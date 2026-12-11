"""Top-level orchestration pipeline connecting all seven ferrite coercivity modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from ferrite_coerc_eq.calcine_batch.contracts import BatchIntakeConfig, CalcineBoatRecord
from ferrite_coerc_eq.calcine_batch.service import CalcineBatchService
from ferrite_coerc_eq.coercive_grad.service import CoerciveGradService, default_model_weights
from ferrite_coerc_eq.ferrite_ckpt.contracts import (
    IdempotencyConflictError,
    RevisionConflictError,
    RuleVersionConflictError,
)
from ferrite_coerc_eq.ferrite_ckpt.ordering import FifoTicketLock
from ferrite_coerc_eq.ferrite_ckpt.service import DEFAULT_CHECKPOINT_ID, FerriteCheckpointStore
from ferrite_coerc_eq.flux_replay.service import FluxReplayService, generate_kiln_lots
from ferrite_coerc_eq.hysteresis_sum.service import HysteresisSumService
from ferrite_coerc_eq.magnet_gate.contracts import MagnetGatePolicy
from ferrite_coerc_eq.magnet_gate.service import MagnetGateService, load_gate_policy
from ferrite_coerc_eq.oxide_norm.contracts import OxideScaleRule
from ferrite_coerc_eq.oxide_norm.service import OxideNormService, build_default_rule, load_default_rule, safe_scaled_ratio

# Bounded re-evaluation attempts when a rule switch lands while a batch is in flight.
MAX_RULE_REBASE_ATTEMPTS = 4


class FerriteCoercivityPipeline:
    """Coordinates intake, normalization, gating, reduction, gradient update, and checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._store = FerriteCheckpointStore(db_path=self._db_path)
        self._batch = CalcineBatchService()
        self._reducer = HysteresisSumService()
        self._replay = FluxReplayService()
        # FIFO admission serializes end-to-end batch accounting so concurrent
        # submissions settle in request-arrival (receipt) order: every batch is
        # computed and committed against one stable checkpoint snapshot, eliminating
        # lost-update overwrites and making concurrency identical to sequential posting.
        self._accounting_lock = FifoTicketLock()
        self._store.ensure_initialized(load_default_rule(), load_gate_policy())
        active = self._store.get_active_rule()
        assert active is not None
        self._rule, self._policy = active
        ckpt = self._store.get_checkpoint(DEFAULT_CHECKPOINT_ID)
        assert ckpt is not None
        self._grad = CoerciveGradService(self._rule, initial_weights=ckpt.weights)

    @property
    def store(self) -> FerriteCheckpointStore:
        return self._store

    @property
    def active_rule(self) -> OxideScaleRule:
        return self._rule

    @property
    def active_policy(self) -> MagnetGatePolicy:
        return self._policy

    def close(self) -> None:
        self._store.close()

    def _sync_from_store(self) -> tuple[OxideScaleRule, MagnetGatePolicy]:
        active = self._store.get_active_rule()
        if active is not None:
            self._rule, self._policy = active
        ckpt = self._store.get_checkpoint(DEFAULT_CHECKPOINT_ID)
        if ckpt is not None:
            self._grad.bind_rule(self._rule, weights=ckpt.weights)
        return self._rule, self._policy

    def health_status(self) -> dict[str, Any]:
        rule, _ = self._sync_from_store()
        ckpt = self._store.get_checkpoint(DEFAULT_CHECKPOINT_ID)
        return {
            "status": "ok", "db_path": self._db_path, "active_rule_version": rule.rule_version,
            "active_rule_digest": rule.rule_digest, "checkpoint_revision": ckpt.revision if ckpt is not None else -1,
        }

    def activate_rule(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Register and activate a new calcination rule, flushing stale accumulator state."""
        rule_version = str(payload.get("rule_version", "")).strip()
        if not rule_version:
            raise ValueError("rule_version is required")
        with self._accounting_lock:
            new_rule = build_default_rule(
                rule_version=rule_version,
                feature_means=payload.get("feature_means", list(self._rule.feature_means)),
                feature_scales=payload.get("feature_scales", list(self._rule.feature_scales)),
                missing_sentinels=payload.get("missing_sentinels", list(self._rule.missing_sentinels)),
                ridge_lambda=float(payload.get("ridge_lambda", self._rule.ridge_lambda)),
                learning_rate=float(payload.get("learning_rate", self._rule.learning_rate)),
                grad_clip_norm=float(payload.get("grad_clip_norm", self._rule.grad_clip_norm)),
            )
            pol_raw = payload.get("gate_policy")
            new_policy = self._policy if not isinstance(pol_raw, dict) else MagnetGatePolicy(
                float(pol_raw.get("hcj_min_ka_m", self._policy.hcj_min_ka_m)),
                float(pol_raw.get("hcj_max_ka_m", self._policy.hcj_max_ka_m)),
                tuple(pol_raw.get("longtail_grades", self._policy.longtail_grades)),
                float(pol_raw.get("longtail_hcj_min_ka_m", self._policy.longtail_hcj_min_ka_m)),
                float(pol_raw.get("longtail_hcj_max_ka_m", self._policy.longtail_hcj_max_ka_m)),
                float(pol_raw.get("longtail_min_weight", self._policy.longtail_min_weight)),
                float(pol_raw.get("probe_spike_delta_ka_m", self._policy.probe_spike_delta_ka_m)),
                float(pol_raw.get("probe_spike_downweight", self._policy.probe_spike_downweight)),
                float(pol_raw.get("accretion_rpm_floor", self._policy.accretion_rpm_floor)),
                float(pol_raw.get("accretion_rpm_ceiling", self._policy.accretion_rpm_ceiling)),
                float(pol_raw.get("accretion_downweight", self._policy.accretion_downweight)),
                float(pol_raw.get("max_shard_quarantine_ratio", self._policy.max_shard_quarantine_ratio)),
            )
            ckpt = self._store.register_rule(new_rule, policy=new_policy, activate=True)
            self._rule, self._policy = new_rule, new_policy
            changed = self._grad.bind_rule(new_rule, weights=ckpt.weights)
            return {"rule": new_rule.to_dict(), "checkpoint": ckpt.to_dict(), "stale_state_cleared": changed}

    def align_batch(
        self, batch_key: str, raw_records: Iterable[CalcineBoatRecord | dict[str, Any]],
        chunk_size: int = 16, cutoff_ts: int | None = None, window_start_ts: int | None = None,
        expected_revision: int | None = None, pad_tail: bool = False,
    ) -> dict[str, Any]:
        """Run end-to-end kiln batch alignment and persist idempotent checkpoint receipt.

        Concurrent submissions are serialized so weights and residuals settle exactly as
        if the batches had been posted one at a time in receipt order. If the active rule
        changes while a batch is in flight, the system (not the caller) decides posting
        timing: the batch is re-evaluated under the current rule before it is allowed to
        touch the checkpoint, so an old-rule batch can never modify new-rule weights.
        """
        if not batch_key or not str(batch_key).strip():
            raise ValueError("batch_key is required")
        norm_batch_key = str(batch_key).strip()
        # Intake (window clipping, canonical ordering, payload digest) is independent of
        # the active rule, so compute it once up front: retries reuse the same hash and
        # the idempotency conflict check still sees the incoming payload digest.
        intake = self._batch.ingest_and_slice(
            raw_records, BatchIntakeConfig(max(1, int(chunk_size)), 0.05, cutoff_ts, window_start_ts, pad_tail),
        )
        with self._accounting_lock:
            # Idempotent fast path: a retried batch returns the original receipt without
            # re-running calibration, even when the caller retries concurrently. A
            # re-submission carrying a different payload under the same key still 409s.
            existing = self._store.get_receipt(norm_batch_key)
            if existing is not None:
                if existing.payload_hash != intake.payload_hash:
                    raise IdempotencyConflictError(
                        f"batch_key '{norm_batch_key}' already exists with different payload digest"
                    )
                return self._build_idempotent_result(existing)

            rebase_count = 0
            while True:
                result = self._evaluate_batch_once(intake)
                try:
                    commit = self._store.commit_batch(
                        norm_batch_key, intake.payload_hash, result["step"].updated_weights,
                        result["aggregate"].active_count, result["gate_report"].quarantined_count,
                        result["step"].total_weight, result["reconcile"].post_mae,
                        result["summary"], expected_revision,
                    )
                except RuleVersionConflictError:
                    rebase_count += 1
                    if rebase_count > MAX_RULE_REBASE_ATTEMPTS:
                        raise
                    # The rule switched while this batch was in flight. The system keeps
                    # accepting measurements but re-evaluates the batch under the rule
                    # currently bound to the checkpoint before posting it.
                    self._sync_from_store()
                    continue
                self._grad.bind_rule(self._rule, weights=commit.checkpoint.weights)
                response = self._build_commit_response(norm_batch_key, commit, result, rebase_count)
                return response

    def _build_idempotent_result(self, receipt: Any) -> dict[str, Any]:
        ckpt = self._store.get_checkpoint(receipt.checkpoint_id)
        assert ckpt is not None
        return {
            "batch_key": receipt.batch_key, "idempotent_replay": True,
            "rule_version": receipt.rule_version, "rule_digest": receipt.rule_digest,
            "intake": {
                "payload_hash": receipt.payload_hash,
                "accepted_count": receipt.accepted_count,
                "quarantined_count": receipt.quarantined_count,
            },
            "aggregate": {}, "gate": {}, "health": {}, "grad_step": {},
            "reconciliation": {}, "checkpoint": ckpt.to_dict(),
        }

    def _evaluate_batch_once(self, intake: Any) -> dict[str, Any]:
        """Evaluate one ingested batch end-to-end against one stable rule/checkpoint snapshot."""
        rule, policy = self._sync_from_store()
        ckpt = self._store.get_checkpoint(DEFAULT_CHECKPOINT_ID)
        assert ckpt is not None

        norm_svc, gate_svc = OxideNormService(rule), MagnetGateService(policy)
        norm_shards = [norm_svc.normalize_shard(s, rule) for s in intake.shards]
        gate_report = gate_svc.evaluate_shards(norm_shards, policy)

        states = [self._reducer.reduce_shard(ns, gate_report.weights_by_key) for ns in norm_shards]
        merged = self._reducer.merge_states(states) if states else self._reducer.empty_state(rule.rule_version, rule.rule_digest)
        aggregate = self._reducer.finalize(merged)
        health = gate_svc.assess_aggregate_health(aggregate, gate_report, policy)

        grad_worker = CoerciveGradService(rule, initial_weights=ckpt.weights)
        for ns in norm_shards:
            grad_worker.accumulate_shard(ns, gate_report.weights_by_key, rule)
        step = grad_worker.commit_step(rule)

        flat_rows = [row for ns in norm_shards for row in ns.rows]
        reconcile = self._replay.reconcile_residuals(flat_rows, gate_report.weights_by_key, step.previous_weights, step.updated_weights)
        summary = {
            "total_input": intake.total_input, "active_count": intake.active_count,
            "padded_count": intake.padded_count, "future_clipped_count": intake.future_clipped_count,
            "key_fingerprint": aggregate.key_fingerprint, "hcj_mean": round(aggregate.hcj_metrics.mean, 6),
            "hcj_std": round(aggregate.hcj_metrics.std, 6), "gate_verdict": health.verdict,
            "pre_mae": round(reconcile.pre_mae, 6), "post_mae": round(reconcile.post_mae, 6),
        }
        return {
            "rule": rule, "intake": intake, "norm_shards": norm_shards,
            "gate_report": gate_report, "aggregate": aggregate, "health": health,
            "step": step, "reconcile": reconcile, "summary": summary,
            "payload_hash": intake.payload_hash,
        }

    def _build_commit_response(self, batch_key: str, commit: Any, result: dict[str, Any], rebase_count: int) -> dict[str, Any]:
        intake, aggregate = result["intake"], result["aggregate"]
        gate_report, health, step, reconcile = (
            result["gate_report"], result["health"], result["step"], result["reconcile"],
        )
        return {
            "batch_key": commit.receipt.batch_key, "idempotent_replay": commit.idempotent_replay,
            "rule_version": result["rule"].rule_version, "rule_digest": result["rule"].rule_digest,
            "rule_rebased": rebase_count > 0, "rule_rebase_count": rebase_count,
            "intake": {
                "total_input": intake.total_input, "active_count": intake.active_count,
                "padded_count": intake.padded_count, "future_clipped_count": intake.future_clipped_count,
                "stale_clipped_count": intake.stale_clipped_count, "payload_hash": intake.payload_hash,
            },
            "aggregate": aggregate.to_dict(), "gate": gate_report.to_dict(), "health": health.to_dict(),
            "grad_step": step.to_dict(), "reconciliation": reconcile.to_dict(), "checkpoint": commit.checkpoint.to_dict(),
        }

    def retract_shard(self, batch_key: str, reason: str = "late_kiln_lot_retraction") -> dict[str, Any]:
        """Retract a previously committed kiln batch and restore checkpoint state."""
        with self._accounting_lock:
            res = self._store.retract_lot(batch_key, reason=reason)
            self._sync_from_store()
            return res.to_dict()

    def inspect_checkpoints(self, limit: int = 20) -> dict[str, Any]:
        """Return active rule, checkpoints, recent receipts, and snapshot history."""
        rule, policy = self._sync_from_store()
        return {
            "active_rule": rule.to_dict(), "gate_policy": policy.to_dict(),
            "checkpoints": [c.to_dict() for c in self._store.list_checkpoints()],
            "receipts": [r.to_dict() for r in self._store.list_receipts(limit=limit)],
            "history": self._store.list_history(limit=limit),
        }

    def run_demo(self) -> dict[str, Any]:
        """Execute an end-to-end multi-zone demonstration including future clipping and retraction."""
        records = generate_kiln_lots(44, seed=1415, include_edge_cases=True)
        cutoff = records[-1].fired_ts
        records.append(CalcineBoatRecord("BOAT-FUTURE-01", "KZ-B", cutoff + 600, 5.91, 1248.0, 1.25, 20.2, 285.0))
        lot1 = self.align_batch("demo-lot-001", records[:24], chunk_size=8, cutoff_ts=cutoff)
        lot2 = self.align_batch("demo-lot-002", records[24:], chunk_size=7, cutoff_ts=cutoff)
        eq = self._replay.verify_five_mode_equivalence(records[:24], self._rule, self._policy, default_model_weights(self._rule), cutoff_ts=cutoff)
        retracted = self.retract_shard("demo-lot-002", reason="late_kiln_recheck")
        return {
            "lot1_revision": lot1["checkpoint"]["revision"], "lot1_hcj_mean": lot1["aggregate"]["hcj_metrics"]["mean"],
            "lot1_longtail_preserved": lot1["gate"]["longtail_preserved_count"], "lot2_future_clipped": lot2["intake"]["future_clipped_count"],
            "five_mode_equivalent": eq.equivalent, "five_mode_max_weight_delta": eq.max_weight_delta,
            "post_retract_revision": retracted["checkpoint"]["revision"],
            "retract_weights_match_lot1": retracted["checkpoint"]["weights"] == lot1["checkpoint"]["weights"],
        }

    def run_fault_replay(self) -> dict[str, Any]:
        """Run adversarial numerical, boundary, version-switch, and rollback checks."""
        rule, policy = load_default_rule(), load_gate_policy()
        lots = generate_kiln_lots(64, seed=2611, include_edge_cases=True)
        eq_report = self._replay.verify_five_mode_equivalence(lots, rule, policy, micro_chunk_size=5)

        offset_rows = [CalcineBoatRecord(f"OFF-{i:02d}", "KZ-B", 1765360000 + i, 5.86, 1220.0, 1.20, 19.2, 1e9 + float(i)) for i in range(1, 6)]
        norm_svc = OxideNormService(rule)
        intake_off = self._batch.ingest_and_slice(offset_rows, BatchIntakeConfig(chunk_size=2))
        agg_off = self._reducer.finalize(self._reducer.merge_states([self._reducer.reduce_shard(norm_svc.normalize_shard(s, rule)) for s in intake_off.shards]))
        offset_var_ok = abs(agg_off.hcj_metrics.variance - 2.0) < 1e-9

        hi_r, _, _ = safe_scaled_ratio(2e120, 1e120, 1e120)
        lo_r, _, _ = safe_scaled_ratio(3e-120, 1e-120, 1e-120)
        zv_r, zv_hit, _ = safe_scaled_ratio(5.86, 5.86, 0.0)
        extreme_ok = abs(hi_r - 1.0) < 1e-12 and abs(lo_r - 2.0) < 1e-12 and zv_hit and zv_r == 0.0

        mem_pipe = FerriteCoercivityPipeline(db_path=":memory:")
        try:
            r1 = mem_pipe.align_batch("fault-lot-1", lots[:20], chunk_size=6)
            r1_dup = mem_pipe.align_batch("fault-lot-1", list(reversed(lots[:20])), chunk_size=4)
            conflict_caught = False
            try:
                mem_pipe.align_batch("fault-lot-2", lots[20:40], chunk_size=6, expected_revision=0)
            except RevisionConflictError:
                conflict_caught = True
            r2 = mem_pipe.align_batch("fault-lot-2", lots[20:40], chunk_size=6, expected_revision=r1["checkpoint"]["revision"])
            rb = mem_pipe.retract_shard("fault-lot-2", reason="fault_replay_rollback")
            sw = mem_pipe.activate_rule({"rule_version": "kiln-rule-2026.02", "learning_rate": 0.05})
            ckpt_ok = (
                r1_dup["idempotent_replay"] and conflict_caught
                and rb["checkpoint"]["weights"] == r1["checkpoint"]["weights"]
                and sw["stale_state_cleared"] and sw["checkpoint"]["accum_samples"] == 0 and r2["checkpoint"]["revision"] == 2
            )
        finally:
            mem_pipe.close()

        checks = {
            "five_mode_equivalence": eq_report.equivalent,
            "large_offset_variance_preserved": offset_var_ok,
            "extreme_scale_and_zero_var_safe": extreme_ok,
            "checkpoint_idempotency_lock_rollback_and_rule_switch": ckpt_ok,
        }
        return {
            "all_passed": all(checks.values()), "checks": checks,
            "five_mode_max_weight_delta": eq_report.max_weight_delta, "large_offset_variance": agg_off.hcj_metrics.variance,
        }
