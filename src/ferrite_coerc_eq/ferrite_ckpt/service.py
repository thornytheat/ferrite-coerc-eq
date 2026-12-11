"""SQLite WAL persistence service for calcine rules, receipts, checkpoints, and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ferrite_coerc_eq.coercive_grad.contracts import CoerciveModelWeights
from ferrite_coerc_eq.magnet_gate.contracts import MagnetGatePolicy
from ferrite_coerc_eq.oxide_norm.contracts import OxideScaleRule

from .contracts import (
    CheckpointRecord, CommitBatchResult, IdempotencyConflictError,
    LotNotFoundError, LotReceipt, RetractionResult, RevisionConflictError,
    RuleVersionConflictError,
)

DEFAULT_CHECKPOINT_ID = "primary"
BASELINE_HCJ_BIAS = 270.0
SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS calcine_rules (rule_version TEXT PRIMARY KEY, rule_digest TEXT NOT NULL, rule_json TEXT NOT NULL, policy_json TEXT NOT NULL, is_active INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS checkpoints (checkpoint_id TEXT PRIMARY KEY, revision INTEGER NOT NULL, rule_version TEXT NOT NULL, rule_digest TEXT NOT NULL, weights_json TEXT NOT NULL, accum_samples INTEGER NOT NULL, total_weight REAL NOT NULL, residual_mae REAL NOT NULL, updated_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS lot_receipts (batch_key TEXT PRIMARY KEY, checkpoint_id TEXT NOT NULL, rule_version TEXT NOT NULL, rule_digest TEXT NOT NULL, payload_hash TEXT NOT NULL, status TEXT NOT NULL, accepted_count INTEGER NOT NULL, quarantined_count INTEGER NOT NULL, checkpoint_revision INTEGER NOT NULL, prev_weights_json TEXT NOT NULL, prev_accum_samples INTEGER NOT NULL, prev_total_weight REAL NOT NULL, prev_residual_mae REAL NOT NULL, summary_json TEXT NOT NULL, committed_at TEXT NOT NULL, retracted_at TEXT);"
    "CREATE TABLE IF NOT EXISTS checkpoint_history (history_id INTEGER PRIMARY KEY AUTOINCREMENT, checkpoint_id TEXT NOT NULL, revision INTEGER NOT NULL, rule_version TEXT NOT NULL, rule_digest TEXT NOT NULL, weights_json TEXT NOT NULL, batch_key TEXT NOT NULL, reason TEXT NOT NULL, recorded_at TEXT NOT NULL);"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class FerriteCheckpointStore:
    """Thread-safe SQLite WAL store managing rule versions, idempotent receipts, and optimistic locks."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
                self._conn.execute("PRAGMA synchronous = NORMAL")
                self._conn.execute("PRAGMA busy_timeout = 3000")
            self._conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def ensure_initialized(self, rule: OxideScaleRule, policy: MagnetGatePolicy, checkpoint_id: str = DEFAULT_CHECKPOINT_ID) -> CheckpointRecord:
        """Ensure an active rule and primary checkpoint exist in the database."""
        with self._lock:
            if self.get_active_rule() is None:
                self.register_rule(rule, policy=policy, activate=True, checkpoint_id=checkpoint_id)
            ckpt = self.get_checkpoint(checkpoint_id)
            if ckpt is None:
                active_rule, _ = self.get_active_rule() or (rule, policy)
                ckpt = self._create_initial_checkpoint(active_rule, checkpoint_id)
            return ckpt

    def _create_initial_checkpoint(self, rule: OxideScaleRule, checkpoint_id: str) -> CheckpointRecord:
        now = _utc_now()
        w = CoerciveModelWeights(BASELINE_HCJ_BIAS, (0.0, 0.0, 0.0, 0.0), rule.rule_version, rule.rule_digest)
        self._conn.execute("INSERT INTO checkpoints VALUES (?, 0, ?, ?, ?, 0, 0.0, 0.0, ?)", (checkpoint_id, rule.rule_version, rule.rule_digest, json.dumps(w.to_dict(), sort_keys=True), now))
        return CheckpointRecord(checkpoint_id, 0, rule.rule_version, rule.rule_digest, w, 0, 0.0, 0.0, now)

    def _log_history(self, ckpt_id: str, rev: int, rule_ver: str, rule_dig: str, wj: str, batch_key: str, reason: str, ts: str) -> None:
        self._conn.execute("INSERT INTO checkpoint_history (checkpoint_id, revision, rule_version, rule_digest, weights_json, batch_key, reason, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (ckpt_id, rev, rule_ver, rule_dig, wj, batch_key, reason, ts))

    def register_rule(self, rule: OxideScaleRule, policy: MagnetGatePolicy | None = None, activate: bool = True, checkpoint_id: str = DEFAULT_CHECKPOINT_ID) -> CheckpointRecord:
        """Persist a rule version; when activated on version change, reset checkpoint cleanly."""
        pol, now = policy if policy is not None else MagnetGatePolicy(), _utc_now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if activate:
                    self._conn.execute("UPDATE calcine_rules SET is_active = 0")
                self._conn.execute(
                    "INSERT INTO calcine_rules VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(rule_version) DO UPDATE SET rule_digest=excluded.rule_digest, rule_json=excluded.rule_json, policy_json=excluded.policy_json, is_active=excluded.is_active",
                    (rule.rule_version, rule.rule_digest, json.dumps(rule.to_dict(), sort_keys=True), json.dumps(pol.to_dict(), sort_keys=True), int(activate), now),
                )
                ckpt = self.get_checkpoint(checkpoint_id)
                if ckpt is None:
                    ckpt = self._create_initial_checkpoint(rule, checkpoint_id)
                elif activate and (ckpt.rule_version != rule.rule_version or ckpt.rule_digest != rule.rule_digest):
                    new_rev = ckpt.revision + 1
                    rw = CoerciveModelWeights(BASELINE_HCJ_BIAS, (0.0, 0.0, 0.0, 0.0), rule.rule_version, rule.rule_digest)
                    wj = json.dumps(rw.to_dict(), sort_keys=True)
                    self._conn.execute("UPDATE checkpoints SET revision=?, rule_version=?, rule_digest=?, weights_json=?, accum_samples=0, total_weight=0.0, residual_mae=0.0, updated_at=? WHERE checkpoint_id=?", (new_rev, rule.rule_version, rule.rule_digest, wj, now, checkpoint_id))
                    self._log_history(checkpoint_id, new_rev, rule.rule_version, rule.rule_digest, wj, f"rule-switch:{rule.rule_version}", "rule_version_activated", now)
                    ckpt = CheckpointRecord(checkpoint_id, new_rev, rule.rule_version, rule.rule_digest, rw, 0, 0.0, 0.0, now)
                self._conn.execute("COMMIT")
                return ckpt
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_active_rule(self) -> tuple[OxideScaleRule, MagnetGatePolicy] | None:
        with self._lock:
            row = self._conn.execute("SELECT rule_json, policy_json FROM calcine_rules WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                return None
            r, p = json.loads(row["rule_json"]), json.loads(row["policy_json"])
            rule = OxideScaleRule(str(r["rule_version"]), tuple(float(v) for v in r["feature_means"]), tuple(float(v) for v in r["feature_scales"]), tuple(float(v) for v in r["missing_sentinels"]), float(r["ridge_lambda"]), float(r["learning_rate"]), float(r["grad_clip_norm"]), float(r.get("scale_floor", 1e-12)), float(r.get("extreme_clip_limit", 25.0)), str(r["rule_digest"]))
            policy = MagnetGatePolicy(float(p["hcj_min_ka_m"]), float(p["hcj_max_ka_m"]), tuple(str(g) for g in p["longtail_grades"]), float(p["longtail_hcj_min_ka_m"]), float(p["longtail_hcj_max_ka_m"]), float(p["longtail_min_weight"]), float(p["probe_spike_delta_ka_m"]), float(p["probe_spike_downweight"]), float(p["accretion_rpm_floor"]), float(p["accretion_rpm_ceiling"]), float(p["accretion_downweight"]), float(p["max_shard_quarantine_ratio"]))
            return rule, policy

    def get_checkpoint(self, checkpoint_id: str = DEFAULT_CHECKPOINT_ID) -> CheckpointRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)).fetchone()
            return self._row_to_checkpoint(row) if row is not None else None

    def list_checkpoints(self) -> list[CheckpointRecord]:
        with self._lock:
            return [self._row_to_checkpoint(r) for r in self._conn.execute("SELECT * FROM checkpoints ORDER BY checkpoint_id").fetchall()]

    def get_receipt(self, batch_key: str) -> LotReceipt | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM lot_receipts WHERE batch_key = ?", (batch_key,)).fetchone()
            return self._row_to_receipt(row) if row is not None else None

    def list_receipts(self, limit: int = 20) -> list[LotReceipt]:
        with self._lock:
            return [self._row_to_receipt(r) for r in self._conn.execute("SELECT * FROM lot_receipts ORDER BY committed_at DESC LIMIT ?", (int(limit),)).fetchall()]

    def list_history(self, checkpoint_id: str = DEFAULT_CHECKPOINT_ID, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT revision, rule_version, rule_digest, batch_key, reason, recorded_at FROM checkpoint_history WHERE checkpoint_id = ? ORDER BY history_id DESC LIMIT ?", (checkpoint_id, int(limit))).fetchall()
            return [dict(r) for r in rows]

    def commit_batch(self, batch_key: str, payload_hash: str, new_weights: CoerciveModelWeights, accepted_count: int, quarantined_count: int, batch_weight: float, residual_mae: float, summary: dict[str, Any], expected_revision: int | None = None, checkpoint_id: str = DEFAULT_CHECKPOINT_ID) -> CommitBatchResult:
        """Atomically commit a batch receipt and advance checkpoint with optimistic lock."""
        now = _utc_now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM lot_receipts WHERE batch_key = ?", (batch_key,)).fetchone()
                if existing is not None:
                    if existing["payload_hash"] != payload_hash:
                        raise IdempotencyConflictError(f"batch_key '{batch_key}' already exists with different payload digest")
                    ckpt = self.get_checkpoint(checkpoint_id)
                    assert ckpt is not None
                    self._conn.execute("COMMIT")
                    return CommitBatchResult(ckpt, self._row_to_receipt(existing), True)
                ckpt = self.get_checkpoint(checkpoint_id)
                if ckpt is None:
                    raise RuntimeError(f"Checkpoint '{checkpoint_id}' is not initialized")
                # Rule-binding guard: a batch computed under an old rule must never
                # overwrite a checkpoint already bound to a newly activated rule.
                if (
                    new_weights.rule_version != ckpt.rule_version
                    or (new_weights.rule_digest and ckpt.rule_digest and new_weights.rule_digest != ckpt.rule_digest)
                ):
                    raise RuleVersionConflictError(
                        f"Batch bound to rule {new_weights.rule_version}/{new_weights.rule_digest} "
                        f"cannot commit to checkpoint bound to {ckpt.rule_version}/{ckpt.rule_digest}"
                    )
                target_rev = ckpt.revision if expected_revision is None else expected_revision
                if target_rev != ckpt.revision:
                    raise RevisionConflictError(f"Expected revision {target_rev}, current is {ckpt.revision}")
                next_rev, next_samples, next_weight = ckpt.revision + 1, ckpt.accum_samples + accepted_count, ckpt.total_weight + batch_weight
                wj, prev_wj = json.dumps(new_weights.to_dict(), sort_keys=True), json.dumps(ckpt.weights.to_dict(), sort_keys=True)
                cur = self._conn.execute("UPDATE checkpoints SET revision=?, rule_version=?, rule_digest=?, weights_json=?, accum_samples=?, total_weight=?, residual_mae=?, updated_at=? WHERE checkpoint_id=? AND revision=?", (next_rev, new_weights.rule_version, new_weights.rule_digest, wj, next_samples, next_weight, float(residual_mae), now, checkpoint_id, target_rev))
                if cur.rowcount != 1:
                    raise RevisionConflictError(f"Concurrent revision update detected for '{checkpoint_id}'")
                self._conn.execute("INSERT INTO lot_receipts VALUES (?, ?, ?, ?, ?, 'committed', ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)", (batch_key, checkpoint_id, new_weights.rule_version, new_weights.rule_digest, payload_hash, accepted_count, quarantined_count, next_rev, prev_wj, ckpt.accum_samples, ckpt.total_weight, ckpt.residual_mae, json.dumps(summary, sort_keys=True), now))
                self._log_history(checkpoint_id, next_rev, new_weights.rule_version, new_weights.rule_digest, wj, batch_key, "batch_committed", now)
                self._conn.execute("COMMIT")
                updated_ckpt = CheckpointRecord(checkpoint_id, next_rev, new_weights.rule_version, new_weights.rule_digest, new_weights, next_samples, next_weight, float(residual_mae), now)
                receipt = LotReceipt(batch_key, checkpoint_id, new_weights.rule_version, new_weights.rule_digest, payload_hash, "committed", accepted_count, quarantined_count, next_rev, summary, now, None)
                return CommitBatchResult(updated_ckpt, receipt, False)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_lot(self, batch_key: str, reason: str = "late_kiln_lot_retraction") -> RetractionResult:
        """Retract a previously committed lot and roll back its checkpoint snapshot atomically."""
        now = _utc_now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT * FROM lot_receipts WHERE batch_key = ?", (batch_key,)).fetchone()
                if row is None:
                    raise LotNotFoundError(f"Unknown batch_key: {batch_key}")
                ckpt_id = str(row["checkpoint_id"])
                ckpt = self.get_checkpoint(ckpt_id)
                assert ckpt is not None
                if row["status"] == "retracted":
                    self._conn.execute("COMMIT")
                    return RetractionResult(batch_key, ckpt, True, ckpt.revision, reason)
                prev_w = CoerciveModelWeights.from_dict(json.loads(row["prev_weights_json"]))
                # Rule-binding guard: a lot committed under an old rule must not roll a
                # checkpoint that has since switched to a new rule back onto old weights.
                if (
                    prev_w.rule_version != ckpt.rule_version
                    or (prev_w.rule_digest and ckpt.rule_digest and prev_w.rule_digest != ckpt.rule_digest)
                ):
                    raise RuleVersionConflictError(
                        f"Cannot retract lot '{batch_key}' bound to rule {prev_w.rule_version}: "
                        f"checkpoint is now bound to {ckpt.rule_version}"
                    )
                prev_samples, prev_weight, prev_mae = int(row["prev_accum_samples"]), float(row["prev_total_weight"]), float(row["prev_residual_mae"])
                old_rev, new_rev, wj = ckpt.revision, ckpt.revision + 1, json.dumps(prev_w.to_dict(), sort_keys=True)
                self._conn.execute("UPDATE lot_receipts SET status='retracted', retracted_at=? WHERE batch_key=?", (now, batch_key))
                self._conn.execute("UPDATE checkpoints SET revision=?, rule_version=?, rule_digest=?, weights_json=?, accum_samples=?, total_weight=?, residual_mae=?, updated_at=? WHERE checkpoint_id=?", (new_rev, prev_w.rule_version, prev_w.rule_digest, wj, prev_samples, prev_weight, prev_mae, now, ckpt_id))
                self._log_history(ckpt_id, new_rev, prev_w.rule_version, prev_w.rule_digest, wj, batch_key, f"retract:{reason}", now)
                self._conn.execute("COMMIT")
                rolled = CheckpointRecord(ckpt_id, new_rev, prev_w.rule_version, prev_w.rule_digest, prev_w, prev_samples, prev_weight, prev_mae, now)
                return RetractionResult(batch_key, rolled, False, old_rev, reason)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _row_to_checkpoint(self, row: sqlite3.Row) -> CheckpointRecord:
        return CheckpointRecord(str(row["checkpoint_id"]), int(row["revision"]), str(row["rule_version"]), str(row["rule_digest"]), CoerciveModelWeights.from_dict(json.loads(row["weights_json"])), int(row["accum_samples"]), float(row["total_weight"]), float(row["residual_mae"]), str(row["updated_at"]))

    def _row_to_receipt(self, row: sqlite3.Row) -> LotReceipt:
        return LotReceipt(str(row["batch_key"]), str(row["checkpoint_id"]), str(row["rule_version"]), str(row["rule_digest"]), str(row["payload_hash"]), str(row["status"]), int(row["accepted_count"]), int(row["quarantined_count"]), int(row["checkpoint_revision"]), json.loads(row["summary_json"]), str(row["committed_at"]), str(row["retracted_at"]) if row["retracted_at"] is not None else None)
