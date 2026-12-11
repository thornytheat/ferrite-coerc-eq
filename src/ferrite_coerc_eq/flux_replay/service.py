"""Service implementation for residual reconciliation, 5-mode equivalence, and benchmarking."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Mapping, Sequence

from ferrite_coerc_eq.calcine_batch.contracts import BatchIntakeConfig, CalcineBoatRecord
from ferrite_coerc_eq.calcine_batch.service import CalcineBatchService
from ferrite_coerc_eq.coercive_grad.contracts import CoerciveModelWeights
from ferrite_coerc_eq.coercive_grad.service import CoerciveGradService, default_model_weights, merge_accumulator_states, predict_hcj
from ferrite_coerc_eq.hysteresis_sum.service import HysteresisSumService
from ferrite_coerc_eq.magnet_gate.contracts import MagnetGatePolicy
from ferrite_coerc_eq.magnet_gate.service import MagnetGateService
from ferrite_coerc_eq.oxide_norm.contracts import NormalizedOxideRow, OxideScaleRule
from ferrite_coerc_eq.oxide_norm.service import OxideNormService

from .contracts import BenchmarkMetrics, FiveModeEquivalenceReport, ModeSnapshot, ResidualReconciliation

ZONES: tuple[str, ...] = ("KZ-A", "KZ-B", "KZ-C", "KZ-D")


def generate_kiln_lots(
    count: int, seed: int = 1415, base_ts: int = 1765360000, include_edge_cases: bool = True,
) -> list[CalcineBoatRecord]:
    """Generate deterministic synthetic ferrite rotary kiln boat measurements."""
    rng = random.Random(seed)
    records: list[CalcineBoatRecord] = []
    for idx in range(count):
        zone = ZONES[idx % len(ZONES)]
        ts = base_ts + idx * 15
        is_pad = include_edge_cases and idx > 0 and idx % 23 == 0
        is_laco = include_edge_cases and not is_pad and idx % 19 == 0
        is_spike = include_edge_cases and not is_pad and not is_laco and idx % 31 == 0

        fe_sr = 5.86 + rng.uniform(-0.14, 0.14)
        temp_c = 1215.0 + (idx % 4) * 12.0 + rng.uniform(-18.0, 18.0)
        rpm = 1.20 + rng.uniform(-0.16, 0.16)
        o2 = 19.2 + rng.uniform(-1.6, 1.6)
        hcj = 272.0 + 18.0 * (fe_sr - 5.86) + 0.15 * (temp_c - 1215.0) - 9.0 * (rpm - 1.20) + 1.8 * (o2 - 19.2) + rng.uniform(-3.0, 3.0)
        grade, mass = "STD", round(4.2 + rng.uniform(0.0, 1.4), 3)

        if is_laco:
            grade, hcj = "La-Co", 388.0 + rng.uniform(-18.0, 22.0)
        elif is_spike:
            hcj = 412.0 + rng.uniform(5.0, 25.0)
        elif is_pad:
            mass, hcj = 0.0, 0.0

        records.append(
            CalcineBoatRecord(
                f"BOAT-{idx:05d}", zone, ts,
                None if (include_edge_cases and idx % 17 == 0 and not is_pad) else round(fe_sr, 6),
                round(temp_c, 4), round(rpm, 5), round(o2, 4), round(hcj, 5), mass, grade, is_pad,
            )
        )
    return records


class FluxReplayService:
    """Provides residual auditing, 5-mode equivalence verification, and O(N) benchmarking."""

    def __init__(self) -> None:
        self._batch = CalcineBatchService()
        self._reducer = HysteresisSumService()

    def reconcile_residuals(
        self, rows: Sequence[NormalizedOxideRow], weights_by_key: Mapping[tuple[str, int, str], float],
        pre_weights: CoerciveModelWeights, post_weights: CoerciveModelWeights,
    ) -> ResidualReconciliation:
        """Compare weighted coercivity MAE and RMSE before and after a gradient update."""
        w_sum = pre_abs = post_abs = pre_sq = post_sq = 0.0
        active = 0
        for row in sorted(rows, key=lambda r: r.canonical_key()):
            if not row.is_active:
                continue
            w = float(weights_by_key.get(row.canonical_key(), 1.0))
            if w <= 0.0:
                continue
            e_pre = predict_hcj(pre_weights, row.features) - row.hcj_ka_m
            e_post = predict_hcj(post_weights, row.features) - row.hcj_ka_m
            w_sum += w
            pre_abs += w * abs(e_pre)
            post_abs += w * abs(e_post)
            pre_sq += w * e_pre * e_pre
            post_sq += w * e_post * e_post
            active += 1

        if w_sum <= 0.0 or active == 0:
            return ResidualReconciliation(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)
        pre_mae, post_mae = pre_abs / w_sum, post_abs / w_sum
        return ResidualReconciliation(
            active, w_sum, pre_mae, post_mae, math.sqrt(pre_sq / w_sum),
            math.sqrt(post_sq / w_sum), pre_mae - post_mae, post_mae <= pre_mae + 1e-12,
        )

    def _run_mode(
        self, mode: str, records: Sequence[CalcineBoatRecord], rule: OxideScaleRule, policy: MagnetGatePolicy,
        base_weights: CoerciveModelWeights, chunk_size: int, pad_tail: bool = False,
        by_zone: bool = False, cutoff_ts: int | None = None,
    ) -> ModeSnapshot:
        norm_svc, gate_svc = OxideNormService(rule), MagnetGateService(policy)
        cfg = BatchIntakeConfig(chunk_size=max(1, chunk_size), pad_tail_to_chunk=pad_tail, cutoff_ts=cutoff_ts)
        intake = self._batch.partition_by_zone(records, cfg) if by_zone else self._batch.ingest_and_slice(records, cfg)
        norm_shards = [norm_svc.normalize_shard(s, rule) for s in intake.shards]
        gate_report = gate_svc.evaluate_shards(norm_shards, policy)

        ordered_shards = list(reversed(norm_shards)) if by_zone else norm_shards
        shard_states = [self._reducer.reduce_shard(ns, gate_report.weights_by_key) for ns in ordered_shards]
        merged_red = self._reducer.merge_states(shard_states)

        grad_svc = CoerciveGradService(rule, initial_weights=base_weights)
        if by_zone and ordered_shards:
            acc_states = []
            for ns in ordered_shards:
                w = CoerciveGradService(rule, initial_weights=base_weights)
                w.accumulate_shard(ns, gate_report.weights_by_key, rule)
                acc_states.append(w.state)
            grad_svc.load_merged_state(merge_accumulator_states(acc_states))
        else:
            for ns in ordered_shards:
                grad_svc.accumulate_shard(ns, gate_report.weights_by_key, rule)
        step = grad_svc.commit_step(rule)
        agg = self._reducer.finalize(merged_red)
        return ModeSnapshot(
            mode, agg.hcj_metrics.mean, agg.hcj_metrics.variance,
            step.updated_weights.as_vector(), step.raw_gradient, agg.key_fingerprint, agg.active_count,
        )

    def verify_five_mode_equivalence(
        self, records: Sequence[CalcineBoatRecord], rule: OxideScaleRule, policy: MagnetGatePolicy,
        base_weights: CoerciveModelWeights | None = None, micro_chunk_size: int = 7,
        seed: int = 2026, cutoff_ts: int | None = None, tolerance: float = 1e-12,
    ) -> FiveModeEquivalenceReport:
        """Verify strict equivalence across single, microbatch, full-batch, shuffled, and sharded paths."""
        weights = base_weights if base_weights is not None else default_model_weights(rule)
        shuffled = list(records)
        random.Random(seed).shuffle(shuffled)

        modes = (
            self._run_mode("single", records, rule, policy, weights, 1, cutoff_ts=cutoff_ts),
            self._run_mode("microbatch", records, rule, policy, weights, micro_chunk_size, pad_tail=True, cutoff_ts=cutoff_ts),
            self._run_mode("full_batch", records, rule, policy, weights, max(1, len(records)), cutoff_ts=cutoff_ts),
            self._run_mode("shuffled", shuffled, rule, policy, weights, micro_chunk_size, cutoff_ts=cutoff_ts),
            self._run_mode("sharded", shuffled, rule, policy, weights, micro_chunk_size, by_zone=True, cutoff_ts=cutoff_ts),
        )
        ref = modes[0]
        max_mean_d = max(abs(m.hcj_mean - ref.hcj_mean) for m in modes[1:])
        max_var_d = max(abs(m.hcj_variance - ref.hcj_variance) for m in modes[1:])
        max_w_d = max(abs(a - b) for m in modes[1:] for a, b in zip(m.updated_vector, ref.updated_vector))
        max_g_d = max(abs(a - b) for m in modes[1:] for a, b in zip(m.raw_gradient, ref.raw_gradient))
        fp_ok = all(m.key_fingerprint == ref.key_fingerprint and m.active_count == ref.active_count for m in modes[1:])
        eq = fp_ok and max(max_mean_d, max_var_d, max_w_d, max_g_d) <= tolerance
        return FiveModeEquivalenceReport(eq, max_mean_d, max_var_d, max_w_d, max_g_d, fp_ok, modes)

    def run_linear_benchmark(
        self, lots: int, chunk_size: int, rule: OxideScaleRule, policy: MagnetGatePolicy, seed: int = 1415,
    ) -> BenchmarkMetrics:
        """Measure O(N) chunked throughput, P95 chunk latency, and tracemalloc peak memory."""
        records = generate_kiln_lots(lots, seed=seed, include_edge_cases=True)
        norm_svc, gate_svc = OxideNormService(rule), MagnetGateService(policy)
        base_weights = default_model_weights(rule)

        tracemalloc.start()
        t_start = time.perf_counter()
        lat_ms: list[float] = []
        intake = self._batch.ingest_and_slice(records, BatchIntakeConfig(chunk_size=max(1, chunk_size)))
        grad_svc = CoerciveGradService(rule, initial_weights=base_weights)
        shard_states = []

        for shard in intake.shards:
            c0 = time.perf_counter()
            ns = norm_svc.normalize_shard(shard, rule)
            gr = gate_svc.evaluate_shards((ns,), policy)
            shard_states.append(self._reducer.reduce_shard(ns, gr.weights_by_key))
            grad_svc.accumulate_shard(ns, gr.weights_by_key, rule)
            lat_ms.append((time.perf_counter() - c0) * 1000.0)

        agg = self._reducer.finalize(self._reducer.merge_states(shard_states))
        step = grad_svc.commit_step(rule)
        elapsed = max(1e-9, time.perf_counter() - t_start)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        sorted_lat = sorted(lat_ms) if lat_ms else [0.0]
        p95_idx = min(len(sorted_lat) - 1, max(0, math.ceil(0.95 * len(sorted_lat)) - 1))
        probe = self.verify_five_mode_equivalence(records[: min(len(records), 48)], rule, policy, base_weights=base_weights)
        max_delta = max(probe.max_mean_delta, probe.max_variance_delta, probe.max_weight_delta, probe.max_grad_delta)
        return BenchmarkMetrics(
            lots, chunk_size, len(intake.shards), elapsed, lots / elapsed,
            sorted_lat[p95_idx], peak_bytes / 1024.0, agg.active_count, max_delta if step.step_applied else 0.0,
        )
