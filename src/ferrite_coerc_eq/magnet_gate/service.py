"""Service implementation for physical bounds gating and high-coercivity long-tail protection."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from ferrite_coerc_eq.hysteresis_sum.contracts import HysteresisAggregate
from ferrite_coerc_eq.oxide_norm.contracts import NormalizedOxideRow, NormalizedShard

from .contracts import BatchGateReport, MagnetGatePolicy, RecordGateDecision, ShardHealthVerdict


def load_gate_policy(config_path: str | Path | None = None) -> MagnetGatePolicy:
    """Load magnetic probe gate bounds from config/flux_bounds.json if available."""
    candidate = Path(config_path) if config_path is not None else Path(__file__).resolve().parents[3] / "config" / "flux_bounds.json"
    if not candidate.is_file():
        return MagnetGatePolicy()
    raw = json.loads(candidate.read_text(encoding="utf-8"))
    return MagnetGatePolicy(
        hcj_min_ka_m=float(raw.get("hcj_min_ka_m", 160.0)),
        hcj_max_ka_m=float(raw.get("hcj_max_ka_m", 360.0)),
        longtail_grades=tuple(str(g) for g in raw.get("longtail_grades", ("La-Co", "La-Co-Ca"))),
        longtail_hcj_min_ka_m=float(raw.get("longtail_hcj_min_ka_m", 340.0)),
        longtail_hcj_max_ka_m=float(raw.get("longtail_hcj_max_ka_m", 450.0)),
        longtail_min_weight=float(raw.get("longtail_min_weight", 0.85)),
        probe_spike_delta_ka_m=float(raw.get("probe_spike_delta_ka_m", 85.0)),
        probe_spike_downweight=float(raw.get("probe_spike_downweight", 0.20)),
        accretion_rpm_floor=float(raw.get("accretion_rpm_floor", 0.45)),
        accretion_rpm_ceiling=float(raw.get("accretion_rpm_ceiling", 2.40)),
        accretion_downweight=float(raw.get("accretion_downweight", 0.25)),
        max_shard_quarantine_ratio=float(raw.get("max_shard_quarantine_ratio", 0.35)),
    )


class MagnetGateService:
    """Evaluates per-boat magnetic probe anomalies while preserving doped long-tail powder."""

    def __init__(self, policy: MagnetGatePolicy | None = None) -> None:
        self._policy = policy if policy is not None else load_gate_policy()

    @property
    def policy(self) -> MagnetGatePolicy:
        return self._policy

    def evaluate_row(self, row: NormalizedOxideRow, policy: MagnetGatePolicy | None = None) -> RecordGateDecision:
        """Assign an order-invariant weight and disposition to a single normalized row."""
        pol = policy or self._policy
        key = row.canonical_key()
        if not row.is_active:
            return RecordGateDecision(key, "padded", 0.0, "empty_or_padded_boat")

        hcj = row.hcj_ka_m
        if not math.isfinite(hcj) or hcj <= 0.0 or hcj < pol.hcj_min_ka_m:
            return RecordGateDecision(key, "quarantined", 0.0, "hcj_below_physical_floor")

        rpm = row.raw_drum_rpm
        accretion = rpm is not None and math.isfinite(rpm) and (rpm < pol.accretion_rpm_floor or rpm > pol.accretion_rpm_ceiling)

        if row.dopant_grade in pol.longtail_grades and pol.longtail_hcj_min_ka_m <= hcj <= pol.longtail_hcj_max_ka_m:
            if accretion:
                return RecordGateDecision(key, "downweighted", max(pol.accretion_downweight, 0.35), "longtail_with_kiln_accretion")
            return RecordGateDecision(key, "longtail_preserved", max(pol.longtail_min_weight, 0.90), "high_coercivity_laco_preserved")

        if hcj > pol.longtail_hcj_max_ka_m:
            return RecordGateDecision(key, "quarantined", 0.0, "hcj_above_physical_ceiling")
        if hcj > pol.hcj_max_ka_m:
            if (hcj - pol.hcj_max_ka_m) > pol.probe_spike_delta_ka_m:
                return RecordGateDecision(key, "quarantined", 0.0, "probe_spike_exceeded")
            return RecordGateDecision(key, "downweighted", pol.probe_spike_downweight, "probe_spike_downweighted")
        if accretion:
            return RecordGateDecision(key, "downweighted", pol.accretion_downweight, "kiln_wall_accretion_rpm")
        if sum(1 for flag in row.missing_mask if flag) >= 3:
            return RecordGateDecision(key, "downweighted", 0.50, "sparse_sensor_channels")
        return RecordGateDecision(key, "accepted", 1.0, "nominal")

    def evaluate_rows(self, rows: Sequence[NormalizedOxideRow], policy: MagnetGatePolicy | None = None) -> BatchGateReport:
        """Evaluate all rows in canonical order and summarize gate disposition counts."""
        pol = policy or self._policy
        decisions: list[RecordGateDecision] = []
        weights_by_key: dict[tuple[str, int, str], float] = {}
        counts = {"accepted": 0, "downweighted": 0, "quarantined": 0, "longtail_preserved": 0, "padded": 0}

        for row in sorted(rows, key=lambda r: r.canonical_key()):
            dec = self.evaluate_row(row, pol)
            decisions.append(dec)
            counts[dec.status] += 1
            if dec.status != "padded":
                weights_by_key[dec.canonical_key] = dec.weight

        active_total = counts["accepted"] + counts["downweighted"] + counts["quarantined"] + counts["longtail_preserved"]
        q_ratio = (counts["quarantined"] / active_total) if active_total > 0 else 0.0
        if active_total == 0:
            verdict = "empty_active_batch"
        elif q_ratio > pol.max_shard_quarantine_ratio:
            verdict = "quarantined_shard"
        elif counts["quarantined"] > 0 or counts["downweighted"] > 0:
            verdict = "degraded"
        else:
            verdict = "pass"

        return BatchGateReport(
            tuple(decisions), weights_by_key, counts["accepted"], counts["downweighted"],
            counts["quarantined"], counts["longtail_preserved"], counts["padded"], q_ratio, verdict,
        )

    def evaluate_shards(self, shards: Sequence[NormalizedShard], policy: MagnetGatePolicy | None = None) -> BatchGateReport:
        return self.evaluate_rows([row for shard in shards for row in shard.rows], policy=policy)

    def assess_aggregate_health(
        self,
        aggregate: HysteresisAggregate,
        gate_report: BatchGateReport,
        policy: MagnetGatePolicy | None = None,
    ) -> ShardHealthVerdict:
        """Validate post-reduction coercivity aggregate against physical operating bounds."""
        pol = policy or self._policy
        warnings: list[str] = []
        hcj_mean, hcj_std = aggregate.hcj_metrics.mean, aggregate.hcj_metrics.std

        if aggregate.active_count == 0:
            warnings.append("no_active_samples_after_gating")
        else:
            if hcj_mean < pol.hcj_min_ka_m or hcj_mean > pol.longtail_hcj_max_ka_m:
                warnings.append("aggregate_hcj_mean_out_of_physical_envelope")
            if hcj_std > pol.probe_spike_delta_ka_m:
                warnings.append("elevated_coercivity_dispersion")
        if gate_report.quarantine_ratio > pol.max_shard_quarantine_ratio:
            warnings.append("quarantine_ratio_exceeds_shard_limit")

        if any(w in warnings for w in ("no_active_samples_after_gating", "quarantine_ratio_exceeds_shard_limit")):
            verdict = "quarantined_shard"
        elif warnings or gate_report.verdict == "degraded":
            verdict = "degraded"
        else:
            verdict = "pass"
        return ShardHealthVerdict(verdict, hcj_mean, hcj_std, gate_report.quarantine_ratio, tuple(warnings))
