"""Public contracts for ferrite physical bounds gating and anomaly downweighting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MagnetGatePolicy:
    """Physical bounds and downweighting parameters for rotary kiln magnetic probes."""

    hcj_min_ka_m: float = 160.0
    hcj_max_ka_m: float = 360.0
    longtail_grades: tuple[str, ...] = ("La-Co", "La-Co-Ca")
    longtail_hcj_min_ka_m: float = 340.0
    longtail_hcj_max_ka_m: float = 450.0
    longtail_min_weight: float = 0.85
    probe_spike_delta_ka_m: float = 85.0
    probe_spike_downweight: float = 0.20
    accretion_rpm_floor: float = 0.45
    accretion_rpm_ceiling: float = 2.40
    accretion_downweight: float = 0.25
    max_shard_quarantine_ratio: float = 0.35

    def to_dict(self) -> dict[str, Any]:
        return {
            "hcj_min_ka_m": self.hcj_min_ka_m,
            "hcj_max_ka_m": self.hcj_max_ka_m,
            "longtail_grades": list(self.longtail_grades),
            "longtail_hcj_min_ka_m": self.longtail_hcj_min_ka_m,
            "longtail_hcj_max_ka_m": self.longtail_hcj_max_ka_m,
            "longtail_min_weight": self.longtail_min_weight,
            "probe_spike_delta_ka_m": self.probe_spike_delta_ka_m,
            "probe_spike_downweight": self.probe_spike_downweight,
            "accretion_rpm_floor": self.accretion_rpm_floor,
            "accretion_rpm_ceiling": self.accretion_rpm_ceiling,
            "accretion_downweight": self.accretion_downweight,
            "max_shard_quarantine_ratio": self.max_shard_quarantine_ratio,
        }


@dataclass(frozen=True)
class RecordGateDecision:
    """Deterministic per-boat gating weight and disposition."""

    canonical_key: tuple[str, int, str]
    status: str
    weight: float
    reason: str


@dataclass(frozen=True)
class BatchGateReport:
    """Aggregated gating decisions across a batch or shard."""

    decisions: tuple[RecordGateDecision, ...]
    weights_by_key: dict[tuple[str, int, str], float]
    accepted_count: int
    downweighted_count: int
    quarantined_count: int
    longtail_preserved_count: int
    padded_count: int
    quarantine_ratio: float
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted_count": self.accepted_count,
            "downweighted_count": self.downweighted_count,
            "quarantined_count": self.quarantined_count,
            "longtail_preserved_count": self.longtail_preserved_count,
            "padded_count": self.padded_count,
            "quarantine_ratio": round(self.quarantine_ratio, 6),
            "verdict": self.verdict,
        }


@dataclass(frozen=True)
class ShardHealthVerdict:
    """Post-reduction physical sanity verdict over merged coercivity aggregates."""

    verdict: str
    hcj_mean: float
    hcj_std: float
    quarantine_ratio: float
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "hcj_mean": round(self.hcj_mean, 6),
            "hcj_std": round(self.hcj_std, 6),
            "quarantine_ratio": round(self.quarantine_ratio, 6),
            "warnings": list(self.warnings),
        }
