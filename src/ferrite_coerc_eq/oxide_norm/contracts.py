"""Public contracts for versioned ferrite oxide feature normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "fe_sr_ratio",
    "peak_temp_c",
    "drum_rpm",
    "o2_kpa",
)


@dataclass(frozen=True)
class OxideScaleRule:
    """Versioned normalization and regularization rule for a kiln calcination recipe."""

    rule_version: str
    feature_means: tuple[float, float, float, float]
    feature_scales: tuple[float, float, float, float]
    missing_sentinels: tuple[float, ...] = (-999.0, -9999.0)
    ridge_lambda: float = 0.015
    learning_rate: float = 0.08
    grad_clip_norm: float = 12.0
    scale_floor: float = 1e-12
    extreme_clip_limit: float = 25.0
    rule_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "feature_means": list(self.feature_means),
            "feature_scales": list(self.feature_scales),
            "missing_sentinels": list(self.missing_sentinels),
            "ridge_lambda": self.ridge_lambda,
            "learning_rate": self.learning_rate,
            "grad_clip_norm": self.grad_clip_norm,
            "scale_floor": self.scale_floor,
            "extreme_clip_limit": self.extreme_clip_limit,
            "rule_digest": self.rule_digest,
        }


@dataclass(frozen=True)
class NormalizedOxideRow:
    """Normalized kiln boat record carrying sentinel masks and rule version bindings."""

    boat_id: str
    kiln_zone: str
    fired_ts: int
    features: tuple[float, float, float, float]
    missing_mask: tuple[bool, bool, bool, bool]
    hcj_ka_m: float
    raw_drum_rpm: float | None
    dopant_grade: str
    is_active: bool
    rule_version: str
    rule_digest: str

    def canonical_key(self) -> tuple[str, int, str]:
        return (self.kiln_zone, self.fired_ts, self.boat_id)


@dataclass(frozen=True)
class OxideNormSummary:
    """Diagnostics captured during normalization of one or more shards."""

    rule_version: str
    rule_digest: str
    active_rows: int
    padded_rows: int
    sentinel_hits: tuple[int, int, int, int]
    zero_variance_guards: int
    extreme_scale_clamps: int


@dataclass(frozen=True)
class NormalizedShard:
    """Normalized shard paired with its diagnostic counters."""

    shard_id: str
    rows: tuple[NormalizedOxideRow, ...]
    summary: OxideNormSummary
