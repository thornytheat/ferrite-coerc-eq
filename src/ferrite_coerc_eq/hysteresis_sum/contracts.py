"""Public contracts for fixed-point deterministic shard reduction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

VALUE_SCALE: int = 10**15
WEIGHT_SCALE: int = 10**9


@dataclass(frozen=True)
class FixedMomentBucket:
    """Exact integer anchor-shifted weighted first and second moment accumulator."""

    count: int = 0
    weight_q: int = 0
    anchor_q: int = 0
    m1_q: int = 0
    m2_q: int = 0


@dataclass(frozen=True)
class MomentMetrics:
    """Decoded floating-point summary derived from an exact FixedMomentBucket."""

    count: int
    total_weight: float
    mean: float
    variance: float
    std: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "total_weight": self.total_weight,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
        }


@dataclass(frozen=True)
class ShardReductionState:
    """Associative, commutative fixed-point state for one or more kiln shards."""

    rule_version: str
    rule_digest: str
    active_count: int
    padded_skipped: int
    zero_weight_skipped: int
    hcj_bucket: FixedMomentBucket
    feature_buckets: tuple[FixedMomentBucket, FixedMomentBucket, FixedMomentBucket, FixedMomentBucket]
    zone_buckets: dict[str, FixedMomentBucket] = field(default_factory=dict)
    key_xor_acc: int = 0


@dataclass(frozen=True)
class HysteresisAggregate:
    """Finalized coercivity distribution statistics after merging all kiln shards."""

    rule_version: str
    rule_digest: str
    active_count: int
    padded_skipped: int
    zero_weight_skipped: int
    hcj_metrics: MomentMetrics
    feature_metrics: tuple[MomentMetrics, MomentMetrics, MomentMetrics, MomentMetrics]
    zone_means: dict[str, float]
    zone_stds: dict[str, float]
    key_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "rule_digest": self.rule_digest,
            "active_count": self.active_count,
            "padded_skipped": self.padded_skipped,
            "zero_weight_skipped": self.zero_weight_skipped,
            "hcj_metrics": self.hcj_metrics.to_dict(),
            "feature_metrics": [m.to_dict() for m in self.feature_metrics],
            "zone_means": dict(sorted(self.zone_means.items())),
            "zone_stds": dict(sorted(self.zone_stds.items())),
            "key_fingerprint": self.key_fingerprint,
        }
