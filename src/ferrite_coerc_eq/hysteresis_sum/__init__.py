"""Deterministic multi-shard fixed-point reduction for kiln coercivity distributions."""

from .contracts import VALUE_SCALE, WEIGHT_SCALE, FixedMomentBucket, HysteresisAggregate, MomentMetrics, ShardReductionState
from .service import (
    HysteresisSumService, empty_moment_bucket, float_to_fixed_value,
    float_to_fixed_weight, merge_moment_buckets, moment_bucket_metrics,
)

__all__ = [
    "FixedMomentBucket", "HysteresisAggregate", "HysteresisSumService", "MomentMetrics", "ShardReductionState",
    "VALUE_SCALE", "WEIGHT_SCALE", "empty_moment_bucket", "float_to_fixed_value",
    "float_to_fixed_weight", "merge_moment_buckets", "moment_bucket_metrics",
]
