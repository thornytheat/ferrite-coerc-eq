"""Versioned oxide-process feature normalization with sentinel and extreme-scale guards."""

from .contracts import FEATURE_NAMES, NormalizedOxideRow, NormalizedShard, OxideNormSummary, OxideScaleRule
from .service import OxideNormService, build_default_rule, compute_rule_digest, load_default_rule, safe_scaled_ratio

__all__ = [
    "FEATURE_NAMES", "NormalizedOxideRow", "NormalizedShard", "OxideNormService", "OxideNormSummary",
    "OxideScaleRule", "build_default_rule", "compute_rule_digest", "load_default_rule", "safe_scaled_ratio",
]
