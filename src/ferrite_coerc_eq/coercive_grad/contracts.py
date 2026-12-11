"""Public contracts for version-locked coercive ridge regression updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CoerciveModelWeights:
    """Linear ridge model weights predicting ferrite coercivity Hcj (kA/m)."""

    bias: float
    coeffs: tuple[float, float, float, float]
    rule_version: str
    rule_digest: str

    def as_vector(self) -> tuple[float, float, float, float, float]:
        return (self.bias, self.coeffs[0], self.coeffs[1], self.coeffs[2], self.coeffs[3])

    def to_dict(self) -> dict[str, Any]:
        return {
            "bias": self.bias,
            "coeffs": list(self.coeffs),
            "rule_version": self.rule_version,
            "rule_digest": self.rule_digest,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CoerciveModelWeights:
        coeffs = payload.get("coeffs", [0.0, 0.0, 0.0, 0.0])
        if len(coeffs) != 4:
            raise ValueError("Expected 4 feature coefficients")
        return cls(
            bias=float(payload["bias"]),
            coeffs=(float(coeffs[0]), float(coeffs[1]), float(coeffs[2]), float(coeffs[3])),
            rule_version=str(payload["rule_version"]),
            rule_digest=str(payload.get("rule_digest", "")),
        )


@dataclass(frozen=True)
class GradAccumulatorState:
    """Associative fixed-point integer gradient accumulator bound to one rule version."""

    rule_version: str
    rule_digest: str
    base_weights: CoerciveModelWeights
    grad_num_q: tuple[int, int, int, int, int] = (0, 0, 0, 0, 0)
    weight_sum_q: int = 0
    loss_sum_q: int = 0
    sample_count: int = 0
    padded_skipped: int = 0
    version_reset_count: int = 0


@dataclass(frozen=True)
class GradStepResult:
    """Outcome of applying a clipped ridge gradient step."""

    previous_weights: CoerciveModelWeights
    updated_weights: CoerciveModelWeights
    raw_gradient: tuple[float, float, float, float, float]
    applied_gradient: tuple[float, float, float, float, float]
    grad_norm: float
    clipped: bool
    mean_weighted_loss: float
    sample_count: int
    total_weight: float
    step_applied: bool
    version_reset_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_weights": self.previous_weights.to_dict(),
            "updated_weights": self.updated_weights.to_dict(),
            "raw_gradient": [round(g, 10) for g in self.raw_gradient],
            "applied_gradient": [round(g, 10) for g in self.applied_gradient],
            "grad_norm": round(self.grad_norm, 10),
            "clipped": self.clipped,
            "mean_weighted_loss": round(self.mean_weighted_loss, 10),
            "sample_count": self.sample_count,
            "total_weight": round(self.total_weight, 8),
            "step_applied": self.step_applied,
            "version_reset_count": self.version_reset_count,
        }
