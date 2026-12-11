"""Public contracts for coercivity residual auditing, 5-mode replay, and benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ResidualReconciliation:
    """Pre-step and post-step weighted coercivity residual reconciliation summary."""

    active_count: int
    total_weight: float
    pre_mae: float
    post_mae: float
    pre_rmse: float
    post_rmse: float
    mae_improvement: float
    improved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_count": self.active_count,
            "total_weight": round(self.total_weight, 8),
            "pre_mae": round(self.pre_mae, 8),
            "post_mae": round(self.post_mae, 8),
            "pre_rmse": round(self.pre_rmse, 8),
            "post_rmse": round(self.post_rmse, 8),
            "mae_improvement": round(self.mae_improvement, 8),
            "improved": self.improved,
        }


@dataclass(frozen=True)
class ModeSnapshot:
    """Captured distribution moments and updated weights for one execution mode."""

    mode: str
    hcj_mean: float
    hcj_variance: float
    updated_vector: tuple[float, float, float, float, float]
    raw_gradient: tuple[float, float, float, float, float]
    key_fingerprint: str
    active_count: int


@dataclass(frozen=True)
class FiveModeEquivalenceReport:
    """Verification report across single, microbatch, full-batch, shuffled, and sharded modes."""

    equivalent: bool
    max_mean_delta: float
    max_variance_delta: float
    max_weight_delta: float
    max_grad_delta: float
    fingerprints_match: bool
    modes: tuple[ModeSnapshot, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "equivalent": self.equivalent,
            "max_mean_delta": self.max_mean_delta,
            "max_variance_delta": self.max_variance_delta,
            "max_weight_delta": self.max_weight_delta,
            "max_grad_delta": self.max_grad_delta,
            "fingerprints_match": self.fingerprints_match,
            "modes": [
                {
                    "mode": m.mode,
                    "hcj_mean": m.hcj_mean,
                    "hcj_variance": m.hcj_variance,
                    "updated_vector": list(m.updated_vector),
                    "key_fingerprint": m.key_fingerprint,
                    "active_count": m.active_count,
                }
                for m in self.modes
            ],
        }


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Throughput, P95 latency, and tracemalloc peak memory measurements."""

    lots: int
    chunk_size: int
    chunks: int
    elapsed_sec: float
    throughput_lots_per_sec: float
    p95_ms: float
    peak_kb: float
    active_count: int
    max_mode_delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "lots": self.lots,
            "chunk_size": self.chunk_size,
            "chunks": self.chunks,
            "elapsed_sec": round(self.elapsed_sec, 6),
            "throughput_lots_per_sec": round(self.throughput_lots_per_sec, 2),
            "p95_ms": round(self.p95_ms, 4),
            "peak_kb": round(self.peak_kb, 2),
            "active_count": self.active_count,
            "max_mode_delta": self.max_mode_delta,
        }
