"""Residual reconciliation, 5-mode equivalence verifier, and O(N) memory/latency benchmark."""

from .contracts import BenchmarkMetrics, FiveModeEquivalenceReport, ModeSnapshot, ResidualReconciliation
from .service import FluxReplayService, generate_kiln_lots

__all__ = ["BenchmarkMetrics", "FiveModeEquivalenceReport", "FluxReplayService", "ModeSnapshot", "ResidualReconciliation", "generate_kiln_lots"]
