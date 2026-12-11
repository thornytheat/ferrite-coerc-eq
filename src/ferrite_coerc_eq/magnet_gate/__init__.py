"""Physical bounds gating, probe spike downweighting, and La-Co long-tail preservation."""

from .contracts import BatchGateReport, MagnetGatePolicy, RecordGateDecision, ShardHealthVerdict
from .service import MagnetGateService, load_gate_policy

__all__ = ["BatchGateReport", "MagnetGatePolicy", "MagnetGateService", "RecordGateDecision", "ShardHealthVerdict", "load_gate_policy"]
