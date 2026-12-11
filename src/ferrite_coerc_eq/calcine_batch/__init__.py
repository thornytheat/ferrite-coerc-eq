"""Rotary kiln calcination batch ingestion, window clipping, and sharding."""

from .contracts import BatchIntakeConfig, BatchIntakeResult, CalcineBoatRecord, CalcineShard, KilnZoneProfile
from .service import CalcineBatchService, canonical_record_key, compute_batch_payload_hash, load_zone_profiles

__all__ = [
    "BatchIntakeConfig", "BatchIntakeResult", "CalcineBatchService", "CalcineBoatRecord",
    "CalcineShard", "KilnZoneProfile", "canonical_record_key", "compute_batch_payload_hash", "load_zone_profiles",
]
