"""Public data contracts for rotary pre-sintering kiln batch intake."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class KilnZoneProfile:
    """Nominal operating targets for a single rotary kiln thermal zone."""

    zone_id: str
    label: str
    nominal_temp_c: float
    nominal_rpm: float
    nominal_o2_kpa: float
    nominal_fe_sr: float


@dataclass(frozen=True)
class CalcineBoatRecord:
    """Single kiln boat magnetic measurement sample."""

    boat_id: str
    kiln_zone: str
    fired_ts: int
    fe_sr_ratio: float | None
    peak_temp_c: float | None
    drum_rpm: float | None
    o2_kpa: float | None
    hcj_ka_m: float
    boat_mass_kg: float = 4.5
    dopant_grade: str = "STD"
    is_padded: bool = False

    def canonical_key(self) -> tuple[str, int, str]:
        return (self.kiln_zone, self.fired_ts, self.boat_id)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CalcineBoatRecord:
        for req in ("boat_id", "kiln_zone", "fired_ts", "hcj_ka_m"):
            if req not in payload:
                raise ValueError(f"Missing required field: {req}")
        return cls(
            boat_id=str(payload["boat_id"]).strip(),
            kiln_zone=str(payload["kiln_zone"]).strip(),
            fired_ts=int(payload["fired_ts"]),
            fe_sr_ratio=_opt_float(payload.get("fe_sr_ratio")),
            peak_temp_c=_opt_float(payload.get("peak_temp_c")),
            drum_rpm=_opt_float(payload.get("drum_rpm")),
            o2_kpa=_opt_float(payload.get("o2_kpa")),
            hcj_ka_m=float(payload["hcj_ka_m"]),
            boat_mass_kg=float(payload.get("boat_mass_kg", 4.5)),
            dopant_grade=str(payload.get("dopant_grade", "STD")).strip() or "STD",
            is_padded=bool(payload.get("is_padded", False)),
        )


@dataclass(frozen=True)
class BatchIntakeConfig:
    """Window clipping, padding mask, and chunking settings."""

    chunk_size: int = 16
    min_active_boat_mass_kg: float = 0.05
    cutoff_ts: int | None = None
    window_start_ts: int | None = None
    pad_tail_to_chunk: bool = False
    allowed_zones: tuple[str, ...] = ("KZ-A", "KZ-B", "KZ-C", "KZ-D")


@dataclass(frozen=True)
class CalcineShard:
    """Deterministic slice of kiln boat records with explicit active mask."""

    shard_id: str
    records: tuple[CalcineBoatRecord, ...]
    active_mask: tuple[bool, ...]
    active_count: int
    padded_count: int
    zones_present: tuple[str, ...] = ()


@dataclass(frozen=True)
class BatchIntakeResult:
    """Output of batch ingestion, window boundary clipping, and microbatch slicing."""

    shards: tuple[CalcineShard, ...]
    total_input: int
    active_count: int
    padded_count: int
    future_clipped_count: int
    stale_clipped_count: int
    unknown_zone_count: int
    payload_hash: str
    effective_cutoff_ts: int | None


def _opt_float(value: Any) -> float | None:
    return None if value is None or value == "" else float(value)
