"""Service implementation for kiln batch intake, window clipping, and sharding."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

from .contracts import BatchIntakeConfig, BatchIntakeResult, CalcineBoatRecord, CalcineShard, KilnZoneProfile

DEFAULT_ZONE_PROFILES: dict[str, KilnZoneProfile] = {
    "KZ-A": KilnZoneProfile("KZ-A", "preheat_feed", 1165.0, 1.15, 18.4, 5.82),
    "KZ-B": KilnZoneProfile("KZ-B", "calcine_peak", 1245.0, 1.28, 20.6, 5.90),
    "KZ-C": KilnZoneProfile("KZ-C", "soak_stabilize", 1215.0, 1.22, 19.5, 5.88),
    "KZ-D": KilnZoneProfile("KZ-D", "discharge_cool", 1180.0, 1.10, 17.8, 5.85),
}


def canonical_record_key(record: CalcineBoatRecord) -> tuple[str, int, str]:
    """Return canonical deterministic ordering key for a kiln boat sample."""
    return (record.kiln_zone, record.fired_ts, record.boat_id)


def load_zone_profiles(config_path: str | Path | None = None) -> dict[str, KilnZoneProfile]:
    """Load kiln zone nominal targets from JSON config, falling back to defaults."""
    candidate = Path(config_path) if config_path is not None else Path(__file__).resolve().parents[3] / "config" / "calcine_zones.json"
    if not candidate.is_file():
        return dict(DEFAULT_ZONE_PROFILES)
    zones_raw = json.loads(candidate.read_text(encoding="utf-8")).get("zones", {})
    profiles = {
        zid: KilnZoneProfile(
            zone_id=zid,
            label=str(e.get("label", zid)),
            nominal_temp_c=float(e.get("nominal_temp_c", 1200.0)),
            nominal_rpm=float(e.get("nominal_rpm", 1.2)),
            nominal_o2_kpa=float(e.get("nominal_o2_kpa", 19.0)),
            nominal_fe_sr=float(e.get("nominal_fe_sr", 5.86)),
        )
        for zid, e in zones_raw.items()
    }
    return profiles or dict(DEFAULT_ZONE_PROFILES)


def _safe_num(value: float | None) -> float | str | None:
    if value is None:
        return None
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Inf" if value > 0 else "-Inf"
    return round(value, 12)


def compute_batch_payload_hash(records: Sequence[CalcineBoatRecord]) -> str:
    """Compute order-invariant SHA-256 digest over canonical records."""
    ordered = sorted(records, key=canonical_record_key)
    rows = [
        [
            r.boat_id, r.kiln_zone, r.fired_ts, _safe_num(r.fe_sr_ratio), _safe_num(r.peak_temp_c),
            _safe_num(r.drum_rpm), _safe_num(r.o2_kpa), _safe_num(r.hcj_ka_m),
            _safe_num(r.boat_mass_kg), r.dopant_grade, r.is_padded,
        ]
        for r in ordered
    ]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


class CalcineBatchService:
    """Ingests raw kiln boat batches, enforces window bounds, masks empty boats, and slices shards."""

    def __init__(self, zone_profiles: dict[str, KilnZoneProfile] | None = None) -> None:
        self._zone_profiles = dict(zone_profiles) if zone_profiles is not None else load_zone_profiles()

    @property
    def zone_profiles(self) -> dict[str, KilnZoneProfile]:
        return dict(self._zone_profiles)

    def parse_records(self, raw_items: Iterable[CalcineBoatRecord | dict]) -> list[CalcineBoatRecord]:
        parsed: list[CalcineBoatRecord] = []
        for item in raw_items:
            if isinstance(item, CalcineBoatRecord):
                parsed.append(item)
            elif isinstance(item, dict):
                parsed.append(CalcineBoatRecord.from_dict(item))
            else:
                raise TypeError(f"Unsupported record type: {type(item).__name__}")
        return parsed

    def is_record_active(self, record: CalcineBoatRecord, min_mass_kg: float) -> bool:
        """Return True iff the kiln boat carries measurable powder rather than empty/padding."""
        if record.is_padded or not math.isfinite(record.boat_mass_kg) or record.boat_mass_kg <= min_mass_kg:
            return False
        return math.isfinite(record.hcj_ka_m)

    def _build_shard(self, shard_id: str, chunk: Sequence[CalcineBoatRecord], min_mass_kg: float) -> CalcineShard:
        mask = tuple(self.is_record_active(rec, min_mass_kg) for rec in chunk)
        active = sum(1 for f in mask if f)
        zones = tuple(sorted({r.kiln_zone for r, a in zip(chunk, mask) if a}))
        return CalcineShard(shard_id, tuple(chunk), mask, active, len(mask) - active, zones)

    def _filter_window(
        self,
        records: Sequence[CalcineBoatRecord],
        cfg: BatchIntakeConfig,
    ) -> tuple[list[CalcineBoatRecord], int, int, int]:
        allowed = set(cfg.allowed_zones) if cfg.allowed_zones else set(self._zone_profiles)
        retained: list[CalcineBoatRecord] = []
        future_clipped = stale_clipped = unknown_zone = 0
        for rec in records:
            if allowed and rec.kiln_zone not in allowed:
                unknown_zone += 1
            elif cfg.cutoff_ts is not None and rec.fired_ts > cfg.cutoff_ts:
                future_clipped += 1
            elif cfg.window_start_ts is not None and rec.fired_ts < cfg.window_start_ts:
                stale_clipped += 1
            else:
                retained.append(rec)
        return sorted(retained, key=canonical_record_key), future_clipped, stale_clipped, unknown_zone

    def ingest_and_slice(
        self,
        raw_records: Iterable[CalcineBoatRecord | dict],
        config: BatchIntakeConfig | None = None,
    ) -> BatchIntakeResult:
        cfg = config or BatchIntakeConfig()
        if cfg.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        records = self.parse_records(raw_records)
        ordered, future_clipped, stale_clipped, unknown_zone = self._filter_window(records, cfg)
        payload_hash = compute_batch_payload_hash(ordered)

        shards: list[CalcineShard] = []
        active_total = padded_total = 0
        for idx in range(0, len(ordered), cfg.chunk_size):
            chunk = list(ordered[idx : idx + cfg.chunk_size])
            if cfg.pad_tail_to_chunk and len(chunk) < cfg.chunk_size:
                anchor_ts = chunk[-1].fired_ts if chunk else (cfg.cutoff_ts or 0)
                anchor_zone = chunk[-1].kiln_zone if chunk else "KZ-A"
                for pad_i in range(cfg.chunk_size - len(chunk)):
                    chunk.append(
                        CalcineBoatRecord(
                            f"__PAD_{idx}_{pad_i}", anchor_zone, anchor_ts,
                            None, None, None, None, 0.0, 0.0, "PAD", True,
                        )
                    )
            shard = self._build_shard(f"chunk-{len(shards):04d}", chunk, cfg.min_active_boat_mass_kg)
            shards.append(shard)
            active_total += shard.active_count
            padded_total += shard.padded_count

        return BatchIntakeResult(
            tuple(shards), len(records), active_total, padded_total,
            future_clipped, stale_clipped, unknown_zone, payload_hash, cfg.cutoff_ts,
        )

    def partition_by_zone(
        self,
        raw_records: Iterable[CalcineBoatRecord | dict],
        config: BatchIntakeConfig | None = None,
    ) -> BatchIntakeResult:
        """Split canonical window-clipped records into per-kiln-zone shards."""
        cfg = config or BatchIntakeConfig()
        records = self.parse_records(raw_records)
        ordered, future_clipped, stale_clipped, unknown_zone = self._filter_window(records, cfg)
        payload_hash = compute_batch_payload_hash(ordered)
        by_zone: dict[str, list[CalcineBoatRecord]] = {}
        for rec in ordered:
            by_zone.setdefault(rec.kiln_zone, []).append(rec)

        shards: list[CalcineShard] = []
        active_total = padded_total = 0
        for zone in sorted(by_zone):
            shard = self._build_shard(f"zone-{zone}", by_zone[zone], cfg.min_active_boat_mass_kg)
            shards.append(shard)
            active_total += shard.active_count
            padded_total += shard.padded_count

        return BatchIntakeResult(
            tuple(shards), len(records), active_total, padded_total,
            future_clipped, stale_clipped, unknown_zone, payload_hash, cfg.cutoff_ts,
        )
