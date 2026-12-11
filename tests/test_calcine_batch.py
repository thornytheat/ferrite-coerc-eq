"""Unit tests for calcine_batch ingestion, window clipping, padding masks, and sharding."""

from __future__ import annotations

import math
import unittest

from ferrite_coerc_eq.calcine_batch.contracts import BatchIntakeConfig, CalcineBoatRecord
from ferrite_coerc_eq.calcine_batch.service import (
    CalcineBatchService,
    canonical_record_key,
    compute_batch_payload_hash,
    load_zone_profiles,
)


def _sample_record(
    boat_id: str,
    zone: str = "KZ-B",
    ts: int = 1765360100,
    hcj: float = 275.0,
    mass: float = 4.6,
    is_padded: bool = False,
) -> CalcineBoatRecord:
    return CalcineBoatRecord(
        boat_id=boat_id,
        kiln_zone=zone,
        fired_ts=ts,
        fe_sr_ratio=5.88,
        peak_temp_c=1240.0,
        drum_rpm=1.24,
        o2_kpa=20.1,
        hcj_ka_m=hcj,
        boat_mass_kg=mass,
        dopant_grade="STD",
        is_padded=is_padded,
    )


class TestCalcineBatch(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CalcineBatchService()

    def test_zone_profiles_loaded_from_config(self) -> None:
        profiles = load_zone_profiles()
        self.assertEqual(set(profiles.keys()), {"KZ-A", "KZ-B", "KZ-C", "KZ-D"})
        self.assertGreater(profiles["KZ-B"].nominal_temp_c, profiles["KZ-A"].nominal_temp_c)

    def test_future_and_stale_window_boundary_clipping(self) -> None:
        rows = [
            _sample_record("B-STALE", "KZ-A", ts=900),
            _sample_record("B-OK-1", "KZ-A", ts=1000),
            _sample_record("B-OK-2", "KZ-B", ts=1050),
            _sample_record("B-FUTURE-1", "KZ-B", ts=1101),
            _sample_record("B-FUTURE-2", "KZ-C", ts=1200),
        ]
        cfg = BatchIntakeConfig(chunk_size=4, window_start_ts=1000, cutoff_ts=1100)
        res = self.svc.ingest_and_slice(rows, cfg)
        self.assertEqual(res.future_clipped_count, 2)
        self.assertEqual(res.stale_clipped_count, 1)
        self.assertEqual(res.active_count, 2)
        kept_ids = [r.boat_id for s in res.shards for r in s.records]
        self.assertEqual(kept_ids, ["B-OK-1", "B-OK-2"])

    def test_empty_boat_and_padded_slot_masking(self) -> None:
        rows = [
            _sample_record("B-ACTIVE", "KZ-A", ts=1000, mass=4.2, is_padded=False),
            _sample_record("B-EMPTY-MASS", "KZ-A", ts=1001, mass=0.01, is_padded=False),
            _sample_record("B-FLAG-PAD", "KZ-A", ts=1002, mass=4.5, is_padded=True),
            _sample_record("B-NAN-HCJ", "KZ-A", ts=1003, hcj=math.nan, mass=4.5, is_padded=False),
        ]
        res = self.svc.ingest_and_slice(rows, BatchIntakeConfig(chunk_size=8))
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.padded_count, 3)
        self.assertEqual(res.shards[0].active_mask, (True, False, False, False))

    def test_tail_padding_preserves_active_count(self) -> None:
        rows = [_sample_record(f"B-{i}", "KZ-C", ts=1000 + i) for i in range(5)]
        res = self.svc.ingest_and_slice(rows, BatchIntakeConfig(chunk_size=4, pad_tail_to_chunk=True))
        self.assertEqual(len(res.shards), 2)
        self.assertEqual(len(res.shards[1].records), 4)
        self.assertEqual(res.active_count, 5)
        self.assertEqual(res.padded_count, 3)

    def test_canonical_ordering_and_order_invariant_payload_hash(self) -> None:
        rows = [
            _sample_record("B-03", "KZ-C", ts=200),
            _sample_record("B-01", "KZ-A", ts=300),
            _sample_record("B-02", "KZ-A", ts=100),
        ]
        rev_rows = list(reversed(rows))
        res_a = self.svc.ingest_and_slice(rows, BatchIntakeConfig(chunk_size=10))
        res_b = self.svc.ingest_and_slice(rev_rows, BatchIntakeConfig(chunk_size=2))
        self.assertEqual(res_a.payload_hash, res_b.payload_hash)
        self.assertEqual(res_a.payload_hash, compute_batch_payload_hash(rows))
        ordered_keys = [canonical_record_key(r) for r in res_a.shards[0].records]
        self.assertEqual(ordered_keys, sorted(ordered_keys))

    def test_partition_by_zone_and_unknown_zone_exclusion(self) -> None:
        rows = [
            _sample_record("B-1", "KZ-D", ts=100),
            _sample_record("B-2", "KZ-A", ts=101),
            _sample_record("B-3", "KZ-UNKNOWN", ts=102),
            _sample_record("B-4", "KZ-D", ts=103),
        ]
        res = self.svc.partition_by_zone(rows, BatchIntakeConfig(chunk_size=2))
        self.assertEqual(res.unknown_zone_count, 1)
        self.assertEqual([s.shard_id for s in res.shards], ["zone-KZ-A", "zone-KZ-D"])
        self.assertEqual(res.shards[1].active_count, 2)


if __name__ == "__main__":
    unittest.main()
