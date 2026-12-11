"""Unit tests for oxide_norm versioned scaling, sentinels, extreme scales, and zero-variance protection."""

from __future__ import annotations

import math
import unittest

from ferrite_coerc_eq.calcine_batch.contracts import BatchIntakeConfig, CalcineBoatRecord
from ferrite_coerc_eq.calcine_batch.service import CalcineBatchService
from ferrite_coerc_eq.oxide_norm.service import (
    OxideNormService,
    build_default_rule,
    safe_scaled_ratio,
)


class TestOxideNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.batch_svc = CalcineBatchService()
        self.rule = build_default_rule(
            rule_version="kiln-rule-test-v1",
            feature_means=(5.86, 1215.0, 1.20, 19.2),
            feature_scales=(0.18, 42.0, 0.25, 2.4),
        )
        self.norm_svc = OxideNormService(self.rule)

    def test_missing_sentinel_and_nan_isolation(self) -> None:
        rec = CalcineBoatRecord(
            boat_id="B-MISS",
            kiln_zone="KZ-B",
            fired_ts=1000,
            fe_sr_ratio=-999.0,
            peak_temp_c=None,
            drum_rpm=math.nan,
            o2_kpa=-9999.0,
            hcj_ka_m=275.0,
        )
        row, hits, zv, clamps = self.norm_svc.normalize_record(rec, is_active=True)
        self.assertEqual(row.features, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(row.missing_mask, (True, True, True, True))
        self.assertEqual(hits, (1, 1, 1, 1))
        self.assertEqual((zv, clamps), (0, 0))
        self.assertIsNone(row.raw_drum_rpm)

    def test_extreme_scale_1e120_and_1e_minus_120_preserved_without_overflow(self) -> None:
        hi_val, hi_zv, hi_clamp = safe_scaled_ratio(2.5e120, 1.0e120, 0.5e120)
        lo_val, lo_zv, lo_clamp = safe_scaled_ratio(3.0e-120, 1.0e-120, 1.0e-120)
        self.assertAlmostEqual(hi_val, 3.0, places=12)
        self.assertAlmostEqual(lo_val, 2.0, places=12)
        self.assertFalse(hi_zv or hi_clamp or lo_zv or lo_clamp)

        wild_val, _, wild_clamp = safe_scaled_ratio(1e120, 5.86, 0.18, clip_limit=25.0)
        self.assertTrue(wild_clamp)
        self.assertEqual(wild_val, 25.0)

    def test_zero_variance_channel_guarded_safely(self) -> None:
        zv_rule = build_default_rule(
            rule_version="kiln-rule-zv",
            feature_means=(5.86, 1215.0, 1.20, 19.2),
            feature_scales=(0.0, 1e-15, 0.25, 2.4),
        )
        rec = CalcineBoatRecord("B-ZV", "KZ-A", 1000, 6.01, 1250.0, 1.45, 21.6, 280.0)
        row, _, zv_count, _ = OxideNormService(zv_rule).normalize_record(rec, is_active=True)
        self.assertEqual(zv_count, 2)
        self.assertEqual(row.features[0], 0.0)
        self.assertEqual(row.features[1], 0.0)
        self.assertAlmostEqual(row.features[2], 1.0, places=12)
        self.assertAlmostEqual(row.features[3], 1.0, places=12)

    def test_padded_row_zeroed_without_incrementing_sentinel_counts(self) -> None:
        rec = CalcineBoatRecord("B-PAD", "KZ-A", 1000, -999.0, 1200.0, 1.2, 19.0, 999.0, boat_mass_kg=0.0, is_padded=True)
        row, hits, zv, clamps = self.norm_svc.normalize_record(rec, is_active=False)
        self.assertFalse(row.is_active)
        self.assertEqual(row.features, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(row.hcj_ka_m, 0.0)
        self.assertEqual(hits, (0, 0, 0, 0))
        self.assertEqual((zv, clamps), (0, 0))

    def test_rule_digest_changes_on_parameter_mutation(self) -> None:
        r1 = build_default_rule(rule_version="v1", ridge_lambda=0.01)
        r2 = build_default_rule(rule_version="v1", ridge_lambda=0.02)
        self.assertNotEqual(r1.rule_digest, r2.rule_digest)

    def test_fit_rule_from_shards_ignores_padded_and_guards_constant_columns(self) -> None:
        rows = [
            CalcineBoatRecord("B-1", "KZ-A", 100, 5.80, 1200.0, 1.20, 19.0, 270.0),
            CalcineBoatRecord("B-2", "KZ-A", 101, 5.90, 1200.0, 1.20, 21.0, 280.0),
            CalcineBoatRecord("B-PAD", "KZ-A", 102, 99.0, 9999.0, 99.0, 99.0, 0.0, boat_mass_kg=0.0, is_padded=True),
        ]
        intake = self.batch_svc.ingest_and_slice(rows, BatchIntakeConfig(chunk_size=10))
        fitted = self.norm_svc.fit_rule_from_shards(intake.shards, rule_version="fitted-v1")
        self.assertAlmostEqual(fitted.feature_means[0], 5.85, places=9)
        self.assertAlmostEqual(fitted.feature_scales[0], 0.05, places=9)
        self.assertEqual(fitted.feature_scales[1], 0.0)
        self.assertEqual(fitted.feature_scales[2], 0.0)
        self.assertAlmostEqual(fitted.feature_scales[3], 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
