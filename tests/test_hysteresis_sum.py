"""Unit tests for hysteresis_sum fixed-point reduction and large-offset variance accuracy."""

from __future__ import annotations

import random
import unittest

from ferrite_coerc_eq.hysteresis_sum.service import (
    HysteresisSumService,
    empty_moment_bucket,
    merge_moment_buckets,
    moment_bucket_metrics,
)
from ferrite_coerc_eq.oxide_norm.contracts import NormalizedOxideRow


def _norm_row(
    boat_id: str,
    zone: str,
    ts: int,
    hcj: float,
    feats: tuple[float, float, float, float] = (0.1, -0.2, 0.3, -0.4),
    is_active: bool = True,
    rule_ver: str = "r1",
    rule_dig: str = "d1",
) -> NormalizedOxideRow:
    return NormalizedOxideRow(
        boat_id=boat_id,
        kiln_zone=zone,
        fired_ts=ts,
        features=feats,
        missing_mask=(False, False, False, False),
        hcj_ka_m=hcj,
        raw_drum_rpm=1.2,
        dopant_grade="STD",
        is_active=is_active,
        rule_version=rule_ver,
        rule_digest=rule_dig,
    )


class TestHysteresisSum(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = HysteresisSumService()

    def test_large_offset_1e9_plus_delta_avoids_cancellation(self) -> None:
        deltas = [1.0, 2.0, 3.0, 4.0, 5.0]
        rows = [_norm_row(f"B-{i}", "KZ-B", 100 + i, 1e9 + d) for i, d in enumerate(deltas)]
        st_full = self.svc.reduce_rows(rows)
        st_parts = [self.svc.reduce_rows([r]) for r in reversed(rows)]
        st_merged = self.svc.merge_states(st_parts)

        self.assertEqual(st_full.hcj_bucket, st_merged.hcj_bucket)
        agg = self.svc.finalize(st_merged)
        self.assertAlmostEqual(agg.hcj_metrics.mean, 1e9 + 3.0, places=9)
        self.assertAlmostEqual(agg.hcj_metrics.variance, 2.0, places=11)

    def test_five_execution_topologies_produce_identical_integer_buckets(self) -> None:
        rng = random.Random(42)
        rows = [
            _norm_row(
                f"B-{i:03d}",
                ("KZ-A", "KZ-B", "KZ-C", "KZ-D")[i % 4],
                1000 + i,
                260.0 + (i * 1.37) % 35.0,
                (rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2)),
            )
            for i in range(29)
        ]
        shuffled = list(rows)
        rng.shuffle(shuffled)

        full = self.svc.reduce_rows(rows)
        single = self.svc.merge_states([self.svc.reduce_rows([r]) for r in rows])
        micro = self.svc.merge_states([self.svc.reduce_rows(rows[i : i + 6]) for i in range(0, len(rows), 6)])
        shuf_micro = self.svc.merge_states([self.svc.reduce_rows(shuffled[i : i + 5]) for i in range(0, len(shuffled), 5)])
        by_zone = self.svc.merge_states(
            [self.svc.reduce_rows([r for r in shuffled if r.kiln_zone == z]) for z in ("KZ-D", "KZ-B", "KZ-A", "KZ-C")]
        )

        for candidate in (single, micro, shuf_micro, by_zone):
            self.assertEqual(full.hcj_bucket, candidate.hcj_bucket)
            self.assertEqual(full.feature_buckets, candidate.feature_buckets)
            self.assertEqual(full.key_xor_acc, candidate.key_xor_acc)
            self.assertEqual(self.svc.finalize(full), self.svc.finalize(candidate))

    def test_padded_and_zero_weight_rows_have_zero_contribution(self) -> None:
        base_rows = [_norm_row("B-1", "KZ-A", 10, 270.0), _norm_row("B-2", "KZ-A", 11, 290.0)]
        extra_rows = base_rows + [
            _norm_row("B-PAD", "KZ-A", 12, 9999.0, is_active=False),
            _norm_row("B-ZERO", "KZ-A", 13, 8888.0, is_active=True),
        ]
        weights = {("KZ-A", 10, "B-1"): 1.0, ("KZ-A", 11, "B-2"): 1.0, ("KZ-A", 13, "B-ZERO"): 0.0}
        agg_base = self.svc.finalize(self.svc.reduce_rows(base_rows))
        agg_extra = self.svc.finalize(self.svc.reduce_rows(extra_rows, weights_by_key=weights))
        self.assertEqual(agg_base.hcj_metrics, agg_extra.hcj_metrics)
        self.assertEqual(agg_extra.padded_skipped, 1)
        self.assertEqual(agg_extra.zero_weight_skipped, 1)

    def test_weighted_moments_and_zone_breakdown(self) -> None:
        rows = [
            _norm_row("B-1", "KZ-A", 1, 200.0),
            _norm_row("B-2", "KZ-B", 2, 300.0),
        ]
        weights = {("KZ-A", 1, "B-1"): 3.0, ("KZ-B", 2, "B-2"): 1.0}
        agg = self.svc.finalize(self.svc.reduce_rows(rows, weights_by_key=weights))
        self.assertAlmostEqual(agg.hcj_metrics.mean, 225.0, places=12)
        self.assertAlmostEqual(agg.hcj_metrics.variance, 1875.0, places=10)
        self.assertAlmostEqual(agg.zone_means["KZ-A"], 200.0, places=12)
        self.assertAlmostEqual(agg.zone_means["KZ-B"], 300.0, places=12)

    def test_merge_rejects_cross_version_states(self) -> None:
        s1 = self.svc.reduce_rows([_norm_row("B-1", "KZ-A", 1, 270.0, rule_ver="v1", rule_dig="d1")])
        s2 = self.svc.reduce_rows([_norm_row("B-2", "KZ-A", 2, 275.0, rule_ver="v2", rule_dig="d2")])
        with self.assertRaises(ValueError):
            self.svc.merge_states([s1, s2])

    def test_empty_bucket_merge_identity(self) -> None:
        empty = empty_moment_bucket()
        self.assertEqual(moment_bucket_metrics(empty).count, 0)
        st = self.svc.reduce_rows([_norm_row("B-1", "KZ-A", 1, 275.5)])
        self.assertEqual(merge_moment_buckets(empty, st.hcj_bucket), st.hcj_bucket)
        self.assertEqual(merge_moment_buckets(st.hcj_bucket, empty), st.hcj_bucket)


if __name__ == "__main__":
    unittest.main()
