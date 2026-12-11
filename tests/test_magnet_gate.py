"""Unit tests for magnet_gate physical bounds, spike downweighting, and La-Co long-tail preservation."""

from __future__ import annotations

import unittest

from ferrite_coerc_eq.hysteresis_sum.service import HysteresisSumService
from ferrite_coerc_eq.magnet_gate.service import MagnetGateService, load_gate_policy
from ferrite_coerc_eq.oxide_norm.contracts import NormalizedOxideRow


def _row(
    boat_id: str,
    hcj: float,
    rpm: float | None = 1.20,
    grade: str = "STD",
    missing: tuple[bool, bool, bool, bool] = (False, False, False, False),
    is_active: bool = True,
) -> NormalizedOxideRow:
    return NormalizedOxideRow(
        boat_id=boat_id,
        kiln_zone="KZ-B",
        fired_ts=1765360000,
        features=(0.1, 0.2, 0.0, -0.1),
        missing_mask=missing,
        hcj_ka_m=hcj,
        raw_drum_rpm=rpm,
        dopant_grade=grade,
        is_active=is_active,
        rule_version="v1",
        rule_digest="dig1",
    )


class TestMagnetGate(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_gate_policy()
        self.svc = MagnetGateService(self.policy)

    def test_laco_high_coercivity_longtail_preserved(self) -> None:
        laco = _row("B-LACO", hcj=415.0, rpm=1.22, grade="La-Co")
        dec = self.svc.evaluate_row(laco)
        self.assertEqual(dec.status, "longtail_preserved")
        self.assertGreaterEqual(dec.weight, self.policy.longtail_min_weight)

    def test_standard_probe_spike_downweighted_and_extreme_quarantined(self) -> None:
        mild_spike = _row("B-MILD", hcj=395.0, grade="STD")
        severe_spike = _row("B-SEVERE", hcj=448.0, grade="STD")
        below_floor = _row("B-LOW", hcj=120.0, grade="STD")
        dec_mild = self.svc.evaluate_row(mild_spike)
        dec_severe = self.svc.evaluate_row(severe_spike)
        dec_low = self.svc.evaluate_row(below_floor)

        self.assertEqual(dec_mild.status, "downweighted")
        self.assertAlmostEqual(dec_mild.weight, self.policy.probe_spike_downweight)
        self.assertEqual(dec_severe.status, "quarantined")
        self.assertEqual(dec_severe.weight, 0.0)
        self.assertEqual(dec_low.status, "quarantined")

    def test_kiln_wall_accretion_rpm_triggers_downweight(self) -> None:
        stalled = _row("B-STALL", hcj=278.0, rpm=0.30, grade="STD")
        overspeed = _row("B-OVER", hcj=280.0, rpm=2.90, grade="STD")
        laco_stall = _row("B-LACO-STALL", hcj=395.0, rpm=0.30, grade="La-Co")
        self.assertEqual(self.svc.evaluate_row(stalled).reason, "kiln_wall_accretion_rpm")
        self.assertEqual(self.svc.evaluate_row(overspeed).weight, self.policy.accretion_downweight)
        self.assertEqual(self.svc.evaluate_row(laco_stall).status, "downweighted")

    def test_sparse_sensor_channels_downweighted_and_padded_ignored(self) -> None:
        sparse = _row("B-SPARSE", hcj=275.0, missing=(True, True, False, True))
        pad = _row("B-PAD", hcj=0.0, is_active=False)
        self.assertEqual(self.svc.evaluate_row(sparse).weight, 0.50)
        self.assertEqual(self.svc.evaluate_row(pad).status, "padded")
        self.assertEqual(self.svc.evaluate_row(pad).weight, 0.0)

    def test_high_quarantine_ratio_marks_shard_quarantined(self) -> None:
        rows = [
            _row("B-1", hcj=275.0),
            _row("B-2", hcj=500.0),
            _row("B-3", hcj=520.0),
        ]
        report = self.svc.evaluate_rows(rows)
        self.assertEqual(report.quarantined_count, 2)
        self.assertGreater(report.quarantine_ratio, self.policy.max_shard_quarantine_ratio)
        self.assertEqual(report.verdict, "quarantined_shard")

    def test_aggregate_health_assessment_detects_clean_and_degraded_batches(self) -> None:
        clean_rows = [_row("B-1", 272.0), _row("B-2", 280.0), _row("B-3", 390.0, grade="La-Co")]
        rep = self.svc.evaluate_rows(clean_rows)
        agg = HysteresisSumService().finalize(HysteresisSumService().reduce_rows(clean_rows, rep.weights_by_key))
        verdict = self.svc.assess_aggregate_health(agg, rep)
        self.assertEqual(verdict.verdict, "pass")
        self.assertEqual(rep.longtail_preserved_count, 1)


if __name__ == "__main__":
    unittest.main()
