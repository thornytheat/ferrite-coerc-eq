"""Unit tests for flux_replay residual reconciliation, 5-mode equivalence, and linear benchmark."""

from __future__ import annotations

import unittest

from ferrite_coerc_eq.calcine_batch.contracts import BatchIntakeConfig
from ferrite_coerc_eq.calcine_batch.service import CalcineBatchService
from ferrite_coerc_eq.coercive_grad.service import CoerciveGradService, default_model_weights
from ferrite_coerc_eq.flux_replay.service import FluxReplayService, generate_kiln_lots
from ferrite_coerc_eq.magnet_gate.service import MagnetGateService, load_gate_policy
from ferrite_coerc_eq.oxide_norm.service import OxideNormService, load_default_rule


class TestFluxReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = load_default_rule()
        self.policy = load_gate_policy()
        self.replay = FluxReplayService()

    def test_five_mode_equivalence_strictly_matches_with_edge_cases(self) -> None:
        lots = generate_kiln_lots(56, seed=1415, include_edge_cases=True)
        report = self.replay.verify_five_mode_equivalence(lots, self.rule, self.policy, micro_chunk_size=6)
        self.assertTrue(report.equivalent)
        self.assertTrue(report.fingerprints_match)
        self.assertEqual(report.max_mean_delta, 0.0)
        self.assertEqual(report.max_variance_delta, 0.0)
        self.assertEqual(report.max_weight_delta, 0.0)
        self.assertEqual(report.max_grad_delta, 0.0)
        self.assertEqual(len(report.modes), 5)

    def test_five_mode_equivalence_with_cutoff_window_clipping(self) -> None:
        lots = generate_kiln_lots(40, seed=77, include_edge_cases=True)
        cutoff = lots[25].fired_ts
        report = self.replay.verify_five_mode_equivalence(lots, self.rule, self.policy, micro_chunk_size=5, cutoff_ts=cutoff)
        self.assertTrue(report.equivalent)
        self.assertGreater(report.modes[0].active_count, 0)
        self.assertLess(report.modes[0].active_count, 30)

    def test_residual_reconciliation_improves_after_gradient_step(self) -> None:
        lots = generate_kiln_lots(36, seed=99, include_edge_cases=False)
        intake = CalcineBatchService().ingest_and_slice(lots, BatchIntakeConfig(chunk_size=12))
        norm_shards = [OxideNormService(self.rule).normalize_shard(s, self.rule) for s in intake.shards]
        gate_rep = MagnetGateService(self.policy).evaluate_shards(norm_shards, self.policy)

        pre_w = default_model_weights(self.rule, baseline_bias=250.0)
        grad = CoerciveGradService(self.rule, initial_weights=pre_w)
        for ns in norm_shards:
            grad.accumulate_shard(ns, gate_rep.weights_by_key, self.rule)
        step = grad.commit_step(self.rule)

        flat_rows = [r for ns in norm_shards for r in ns.rows]
        rec = self.replay.reconcile_residuals(flat_rows, gate_rep.weights_by_key, pre_w, step.updated_weights)
        self.assertTrue(rec.improved)
        self.assertGreater(rec.mae_improvement, 0.0)
        self.assertLess(rec.post_rmse, rec.pre_rmse)

    def test_reconcile_residuals_handles_empty_rows_safely(self) -> None:
        w = default_model_weights(self.rule)
        rec = self.replay.reconcile_residuals([], {}, w, w)
        self.assertEqual(rec.active_count, 0)
        self.assertEqual(rec.pre_mae, 0.0)
        self.assertFalse(rec.improved)

    def test_linear_benchmark_reports_throughput_p95_and_tracemalloc_peak(self) -> None:
        metrics = self.replay.run_linear_benchmark(lots=120, chunk_size=24, rule=self.rule, policy=self.policy)
        self.assertEqual(metrics.lots, 120)
        self.assertEqual(metrics.chunks, 5)
        self.assertGreater(metrics.throughput_lots_per_sec, 0.0)
        self.assertGreaterEqual(metrics.p95_ms, 0.0)
        self.assertGreater(metrics.peak_kb, 0.0)
        self.assertEqual(metrics.max_mode_delta, 0.0)

    def test_generate_kiln_lots_is_deterministic_and_includes_laco_and_padding(self) -> None:
        a = generate_kiln_lots(70, seed=1415, include_edge_cases=True)
        b = generate_kiln_lots(70, seed=1415, include_edge_cases=True)
        self.assertEqual(a, b)
        self.assertTrue(any(r.is_padded for r in a))
        self.assertTrue(any(r.dopant_grade == "La-Co" for r in a))


if __name__ == "__main__":
    unittest.main()
