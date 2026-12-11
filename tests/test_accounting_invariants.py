"""Integration tests for serialized accounting, rule-switch arbitration, and idempotent retries."""

from __future__ import annotations

import json
import threading
import unittest

from ferrite_coerc_eq.ferrite_ckpt.contracts import (
    IdempotencyConflictError,
    RuleVersionConflictError,
)
from ferrite_coerc_eq.flux_replay.service import generate_kiln_lots
from ferrite_coerc_eq.http_api import FerriteApiRouter
from ferrite_coerc_eq.pipeline import FerriteCoercivityPipeline


class TestSerializedAccounting(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = FerriteCoercivityPipeline(":memory:")
        self.records = [r.to_dict() for r in generate_kiln_lots(28, seed=711, include_edge_cases=True)]
        self.half = 14

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_concurrent_batches_without_revision_match_sequential_posting(self) -> None:
        """Two concurrent no-revision batches settle in arrival order, equal to sequential posting."""
        rows_a, rows_b = self.records[: self.half], self.records[self.half :]

        # Reference: post the same two batches one at a time in receipt order.
        ref = FerriteCoercivityPipeline(":memory:")
        ref.align_batch("ref-lot-1", rows_a, chunk_size=6)
        ref_ref = ref.align_batch("ref-lot-2", rows_b, chunk_size=6)
        ref_weights = ref_ref["checkpoint"]["weights"]
        ref_revision = ref_ref["checkpoint"]["revision"]
        ref_samples = ref_ref["checkpoint"]["accum_samples"]
        ref_mae = ref_ref["checkpoint"]["residual_mae"]
        ref.close()

        first_inside = threading.Event()
        outcomes: dict[str, dict] = {}

        def lot_one() -> None:
            first_inside.set()
            outcomes["lot-1"] = self.pipeline.align_batch("conc-lot-1", rows_a, chunk_size=6)

        def lot_two() -> None:
            first_inside.wait()
            outcomes["lot-2"] = self.pipeline.align_batch("conc-lot-2", rows_b, chunk_size=6)

        t1 = threading.Thread(target=lot_one)
        t2 = threading.Thread(target=lot_two)
        t1.start()
        first_inside.wait()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

        self.assertEqual(set(outcomes), {"lot-1", "lot-2"})
        # Arrival order is honored by the receipt revisions.
        self.assertEqual(outcomes["lot-1"]["checkpoint"]["revision"], 1)
        self.assertEqual(outcomes["lot-2"]["checkpoint"]["revision"], 2)
        final = self.pipeline.store.get_checkpoint()
        self.assertEqual(final.revision, ref_revision)
        self.assertEqual(final.accum_samples, ref_samples)
        self.assertEqual(final.weights.to_dict(), ref_weights)
        self.assertAlmostEqual(final.residual_mae, ref_mae, places=8)

    def test_concurrent_duplicate_batch_keys_calibrate_only_once(self) -> None:
        """The same batch retried concurrently after a disconnect returns the original receipt once."""
        rows = self.records[:10]
        barrier = threading.Barrier(2)
        outcomes: list[dict] = []
        outcome_lock = threading.Lock()

        def retry() -> None:
            barrier.wait()
            result = self.pipeline.align_batch("retry-lot", rows, chunk_size=5)
            with outcome_lock:
                outcomes.append(result)

        threads = [threading.Thread(target=retry) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        self.assertEqual(len(outcomes), 2)
        self.assertEqual(
            sorted(o["idempotent_replay"] for o in outcomes), [False, True]
        )
        ckpt = self.pipeline.store.get_checkpoint()
        self.assertEqual(ckpt.revision, 1)
        self.assertEqual(len(self.pipeline.store.list_receipts(limit=10)), 1)

    def test_resubmission_with_different_payload_conflicts(self) -> None:
        self.pipeline.align_batch("idem-lot", self.records[:10], chunk_size=5)
        with self.assertRaises(IdempotencyConflictError):
            self.pipeline.align_batch("idem-lot", self.records[10:20], chunk_size=5)


class TestRuleSwitchArbitration(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = FerriteCoercivityPipeline(":memory:")
        self.records = [r.to_dict() for r in generate_kiln_lots(20, seed=812, include_edge_cases=True)]

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_batch_landing_after_switch_posts_under_new_rule(self) -> None:
        """Measurements keep flowing; a batch arriving after a switch is posted to the new rule."""
        self.pipeline.align_batch("v1-lot", self.records[:10], chunk_size=5)
        self.pipeline.activate_rule({"rule_version": "kiln-rule-2026.02", "learning_rate": 0.05})

        result = self.pipeline.align_batch("v2-lot", self.records[10:], chunk_size=5)
        self.assertEqual(result["rule_version"], "kiln-rule-2026.02")
        self.assertEqual(result["checkpoint"]["rule_version"], "kiln-rule-2026.02")
        ckpt = self.pipeline.store.get_checkpoint()
        self.assertEqual(ckpt.rule_version, "kiln-rule-2026.02")
        # Only the new-rule batch is accumulated; the v1 state was reset by the switch.
        self.assertEqual(ckpt.accum_samples, result["checkpoint"]["accum_samples"])
        self.assertGreater(ckpt.accum_samples, 0)

    def test_inflight_old_rule_commit_is_rebased_onto_active_rule(self) -> None:
        """If a rule switch lands between evaluation and commit, the system re-evaluates once."""
        evaluate = self.pipeline._evaluate_batch_once
        calls = {"count": 0}

        def rebasing_evaluate(intake):  # noqa: ANN001
            result = evaluate(intake)
            calls["count"] += 1
            if calls["count"] == 1:
                # The evaluation just produced v1 weights; flip the active rule before the
                # commit boundary, exactly as a switch landing on an in-flight batch would.
                self.pipeline.activate_rule(
                    {"rule_version": "kiln-rule-2026.03", "learning_rate": 0.04}
                )
            return result

        self.pipeline._evaluate_batch_once = rebasing_evaluate  # type: ignore[method-assign]
        result = self.pipeline.align_batch("rebase-lot", self.records, chunk_size=6)
        self.assertEqual(result["rule_version"], "kiln-rule-2026.03")
        self.assertTrue(result["rule_rebased"])
        self.assertGreaterEqual(result["rule_rebase_count"], 1)
        self.assertEqual(result["checkpoint"]["rule_version"], "kiln-rule-2026.03")
        self.assertEqual(calls["count"], 2)
        # The rejected v1 attempt never wrote a receipt.
        receipt = self.pipeline.store.get_receipt("rebase-lot")
        self.assertIsNotNone(receipt)
        self.assertEqual(receipt.rule_version, "kiln-rule-2026.03")

    def test_rule_version_conflict_maps_to_http_409(self) -> None:
        router = FerriteApiRouter(self.pipeline)
        # Directly drive a stale-rule commit through the store to confirm API semantics.
        from ferrite_coerc_eq.coercive_grad.service import default_model_weights

        rule = self.pipeline.active_rule
        self.pipeline.align_batch("v1-lot", self.records[:8], chunk_size=4)
        self.pipeline.activate_rule({"rule_version": "kiln-rule-2026.04"})
        stale = default_model_weights(rule)
        with self.assertRaises(RuleVersionConflictError):
            self.pipeline.store.commit_batch(
                "stale-lot", "stale-hash", stale, 5, 0, 5.0, 1.0, {},
            )
        # A normal alignment after the switch still succeeds over HTTP dispatch.
        body = json.dumps({"batch_key": "http-v2-lot", "records": self.records[8:]}).encode("utf-8")
        status, payload = router.dispatch("POST", "/ferrite/calcine/align", body)
        self.assertEqual(status, 200)
        self.assertEqual(payload["rule_version"], "kiln-rule-2026.04")

    def test_cross_rule_retraction_returns_conflict_and_keeps_new_checkpoint(self) -> None:
        router = FerriteApiRouter(self.pipeline)
        self.pipeline.align_batch("old-lot", self.records[:8], chunk_size=4)
        self.pipeline.activate_rule({"rule_version": "kiln-rule-2026.05"})
        self.pipeline.align_batch("new-lot", self.records[8:], chunk_size=4)

        retract_body = json.dumps({"batch_key": "old-lot", "reason": "late_kiln_retest"}).encode("utf-8")
        status, payload = router.dispatch("POST", "/ferrite/shards/retract", retract_body)
        self.assertEqual(status, 409)
        self.assertIn("kiln-rule-2026.05", payload["error"])

        ckpt = self.pipeline.store.get_checkpoint()
        self.assertEqual(ckpt.rule_version, "kiln-rule-2026.05")
        self.assertEqual(self.pipeline.store.get_receipt("old-lot").status, "committed")


if __name__ == "__main__":
    unittest.main()
