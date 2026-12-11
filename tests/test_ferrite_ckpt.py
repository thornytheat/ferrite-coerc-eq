"""Unit tests for ferrite_ckpt SQLite WAL persistence, idempotency, optimistic locks, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ferrite_coerc_eq.coercive_grad.contracts import CoerciveModelWeights
from ferrite_coerc_eq.ferrite_ckpt.contracts import (
    IdempotencyConflictError,
    LotNotFoundError,
    RevisionConflictError,
)
from ferrite_coerc_eq.ferrite_ckpt.service import FerriteCheckpointStore
from ferrite_coerc_eq.magnet_gate.service import load_gate_policy
from ferrite_coerc_eq.oxide_norm.service import build_default_rule


class TestFerriteCkpt(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = build_default_rule(rule_version="ckpt-v1")
        self.policy = load_gate_policy()
        self.store = FerriteCheckpointStore(":memory:")
        self.store.ensure_initialized(self.rule, self.policy)

    def tearDown(self) -> None:
        self.store.close()

    def _weights(self, bias: float, rule=None) -> CoerciveModelWeights:
        r = rule or self.rule
        return CoerciveModelWeights(bias, (0.5, -0.2, 0.1, 0.3), r.rule_version, r.rule_digest)

    def test_wal_file_persistence_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "ferrite.db"
            s1 = FerriteCheckpointStore(db_file)
            s1.ensure_initialized(self.rule, self.policy)
            s1.commit_batch("lot-wal-1", "hash-1", self._weights(274.5), 10, 0, 10.0, 2.1, {"k": 1})
            s1.close()

            s2 = FerriteCheckpointStore(db_file)
            try:
                ckpt = s2.get_checkpoint()
                assert ckpt is not None
                self.assertEqual(ckpt.revision, 1)
                self.assertAlmostEqual(ckpt.weights.bias, 274.5)
                self.assertEqual(ckpt.accum_samples, 10)
            finally:
                s2.close()

    def test_idempotent_batch_replay_returns_cached_receipt_without_double_commit(self) -> None:
        c1 = self.store.commit_batch("lot-idem", "hash-abc", self._weights(273.0), 8, 1, 7.5, 1.9, {"ok": True})
        c2 = self.store.commit_batch("lot-idem", "hash-abc", self._weights(299.0), 8, 1, 7.5, 1.9, {"ok": True})
        self.assertFalse(c1.idempotent_replay)
        self.assertTrue(c2.idempotent_replay)
        self.assertEqual(c2.checkpoint.revision, 1)
        self.assertEqual(c2.checkpoint.accum_samples, 8)
        self.assertAlmostEqual(c2.checkpoint.weights.bias, 273.0)

    def test_idempotency_conflict_raises_on_payload_mismatch(self) -> None:
        self.store.commit_batch("lot-dup", "hash-111", self._weights(272.0), 5, 0, 5.0, 1.5, {})
        with self.assertRaises(IdempotencyConflictError):
            self.store.commit_batch("lot-dup", "hash-222", self._weights(274.0), 5, 0, 5.0, 1.5, {})

    def test_optimistic_lock_rejects_stale_expected_revision(self) -> None:
        c1 = self.store.commit_batch("lot-rev-1", "h1", self._weights(272.0), 4, 0, 4.0, 2.0, {}, expected_revision=0)
        self.assertEqual(c1.checkpoint.revision, 1)
        with self.assertRaises(RevisionConflictError):
            self.store.commit_batch("lot-rev-2", "h2", self._weights(275.0), 4, 0, 4.0, 1.8, {}, expected_revision=0)

    def test_late_lot_retraction_rolls_back_checkpoint_and_is_idempotent(self) -> None:
        c1 = self.store.commit_batch("lot-a", "ha", self._weights(273.5), 10, 0, 10.0, 2.4, {})
        c2 = self.store.commit_batch("lot-b", "hb", self._weights(281.0), 6, 1, 5.5, 3.1, {}, expected_revision=c1.checkpoint.revision)
        self.assertEqual(c2.checkpoint.revision, 2)

        rb1 = self.store.retract_lot("lot-b", reason="late_probe_fault")
        self.assertFalse(rb1.already_retracted)
        self.assertEqual(rb1.checkpoint.revision, 3)
        self.assertEqual(rb1.checkpoint.weights, c1.checkpoint.weights)
        self.assertEqual(rb1.checkpoint.accum_samples, 10)

        rb2 = self.store.retract_lot("lot-b", reason="late_probe_fault")
        self.assertTrue(rb2.already_retracted)
        with self.assertRaises(LotNotFoundError):
            self.store.retract_lot("lot-missing")

    def test_rule_switch_resets_checkpoint_and_records_history(self) -> None:
        self.store.commit_batch("lot-v1", "hv1", self._weights(285.0), 12, 0, 12.0, 1.4, {})
        rule_v2 = build_default_rule(rule_version="ckpt-v2", learning_rate=0.04)
        ckpt_v2 = self.store.register_rule(rule_v2, self.policy, activate=True)
        self.assertEqual(ckpt_v2.rule_version, "ckpt-v2")
        self.assertEqual(ckpt_v2.accum_samples, 0)
        self.assertEqual(ckpt_v2.weights.coeffs, (0.0, 0.0, 0.0, 0.0))
        self.assertGreaterEqual(len(self.store.list_history()), 2)


if __name__ == "__main__":
    unittest.main()
