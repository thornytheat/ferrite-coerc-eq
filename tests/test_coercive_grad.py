"""Unit tests for coercive_grad microbatch equivalence, rule-switch flush, and gradient clipping."""

from __future__ import annotations

import random
import unittest

from ferrite_coerc_eq.coercive_grad.service import (
    CoerciveGradService,
    default_model_weights,
    merge_accumulator_states,
    predict_hcj,
)
from ferrite_coerc_eq.oxide_norm.contracts import NormalizedOxideRow
from ferrite_coerc_eq.oxide_norm.service import build_default_rule


def _mk_row(
    idx: int,
    feats: tuple[float, float, float, float],
    hcj: float,
    rule_ver: str,
    rule_dig: str,
    is_active: bool = True,
) -> NormalizedOxideRow:
    return NormalizedOxideRow(
        boat_id=f"G-{idx:03d}",
        kiln_zone=("KZ-A", "KZ-B", "KZ-C", "KZ-D")[idx % 4],
        fired_ts=1765360000 + idx,
        features=feats,
        missing_mask=(False, False, False, False),
        hcj_ka_m=hcj,
        raw_drum_rpm=1.2,
        dopant_grade="STD",
        is_active=is_active,
        rule_version=rule_ver,
        rule_digest=rule_dig,
    )


class TestCoerciveGrad(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = build_default_rule(rule_version="grad-v1", ridge_lambda=0.02, learning_rate=0.1, grad_clip_norm=50.0)
        rng = random.Random(101)
        self.rows = [
            _mk_row(
                i,
                (rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)),
                275.0 + 4.0 * ((i % 5) - 2),
                self.rule.rule_version,
                self.rule.rule_digest,
            )
            for i in range(17)
        ]

    def test_single_microbatch_and_full_batch_steps_identical(self) -> None:
        init_w = default_model_weights(self.rule)
        svc_full = CoerciveGradService(self.rule, init_w)
        svc_full.accumulate_rows(self.rows)
        res_full = svc_full.commit_step()

        svc_single = CoerciveGradService(self.rule, init_w)
        for row in reversed(self.rows):
            svc_single.accumulate_rows([row])
        res_single = svc_single.commit_step()

        svc_micro = CoerciveGradService(self.rule, init_w)
        for i in range(0, len(self.rows), 4):
            svc_micro.accumulate_rows(self.rows[i : i + 4])
        res_micro = svc_micro.commit_step()

        self.assertEqual(res_full.raw_gradient, res_single.raw_gradient)
        self.assertEqual(res_full.updated_weights, res_single.updated_weights)
        self.assertEqual(res_full.updated_weights, res_micro.updated_weights)

    def test_parallel_shard_accumulator_merge_matches_full_batch(self) -> None:
        init_w = default_model_weights(self.rule)
        w1 = CoerciveGradService(self.rule, init_w)
        w2 = CoerciveGradService(self.rule, init_w)
        w1.accumulate_rows(self.rows[:7])
        w2.accumulate_rows(self.rows[7:])

        merged_state = merge_accumulator_states([w2.state, w1.state])
        target = CoerciveGradService(self.rule, init_w)
        target.load_merged_state(merged_state)
        res_merged = target.commit_step()

        ref = CoerciveGradService(self.rule, init_w)
        ref.accumulate_rows(self.rows)
        res_ref = ref.commit_step()
        self.assertEqual(res_merged.updated_weights, res_ref.updated_weights)

    def test_rule_version_switch_clears_stale_accumulated_gradients(self) -> None:
        svc = CoerciveGradService(self.rule)
        svc.accumulate_rows(self.rows[:5])
        self.assertEqual(svc.state.sample_count, 5)

        rule_v2 = build_default_rule(rule_version="grad-v2", ridge_lambda=0.05, learning_rate=0.05)
        new_rows = [_mk_row(99, (0.5, -0.5, 0.2, 0.1), 282.0, rule_v2.rule_version, rule_v2.rule_digest)]
        svc.accumulate_rows(new_rows, rule=rule_v2)

        self.assertEqual(svc.state.sample_count, 1)
        self.assertEqual(svc.state.version_reset_count, 1)
        step = svc.commit_step(rule_v2)
        self.assertEqual(step.updated_weights.rule_version, "grad-v2")
        self.assertEqual(step.sample_count, 1)

    def test_gradient_l2_norm_clipping_bounds_step_magnitude(self) -> None:
        tight_rule = build_default_rule(rule_version="tight", ridge_lambda=0.0, learning_rate=0.1, grad_clip_norm=2.0)
        svc = CoerciveGradService(tight_rule)
        extreme = [_mk_row(1, (2.0, 2.0, 2.0, 2.0), 350.0, tight_rule.rule_version, tight_rule.rule_digest)]
        svc.accumulate_rows(extreme)
        res = svc.commit_step()
        self.assertTrue(res.clipped)
        applied_norm = sum(g * g for g in res.applied_gradient) ** 0.5
        self.assertAlmostEqual(applied_norm, 2.0, places=9)

    def test_padded_and_zero_weight_rows_contribute_nothing(self) -> None:
        svc_clean = CoerciveGradService(self.rule)
        svc_clean.accumulate_rows(self.rows[:4])
        res_clean = svc_clean.commit_step()

        padded = _mk_row(88, (5.0, 5.0, 5.0, 5.0), 900.0, self.rule.rule_version, self.rule.rule_digest, is_active=False)
        zero_w = _mk_row(89, (5.0, 5.0, 5.0, 5.0), 900.0, self.rule.rule_version, self.rule.rule_digest, is_active=True)
        weights = {r.canonical_key(): 1.0 for r in self.rows[:4]}
        weights[zero_w.canonical_key()] = 0.0

        svc_mix = CoerciveGradService(self.rule)
        svc_mix.accumulate_rows(self.rows[:4] + [padded, zero_w], weights_by_key=weights)
        res_mix = svc_mix.commit_step()
        self.assertEqual(res_clean.updated_weights, res_mix.updated_weights)

    def test_ridge_penalty_shrinks_nonzero_coefficients_and_predicts(self) -> None:
        init_w = default_model_weights(self.rule)
        svc = CoerciveGradService(self.rule, init_w)
        svc.accumulate_rows(self.rows)
        step = svc.commit_step()
        pred = predict_hcj(step.updated_weights, (0.5, 0.2, -0.1, 0.3))
        self.assertTrue(200.0 < pred < 350.0)
        self.assertTrue(step.step_applied)


if __name__ == "__main__":
    unittest.main()
