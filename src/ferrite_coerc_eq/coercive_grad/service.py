"""Service implementation for deterministic weighted ridge microbatch gradient accumulation."""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Mapping, Sequence

from ferrite_coerc_eq.hysteresis_sum.contracts import VALUE_SCALE, WEIGHT_SCALE
from ferrite_coerc_eq.oxide_norm.contracts import NormalizedOxideRow, NormalizedShard, OxideScaleRule

from .contracts import CoerciveModelWeights, GradAccumulatorState, GradStepResult

DEFAULT_BASELINE_HCJ: float = 270.0


def default_model_weights(rule: OxideScaleRule, baseline_bias: float = DEFAULT_BASELINE_HCJ) -> CoerciveModelWeights:
    """Create initial zero-slope ferrite coercivity weights bound to a rule version."""
    return CoerciveModelWeights(float(baseline_bias), (0.0, 0.0, 0.0, 0.0), rule.rule_version, rule.rule_digest)


def predict_hcj(weights: CoerciveModelWeights, features: Sequence[float]) -> float:
    """Predict pre-sintered ferrite coercivity Hcj (kA/m) from normalized features."""
    return (
        weights.bias
        + weights.coeffs[0] * features[0]
        + weights.coeffs[1] * features[1]
        + weights.coeffs[2] * features[2]
        + weights.coeffs[3] * features[3]
    )


def _quantize_val(val: float) -> int:
    with localcontext() as ctx:
        ctx.prec = 64
        return int((Decimal(str(val)) * Decimal(VALUE_SCALE)).to_integral_value(rounding=ROUND_HALF_EVEN))


def _quantize_weight(weight: float) -> int:
    with localcontext() as ctx:
        ctx.prec = 40
        return int((Decimal(str(weight)) * Decimal(WEIGHT_SCALE)).to_integral_value(rounding=ROUND_HALF_EVEN))


def merge_accumulator_states(states: Sequence[GradAccumulatorState]) -> GradAccumulatorState:
    """Associatively merge fixed-point gradient accumulators sharing rule version and base weights."""
    if not states:
        raise ValueError("Cannot merge empty accumulator sequence")
    first = states[0]
    grad_acc = [0, 0, 0, 0, 0]
    weight_sum = loss_sum = samples = padded = resets = 0
    for st in states:
        if st.rule_version != first.rule_version or st.rule_digest != first.rule_digest:
            raise ValueError(f"Rule mismatch: {first.rule_version}/{first.rule_digest} vs {st.rule_version}/{st.rule_digest}")
        if st.base_weights != first.base_weights:
            raise ValueError("Base weights mismatch across shard gradient accumulators")
        for idx in range(5):
            grad_acc[idx] += st.grad_num_q[idx]
        weight_sum += st.weight_sum_q
        loss_sum += st.loss_sum_q
        samples += st.sample_count
        padded += st.padded_skipped
        resets += st.version_reset_count
    return GradAccumulatorState(
        first.rule_version, first.rule_digest, first.base_weights,
        (grad_acc[0], grad_acc[1], grad_acc[2], grad_acc[3], grad_acc[4]),
        weight_sum, loss_sum, samples, padded, resets,
    )


class CoerciveGradService:
    """Version-locked weighted ridge gradient accumulator with rule-switch flush and norm clipping."""

    def __init__(self, rule: OxideScaleRule, initial_weights: CoerciveModelWeights | None = None) -> None:
        self._rule = rule
        weights = initial_weights if initial_weights is not None else default_model_weights(rule)
        if weights.rule_version != rule.rule_version or weights.rule_digest != rule.rule_digest:
            weights = default_model_weights(rule)
        self._state = GradAccumulatorState(rule.rule_version, rule.rule_digest, weights)

    @property
    def rule(self) -> OxideScaleRule:
        return self._rule

    @property
    def state(self) -> GradAccumulatorState:
        return self._state

    @property
    def weights(self) -> CoerciveModelWeights:
        return self._state.base_weights

    def bind_rule(self, new_rule: OxideScaleRule, weights: CoerciveModelWeights | None = None) -> bool:
        """Switch to a new rule version, clearing all stale accumulated gradients."""
        changed = new_rule.rule_version != self._state.rule_version or new_rule.rule_digest != self._state.rule_digest
        next_resets = self._state.version_reset_count + int(changed)
        if weights is not None and weights.rule_version == new_rule.rule_version and weights.rule_digest == new_rule.rule_digest:
            next_weights = weights
        elif changed:
            next_weights = default_model_weights(new_rule)
        else:
            next_weights = self._state.base_weights
        self._rule = new_rule
        self._state = GradAccumulatorState(
            new_rule.rule_version, new_rule.rule_digest, next_weights,
            (0, 0, 0, 0, 0), 0, 0, 0, 0, next_resets,
        )
        return changed

    def reset_accumulator(self, weights: CoerciveModelWeights | None = None) -> None:
        """Zero out pending gradient sums while optionally updating the frozen base weights."""
        target = weights if weights is not None else self._state.base_weights
        self._state = GradAccumulatorState(
            self._rule.rule_version, self._rule.rule_digest, target,
            (0, 0, 0, 0, 0), 0, 0, 0, 0, self._state.version_reset_count,
        )

    def accumulate_rows(
        self,
        rows: Sequence[NormalizedOxideRow],
        weights_by_key: Mapping[tuple[str, int, str], float] | None = None,
        rule: OxideScaleRule | None = None,
    ) -> GradAccumulatorState:
        """Accumulate exact fixed-point ridge gradients for active weighted rows."""
        if rule is not None and (rule.rule_version != self._state.rule_version or rule.rule_digest != self._state.rule_digest):
            self.bind_rule(rule)

        base = self._state.base_weights
        grad_acc = list(self._state.grad_num_q)
        weight_sum, loss_sum = self._state.weight_sum_q, self._state.loss_sum_q
        sample_count, padded_skipped = self._state.sample_count, self._state.padded_skipped

        for row in sorted(rows, key=lambda r: r.canonical_key()):
            if not row.is_active:
                padded_skipped += 1
                continue
            if row.rule_version != self._state.rule_version or (
                self._state.rule_digest and row.rule_digest and row.rule_digest != self._state.rule_digest
            ):
                raise ValueError(f"Row rule {row.rule_version}/{row.rule_digest} mismatches {self._state.rule_version}/{self._state.rule_digest}")
            sample_w = 1.0 if weights_by_key is None else float(weights_by_key.get(row.canonical_key(), 1.0))
            if sample_w <= 0.0:
                continue
            w_q = _quantize_weight(sample_w)
            if w_q == 0:
                continue

            err = predict_hcj(base, row.features) - row.hcj_ka_m
            phi = (1.0, row.features[0], row.features[1], row.features[2], row.features[3])
            for idx in range(5):
                grad_acc[idx] += w_q * _quantize_val(err * phi[idx])
            loss_sum += w_q * _quantize_val(0.5 * err * err)
            weight_sum += w_q
            sample_count += 1

        self._state = GradAccumulatorState(
            self._state.rule_version, self._state.rule_digest, base,
            (grad_acc[0], grad_acc[1], grad_acc[2], grad_acc[3], grad_acc[4]),
            weight_sum, loss_sum, sample_count, padded_skipped, self._state.version_reset_count,
        )
        return self._state

    def accumulate_shard(
        self,
        shard: NormalizedShard,
        weights_by_key: Mapping[tuple[str, int, str], float] | None = None,
        rule: OxideScaleRule | None = None,
    ) -> GradAccumulatorState:
        return self.accumulate_rows(shard.rows, weights_by_key=weights_by_key, rule=rule)

    def load_merged_state(self, merged: GradAccumulatorState) -> None:
        if merged.rule_version != self._rule.rule_version or merged.rule_digest != self._rule.rule_digest:
            raise ValueError("Merged accumulator rule does not match active service rule")
        self._state = merged

    def commit_step(self, rule: OxideScaleRule | None = None) -> GradStepResult:
        """Compute L2-regularized clipped gradient and update model weights atomically."""
        active_rule = rule or self._rule
        if active_rule.rule_version != self._state.rule_version or active_rule.rule_digest != self._state.rule_digest:
            self.bind_rule(active_rule)
        prev = self._state.base_weights
        if self._state.weight_sum_q == 0 or self._state.sample_count == 0:
            z5 = (0.0, 0.0, 0.0, 0.0, 0.0)
            return GradStepResult(prev, prev, z5, z5, 0.0, False, 0.0, 0, 0.0, False, self._state.version_reset_count)

        with localcontext() as ctx:
            ctx.prec = 70
            denom = Decimal(self._state.weight_sum_q) * Decimal(VALUE_SCALE)
            raw_list = [float(Decimal(self._state.grad_num_q[i]) / denom) for i in range(5)]
            mean_loss = float(Decimal(self._state.loss_sum_q) / denom)
            total_w = float(Decimal(self._state.weight_sum_q) / Decimal(WEIGHT_SCALE))

        for k in range(4):
            raw_list[k + 1] += active_rule.ridge_lambda * prev.coeffs[k]

        grad_norm = math.sqrt(sum(g * g for g in raw_list))
        clipped = active_rule.grad_clip_norm > 0.0 and grad_norm > active_rule.grad_clip_norm
        scale = (active_rule.grad_clip_norm / grad_norm) if clipped else 1.0
        applied = [g * scale for g in raw_list]

        lr = active_rule.learning_rate
        updated = CoerciveModelWeights(
            prev.bias - lr * applied[0],
            (prev.coeffs[0] - lr * applied[1], prev.coeffs[1] - lr * applied[2],
             prev.coeffs[2] - lr * applied[3], prev.coeffs[3] - lr * applied[4]),
            active_rule.rule_version, active_rule.rule_digest,
        )
        sample_count, resets = self._state.sample_count, self._state.version_reset_count
        self.reset_accumulator(weights=updated)
        return GradStepResult(
            prev, updated,
            (raw_list[0], raw_list[1], raw_list[2], raw_list[3], raw_list[4]),
            (applied[0], applied[1], applied[2], applied[3], applied[4]),
            grad_norm, clipped, mean_loss, sample_count, total_w, True, resets,
        )
