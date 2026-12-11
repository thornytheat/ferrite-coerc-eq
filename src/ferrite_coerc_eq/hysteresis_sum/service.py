"""Service implementation for order-invariant fixed-point shard reduction."""

from __future__ import annotations

import hashlib
import math
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Mapping, Sequence

from ferrite_coerc_eq.oxide_norm.contracts import NormalizedOxideRow, NormalizedShard

from .contracts import (
    VALUE_SCALE, WEIGHT_SCALE, FixedMomentBucket, HysteresisAggregate, MomentMetrics, ShardReductionState,
)


def empty_moment_bucket() -> FixedMomentBucket:
    return FixedMomentBucket()


def float_to_fixed_value(value: float) -> int:
    """Convert a finite float into an exact 10^15 scaled integer."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value cannot be quantized: {value}")
    with localcontext() as ctx:
        ctx.prec = 64
        return int((Decimal(str(value)) * Decimal(VALUE_SCALE)).to_integral_value(rounding=ROUND_HALF_EVEN))


def float_to_fixed_weight(weight: float) -> int:
    """Convert a non-negative finite weight into an exact 10^9 scaled integer."""
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError(f"Weight must be finite and non-negative, got {weight}")
    with localcontext() as ctx:
        ctx.prec = 40
        return int((Decimal(str(weight)) * Decimal(WEIGHT_SCALE)).to_integral_value(rounding=ROUND_HALF_EVEN))


def _single_sample_bucket(value: float, weight: float) -> FixedMomentBucket:
    w_q = float_to_fixed_weight(weight)
    return FixedMomentBucket() if w_q == 0 else FixedMomentBucket(1, w_q, float_to_fixed_value(value), 0, 0)


def merge_moment_buckets(left: FixedMomentBucket, right: FixedMomentBucket) -> FixedMomentBucket:
    """Associative, commutative merge of two anchor-shifted integer moment buckets."""
    if left.weight_q == 0:
        return right
    if right.weight_q == 0:
        return left

    new_anchor = left.anchor_q if left.anchor_q <= right.anchor_q else right.anchor_q
    dl = left.anchor_q - new_anchor
    dr = right.anchor_q - new_anchor
    m1_l = left.m1_q + left.weight_q * dl
    m2_l = left.m2_q + 2 * dl * left.m1_q + left.weight_q * dl * dl
    m1_r = right.m1_q + right.weight_q * dr
    m2_r = right.m2_q + 2 * dr * right.m1_q + right.weight_q * dr * dr
    return FixedMomentBucket(left.count + right.count, left.weight_q + right.weight_q, new_anchor, m1_l + m1_r, m2_l + m2_r)


def moment_bucket_metrics(bucket: FixedMomentBucket) -> MomentMetrics:
    """Decode exact integer moments into high-precision floating-point mean/variance/std."""
    if bucket.weight_q == 0 or bucket.count == 0:
        return MomentMetrics(0, 0.0, 0.0, 0.0, 0.0)
    with localcontext() as ctx:
        ctx.prec = 70
        w_dec, s_dec = Decimal(bucket.weight_q), Decimal(VALUE_SCALE)
        mean_val = float((Decimal(bucket.anchor_q) + Decimal(bucket.m1_q) / w_dec) / s_dec)
        var_num = bucket.weight_q * bucket.m2_q - bucket.m1_q * bucket.m1_q
        var_val = 0.0 if var_num <= 0 else float(Decimal(var_num) / (w_dec * w_dec * s_dec * s_dec))
        total_w = float(w_dec / Decimal(WEIGHT_SCALE))
    return MomentMetrics(bucket.count, total_w, mean_val, var_val, math.sqrt(var_val))


def _key_hash_int(key: tuple[str, int, str]) -> int:
    return int.from_bytes(hashlib.sha256(f"{key[0]}|{key[1]}|{key[2]}".encode("utf-8")).digest(), "big")


class HysteresisSumService:
    """Reduces normalized kiln shards into canonical fixed-point coercivity statistics."""

    def empty_state(self, rule_version: str, rule_digest: str) -> ShardReductionState:
        e = empty_moment_bucket()
        return ShardReductionState(rule_version, rule_digest, 0, 0, 0, e, (e, e, e, e), {}, 0)

    def reduce_rows(
        self,
        rows: Sequence[NormalizedOxideRow],
        weights_by_key: Mapping[tuple[str, int, str], float] | None = None,
        rule_version: str | None = None,
        rule_digest: str | None = None,
    ) -> ShardReductionState:
        """Reduce normalized rows into an associative fixed-point state."""
        ordered = sorted(rows, key=lambda r: r.canonical_key())
        ver = rule_version or (ordered[0].rule_version if ordered else "unknown")
        dig = rule_digest or (ordered[0].rule_digest if ordered else "")

        hcj_b = empty_moment_bucket()
        feat_b = [empty_moment_bucket() for _ in range(4)]
        zone_b: dict[str, FixedMomentBucket] = {}
        active = padded = zero_w = key_xor = 0

        for row in ordered:
            if not row.is_active:
                padded += 1
                continue
            if row.rule_version != ver or (dig and row.rule_digest and row.rule_digest != dig):
                raise ValueError(f"Rule mismatch in reduction: {ver}/{dig} vs {row.rule_version}/{row.rule_digest}")
            key = row.canonical_key()
            weight = 1.0 if weights_by_key is None else float(weights_by_key.get(key, 1.0))
            if weight <= 0.0:
                zero_w += 1
                continue
            active += 1
            key_xor ^= _key_hash_int(key)
            s_hcj = _single_sample_bucket(row.hcj_ka_m, weight)
            hcj_b = merge_moment_buckets(hcj_b, s_hcj)
            zone_b[row.kiln_zone] = merge_moment_buckets(zone_b.get(row.kiln_zone, empty_moment_bucket()), s_hcj)
            for idx in range(4):
                feat_b[idx] = merge_moment_buckets(feat_b[idx], _single_sample_bucket(row.features[idx], weight))

        return ShardReductionState(ver, dig, active, padded, zero_w, hcj_b, (feat_b[0], feat_b[1], feat_b[2], feat_b[3]), zone_b, key_xor)

    def reduce_shard(
        self,
        shard: NormalizedShard,
        weights_by_key: Mapping[tuple[str, int, str], float] | None = None,
    ) -> ShardReductionState:
        return self.reduce_rows(shard.rows, weights_by_key, shard.summary.rule_version, shard.summary.rule_digest)

    def merge_states(self, states: Sequence[ShardReductionState]) -> ShardReductionState:
        """Merge multiple shard reduction states in any order with bit-identical outcome."""
        if not states:
            return self.empty_state("unknown", "")
        ver, dig = states[0].rule_version, states[0].rule_digest
        hcj_b = empty_moment_bucket()
        feat_b = [empty_moment_bucket() for _ in range(4)]
        zone_b: dict[str, FixedMomentBucket] = {}
        active = padded = zero_w = key_xor = 0

        for st in states:
            if st.rule_version != ver or (dig and st.rule_digest and st.rule_digest != dig):
                raise ValueError(f"Cannot merge across rule versions: {ver}/{dig} vs {st.rule_version}/{st.rule_digest}")
            active += st.active_count
            padded += st.padded_skipped
            zero_w += st.zero_weight_skipped
            key_xor ^= st.key_xor_acc
            hcj_b = merge_moment_buckets(hcj_b, st.hcj_bucket)
            for idx in range(4):
                feat_b[idx] = merge_moment_buckets(feat_b[idx], st.feature_buckets[idx])
            for zone, zb in st.zone_buckets.items():
                zone_b[zone] = merge_moment_buckets(zone_b.get(zone, empty_moment_bucket()), zb)

        return ShardReductionState(ver, dig, active, padded, zero_w, hcj_b, (feat_b[0], feat_b[1], feat_b[2], feat_b[3]), zone_b, key_xor)

    def finalize(self, state: ShardReductionState) -> HysteresisAggregate:
        """Convert merged integer state into finalized floating-point distribution metrics."""
        hcj_m = moment_bucket_metrics(state.hcj_bucket)
        fm = tuple(moment_bucket_metrics(b) for b in state.feature_buckets)
        zone_means: dict[str, float] = {}
        zone_stds: dict[str, float] = {}
        for zone in sorted(state.zone_buckets):
            zm = moment_bucket_metrics(state.zone_buckets[zone])
            zone_means[zone] = zm.mean
            zone_stds[zone] = zm.std
        return HysteresisAggregate(
            state.rule_version, state.rule_digest, state.active_count, state.padded_skipped,
            state.zero_weight_skipped, hcj_m, (fm[0], fm[1], fm[2], fm[3]),
            zone_means, zone_stds, f"{state.key_xor_acc:064x}"[:16],
        )
