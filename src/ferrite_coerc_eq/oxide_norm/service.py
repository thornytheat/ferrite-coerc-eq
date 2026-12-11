"""Service logic for versioned feature normalization, sentinel isolation, and extreme-scale guards."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

from ferrite_coerc_eq.calcine_batch.contracts import CalcineBoatRecord, CalcineShard

from .contracts import FEATURE_NAMES, NormalizedOxideRow, NormalizedShard, OxideNormSummary, OxideScaleRule

DEFAULT_MEANS: tuple[float, float, float, float] = (5.86, 1215.0, 1.20, 19.2)
DEFAULT_SCALES: tuple[float, float, float, float] = (0.18, 42.0, 0.25, 2.4)


def compute_rule_digest(rule: OxideScaleRule) -> str:
    """Return deterministic SHA-256 hex digest over all numeric rule parameters."""
    payload = {
        "rule_version": rule.rule_version,
        "means": [round(float(v), 12) for v in rule.feature_means],
        "scales": [round(float(v), 12) for v in rule.feature_scales],
        "sentinels": [round(float(v), 9) for v in sorted(rule.missing_sentinels)],
        "hp": [round(float(rule.ridge_lambda), 12), round(float(rule.learning_rate), 12), round(float(rule.grad_clip_norm), 12), float(rule.scale_floor), round(float(rule.extreme_clip_limit), 12)],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


def build_default_rule(
    rule_version: str = "kiln-rule-2026.01", feature_means: Sequence[float] = DEFAULT_MEANS,
    feature_scales: Sequence[float] = DEFAULT_SCALES, missing_sentinels: Sequence[float] = (-999.0, -9999.0),
    ridge_lambda: float = 0.015, learning_rate: float = 0.08, grad_clip_norm: float = 12.0,
    scale_floor: float = 1e-12, extreme_clip_limit: float = 25.0,
) -> OxideScaleRule:
    """Construct an OxideScaleRule with a populated deterministic rule_digest."""
    if len(feature_means) != len(FEATURE_NAMES) or len(feature_scales) != len(FEATURE_NAMES):
        raise ValueError(f"Expected {len(FEATURE_NAMES)} feature means and scales")
    base = OxideScaleRule(
        rule_version, tuple(float(v) for v in feature_means), tuple(float(v) for v in feature_scales),
        tuple(float(s) for s in missing_sentinels), float(ridge_lambda), float(learning_rate),
        float(grad_clip_norm), float(scale_floor), float(extreme_clip_limit), "",
    )
    return OxideScaleRule(
        base.rule_version, base.feature_means, base.feature_scales, base.missing_sentinels,
        base.ridge_lambda, base.learning_rate, base.grad_clip_norm,
        base.scale_floor, base.extreme_clip_limit, compute_rule_digest(base),
    )


def load_default_rule(config_path: str | Path | None = None) -> OxideScaleRule:
    """Load default calcination rule from config/calcine_zones.json if present."""
    candidate = Path(config_path) if config_path is not None else Path(__file__).resolve().parents[3] / "config" / "calcine_zones.json"
    if not candidate.is_file():
        return build_default_rule()
    d = json.loads(candidate.read_text(encoding="utf-8"))
    return build_default_rule(
        str(d.get("default_rule_version", "kiln-rule-2026.01")), d.get("default_feature_means", DEFAULT_MEANS),
        d.get("default_feature_scales", DEFAULT_SCALES), d.get("missing_sentinels", (-999.0, -9999.0)),
        float(d.get("default_ridge_lambda", 0.015)), float(d.get("default_learning_rate", 0.08)),
        float(d.get("default_grad_clip_norm", 12.0)),
    )


def safe_scaled_ratio(
    value: float,
    mean: float,
    scale: float,
    scale_floor: float = 1e-12,
    clip_limit: float = 25.0,
) -> tuple[float, bool, bool]:
    """Compute (value - mean) / scale without overflow, underflow, or zero-division."""
    if not math.isfinite(scale) or scale == 0.0:
        return 0.0, True, False
    if not math.isfinite(value) or not math.isfinite(mean):
        return 0.0, False, True

    exps = [math.frexp(abs(num))[1] for num in (value, mean, scale) if num != 0.0]
    if not exps:
        return 0.0, False, False

    ref_exp = max(exps)
    s_adj = math.ldexp(scale, -ref_exp)
    if abs(scale) <= scale_floor and abs(s_adj) <= scale_floor:
        return 0.0, True, False
    diff_adj = math.ldexp(value, -ref_exp) - math.ldexp(mean, -ref_exp)
    if diff_adj == 0.0:
        return 0.0, False, False
    if abs(s_adj) == 0.0:
        return math.copysign(clip_limit, diff_adj * (1.0 if scale > 0 else -1.0)), False, True

    ratio = diff_adj / s_adj
    if not math.isfinite(ratio) or abs(ratio) > clip_limit:
        return math.copysign(clip_limit, ratio if math.isfinite(ratio) else diff_adj), False, True
    return ratio, False, False


class OxideNormService:
    """Normalizes kiln boat features under a pinned OxideScaleRule."""

    def __init__(self, rule: OxideScaleRule | None = None) -> None:
        raw_rule = rule if rule is not None else load_default_rule()
        self._rule = raw_rule if raw_rule.rule_digest else build_default_rule(
            raw_rule.rule_version, raw_rule.feature_means, raw_rule.feature_scales,
            raw_rule.missing_sentinels, raw_rule.ridge_lambda, raw_rule.learning_rate,
            raw_rule.grad_clip_norm, raw_rule.scale_floor, raw_rule.extreme_clip_limit,
        )

    @property
    def rule(self) -> OxideScaleRule:
        return self._rule

    def _is_missing_value(self, value: float | None, rule: OxideScaleRule) -> bool:
        if value is None or not math.isfinite(value):
            return True
        return any(abs(value - sentinel) <= 1e-9 for sentinel in rule.missing_sentinels)

    def normalize_record(
        self,
        record: CalcineBoatRecord,
        is_active: bool,
        rule: OxideScaleRule | None = None,
    ) -> tuple[NormalizedOxideRow, tuple[int, int, int, int], int, int]:
        active_rule = rule or self._rule
        if not is_active:
            row = NormalizedOxideRow(
                record.boat_id, record.kiln_zone, record.fired_ts, (0.0, 0.0, 0.0, 0.0),
                (True, True, True, True), 0.0, None, record.dopant_grade,
                False, active_rule.rule_version, active_rule.rule_digest,
            )
            return row, (0, 0, 0, 0), 0, 0

        raw_vals = (record.fe_sr_ratio, record.peak_temp_c, record.drum_rpm, record.o2_kpa)
        norm_vals: list[float] = []
        miss_flags: list[bool] = []
        sentinel_hits = [0, 0, 0, 0]
        zv_guards = clamps = 0

        for idx, raw_val in enumerate(raw_vals):
            if self._is_missing_value(raw_val, active_rule):
                norm_vals.append(0.0)
                miss_flags.append(True)
                sentinel_hits[idx] += 1
                continue
            assert raw_val is not None
            scaled, hit_zv, hit_clamp = safe_scaled_ratio(
                raw_val, active_rule.feature_means[idx], active_rule.feature_scales[idx],
                active_rule.scale_floor, active_rule.extreme_clip_limit,
            )
            norm_vals.append(scaled)
            miss_flags.append(False)
            zv_guards += int(hit_zv)
            clamps += int(hit_clamp)

        row = NormalizedOxideRow(
            record.boat_id, record.kiln_zone, record.fired_ts,
            (norm_vals[0], norm_vals[1], norm_vals[2], norm_vals[3]),
            (miss_flags[0], miss_flags[1], miss_flags[2], miss_flags[3]),
            record.hcj_ka_m, None if miss_flags[2] else record.drum_rpm,
            record.dopant_grade, True, active_rule.rule_version, active_rule.rule_digest,
        )
        return row, (sentinel_hits[0], sentinel_hits[1], sentinel_hits[2], sentinel_hits[3]), zv_guards, clamps

    def normalize_shard(self, shard: CalcineShard, rule: OxideScaleRule | None = None) -> NormalizedShard:
        active_rule = rule or self._rule
        rows: list[NormalizedOxideRow] = []
        sentinel_totals = [0, 0, 0, 0]
        zv_total = clamp_total = active_rows = padded_rows = 0

        for rec, active in zip(shard.records, shard.active_mask):
            row, s_hits, zv_count, c_count = self.normalize_record(rec, active, active_rule)
            rows.append(row)
            active_rows += int(active)
            padded_rows += int(not active)
            for i in range(4):
                sentinel_totals[i] += s_hits[i]
            zv_total += zv_count
            clamp_total += c_count

        summary = OxideNormSummary(
            active_rule.rule_version, active_rule.rule_digest, active_rows, padded_rows,
            (sentinel_totals[0], sentinel_totals[1], sentinel_totals[2], sentinel_totals[3]),
            zv_total, clamp_total,
        )
        return NormalizedShard(shard.shard_id, tuple(rows), summary)

    def fit_rule_from_shards(
        self,
        shards: Sequence[CalcineShard],
        rule_version: str,
        missing_sentinels: Sequence[float] = (-999.0, -9999.0),
        scale_floor: float = 1e-12,
    ) -> OxideScaleRule:
        """Fit a safe scale rule from active records only, guarding constant/empty channels."""
        probe = build_default_rule(rule_version=rule_version, missing_sentinels=missing_sentinels, scale_floor=scale_floor)
        channel_vals: list[list[float]] = [[], [], [], []]
        for shard in shards:
            for rec, active in zip(shard.records, shard.active_mask):
                if not active:
                    continue
                for idx, val in enumerate((rec.fe_sr_ratio, rec.peak_temp_c, rec.drum_rpm, rec.o2_kpa)):
                    if not self._is_missing_value(val, probe) and val is not None:
                        channel_vals[idx].append(val)

        means: list[float] = []
        scales: list[float] = []
        for idx, vals in enumerate(channel_vals):
            if not vals:
                means.append(DEFAULT_MEANS[idx])
                scales.append(0.0)
                continue
            max_abs = max(abs(v) for v in vals)
            if max_abs == 0.0:
                means.append(0.0)
                scales.append(0.0)
                continue
            _, exp = math.frexp(max_abs)
            scaled = [math.ldexp(v, -exp) for v in vals]
            anchor = scaled[0]
            mean_s = anchor + sum(x - anchor for x in scaled) / len(scaled)
            var_s = sum((x - mean_s) ** 2 for x in scaled) / len(scaled)
            std_val = math.ldexp(math.sqrt(max(0.0, var_s)), exp)
            means.append(math.ldexp(mean_s, exp))
            scales.append(std_val if std_val > scale_floor else 0.0)
        return build_default_rule(rule_version, means, scales, missing_sentinels, scale_floor=scale_floor)
