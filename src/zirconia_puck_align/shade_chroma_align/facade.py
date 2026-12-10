from __future__ import annotations

import math
from typing import Mapping, Sequence

from ..arch_case_loader.dto import PuckCandidate
from .dto import (
    AlignedPuckFeature,
    ChromaBucketReport,
    ChromaMomentState,
    ShadeAlignConfig,
)


def _pairwise_compensated_sum(values: Sequence[float]) -> float:
    """Deterministic pairwise tree reduction with two-sum residual carry."""

    length = len(values)
    if length == 0:
        return 0.0
    if length == 1:
        return float(values[0])
    if length <= 8:
        total = 0.0
        comp = 0.0
        for val in values:
            nxt = total + val
            if abs(total) >= abs(val):
                comp += (total - nxt) + val
            else:
                comp += (val - nxt) + total
            total = nxt
        return total + comp
    mid = length // 2
    left = _pairwise_compensated_sum(values[:mid])
    right = _pairwise_compensated_sum(values[mid:])
    return left + right


def _clamp(value: float, limit: float) -> float:
    if value > limit:
        return limit
    if value < -limit:
        return -limit
    return value


class ShadeChromaAligner:
    """Aligns high-baseline lightness and translucency telemetry without cancellation loss."""

    def compute_bucket_moments(
        self,
        candidates: Sequence[PuckCandidate],
        config: ShadeAlignConfig | None = None,
    ) -> dict[str, ChromaMomentState]:
        cfg = config or ShadeAlignConfig()
        grouped: dict[str, list[PuckCandidate]] = {}
        for item in candidates:
            if item.is_padding or item.is_scrapped:
                continue
            grouped.setdefault(item.shade_group, []).append(item)

        states: dict[str, ChromaMomentState] = {}
        for shade in sorted(grouped):
            members = sorted(grouped[shade], key=lambda rec: rec.canonical_key())
            n = len(members)
            anchor_l = min(rec.lightness_l for rec in members)
            anchor_t = min(rec.translucency_pct for rec in members)

            deltas_l = [rec.lightness_l - anchor_l for rec in members]
            deltas_t = [rec.translucency_pct - anchor_t for rec in members]

            mean_dl = _pairwise_compensated_sum(deltas_l) / n
            mean_dt = _pairwise_compensated_sum(deltas_t) / n

            sq_l = [(d - mean_dl) * (d - mean_dl) for d in deltas_l]
            sq_t = [(d - mean_dt) * (d - mean_dt) for d in deltas_t]

            m2_l = _pairwise_compensated_sum(sq_l)
            m2_t = _pairwise_compensated_sum(sq_t)

            states[shade] = ChromaMomentState(
                shade_group=shade,
                count=n,
                anchor_l=anchor_l,
                anchor_t=anchor_t,
                mean_delta_l=mean_dl,
                m2_l=m2_l,
                mean_delta_t=mean_dt,
                m2_t=m2_t,
                rule_version=cfg.rule_version,
            )
        return states

    def merge_moment_states(
        self,
        left: ChromaMomentState,
        right: ChromaMomentState,
    ) -> ChromaMomentState:
        if left.shade_group != right.shade_group:
            raise ValueError(f"shade bucket mismatch: {left.shade_group} vs {right.shade_group}")
        if left.rule_version != right.rule_version:
            raise ValueError(f"rule version mismatch: {left.rule_version} vs {right.rule_version}")
        if left.count == 0:
            return right
        if right.count == 0:
            return left

        n1 = left.count
        n2 = right.count
        total_n = n1 + n2

        new_anchor_l = min(left.anchor_l, right.anchor_l)
        mean1_l = left.mean_delta_l + (left.anchor_l - new_anchor_l)
        mean2_l = right.mean_delta_l + (right.anchor_l - new_anchor_l)
        diff_l = mean2_l - mean1_l
        new_mean_l = (n1 * mean1_l + n2 * mean2_l) / total_n
        new_m2_l = left.m2_l + right.m2_l + (diff_l * diff_l) * (n1 * n2 / total_n)

        new_anchor_t = min(left.anchor_t, right.anchor_t)
        mean1_t = left.mean_delta_t + (left.anchor_t - new_anchor_t)
        mean2_t = right.mean_delta_t + (right.anchor_t - new_anchor_t)
        diff_t = mean2_t - mean1_t
        new_mean_t = (n1 * mean1_t + n2 * mean2_t) / total_n
        new_m2_t = left.m2_t + right.m2_t + (diff_t * diff_t) * (n1 * n2 / total_n)

        return ChromaMomentState(
            shade_group=left.shade_group,
            count=total_n,
            anchor_l=new_anchor_l,
            anchor_t=new_anchor_t,
            mean_delta_l=new_mean_l,
            m2_l=new_m2_l,
            mean_delta_t=new_mean_t,
            m2_t=new_m2_t,
            rule_version=left.rule_version,
        )

    def merge_moment_maps(
        self,
        shard_maps: Sequence[Mapping[str, ChromaMomentState]],
    ) -> dict[str, ChromaMomentState]:
        merged: dict[str, ChromaMomentState] = {}
        all_shades = sorted({shade for smap in shard_maps for shade in smap})
        for shade in all_shades:
            acc: ChromaMomentState | None = None
            for smap in shard_maps:
                if shade not in smap:
                    continue
                acc = smap[shade] if acc is None else self.merge_moment_states(acc, smap[shade])
            if acc is not None:
                merged[shade] = acc
        return merged

    def align_candidates(
        self,
        candidates: Sequence[PuckCandidate],
        config: ShadeAlignConfig | None = None,
        precomputed_moments: Mapping[str, ChromaMomentState] | None = None,
        expected_shades: Sequence[str] = (),
    ) -> ChromaBucketReport:
        cfg = config or ShadeAlignConfig()
        active = sorted(
            (c for c in candidates if not c.is_padding and not c.is_scrapped),
            key=lambda rec: rec.canonical_key(),
        )
        moments = (
            dict(precomputed_moments)
            if precomputed_moments is not None
            else self.compute_bucket_moments(active, cfg)
        )

        empty_buckets: list[str] = []
        for shade in sorted(set(expected_shades)):
            if shade not in moments or moments[shade].count == 0:
                empty_buckets.append(shade)
                moments[shade] = ChromaMomentState(
                    shade_group=shade,
                    count=0,
                    anchor_l=0.0,
                    anchor_t=0.0,
                    mean_delta_l=0.0,
                    m2_l=0.0,
                    mean_delta_t=0.0,
                    m2_t=0.0,
                    rule_version=cfg.rule_version,
                )

        zero_var_set: set[str] = set()
        aligned: list[AlignedPuckFeature] = []
        for item in active:
            state = moments[item.shade_group]
            var_l = state.variance_l()
            var_t = state.variance_t()
            is_zero_var = var_l <= cfg.var_floor or var_t <= cfg.var_floor

            if var_l <= cfg.var_floor:
                z_l = 0.0
                zero_var_set.add(item.shade_group)
            else:
                z_l = _clamp(((item.lightness_l - state.anchor_l) - state.mean_delta_l) / math.sqrt(var_l), cfg.z_clip_limit)

            if var_t <= cfg.var_floor:
                z_t = 0.0
                zero_var_set.add(item.shade_group)
            else:
                z_t = _clamp(((item.translucency_pct - state.anchor_t) - state.mean_delta_t) / math.sqrt(var_t), cfg.z_clip_limit)

            chroma_dist = math.hypot(item.chroma_a - cfg.chroma_offset_bias, item.chroma_b)
            composite = item.raw_rank_score + 0.35 * z_l + 0.25 * z_t - 0.15 * chroma_dist
            status = "zero_variance_clamped" if is_zero_var else "aligned"

            aligned.append(
                AlignedPuckFeature(
                    candidate_key=item.canonical_key(),
                    case_id=item.case_id,
                    puck_id=item.puck_id,
                    shade_group=item.shade_group,
                    z_lightness=z_l,
                    z_translucency=z_t,
                    chroma_distance=chroma_dist,
                    composite_fit_score=composite,
                    raw_rank_score=item.raw_rank_score,
                    delta_e=item.delta_e,
                    milling_fit_target=item.milling_fit_target,
                    rule_version=cfg.rule_version,
                    bucket_status=status,
                )
            )

        return ChromaBucketReport(
            rule_version=cfg.rule_version,
            moment_states=moments,
            aligned_features=tuple(aligned),
            empty_buckets=tuple(sorted(empty_buckets)),
            zero_var_buckets=tuple(sorted(zero_var_set)),
        )
