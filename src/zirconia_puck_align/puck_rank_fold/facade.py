from __future__ import annotations

import hashlib
import json
import math
from typing import Mapping, Sequence

from ..arch_case_loader.dto import PuckCandidate
from ..shade_chroma_align.dto import AlignedPuckFeature, ChromaMomentState, ShadeAlignConfig
from ..shade_chroma_align.facade import ShadeChromaAligner, ShadeVarianceResolver
from .dto import (
    DEFAULT_CHROMA_COEFF,
    DEFAULT_LIGHTNESS_COEFF,
    DEFAULT_TRANSLUCENCY_COEFF,
    QUANTUM_SCALE,
    FoldRankingSummary,
    PuckBucketAggregate,
    RankedPuckEntry,
    RankFoldAccumulator,
    RetractionNotice,
)


def _quantize(value: float) -> int:
    return int(round(value * QUANTUM_SCALE))


def _combine_buckets(left: PuckBucketAggregate, right: PuckBucketAggregate) -> PuckBucketAggregate:
    if left.shade_group != right.shade_group or left.puck_id != right.puck_id:
        raise ValueError("cannot combine aggregates with different (shade_group, puck_id) keys")
    return PuckBucketAggregate(
        left.shade_group,
        left.puck_id,
        left.active_count + right.active_count,
        left.rank_sum_q + right.rank_sum_q,
        left.chroma_sum_q + right.chroma_sum_q,
        left.target_sum_q + right.target_sum_q,
        left.z_light_sum_q + right.z_light_sum_q,
        left.z_trans_sum_q + right.z_trans_sum_q,
        left.delta_e_sum_q + right.delta_e_sum_q,
        left.raw_light_sum_q + right.raw_light_sum_q,
        left.raw_trans_sum_q + right.raw_trans_sum_q,
    )


def _pairwise_fold_group(shade_group: str, puck_id: str, leaves: Sequence[PuckBucketAggregate]) -> PuckBucketAggregate:
    """Balanced binary tree fold guaranteeing deterministic order-invariant reduction."""

    n = len(leaves)
    if n == 0:
        return PuckBucketAggregate(shade_group, puck_id, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    if n == 1:
        return leaves[0]
    mid = n // 2
    return _combine_buckets(
        _pairwise_fold_group(shade_group, puck_id, leaves[:mid]),
        _pairwise_fold_group(shade_group, puck_id, leaves[mid:]),
    )


def _feature_to_leaf(feature: AlignedPuckFeature) -> PuckBucketAggregate:
    return PuckBucketAggregate(
        feature.shade_group,
        feature.puck_id,
        1,
        _quantize(feature.raw_rank_score),
        _quantize(feature.chroma_distance),
        _quantize(feature.milling_fit_target),
        _quantize(feature.z_lightness),
        _quantize(feature.z_translucency),
        _quantize(feature.delta_e),
        _quantize(feature.raw_lightness),
        _quantize(feature.raw_translucency),
    )


class RankFoldEngine:
    """Canonical-key pairwise compensated folding engine for batch-invariant puck ranking."""

    def empty_accumulator(self, rule_version: str = "vita-v1") -> RankFoldAccumulator:
        return RankFoldAccumulator(rule_version=rule_version, buckets={}, total_active_count=0, retracted_ids=frozenset())

    def fold_features(self, features: Sequence[AlignedPuckFeature], rule_version: str = "vita-v1") -> RankFoldAccumulator:
        grouped: dict[tuple[str, str], list[AlignedPuckFeature]] = {}
        for feat in features:
            if feat.rule_version != rule_version:
                raise ValueError(f"feature rule_version {feat.rule_version} != fold version {rule_version}")
            grouped.setdefault((feat.shade_group, feat.puck_id), []).append(feat)

        buckets: dict[tuple[str, str], PuckBucketAggregate] = {}
        total_active = 0
        for key in sorted(grouped):
            leaves = [_feature_to_leaf(item) for item in sorted(grouped[key], key=lambda rec: rec.candidate_key)]
            agg = _pairwise_fold_group(key[0], key[1], leaves)
            if agg.active_count > 0:
                buckets[key] = agg
                total_active += agg.active_count
        return RankFoldAccumulator(rule_version=rule_version, buckets=buckets, total_active_count=total_active)

    def merge_accumulators(self, accumulators: Sequence[RankFoldAccumulator]) -> RankFoldAccumulator:
        if not accumulators:
            return self.empty_accumulator()
        rule_version = accumulators[0].rule_version
        for acc in accumulators[1:]:
            if acc.rule_version != rule_version:
                raise ValueError(f"cross-version fold merge rejected: {acc.rule_version} != {rule_version}")

        all_keys = sorted({key for acc in accumulators for key in acc.buckets})
        merged_buckets: dict[tuple[str, str], PuckBucketAggregate] = {}
        total_active = 0
        for key in all_keys:
            members = [acc.buckets[key] for acc in accumulators if key in acc.buckets]
            combined = _pairwise_fold_group(key[0], key[1], members)
            if combined.active_count > 0:
                merged_buckets[key] = combined
                total_active += combined.active_count

        merged_retractions = frozenset().union(*(acc.retracted_ids for acc in accumulators))
        return RankFoldAccumulator(rule_version, merged_buckets, total_active, merged_retractions)

    def build_retraction_from_features(
        self,
        retraction_id: str,
        features: Sequence[AlignedPuckFeature],
        rule_version: str,
    ) -> list[RetractionNotice]:
        folded = self.fold_features(features, rule_version=rule_version)
        return [
            RetractionNotice(
                f"{retraction_id}:{k[0]}:{k[1]}",
                rule_version,
                agg.shade_group,
                agg.puck_id,
                agg.active_count,
                agg.rank_sum_q,
                agg.chroma_sum_q,
                agg.target_sum_q,
                agg.z_light_sum_q,
                agg.z_trans_sum_q,
                agg.delta_e_sum_q,
                agg.raw_light_sum_q,
                agg.raw_trans_sum_q,
            )
            for k in sorted(folded.buckets)
            for agg in (folded.buckets[k],)
        ]

    def build_retraction_from_candidates(
        self,
        retraction_id: str,
        candidates: Sequence["PuckCandidate"],
        moments: Mapping[str, ChromaMomentState],
        shade_config: ShadeAlignConfig,
        aligner: "ShadeChromaAligner",
    ) -> list[RetractionNotice]:
        """Builds retraction notices for raw candidates (incl. scrapped ones the
        aligner would normally mask) using the current global moments."""

        features = aligner.align_candidates(
            [c for c in candidates if not c.is_padding and not c.is_scrapped],
            shade_config,
            precomputed_moments=moments,
        ).aligned_features
        # Scrapped records are masked by the aligner; reconstruct their leaf directly
        # from raw telemetry so the fold can still subtract their stored contribution.
        scrap_leaves: list[AlignedPuckFeature] = []
        for cand in candidates:
            if not cand.is_scrapped:
                continue
            scrap_leaves.append(
                AlignedPuckFeature(
                    candidate_key=cand.canonical_key(),
                    case_id=cand.case_id,
                    puck_id=cand.puck_id,
                    shade_group=cand.shade_group,
                    z_lightness=0.0,
                    z_translucency=0.0,
                    chroma_distance=math.hypot(cand.chroma_a - shade_config.chroma_offset_bias, cand.chroma_b),
                    composite_fit_score=cand.raw_rank_score,
                    raw_rank_score=cand.raw_rank_score,
                    delta_e=cand.delta_e,
                    milling_fit_target=cand.milling_fit_target,
                    rule_version=shade_config.rule_version,
                    bucket_status="scrapped_retraction",
                    raw_lightness=cand.lightness_l,
                    raw_translucency=cand.translucency_pct,
                )
            )
        return self.build_retraction_from_features(
            retraction_id, tuple(features) + tuple(scrap_leaves), shade_config.rule_version
        )

    def apply_retraction(self, accumulator: RankFoldAccumulator, notice: RetractionNotice) -> RankFoldAccumulator:
        if notice.rule_version != accumulator.rule_version:
            raise ValueError(f"retraction version {notice.rule_version} != accumulator {accumulator.rule_version}")
        if notice.retraction_id in accumulator.retracted_ids:
            return accumulator

        key = (notice.shade_group, notice.puck_id)
        updated = dict(accumulator.buckets)
        existing = updated.get(key)
        if existing is None or existing.active_count < notice.retracted_count:
            raise ValueError(f"cannot retract {notice.retracted_count} items from bucket {key}")

        remaining = existing.active_count - notice.retracted_count
        if remaining == 0:
            updated.pop(key, None)
        else:
            updated[key] = PuckBucketAggregate(
                existing.shade_group,
                existing.puck_id,
                remaining,
                existing.rank_sum_q - notice.rank_sum_q,
                existing.chroma_sum_q - notice.chroma_sum_q,
                existing.target_sum_q - notice.target_sum_q,
                existing.z_light_sum_q - notice.z_light_sum_q,
                existing.z_trans_sum_q - notice.z_trans_sum_q,
                existing.delta_e_sum_q - notice.delta_e_sum_q,
                existing.raw_light_sum_q - notice.raw_light_sum_q,
                existing.raw_trans_sum_q - notice.raw_trans_sum_q,
            )
        return RankFoldAccumulator(
            accumulator.rule_version,
            updated,
            sum(a.active_count for a in updated.values()),
            accumulator.retracted_ids | {notice.retraction_id},
        )

    def _global_z_overrides(
        self,
        accumulator: RankFoldAccumulator,
        moments: Mapping[str, ChromaMomentState],
        shade_config: ShadeAlignConfig,
    ) -> dict[tuple[str, str], tuple[float, float]]:
        """Re-standardizes every bucket against the global cumulative shade moments."""

        resolver = ShadeVarianceResolver(shade_config)
        resolved = resolver.resolve(dict(moments))
        overrides: dict[tuple[str, str], tuple[float, float]] = {}
        for key, agg in accumulator.buckets.items():
            state = moments.get(agg.shade_group)
            if state is None or state.count <= 0:
                continue
            var_l, var_t, _, _ = resolved[agg.shade_group]
            if var_l > shade_config.var_floor:
                z_l = (agg.mean_raw_lightness() - state.mean_l()) / math.sqrt(var_l)
                z_l = max(-shade_config.z_clip_limit, min(shade_config.z_clip_limit, z_l))
            else:
                z_l = 0.0
            if var_t > shade_config.var_floor:
                z_t = (agg.mean_raw_translucency() - state.mean_t()) / math.sqrt(var_t)
                z_t = max(-shade_config.z_clip_limit, min(shade_config.z_clip_limit, z_t))
            else:
                z_t = 0.0
            overrides[key] = (z_l, z_t)
        return overrides

    def summarize(
        self,
        accumulator: RankFoldAccumulator,
        moments: Mapping[str, ChromaMomentState] | None = None,
        shade_config: ShadeAlignConfig | None = None,
        selection_coeffs: tuple[float, float, float] | None = None,
    ) -> FoldRankingSummary:
        """Projects the fold into a canonical ranking.

        When global ``moments`` + ``shade_config`` are supplied, every bucket's
        z-scores are re-derived from the cumulative population (the same statistics
        a full-batch run would have), so split/streaming/shuffled ingestion all yield
        the full-batch ranking. ``selection_coeffs`` carries milling feedback into the
        composite score; defaults reproduce the legacy formula.
        """

        c_l, c_t, c_c = selection_coeffs or (
            DEFAULT_LIGHTNESS_COEFF,
            DEFAULT_TRANSLUCENCY_COEFF,
            DEFAULT_CHROMA_COEFF,
        )
        overrides: dict[tuple[str, str], tuple[float, float]] = {}
        if moments is not None and shade_config is not None:
            overrides = self._global_z_overrides(accumulator, moments, shade_config)

        raw_entries: list[tuple[float, str, str, PuckBucketAggregate, float, float]] = []
        for key in sorted(accumulator.buckets):
            agg = accumulator.buckets[key]
            if agg.active_count <= 0:
                continue
            z_override = overrides.get(key)
            z_l = agg.mean_z_lightness() if z_override is None else z_override[0]
            z_t = agg.mean_z_translucency() if z_override is None else z_override[1]
            score = agg.mean_score(c_l, c_t, c_c, z_l, z_t)
            raw_entries.append((score, agg.shade_group, agg.puck_id, agg, z_l, z_t))
        raw_entries.sort(key=lambda item: (-round(item[0], 11), item[1], item[2]))

        ranked: list[RankedPuckEntry] = []
        digest_rows: list[dict[str, object]] = []
        for pos, (score, _, _, agg, z_l, z_t) in enumerate(raw_entries, start=1):
            entry = RankedPuckEntry(
                pos,
                agg.shade_group,
                agg.puck_id,
                agg.active_count,
                score,
                agg.mean_target(),
                z_l,
                z_t,
                agg.mean_delta_e(),
            )
            ranked.append(entry)
            digest_rows.append(
                {
                    "p": pos,
                    "s": agg.shade_group,
                    "k": agg.puck_id,
                    "n": agg.active_count,
                    "m": f"{entry.mean_score:.11f}",
                    "zl": f"{z_l:.11f}",
                    "zt": f"{z_t:.11f}",
                }
            )

        canonical = json.dumps(
            {
                "v": accumulator.rule_version,
                "c": [round(c_l, 11), round(c_t, 11), round(c_c, 11)],
                "rows": digest_rows,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return FoldRankingSummary(
            accumulator.rule_version,
            tuple(ranked),
            accumulator.total_active_count,
            len(ranked),
            hashlib.sha256(canonical).hexdigest()[:24],
        )

    def serialize_accumulator(self, accumulator: RankFoldAccumulator) -> dict[str, object]:
        return {
            "rule_version": accumulator.rule_version,
            "total_active_count": accumulator.total_active_count,
            "retracted_ids": sorted(accumulator.retracted_ids),
            "buckets": [accumulator.buckets[k].to_dict() for k in sorted(accumulator.buckets)],
        }

    def deserialize_accumulator(self, payload: dict[str, object]) -> RankFoldAccumulator:
        buckets: dict[tuple[str, str], PuckBucketAggregate] = {}
        raw_buckets = payload.get("buckets", [])
        if isinstance(raw_buckets, list):
            for item in raw_buckets:
                if isinstance(item, dict):
                    agg = PuckBucketAggregate.from_dict(item)
                    buckets[(agg.shade_group, agg.puck_id)] = agg
        retracted = payload.get("retracted_ids", [])
        return RankFoldAccumulator(
            str(payload.get("rule_version", "vita-v1")),
            buckets,
            int(payload.get("total_active_count", 0)),
            frozenset(str(x) for x in retracted) if isinstance(retracted, list) else frozenset(),
        )
