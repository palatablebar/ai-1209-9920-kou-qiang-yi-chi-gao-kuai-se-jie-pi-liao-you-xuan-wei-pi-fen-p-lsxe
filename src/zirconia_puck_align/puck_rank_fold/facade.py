from __future__ import annotations

import hashlib
import json
from typing import Sequence

from ..shade_chroma_align.dto import AlignedPuckFeature
from .dto import (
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
        left.shade_group, left.puck_id,
        left.active_count + right.active_count,
        left.score_sum_q + right.score_sum_q,
        left.target_sum_q + right.target_sum_q,
        left.z_light_sum_q + right.z_light_sum_q,
        left.z_trans_sum_q + right.z_trans_sum_q,
        left.delta_e_sum_q + right.delta_e_sum_q,
    )


def _pairwise_fold_group(shade_group: str, puck_id: str, leaves: Sequence[PuckBucketAggregate]) -> PuckBucketAggregate:
    """Balanced binary tree fold guaranteeing deterministic order-invariant reduction."""

    n = len(leaves)
    if n == 0:
        return PuckBucketAggregate(shade_group, puck_id, 0, 0, 0, 0, 0, 0)
    if n == 1:
        return leaves[0]
    mid = n // 2
    return _combine_buckets(
        _pairwise_fold_group(shade_group, puck_id, leaves[:mid]),
        _pairwise_fold_group(shade_group, puck_id, leaves[mid:]),
    )


def _feature_to_leaf(feature: AlignedPuckFeature) -> PuckBucketAggregate:
    return PuckBucketAggregate(
        feature.shade_group, feature.puck_id, 1,
        _quantize(feature.composite_fit_score), _quantize(feature.milling_fit_target),
        _quantize(feature.z_lightness), _quantize(feature.z_translucency), _quantize(feature.delta_e),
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
                f"{retraction_id}:{k[0]}:{k[1]}", rule_version, agg.shade_group, agg.puck_id,
                agg.active_count, agg.score_sum_q, agg.target_sum_q,
                agg.z_light_sum_q, agg.z_trans_sum_q, agg.delta_e_sum_q,
            )
            for k in sorted(folded.buckets)
            for agg in (folded.buckets[k],)
        ]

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
                existing.shade_group, existing.puck_id, remaining,
                existing.score_sum_q - notice.score_sum_q,
                existing.target_sum_q - notice.target_sum_q,
                existing.z_light_sum_q - notice.z_light_sum_q,
                existing.z_trans_sum_q - notice.z_trans_sum_q,
                existing.delta_e_sum_q - notice.delta_e_sum_q,
            )
        return RankFoldAccumulator(
            accumulator.rule_version, updated, sum(a.active_count for a in updated.values()),
            accumulator.retracted_ids | {notice.retraction_id},
        )

    def summarize(self, accumulator: RankFoldAccumulator) -> FoldRankingSummary:
        raw_entries = [
            (agg.mean_score(), agg.shade_group, agg.puck_id, agg)
            for key in sorted(accumulator.buckets)
            for agg in (accumulator.buckets[key],)
            if agg.active_count > 0
        ]
        raw_entries.sort(key=lambda item: (-round(item[0], 11), item[1], item[2]))

        ranked: list[RankedPuckEntry] = []
        digest_rows: list[dict[str, object]] = []
        for pos, (_, _, _, agg) in enumerate(raw_entries, start=1):
            entry = RankedPuckEntry(
                pos, agg.shade_group, agg.puck_id, agg.active_count,
                agg.mean_score(), agg.mean_target(), agg.mean_z_lightness(),
                agg.mean_z_translucency(), agg.mean_delta_e(),
            )
            ranked.append(entry)
            digest_rows.append({"p": pos, "s": agg.shade_group, "k": agg.puck_id, "n": agg.active_count, "m": f"{entry.mean_score:.11f}"})

        canonical = json.dumps({"v": accumulator.rule_version, "rows": digest_rows}, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return FoldRankingSummary(
            accumulator.rule_version, tuple(ranked), accumulator.total_active_count, len(ranked), hashlib.sha256(canonical).hexdigest()[:24]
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
