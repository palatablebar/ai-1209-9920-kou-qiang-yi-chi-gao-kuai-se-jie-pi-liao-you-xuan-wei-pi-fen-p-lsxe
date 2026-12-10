from __future__ import annotations

import math
import random
from typing import Sequence

from .dto import ArchCaseBatch, FilteredBatchResult, LoaderPolicy, PuckCandidate


def _has_invalid_numerics(c: PuckCandidate, policy: LoaderPolicy) -> bool:
    vals = (c.thickness_mm, c.lightness_l, c.chroma_a, c.chroma_b, c.translucency_pct, c.delta_e, c.raw_rank_score, c.milling_fit_target)
    if any(not math.isfinite(v) for v in vals):
        return True
    if c.thickness_mm < policy.min_thickness_mm or c.thickness_mm > policy.max_thickness_mm:
        return True
    return c.translucency_pct <= policy.sentinel_threshold or c.delta_e < 0.0


class ArchCaseLoader:
    """Ingests dental arch batches with causal watermark fencing and zero-contribution masking."""

    def filter_and_canonicalize(self, batch: ArchCaseBatch, policy: LoaderPolicy | None = None) -> FilteredBatchResult:
        eff = policy or LoaderPolicy(watermark_ts=batch.watermark_ts)
        active: list[PuckCandidate] = []
        fenced_ids: list[str] = []
        masked_ids: list[str] = []

        for item in batch.candidates:
            tag = f"{item.case_id}:{item.puck_id}"
            if item.is_padding or item.is_scrapped or _has_invalid_numerics(item, eff):
                masked_ids.append(tag)
                continue
            if item.event_ts > eff.watermark_ts:
                fenced_ids.append(tag)
                continue
            if not item.case_id.strip() or not item.puck_id.strip() or not item.shade_group.strip():
                masked_ids.append(tag)
                continue
            active.append(item)

        if eff.strict_canonical_order:
            active.sort(key=lambda rec: rec.canonical_key())

        return FilteredBatchResult(
            batch.batch_id, batch.commit_key, batch.shard_id, eff.watermark_ts,
            tuple(active), len(masked_ids), len(fenced_ids), len(batch.candidates),
            tuple(sorted(fenced_ids)), tuple(sorted(masked_ids)),
        )

    def partition_into_shards(self, candidates: Sequence[PuckCandidate], shard_count: int = 3) -> list[tuple[PuckCandidate, ...]]:
        if shard_count <= 0:
            raise ValueError("shard_count must be positive")
        buckets: list[list[PuckCandidate]] = [[] for _ in range(shard_count)]
        for idx, item in enumerate(candidates):
            buckets[idx % shard_count].append(item)
        return [tuple(bucket) for bucket in buckets]

    def chunk_micro_batches(self, candidates: Sequence[PuckCandidate], sizes: Sequence[int]) -> list[tuple[PuckCandidate, ...]]:
        if not sizes or any(sz <= 0 for sz in sizes):
            raise ValueError("micro-batch sizes must contain positive integers")
        chunks: list[tuple[PuckCandidate, ...]] = []
        cursor, size_idx, total = 0, 0, len(candidates)
        while cursor < total:
            step = sizes[size_idx % len(sizes)]
            chunks.append(tuple(candidates[cursor : cursor + step]))
            cursor += step
            size_idx += 1
        return chunks


def build_synthetic_arch_batch(
    batch_id: str = "arch-batch-001",
    commit_key: str | None = None,
    shard_id: str = "mill-s0",
    watermark_ts: int = 1735600000,
    count: int = 36,
    seed: int = 42,
    high_baseline: float = 10_000_000.0,
    include_anomalies: bool = True,
) -> ArchCaseBatch:
    """Generates realistic zirconia puck candidates across VITA shade families."""

    rng = random.Random(seed)
    shades = ("A1", "A2", "A3", "B2", "C1", "BL2")
    sites = ("FDI-11", "FDI-21", "FDI-14", "FDI-26", "FDI-36", "FDI-46")
    thicknesses = (14.0, 16.0, 18.0, 20.0)
    records: list[PuckCandidate] = []

    for idx in range(count):
        shade = shades[idx % len(shades)]
        records.append(
            PuckCandidate(
                case_id=f"CASE-{(idx // 3) + 1:04d}",
                puck_id=f"ZIRC-{shade}-{(idx % 9) + 1:02d}",
                shade_group=shade,
                tooth_site=sites[idx % len(sites)],
                thickness_mm=thicknesses[idx % len(thicknesses)],
                lightness_l=high_baseline + 68.0 + (idx % 6) * 2.15 + rng.uniform(-0.85, 0.85),
                chroma_a=round(0.9 + rng.uniform(-0.4, 0.9), 4),
                chroma_b=round(11.5 + rng.uniform(-2.0, 2.5), 4),
                translucency_pct=high_baseline * 0.1 + 43.0 + (idx % 4) * 2.4 + rng.uniform(-0.6, 0.6),
                delta_e=round(0.45 + rng.uniform(0.0, 1.35), 4),
                raw_rank_score=round(1.8 + rng.uniform(-1.5, 3.5), 4),
                milling_fit_target=round(0.55 + rng.uniform(0.0, 0.4), 4),
                event_ts=watermark_ts - (count - idx) * 15,
                revision_seq=idx % 2,
                shard_id=f"mill-s{idx % 3}",
            )
        )

    if include_anomalies:
        records.extend(
            [
                PuckCandidate("CASE-PAD-1", "ZIRC-PAD-00", "A1", "FDI-11", 16.0, high_baseline + 999.0, 0.0, 0.0, high_baseline * 0.1 + 50.0, 0.0, 500.0, 1.0, watermark_ts - 5, is_padding=True),
                PuckCandidate("CASE-SCRAP-1", "ZIRC-A2-SCRAP", "A2", "FDI-26", 18.0, high_baseline + 71.0, 1.1, 12.0, high_baseline * 0.1 + 44.0, 0.7, 9.5, 0.8, watermark_ts - 10, is_scrapped=True),
                PuckCandidate("CASE-FUTURE-1", "ZIRC-A3-FUTURE", "A3", "FDI-36", 16.0, high_baseline + 74.0, 1.4, 13.2, high_baseline * 0.1 + 46.0, 0.6, 4.2, 0.9, watermark_ts + 600),
                PuckCandidate("CASE-DRIFT-1", "ZIRC-B2-DRIFT", "B2", "FDI-46", 20.0, high_baseline + 79.0, 2.1, 16.5, high_baseline * 0.1 + 48.0, 5.8, 6.4, 0.5, watermark_ts - 20),
            ]
        )

    return ArchCaseBatch(batch_id, commit_key or f"ck-{batch_id}", shard_id, watermark_ts, tuple(records))
