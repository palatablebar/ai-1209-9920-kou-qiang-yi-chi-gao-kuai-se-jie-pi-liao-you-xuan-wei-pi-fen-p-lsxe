from __future__ import annotations

import math
import unittest

from zirconia_puck_align.arch_case_loader import (
    ArchCaseBatch,
    ArchCaseLoader,
    LoaderPolicy,
    PuckCandidate,
    build_synthetic_arch_batch,
)


class TestArchCaseLoader(unittest.TestCase):
    def setUp(self) -> None:
        self.loader = ArchCaseLoader()

    def _make_cand(self, case_id: str, puck_id: str, **overrides: object) -> PuckCandidate:
        base = {
            "case_id": case_id,
            "puck_id": puck_id,
            "shade_group": "A2",
            "tooth_site": "FDI-11",
            "thickness_mm": 16.0,
            "lightness_l": 10_000_072.5,
            "chroma_a": 1.1,
            "chroma_b": 12.2,
            "translucency_pct": 1_000_045.0,
            "delta_e": 0.9,
            "raw_rank_score": 2.4,
            "milling_fit_target": 0.8,
            "event_ts": 1000,
        }
        base.update(overrides)
        return PuckCandidate(**base)  # type: ignore[arg-type]

    def test_causal_watermark_fences_future_records(self) -> None:
        c_past = self._make_cand("C1", "P1", event_ts=990)
        c_edge = self._make_cand("C2", "P2", event_ts=1000)
        c_future = self._make_cand("C3", "P3", event_ts=1001)
        batch = ArchCaseBatch("b1", "ck1", "s0", 1000, (c_past, c_edge, c_future))
        res = self.loader.filter_and_canonicalize(batch, LoaderPolicy(watermark_ts=1000))
        self.assertEqual(len(res.active_candidates), 2)
        self.assertEqual(res.future_fenced_count, 1)
        self.assertIn("C3:P3", res.fenced_ids)

    def test_scrapped_and_padding_records_masked_out(self) -> None:
        c_ok = self._make_cand("C1", "P1")
        c_pad = self._make_cand("C2", "P2", is_padding=True)
        c_scrap = self._make_cand("C3", "P3", is_scrapped=True)
        batch = ArchCaseBatch("b2", "ck2", "s0", 1000, (c_ok, c_pad, c_scrap))
        res = self.loader.filter_and_canonicalize(batch)
        self.assertEqual(len(res.active_candidates), 1)
        self.assertEqual(res.masked_count, 2)
        self.assertEqual(res.active_candidates[0].puck_id, "P1")

    def test_non_finite_and_sentinel_values_masked(self) -> None:
        c_ok = self._make_cand("C1", "P1")
        c_nan = self._make_cand("C2", "P2", lightness_l=math.nan)
        c_sent = self._make_cand("C3", "P3", translucency_pct=-999.0)
        c_thin = self._make_cand("C4", "P4", thickness_mm=4.0)
        batch = ArchCaseBatch("b3", "ck3", "s0", 1000, (c_ok, c_nan, c_sent, c_thin))
        res = self.loader.filter_and_canonicalize(batch)
        self.assertEqual(len(res.active_candidates), 1)
        self.assertEqual(res.masked_count, 3)

    def test_canonical_order_invariant_to_input_permutation(self) -> None:
        c1 = self._make_cand("C2", "P2", shade_group="B2", event_ts=950)
        c2 = self._make_cand("C1", "P1", shade_group="A1", event_ts=980)
        c3 = self._make_cand("C1", "P2", shade_group="A1", event_ts=960)
        res_a = self.loader.filter_and_canonicalize(ArchCaseBatch("ba", "cka", "s0", 1000, (c1, c2, c3)))
        res_b = self.loader.filter_and_canonicalize(ArchCaseBatch("bb", "ckb", "s0", 1000, (c3, c1, c2)))
        self.assertEqual(res_a.active_candidates, res_b.active_candidates)

    def test_partition_into_shards_preserves_all_items(self) -> None:
        batch = build_synthetic_arch_batch(count=18, include_anomalies=False)
        shards = self.loader.partition_into_shards(batch.candidates, shard_count=3)
        self.assertEqual(len(shards), 3)
        flattened = [item for sh in shards for item in sh]
        self.assertEqual(len(flattened), 18)
        with self.assertRaises(ValueError):
            self.loader.partition_into_shards(batch.candidates, shard_count=0)

    def test_chunk_micro_batches_variable_sizes(self) -> None:
        batch = build_synthetic_arch_batch(count=10, include_anomalies=False)
        chunks = self.loader.chunk_micro_batches(batch.candidates, (2, 3))
        self.assertEqual([len(c) for c in chunks], [2, 3, 2, 3])
        with self.assertRaises(ValueError):
            self.loader.chunk_micro_batches(batch.candidates, (0, 2))

    def test_candidate_dict_roundtrip_and_synthetic_anomalies(self) -> None:
        batch = build_synthetic_arch_batch(count=12, include_anomalies=True)
        res = self.loader.filter_and_canonicalize(batch)
        self.assertEqual(res.masked_count, 2)
        self.assertEqual(res.future_fenced_count, 1)
        rebuilt = PuckCandidate.from_dict(res.active_candidates[0].to_dict())
        self.assertEqual(rebuilt, res.active_candidates[0])


if __name__ == "__main__":
    unittest.main()
