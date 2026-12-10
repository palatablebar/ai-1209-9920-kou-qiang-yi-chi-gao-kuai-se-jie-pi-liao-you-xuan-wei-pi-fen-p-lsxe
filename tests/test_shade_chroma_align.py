from __future__ import annotations

import math
import unittest

from zirconia_puck_align.arch_case_loader import PuckCandidate, build_synthetic_arch_batch
from zirconia_puck_align.shade_chroma_align import (
    ShadeAlignConfig,
    ShadeChromaAligner,
)


class TestShadeChromaAlign(unittest.TestCase):
    def setUp(self) -> None:
        self.aligner = ShadeChromaAligner()

    def _cand(self, cid: str, shade: str, l_val: float, t_val: float, score: float = 2.0) -> PuckCandidate:
        return PuckCandidate(
            case_id=cid,
            puck_id=f"Z-{shade}-{cid}",
            shade_group=shade,
            tooth_site="FDI-21",
            thickness_mm=16.0,
            lightness_l=l_val,
            chroma_a=1.0,
            chroma_b=12.0,
            translucency_pct=t_val,
            delta_e=0.7,
            raw_rank_score=score,
            milling_fit_target=0.75,
            event_ts=1000,
        )

    def test_high_baseline_offset_avoids_catastrophic_cancellation(self) -> None:
        base = 1e8
        offsets = (1.0, 2.0, 3.0, 4.0)
        cands = [self._cand(f"C{i}", "A1", base + d, base + 2.0 * d) for i, d in enumerate(offsets)]
        moments = self.aligner.compute_bucket_moments(cands)
        self.assertAlmostEqual(moments["A1"].variance_l(), 1.25, places=11)
        self.assertAlmostEqual(moments["A1"].variance_t(), 5.0, places=11)
        self.assertAlmostEqual(moments["A1"].mean_l() - base, 2.5, places=10)

    def test_zero_variance_bucket_clamped_without_nan(self) -> None:
        cands = [self._cand(f"C{i}", "A2", 1e7 + 70.0, 1e6 + 44.0) for i in range(4)]
        report = self.aligner.align_candidates(cands, ShadeAlignConfig(rule_version="vita-v1"))
        self.assertIn("A2", report.zero_var_buckets)
        for feat in report.aligned_features:
            self.assertEqual(feat.z_lightness, 0.0)
            self.assertEqual(feat.z_translucency, 0.0)
            self.assertEqual(feat.bucket_status, "zero_variance_clamped")
            self.assertTrue(math.isfinite(feat.composite_fit_score))

    def test_empty_expected_shade_bucket_handled_safely(self) -> None:
        cands = [self._cand("C1", "A1", 70.0, 42.0), self._cand("C2", "A1", 72.0, 46.0)]
        report = self.aligner.align_candidates(cands, expected_shades=("A1", "BL2", "C1"))
        self.assertEqual(report.empty_buckets, ("BL2", "C1"))
        self.assertEqual(report.moment_states["BL2"].count, 0)
        self.assertEqual(report.moment_states["BL2"].variance_l(), 0.0)

    def test_parallel_shard_moment_merge_matches_full_batch(self) -> None:
        batch = build_synthetic_arch_batch(count=30, seed=11, include_anomalies=False)
        full_m = self.aligner.compute_bucket_moments(batch.candidates)
        shard_maps = [
            self.aligner.compute_bucket_moments(batch.candidates[i::3])
            for i in range(3)
        ]
        merged_m = self.aligner.merge_moment_maps(shard_maps)
        self.assertEqual(set(full_m.keys()), set(merged_m.keys()))
        for shade in full_m:
            self.assertEqual(full_m[shade].count, merged_m[shade].count)
            self.assertAlmostEqual(full_m[shade].mean_l(), merged_m[shade].mean_l(), places=10)
            self.assertAlmostEqual(full_m[shade].variance_l(), merged_m[shade].variance_l(), places=11)
            self.assertAlmostEqual(full_m[shade].variance_t(), merged_m[shade].variance_t(), places=11)

    def test_merge_rejects_mismatched_shade_or_rule_version(self) -> None:
        m_a1 = self.aligner.compute_bucket_moments([self._cand("C1", "A1", 70.0, 42.0)], ShadeAlignConfig("vita-v1"))["A1"]
        m_a2 = self.aligner.compute_bucket_moments([self._cand("C2", "A2", 71.0, 43.0)], ShadeAlignConfig("vita-v1"))["A2"]
        m_v2 = self.aligner.compute_bucket_moments([self._cand("C3", "A1", 72.0, 44.0)], ShadeAlignConfig("vita-v2"))["A1"]
        with self.assertRaises(ValueError):
            self.aligner.merge_moment_states(m_a1, m_a2)
        with self.assertRaises(ValueError):
            self.aligner.merge_moment_states(m_a1, m_v2)

    def test_rule_version_chroma_offset_propagates_to_composite_score(self) -> None:
        cands = [self._cand("C1", "A1", 70.0, 42.0), self._cand("C2", "A1", 74.0, 46.0)]
        rep_v1 = self.aligner.align_candidates(cands, ShadeAlignConfig("vita-v1", chroma_offset_bias=0.0))
        rep_v2 = self.aligner.align_candidates(cands, ShadeAlignConfig("vita-v2", chroma_offset_bias=0.5))
        self.assertNotEqual(
            rep_v1.aligned_features[0].composite_fit_score,
            rep_v2.aligned_features[0].composite_fit_score,
        )

    def test_padding_records_ignored_by_aligner_even_if_unfiltered(self) -> None:
        c1 = self._cand("C1", "A1", 70.0, 42.0)
        c2 = self._cand("C2", "A1", 74.0, 46.0)
        pad = PuckCandidate(**{**c1.to_dict(), "case_id": "PAD", "lightness_l": 9e9, "is_padding": True})
        rep_clean = self.aligner.align_candidates([c1, c2])
        rep_padded = self.aligner.align_candidates([c1, c2, pad])
        self.assertEqual(rep_clean.aligned_features, rep_padded.aligned_features)


if __name__ == "__main__":
    unittest.main()
