from __future__ import annotations

import random
import unittest

from zirconia_puck_align.arch_case_loader import build_synthetic_arch_batch
from zirconia_puck_align.puck_rank_fold import RankFoldEngine
from zirconia_puck_align.shade_chroma_align import ShadeAlignConfig, ShadeChromaAligner


class TestPuckRankFold(unittest.TestCase):
    def setUp(self) -> None:
        self.aligner = ShadeChromaAligner()
        self.folder = RankFoldEngine()

    def _sample_features(self, count: int = 24, seed: int = 7, rule_version: str = "vita-v1"):
        batch = build_synthetic_arch_batch(count=count, seed=seed, include_anomalies=False)
        report = self.aligner.align_candidates(batch.candidates, ShadeAlignConfig(rule_version=rule_version))
        return report.aligned_features

    def test_single_micro_full_shuffled_sharded_five_mode_exact_parity(self) -> None:
        feats = list(self._sample_features(count=30, seed=13))
        full_sum = self.folder.summarize(self.folder.fold_features(feats, "vita-v1"))

        single_accs = [self.folder.fold_features([f], "vita-v1") for f in feats]
        single_sum = self.folder.summarize(self.folder.merge_accumulators(single_accs))

        micro_accs = [self.folder.fold_features(feats[i : i + 4], "vita-v1") for i in range(0, len(feats), 4)]
        micro_sum = self.folder.summarize(self.folder.merge_accumulators(micro_accs))

        shuffled = list(feats)
        random.Random(99).shuffle(shuffled)
        shuf_sum = self.folder.summarize(self.folder.fold_features(shuffled, "vita-v1"))

        shard_accs = [self.folder.fold_features(shuffled[i::3], "vita-v1") for i in range(3)]
        shard_sum = self.folder.summarize(self.folder.merge_accumulators(shard_accs))

        for candidate in (single_sum, micro_sum, shuf_sum, shard_sum):
            self.assertEqual(candidate.fold_digest, full_sum.fold_digest)
            self.assertEqual(candidate.total_active_count, full_sum.total_active_count)
            for a, b in zip(full_sum.ranked_pucks, candidate.ranked_pucks):
                self.assertEqual((a.shade_group, a.puck_id), (b.shade_group, b.puck_id))
                self.assertAlmostEqual(a.mean_score, b.mean_score, places=12)

    def test_late_puck_retraction_restores_exact_pre_ingest_state(self) -> None:
        feats = list(self._sample_features(count=18, seed=21))
        part_a, part_b = feats[:12], feats[12:]
        acc_a = self.folder.fold_features(part_a, "vita-v1")
        acc_ab = self.folder.merge_accumulators([acc_a, self.folder.fold_features(part_b, "vita-v1")])

        notices = self.folder.build_retraction_from_features("ret-crack-1", part_b, "vita-v1")
        cur = acc_ab
        for notice in notices:
            cur = self.folder.apply_retraction(cur, notice)

        self.assertEqual(self.folder.summarize(cur).fold_digest, self.folder.summarize(acc_a).fold_digest)
        self.assertEqual(cur.total_active_count, acc_a.total_active_count)

    def test_retraction_is_idempotent_on_duplicate_delivery(self) -> None:
        feats = list(self._sample_features(count=12, seed=5))
        acc = self.folder.fold_features(feats, "vita-v1")
        notices = self.folder.build_retraction_from_features("ret-dup", feats[:3], "vita-v1")
        once = acc
        for n in notices:
            once = self.folder.apply_retraction(once, n)
        twice = once
        for n in notices:
            twice = self.folder.apply_retraction(twice, n)
        self.assertEqual(once, twice)

    def test_cross_version_merge_and_feature_mismatch_rejected(self) -> None:
        f_v1 = self._sample_features(count=6, seed=1, rule_version="vita-v1")
        f_v2 = self._sample_features(count=6, seed=2, rule_version="vita-v2")
        acc_v1 = self.folder.fold_features(f_v1, "vita-v1")
        acc_v2 = self.folder.fold_features(f_v2, "vita-v2")
        with self.assertRaises(ValueError):
            self.folder.merge_accumulators([acc_v1, acc_v2])
        with self.assertRaises(ValueError):
            self.folder.fold_features(f_v1, "vita-v2")

    def test_serialization_roundtrip_preserves_exact_digest(self) -> None:
        feats = self._sample_features(count=18, seed=17)
        acc = self.folder.fold_features(feats, "vita-v1")
        payload = self.folder.serialize_accumulator(acc)
        restored = self.folder.deserialize_accumulator(payload)
        self.assertEqual(self.folder.summarize(acc).fold_digest, self.folder.summarize(restored).fold_digest)
        self.assertEqual(acc.buckets, restored.buckets)

    def test_over_retraction_raises_value_error(self) -> None:
        feats = self._sample_features(count=6, seed=3)
        acc = self.folder.fold_features(feats[:2], "vita-v1")
        notices = self.folder.build_retraction_from_features("ret-bad", feats, "vita-v1")
        with self.assertRaises(ValueError):
            for n in notices:
                acc = self.folder.apply_retraction(acc, n)

    def test_accumulator_bounded_by_unique_puck_buckets(self) -> None:
        feats = self._sample_features(count=60, seed=29)
        acc = self.folder.fold_features(feats, "vita-v1")
        self.assertEqual(acc.total_active_count, 60)
        self.assertLessEqual(len(acc.buckets), 54)


if __name__ == "__main__":
    unittest.main()
