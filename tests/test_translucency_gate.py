from __future__ import annotations

import math
import unittest

from zirconia_puck_align.puck_rank_fold import FoldRankingSummary, RankedPuckEntry
from zirconia_puck_align.translucency_gate import (
    TranslucencyGate,
    TranslucencyGateConfig,
)


class TestTranslucencyGate(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = TranslucencyGate()

    def _entry(
        self,
        pos: int,
        shade: str,
        puck_id: str,
        score: float,
        delta_e: float = 0.8,
        z_trans: float = 0.5,
    ) -> RankedPuckEntry:
        return RankedPuckEntry(
            rank_pos=pos,
            shade_group=shade,
            puck_id=puck_id,
            active_count=3,
            mean_score=score,
            mean_target=0.8,
            mean_z_lightness=0.2,
            mean_z_translucency=z_trans,
            mean_delta_e=delta_e,
        )

    def test_extreme_positive_and_negative_logits_no_overflow_or_underflow(self) -> None:
        scores = [(("A1", "P1"), 1500.0), (("A1", "P2"), 1499.0), (("A2", "P3"), -1500.0)]
        weights, max_l = self.gate.normalize_safe_weights(scores, temp_scale=1.0)
        self.assertEqual(max_l, 1500.0)
        self.assertTrue(all(math.isfinite(w) for w in weights.values()))
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=12)
        self.assertGreater(weights[("A1", "P1")], weights[("A1", "P2")])

    def test_all_deep_negative_logits_still_sum_to_one(self) -> None:
        scores = [(("A1", "P1"), -1200.0), (("A2", "P2"), -1201.0), (("A3", "P3"), -1202.0)]
        weights, _ = self.gate.normalize_safe_weights(scores, temp_scale=1.0)
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=12)
        self.assertGreater(weights[("A1", "P1")], weights[("A3", "P3")])

    def test_delta_e_drift_puck_is_quarantined_with_zero_weight(self) -> None:
        summary = FoldRankingSummary(
            rule_version="vita-v1",
            ranked_pucks=(
                self._entry(1, "A1", "P1", 3.0, delta_e=0.7),
                self._entry(2, "A2", "P2", 5.0, delta_e=4.8),
                self._entry(3, "A3", "P3", 2.0, delta_e=1.1),
            ),
            total_active_count=9,
            bucket_count=3,
            fold_digest="dig1",
        )
        rep = self.gate.evaluate_puck_buckets(summary, TranslucencyGateConfig("vita-v1", delta_e_limit=3.2))
        self.assertEqual(len(rep.quarantined), 1)
        self.assertEqual(rep.quarantined[0].puck_id, "P2")
        self.assertEqual(rep.quarantined[0].reason, "delta_e_drift")
        p2_entry = [e for e in rep.entries if e.puck_id == "P2"][0]
        self.assertEqual(p2_entry.normalized_weight, 0.0)
        self.assertAlmostEqual(rep.weight_sum, 1.0, places=12)

    def test_translucency_z_drift_and_non_finite_quarantined(self) -> None:
        summary = FoldRankingSummary(
            rule_version="vita-v1",
            ranked_pucks=(
                self._entry(1, "A1", "P1", 2.0, z_trans=0.3),
                self._entry(2, "A2", "P2", 2.5, z_trans=6.2),
                self._entry(3, "A3", "P3", math.inf, z_trans=0.1),
            ),
            total_active_count=9,
            bucket_count=3,
            fold_digest="dig2",
        )
        rep = self.gate.evaluate_puck_buckets(summary, TranslucencyGateConfig("vita-v1"))
        reasons = {q.puck_id: q.reason for q in rep.quarantined}
        self.assertEqual(reasons["P2"], "translucency_z_drift")
        self.assertEqual(reasons["P3"], "non_finite_metric")
        self.assertEqual(rep.active_puck_count, 1)

    def test_input_order_invariance_of_normalized_weights(self) -> None:
        s1 = [(("C1", "P3"), 1.2), (("A1", "P1"), 2.4), (("B2", "P2"), 1.8)]
        s2 = [(("A1", "P1"), 2.4), (("C1", "P3"), 1.2), (("B2", "P2"), 1.8)]
        w1, _ = self.gate.normalize_safe_weights(s1, temp_scale=0.85)
        w2, _ = self.gate.normalize_safe_weights(s2, temp_scale=0.85)
        self.assertEqual(w1, w2)

    def test_temperature_and_rule_version_mismatch_enforced(self) -> None:
        summary = FoldRankingSummary(
            rule_version="vita-v1",
            ranked_pucks=(self._entry(1, "A1", "P1", 3.0), self._entry(2, "A2", "P2", 1.0)),
            total_active_count=6,
            bucket_count=2,
            fold_digest="dig3",
        )
        rep_sharp = self.gate.evaluate_puck_buckets(summary, TranslucencyGateConfig("vita-v1", temp_scale=0.5))
        rep_flat = self.gate.evaluate_puck_buckets(summary, TranslucencyGateConfig("vita-v1", temp_scale=2.0))
        self.assertGreater(rep_sharp.entries[0].normalized_weight, rep_flat.entries[0].normalized_weight)
        with self.assertRaises(ValueError):
            self.gate.evaluate_puck_buckets(summary, TranslucencyGateConfig("vita-v2"))

    def test_empty_summary_returns_zero_weight_report(self) -> None:
        summary = FoldRankingSummary("vita-v1", (), 0, 0, "empty")
        rep = self.gate.evaluate_puck_buckets(summary, TranslucencyGateConfig("vita-v1"))
        self.assertEqual(rep.active_puck_count, 0)
        self.assertEqual(rep.weight_sum, 0.0)


if __name__ == "__main__":
    unittest.main()
