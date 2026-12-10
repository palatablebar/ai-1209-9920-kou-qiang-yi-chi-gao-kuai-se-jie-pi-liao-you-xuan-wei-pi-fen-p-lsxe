from __future__ import annotations

import random
import unittest

from zirconia_puck_align.milling_score_step import (
    MillingScoreStepper,
    StepScheduleConfig,
)
from zirconia_puck_align.translucency_gate import GateWeightEntry


class TestMillingScoreStep(unittest.TestCase):
    def setUp(self) -> None:
        self.stepper = MillingScoreStepper()

    def _entries(self) -> list[GateWeightEntry]:
        raw = [
            ("A1", "P1", 2.5, 0.25, 0.85, 0.4, -0.2),
            ("A2", "P2", 1.9, 0.20, 0.65, -0.5, 0.3),
            ("A3", "P3", 3.2, 0.30, 0.90, 0.8, 0.6),
            ("B2", "P4", 1.1, 0.15, 0.55, -0.3, -0.4),
            ("C1", "P5", 0.9, 0.10, 0.60, 0.1, 0.2),
        ]
        return [
            GateWeightEntry(
                shade_group=s,
                puck_id=p,
                raw_mean_score=sc,
                normalized_weight=w,
                is_quarantined=False,
                active_count=4,
                mean_target=tgt,
                mean_z_lightness=zl,
                mean_z_translucency=zt,
            )
            for s, p, sc, w, tgt, zl, zt in raw
        ]

    def test_micro_batch_accumulation_equals_full_batch_step(self) -> None:
        entries = self._entries()
        cfg = StepScheduleConfig("vita-v1", lr_base=0.05, max_grad_norm=1.5)
        init = self.stepper.initial_state("vita-v1")

        full_acc = self.stepper.accumulate_micro_entries(
            init, self.stepper.empty_grad_accumulator("vita-v1"), entries, "vita-v1"
        )
        full_res, _ = self.stepper.commit_accumulated_step(init, full_acc, cfg)

        shuffled = list(entries)
        random.Random(17).shuffle(shuffled)
        micro_acc = self.stepper.empty_grad_accumulator("vita-v1")
        for chunk in (shuffled[0:2], shuffled[2:3], shuffled[3:]):
            micro_acc = self.stepper.accumulate_micro_entries(init, micro_acc, chunk, "vita-v1")
        micro_res, _ = self.stepper.commit_accumulated_step(init, micro_acc, cfg)

        self.assertEqual(full_res.state.weight_digest(), micro_res.state.weight_digest())
        for w_full, w_micro in zip(full_res.state.weights, micro_res.state.weights):
            self.assertAlmostEqual(w_full, w_micro, places=13)

    def test_global_l2_norm_clipping_bounds_large_gradients(self) -> None:
        extreme = [
            GateWeightEntry("A1", "P1", 120.0, 1.0, False, 5, -50.0, 10.0, 10.0),
        ]
        cfg = StepScheduleConfig("vita-v1", lr_base=0.05, max_grad_norm=0.5)
        init = self.stepper.initial_state("vita-v1")
        acc = self.stepper.accumulate_micro_entries(init, self.stepper.empty_grad_accumulator("vita-v1"), extreme, "vita-v1")
        res, _ = self.stepper.commit_accumulated_step(init, acc, cfg)
        self.assertTrue(res.was_clipped)
        self.assertGreater(res.raw_grad_norm, 0.5)
        self.assertAlmostEqual(res.clipped_grad_norm, 0.5, places=12)

    def test_learning_rate_decay_schedule_monotone_with_floor(self) -> None:
        cfg = StepScheduleConfig("vita-v1", lr_base=0.05, decay_rate=0.5, min_lr=0.01)
        lr0 = self.stepper.compute_learning_rate(0, cfg)
        lr5 = self.stepper.compute_learning_rate(5, cfg)
        lr_far = self.stepper.compute_learning_rate(5000, cfg)
        self.assertAlmostEqual(lr0, 0.05, places=12)
        self.assertLess(lr5, lr0)
        self.assertEqual(lr_far, 0.01)

    def test_reset_for_rule_version_discards_stale_pending_gradients(self) -> None:
        init = self.stepper.initial_state("vita-v1")
        acc = self.stepper.empty_grad_accumulator("vita-v1")
        acc = self.stepper.accumulate_micro_entries(init, acc, self._entries()[:2], "vita-v1")
        acc = self.stepper.accumulate_micro_entries(init, acc, self._entries()[2:4], "vita-v1")
        self.assertEqual(acc.micro_batch_count, 2)

        new_state, new_acc = self.stepper.reset_for_rule_version(init, acc, "vita-v2", None)
        self.assertEqual(new_state.rule_version, "vita-v2")
        self.assertEqual(new_state.discarded_stale_batches, 2)
        self.assertEqual(new_acc.micro_batch_count, 0)
        self.assertEqual(new_acc.grad_sums_q, (0, 0, 0, 0))

    def test_cross_version_accumulation_and_commit_raise_error(self) -> None:
        init = self.stepper.initial_state("vita-v1")
        acc = self.stepper.empty_grad_accumulator("vita-v1")
        with self.assertRaises(ValueError):
            self.stepper.accumulate_micro_entries(init, acc, self._entries(), "vita-v2")
        with self.assertRaises(ValueError):
            self.stepper.commit_accumulated_step(init, acc, StepScheduleConfig("vita-v2"))

    def test_quarantined_entries_contribute_zero_gradient(self) -> None:
        entries = self._entries()
        quarantined = GateWeightEntry("A1", "P-BAD", 999.0, 0.5, True, 10, -99.0, 9.0, 9.0)
        init = self.stepper.initial_state("vita-v1")
        cfg = StepScheduleConfig("vita-v1")
        acc_clean = self.stepper.accumulate_micro_entries(init, self.stepper.empty_grad_accumulator("vita-v1"), entries, "vita-v1")
        acc_with_q = self.stepper.accumulate_micro_entries(init, self.stepper.empty_grad_accumulator("vita-v1"), entries + [quarantined], "vita-v1")
        res_a, _ = self.stepper.commit_accumulated_step(init, acc_clean, cfg)
        res_b, _ = self.stepper.commit_accumulated_step(init, acc_with_q, cfg)
        self.assertEqual(res_a.state.weights, res_b.state.weights)

    def test_empty_accumulator_commit_leaves_weights_unchanged(self) -> None:
        init = self.stepper.initial_state("vita-v1")
        res, cleared = self.stepper.commit_accumulated_step(
            init, self.stepper.empty_grad_accumulator("vita-v1"), StepScheduleConfig("vita-v1")
        )
        self.assertEqual(res.state.weights, init.weights)
        self.assertEqual(res.applied_entries, 0)
        self.assertEqual(cleared.micro_batch_count, 0)


if __name__ == "__main__":
    unittest.main()
