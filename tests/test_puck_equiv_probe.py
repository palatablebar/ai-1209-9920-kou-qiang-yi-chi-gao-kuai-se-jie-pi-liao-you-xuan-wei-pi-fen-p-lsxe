from __future__ import annotations

import unittest

from zirconia_puck_align.arch_case_loader import build_synthetic_arch_batch
from zirconia_puck_align.puck_equiv_probe import PuckEquivalenceProbe


class TestPuckEquivProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = PuckEquivalenceProbe()

    def test_five_mode_parity_passes_within_strict_tolerance(self) -> None:
        report = self.probe.verify_five_mode_parity(seed=31, tol=1e-12)
        self.assertTrue(report.all_passed)
        self.assertLessEqual(report.overall_max_delta, 1e-12)
        mode_names = {c.mode_name for c in report.cases}
        self.assertEqual(
            mode_names,
            {"single_record", "micro_batch", "shuffled_order", "sharded_3way", "padded_masked"},
        )
        for case in report.cases:
            self.assertTrue(case.digest_match)

    def test_five_mode_parity_with_high_baseline_batch(self) -> None:
        batch = build_synthetic_arch_batch(
            batch_id="hb-parity",
            count=24,
            seed=77,
            high_baseline=50_000_000.0,
            include_anomalies=True,
        )
        report = self.probe.verify_five_mode_parity(batch=batch, rule_version="vita-v2", tol=1e-12)
        self.assertTrue(report.all_passed)
        self.assertEqual(report.rule_version, "vita-v2")

    def test_memory_throughput_benchmark_linear_scaling(self) -> None:
        metrics = self.probe.run_memory_throughput_benchmark(items=240, batches=8, seed=19)
        self.assertEqual(metrics.total_items, 240)
        self.assertEqual(metrics.batch_count, 8)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreater(metrics.peak_memory_kib, 0.0)
        self.assertLess(metrics.scaling_ratio_2n_over_n, 2.6)

    def test_fault_replay_suite_all_faults_verified(self) -> None:
        report = self.probe.run_fault_replay_suite(seed=42)
        self.assertTrue(report.all_passed)
        self.assertTrue(report.parity_report.all_passed)
        fault_names = {c.fault_name for c in report.fault_cases}
        self.assertIn("high_baseline_cancellation", fault_names)
        self.assertIn("extreme_logit_stability", fault_names)
        self.assertIn("late_retraction_idempotency", fault_names)
        self.assertIn("concurrent_optimistic_lock", fault_names)
        self.assertIn("rollback_accumulator_isolation", fault_names)

    def test_parity_report_and_benchmark_serialization(self) -> None:
        parity_dict = self.probe.verify_five_mode_parity(seed=5).to_dict()
        bench_dict = self.probe.run_memory_throughput_benchmark(items=120, batches=4, seed=5).to_dict()
        self.assertIn("baseline_digest", parity_dict)
        self.assertEqual(len(parity_dict["cases"]), 5)
        self.assertIn("peak_memory_kib", bench_dict)
        self.assertIn("scaling_ratio_2n_over_n", bench_dict)

    def test_fault_replay_report_deterministic_across_runs(self) -> None:
        rep_a = self.probe.run_fault_replay_suite(seed=88)
        rep_b = self.probe.run_fault_replay_suite(seed=88)
        self.assertEqual(rep_a.parity_report.baseline_digest, rep_b.parity_report.baseline_digest)
        self.assertEqual(rep_a.all_passed, rep_b.all_passed)


if __name__ == "__main__":
    unittest.main()
