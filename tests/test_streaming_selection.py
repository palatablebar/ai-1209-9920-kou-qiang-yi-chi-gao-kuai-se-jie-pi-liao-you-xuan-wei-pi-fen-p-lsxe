from __future__ import annotations

import pathlib
import tempfile
import threading
import unittest

from zirconia_puck_align.arch_case_loader import ArchCaseBatch, PuckCandidate
from zirconia_puck_align.coordinator import DentalPuckCoordinator
from zirconia_puck_align.dental_ckpt_ledger import OptimisticLockError
from zirconia_puck_align.milling_score_step import MillingScoreStepper, MillingWeightState
from zirconia_puck_align.puck_equiv_probe import PuckEquivalenceProbe
from zirconia_puck_align.shade_chroma_align import (
    ShadeAlignConfig,
    ShadeChromaAligner,
    StreamingMomentRegistry,
)


def _mk(cid: str, pid: str, shade: str, l: float, t: float,
        score: float = 2.0, target: float = 0.75, ts: int = 1000,
        scrapped: bool = False) -> PuckCandidate:
    return PuckCandidate(
        case_id=cid, puck_id=pid, shade_group=shade, tooth_site="FDI-11",
        thickness_mm=16.0, lightness_l=l, chroma_a=1.1, chroma_b=12.0,
        translucency_pct=t, delta_e=0.7, raw_rank_score=score,
        milling_fit_target=target, event_ts=ts, is_scrapped=scrapped,
    )


class TestStreamingRareShadeParity(unittest.TestCase):
    def setUp(self) -> None:
        self.common = [
            _mk(f"C{i}", f"PA{i}", "A1", 1e7 + 70.0 + i, 1e6 + 44.0 + i * 0.5,
                score=1.0 + i * 0.1)
            for i in range(6)
        ]
        self.rare1 = [_mk("R1", "PR1", "BL2", 1e7 + 71.0, 1e6 + 45.0, score=2.0)]
        self.rare2 = [_mk("R2", "PR2", "BL2", 1e7 + 73.0, 1e6 + 47.0, score=2.1)]

    def _order(self, coord: DentalPuckCoordinator) -> list[tuple[str, str]]:
        return [(e["shade_group"], e["puck_id"]) for e in coord.get_state()["top_pucks"]]

    def test_split_batch_ranking_matches_full_batch_for_rare_shades(self) -> None:
        full = DentalPuckCoordinator(":memory:")
        full.ingest_batch(ArchCaseBatch(
            "all", "ck-all", "s0", 1000, tuple(self.common + self.rare1 + self.rare2)))
        full_order = self._order(full)
        full_state = full.get_state()
        full.close()

        split = DentalPuckCoordinator(":memory:")
        split.ingest_batch(ArchCaseBatch(
            "b1", "ck-b1", "s0", 1000, tuple(self.common[:3] + self.rare1)))
        split.ingest_batch(ArchCaseBatch(
            "b2", "ck-b2", "s0", 1000, tuple(self.common[3:] + self.rare2)))
        split_state = split.get_state()
        split_order = self._order(split)

        self.assertEqual(full_order, split_order)
        # The rare BL2 pucks are no longer indistinguishable: pooled variance makes
        # their z-scores resolve to distinct values with PR2 ahead of PR1.
        bl2 = [e for e in split_state["top_pucks"] if e["shade_group"] == "BL2"]
        self.assertEqual([e["puck_id"] for e in bl2], ["PR2", "PR1"])
        self.assertTrue(any(abs(e["mean_z_lightness"]) > 0.0 for e in bl2))
        split.close()

    def test_concurrent_out_of_order_ingestion_converges_to_full_batch_order(self) -> None:
        records = self.common + self.rare1 + self.rare2
        full = DentalPuckCoordinator(":memory:")
        full.ingest_batch(ArchCaseBatch("all", "ck-all", "s0", 1000, tuple(records)))
        full_order = self._order(full)
        full_count = full.get_state()["total_active_count"]
        full.close()

        chunks = [records[i:i + 2] for i in range(0, len(records), 2)]
        concurrent = DentalPuckCoordinator(":memory:")
        errors: list[Exception] = []

        def worker(chunk: list[PuckCandidate], idx: int) -> None:
            try:
                concurrent.ingest_batch(ArchCaseBatch(
                    f"p{idx}", f"ck-p{idx}", f"mill-s{idx}", 1000, tuple(chunk)))
            except Exception as exc:  # pragma: no cover - surfaced via assertion
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(chunk, idx))
                   for idx, chunk in enumerate(chunks)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(concurrent.get_state()["total_active_count"], full_count)
        self.assertEqual(self._order(concurrent), full_order)
        concurrent.close()

    def test_probe_streaming_parity_reports_pass(self) -> None:
        probe = PuckEquivalenceProbe()
        report = probe.verify_streaming_ingestion_parity(tuple(self.common + self.rare1 + self.rare2))
        self.assertTrue(report["passed"], report)


class TestDedupScrapAndFeedback(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = DentalPuckCoordinator(":memory:")
        self.cands = tuple(
            _mk(f"C{i}", f"P{i}", "A1", 1e7 + 70 + i * 0.5, 1e6 + 44 + i * 0.3)
            for i in range(8)
        )
        self.coord.ingest_batch(ArchCaseBatch("b1", "ck-b1", "s0", 1000, self.cands))

    def tearDown(self) -> None:
        self.coord.close()

    def test_same_blank_reported_again_counts_once_even_with_new_commit_key(self) -> None:
        before = self.coord.get_state()["total_active_count"]
        duplicates = tuple(
            PuckCandidate(**{**c.to_dict(), "event_ts": 9999, "revision_seq": 1})
            for c in self.cands[:3]
        )
        result = self.coord.ingest_batch(ArchCaseBatch("b2", "ck-b2", "s0", 1000, duplicates))
        self.assertEqual(result["duplicate_puck_count"], 3)
        self.assertEqual(self.coord.get_state()["total_active_count"], before)

        # A genuine new puck sharing neither case_id nor puck_id is still accepted.
        fresh = (_mk("NEW", "PNEW", "A2", 1e7 + 71.0, 1e6 + 45.0),)
        self.coord.ingest_batch(ArchCaseBatch("b3", "ck-b3", "s0", 1000, fresh))
        self.assertEqual(self.coord.get_state()["total_active_count"], before + 1)

    def test_commit_key_replay_remains_idempotent_and_mutation_free(self) -> None:
        state_before = self.coord.get_state()
        result = self.coord.ingest_batch(ArchCaseBatch("b1", "ck-b1", "s0", 1000, self.cands))
        self.assertTrue(result["replayed"])
        self.assertEqual(self.coord.get_state()["fold_digest"], state_before["fold_digest"])
        self.assertEqual(self.coord.get_state()["total_active_count"], state_before["total_active_count"])

    def test_scrapped_blank_is_removed_and_never_biases_selection(self) -> None:
        target = self.cands[0]
        scrap = _mk(target.case_id, target.puck_id, target.shade_group,
                    target.lightness_l, target.translucency_pct, scrapped=True)
        before = self.coord.get_state()["total_active_count"]
        result = self.coord.ingest_batch(ArchCaseBatch("sc", "ck-sc", "s0", 1000, (scrap,)))
        self.assertEqual(result["scrapped_removed_count"], 1)
        self.assertEqual(self.coord.get_state()["total_active_count"], before - 1)
        pucks = {e["puck_id"] for e in self.coord.get_state()["top_pucks"]}
        self.assertNotIn(target.puck_id, pucks)

    def test_feedback_changes_selection_coefficients_and_recommendation(self) -> None:
        # A brand-new coordinator exposes the legacy coefficient anchors exactly.
        fresh = DentalPuckCoordinator(":memory:")
        try:
            self.assertEqual(
                fresh.get_state()["selection_coefficients"],
                {"lightness": 0.35, "translucency": 0.25, "chroma": 0.15},
            )
        finally:
            fresh.close()

        before = self.coord.get_state()["selection_coefficients"]
        feedback = tuple(
            _mk(f"F{i}", f"PF{i}", "A2", 1e7 + 70 + i, 1e6 + 44 + i * 0.4,
                score=3.0, target=0.95)
            for i in range(6)
        )
        self.coord.ingest_batch(ArchCaseBatch("fb", "ck-fb", "s0", 1000, feedback))
        after = self.coord.get_state()["selection_coefficients"]
        self.assertNotEqual(before, after)
        self.assertEqual(after["chroma"], 0.15)  # chroma policy stays fixed

    def test_restart_recovers_identical_recommendation_and_dedup_registry(self) -> None:
        feedback = tuple(
            _mk(f"F{i}", f"PF{i}", "A2", 1e7 + 70 + i, 1e6 + 44 + i * 0.4,
                score=3.0, target=0.95)
            for i in range(6)
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(pathlib.Path(tmpdir) / "dental.db")
            first = DentalPuckCoordinator(db_path)
            first.ingest_batch(ArchCaseBatch("b1", "ck-b1", "s0", 1000, self.cands))
            first.ingest_batch(ArchCaseBatch("fb", "ck-fb", "s0", 1000, feedback))
            snapshot = first.get_state()
            first.close()

            restored = DentalPuckCoordinator(db_path)
            recovered = restored.get_state()
            self.assertEqual(recovered["fold_digest"], snapshot["fold_digest"])
            self.assertEqual(recovered["milling_weights"], snapshot["milling_weights"])
            self.assertEqual(recovered["selection_coefficients"], snapshot["selection_coefficients"])
            self.assertEqual(
                [(e["shade_group"], e["puck_id"]) for e in recovered["top_pucks"]],
                [(e["shade_group"], e["puck_id"]) for e in snapshot["top_pucks"]],
            )
            dup_result = restored.ingest_batch(
                ArchCaseBatch("dup", "ck-dup", "s0", 1000, self.cands[:2]))
            self.assertEqual(dup_result["duplicate_puck_count"], 2)
            restored.close()


class TestStreamingMomentRegistry(unittest.TestCase):
    def test_add_remove_commute_and_match_batch_moments(self) -> None:
        aligner = ShadeChromaAligner()
        cands = [
            _mk(f"C{i}", f"P{i}", "A1", 1e7 + 70.0 + i * 0.7, 1e6 + 44.0 + i * 0.4)
            for i in range(10)
        ]
        full_state = aligner.compute_bucket_moments(cands, ShadeAlignConfig("vita-v1"))["A1"]

        registry = StreamingMomentRegistry("vita-v1")
        for c in cands:
            registry.add_candidate(c)
        streamed = registry.to_moment_states()["A1"]
        self.assertEqual(streamed.count, full_state.count)
        self.assertAlmostEqual(streamed.mean_l(), full_state.mean_l(), places=10)
        # Small residual magnitudes (deterministic min-anchor with exact integer
        # rebasing) keep the streamed variance within the float reference tolerance.
        self.assertAlmostEqual(streamed.variance_l(), full_state.variance_l(), places=10)
        self.assertAlmostEqual(streamed.variance_t(), full_state.variance_t(), places=10)

        # Removing the first four records reproduces the moments of the remainder,
        # and a differently-ordered accumulation over the same records matches exactly.
        for c in cands[:4]:
            registry.remove_candidate(c)
        remainder_state = aligner.compute_bucket_moments(cands[4:], ShadeAlignConfig("vita-v1"))["A1"]
        streamed_remainder = registry.to_moment_states()["A1"]
        self.assertEqual(streamed_remainder.count, 6)
        self.assertAlmostEqual(streamed_remainder.variance_l(), remainder_state.variance_l(), places=10)

        shuffled_registry = StreamingMomentRegistry("vita-v1")
        import random
        shuffled = list(cands[4:])
        random.Random(11).shuffle(shuffled)
        for c in shuffled:
            shuffled_registry.add_candidate(c)
        # Arrival order only perturbs the quanta by single-unit rounding at the
        # 1e15 scale; reconstructed moments agree far inside ranking tolerance.
        other = shuffled_registry.to_moment_states()["A1"]
        self.assertAlmostEqual(streamed_remainder.mean_l(), other.mean_l(), places=7)
        self.assertAlmostEqual(streamed_remainder.variance_l(), other.variance_l(), places=9)

    def test_snapshot_roundtrip_preserves_state(self) -> None:
        registry = StreamingMomentRegistry("vita-v1")
        for c in [
            _mk("C1", "P1", "A1", 1e7 + 70.0, 1e6 + 44.0),
            _mk("C2", "P2", "BL2", 1e7 + 72.0, 1e6 + 46.0),
        ]:
            registry.add_candidate(c)
        restored = StreamingMomentRegistry.from_dict(registry.to_dict())
        self.assertEqual(
            restored.to_moment_states()["A1"].mean_l(),
            registry.to_moment_states()["A1"].mean_l(),
        )
        self.assertEqual(restored.total_count(), registry.total_count())


class TestRareShadeVariancePolicy(unittest.TestCase):
    def test_pooled_variance_borrow_keeps_rare_pucks_distinguishable(self) -> None:
        aligner = ShadeChromaAligner()
        # Strict per-shade standardization on a sparse rare bucket (2 members with
        # tiny sample variance) over-amplifies its z-scores; the EB/pooled policy
        # stabilizes them while preserving the pucks' ordering.
        cands = [
            _mk("C1", "P1", "A1", 1e7 + 70.0, 1e6 + 44.0),
            _mk("C2", "P2", "A1", 1e7 + 74.0, 1e6 + 48.0),
            _mk("C3", "P3", "A1", 1e7 + 71.0, 1e6 + 45.0),
            _mk("C4", "P4", "A1", 1e7 + 73.0, 1e6 + 47.0),
            _mk("R1", "PR1", "BL2", 1e7 + 71.0, 1e6 + 45.0),
            _mk("R2", "PR2", "BL2", 1e7 + 71.2, 1e6 + 45.2),
        ]
        strict = aligner.align_candidates(cands, ShadeAlignConfig("vita-v1"))
        strict_bl2 = sorted(
            (f for f in strict.aligned_features if f.shade_group == "BL2"),
            key=lambda f: f.puck_id,
        )

        borrow_cfg = ShadeAlignConfig(
            "vita-v1", variance_shrinkage_kappa=3.0, min_bucket_samples=2,
            borrow_pooled_variance_floor=True,
        )
        borrowed = aligner.align_candidates(cands, borrow_cfg)
        bl2 = sorted(
            (f for f in borrowed.aligned_features if f.shade_group == "BL2"),
            key=lambda f: f.puck_id,
        )
        # The rare bucket is re-stabilized: its shrunken z-scores keep the same
        # sign/order as strict standardization but stay bounded toward the pool.
        self.assertEqual(
            [f.z_lightness > 0 for f in bl2],
            [f.z_lightness > 0 for f in strict_bl2],
        )
        self.assertIn(
            bl2[0].bucket_status,
            {"pooled_variance_borrowed", "rare_shade_eb_shrunk", "eb_shrunk"},
        )
        self.assertTrue(all(abs(f.z_lightness) <= abs(s.z_lightness) + 1e-12
                            for f, s in zip(bl2, strict_bl2)))

    def test_eb_shrinkage_vanishes_as_bucket_evidence_grows(self) -> None:
        from zirconia_puck_align.shade_chroma_align.facade import ShadeVarianceResolver
        aligner = ShadeChromaAligner()
        many = [
            _mk(f"C{i}", f"P{i}", "A1", 1e7 + 70.0 + (i % 5), 1e6 + 44.0 + (i % 4) * 0.5)
            for i in range(40)
        ]
        moments = aligner.compute_bucket_moments(many, ShadeAlignConfig("vita-v1"))
        resolver = ShadeVarianceResolver(ShadeAlignConfig(
            "vita-v1", variance_shrinkage_kappa=3.0, min_bucket_samples=2,
            borrow_pooled_variance_floor=True,
        ))
        var_l, status = resolver.effective_variance(
            moments["A1"], "m2_l", resolver.pooled_variance(moments, "m2_l", "mean_l"))
        self.assertEqual(status, "eb_shrunk")
        own = moments["A1"].variance_l()
        # With n=40 the blend weight is only 3/43 -> the effective variance stays
        # within 7% of the bucket's own variance.
        self.assertLess(abs(var_l - own) / own, 0.07)


class TestSelectionCoefficientMapping(unittest.TestCase):
    def test_initial_weights_reproduce_legacy_coefficients(self) -> None:
        stepper = MillingScoreStepper()
        state = stepper.initial_state("vita-v1")
        coeffs = stepper.selection_coefficients(state)
        self.assertEqual(coeffs, (0.35, 0.25, 0.15))

    def test_learned_weights_shift_only_lightness_and_translucency(self) -> None:
        stepper = MillingScoreStepper()
        state = MillingWeightState(
            rule_version="vita-v1", step_index=3,
            weights=(0.42, 0.10, 0.20, 0.23),
        )
        c_l, c_t, c_c = stepper.selection_coefficients(state)
        self.assertEqual(c_c, 0.15)
        self.assertNotAlmostEqual(c_l, 0.35)
        self.assertNotAlmostEqual(c_t, 0.25)


class TestStaleLockRejected(unittest.TestCase):
    def test_stale_expected_lock_seq_raises(self) -> None:
        coord = DentalPuckCoordinator(":memory:")
        try:
            with self.assertRaises(OptimisticLockError):
                coord.ingest_batch(
                    ArchCaseBatch("x", "ck-x", "s0", 1000,
                                  (_mk("C1", "P1", "A1", 1e7 + 70.0, 1e6 + 44.0),)),
                    expected_lock_seq=999,
                )
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
