from __future__ import annotations

import pathlib
import tempfile
import unittest

from zirconia_puck_align.dental_ckpt_ledger import (
    DentalCheckpointLedger,
    OptimisticLockError,
    PuckCommitRecord,
    ShadeRuleVersion,
)
from zirconia_puck_align.milling_score_step import MillingWeightState


class TestDentalCkptLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = DentalCheckpointLedger(":memory:")

    def tearDown(self) -> None:
        self.ledger.close()

    def _make_state(self, version: str = "vita-v1", step: int = 1) -> MillingWeightState:
        return MillingWeightState(
            rule_version=version,
            step_index=step,
            weights=(0.31, 0.19, 0.14, 0.21),
        )

    def test_default_rules_seeded_and_active_v1(self) -> None:
        active = self.ledger.get_active_rule()
        self.assertEqual(active.version_id, "vita-v1")
        self.assertTrue(active.is_active)
        self.assertEqual(active.lock_seq, 1)
        versions = [r.version_id for r in self.ledger.list_rule_versions()]
        self.assertEqual(versions, ["vita-v1", "vita-v2"])

    def test_idempotent_batch_commit_replay_returns_stored_digest(self) -> None:
        rule = self.ledger.get_active_rule()
        ckpt = self.ledger.build_checkpoint_record(self._make_state(), {"buckets": []}, 1000, rule.lock_seq)
        rec = PuckCommitRecord("ck-idem-1", "batch-1", rule.version_id, "s0", 1000, 12, 1, 1, 0, "digest-a")
        replayed1, saved1, ckpt1 = self.ledger.commit_puck_batch(rec, ckpt, expected_lock_seq=rule.lock_seq)
        self.assertFalse(replayed1)
        self.assertEqual(ckpt1.lock_seq, 2)

        replayed2, saved2, ckpt2 = self.ledger.commit_puck_batch(rec, ckpt, expected_lock_seq=999)
        self.assertTrue(replayed2)
        self.assertEqual(saved2.fold_digest, saved1.fold_digest)
        self.assertEqual(ckpt2.ckpt_digest, ckpt1.ckpt_digest)
        self.assertEqual(self.ledger.get_active_rule().lock_seq, 2)

    def test_optimistic_lock_rejects_stale_commit_and_rollback(self) -> None:
        rule = self.ledger.get_active_rule()
        ckpt = self.ledger.build_checkpoint_record(self._make_state(), {}, 1000, rule.lock_seq)
        rec1 = PuckCommitRecord("ck-lock-a", "b1", "vita-v1", "s0", 1000, 5, 0, 0, 0, "d1")
        self.ledger.commit_puck_batch(rec1, ckpt, expected_lock_seq=1)

        rec2 = PuckCommitRecord("ck-lock-b", "b2", "vita-v1", "s0", 1010, 5, 0, 0, 0, "d2")
        with self.assertRaises(OptimisticLockError):
            self.ledger.commit_puck_batch(rec2, ckpt, expected_lock_seq=1)
        with self.assertRaises(OptimisticLockError):
            self.ledger.rollback_rule_version("vita-v2", expected_lock_seq=1)

    def test_rollback_restores_target_version_checkpoint_and_advances_lock_seq(self) -> None:
        ckpt_v1 = self.ledger.build_checkpoint_record(self._make_state("vita-v1", 2), {"b": 1}, 1200, 1)
        self.ledger.commit_puck_batch(
            PuckCommitRecord("ck-v1", "b1", "vita-v1", "s0", 1200, 8, 0, 0, 0, "dig-v1"),
            ckpt_v1,
            expected_lock_seq=1,
        )
        new_rule, ckpt_v2 = self.ledger.rollback_rule_version("vita-v2", expected_lock_seq=2)
        self.assertEqual(new_rule.version_id, "vita-v2")
        self.assertIsNone(ckpt_v2)
        self.assertEqual(new_rule.lock_seq, 3)

        back_rule, restored_v1 = self.ledger.rollback_rule_version("vita-v1", expected_lock_seq=3)
        self.assertEqual(back_rule.version_id, "vita-v1")
        self.assertIsNotNone(restored_v1)
        assert restored_v1 is not None
        self.assertEqual(restored_v1.step_index, 2)

    def test_record_retraction_marks_commit_and_is_idempotent(self) -> None:
        ckpt = self.ledger.build_checkpoint_record(self._make_state("vita-v1", 1), {"buckets": []}, 1000, 1)
        self.ledger.commit_puck_batch(
            PuckCommitRecord("ck-ret-1", "b1", "vita-v1", "s0", 1000, 6, 0, 0, 0, "dig-1"),
            ckpt,
            expected_lock_seq=1,
        )
        ckpt_after = self.ledger.build_checkpoint_record(self._make_state("vita-v1", 1), {"buckets": []}, 1000, 2)
        already1, _ = self.ledger.record_retraction("ck-ret-1", "ret-001", ckpt_after, expected_lock_seq=2)
        already2, _ = self.ledger.record_retraction("ck-ret-1", "ret-001", ckpt_after, expected_lock_seq=99)
        self.assertFalse(already1)
        self.assertTrue(already2)
        audit = self.ledger.get_audit_summary()
        self.assertEqual(audit.retracted_commits, 1)

    def test_wal_file_persistence_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(pathlib.Path(tmpdir) / "dental_ledger.db")
            led1 = DentalCheckpointLedger(db_file)
            ckpt = led1.build_checkpoint_record(self._make_state("vita-v1", 1), {"buckets": []}, 2000, 1)
            led1.commit_puck_batch(
                PuckCommitRecord("ck-wal", "b-wal", "vita-v1", "s0", 2000, 4, 0, 0, 0, "d-wal"),
                ckpt,
                expected_lock_seq=1,
            )
            led1.close()

            led2 = DentalCheckpointLedger(db_file)
            try:
                audit = led2.get_audit_summary()
                self.assertEqual(audit.total_commits, 1)
                self.assertEqual(audit.active_rule.lock_seq, 2)
            finally:
                led2.close()

    def test_register_custom_rule_version_and_unknown_rollback(self) -> None:
        custom = ShadeRuleVersion("vita-v3", "Custom Bleach", 0.9, 2.2, 0.1, 0.04, False, 1, 0.0)
        saved = self.ledger.register_rule_version(custom)
        self.assertEqual(saved.version_id, "vita-v3")
        with self.assertRaises(KeyError):
            self.ledger.rollback_rule_version("non-existent-v9", expected_lock_seq=1)


if __name__ == "__main__":
    unittest.main()
