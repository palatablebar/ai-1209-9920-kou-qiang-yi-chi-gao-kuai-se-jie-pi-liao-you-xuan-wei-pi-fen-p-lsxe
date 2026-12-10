from __future__ import annotations

import json
import threading
from typing import Any, Sequence

from .arch_case_loader import (
    ArchCaseBatch,
    ArchCaseLoader,
    LoaderPolicy,
    PuckCandidate,
    build_synthetic_arch_batch,
)
from .dental_ckpt_ledger import (
    DentalCheckpointLedger,
    MillingCheckpoint,
    PuckCommitRecord,
    ShadeRuleVersion,
)
from .milling_score_step import (
    MicroGradAccumulator,
    MillingScoreStepper,
    MillingWeightState,
    StepScheduleConfig,
)
from .puck_equiv_probe import PuckEquivalenceProbe
from .puck_rank_fold import RankFoldAccumulator, RankFoldEngine
from .shade_chroma_align import (
    ChromaBucketReport,
    ShadeAlignConfig,
    ShadeChromaAligner,
    StreamingMomentRegistry,
)
from .translucency_gate import TranslucencyGate, TranslucencyGateConfig


def _puck_identity(candidate: PuckCandidate) -> tuple[str, str]:
    """Stable physical blank identity; independent of event timestamp / revision."""

    return (candidate.case_id, candidate.puck_id)


class DentalPuckCoordinator:
    """Top-level orchestrator propagating active shade rule versions across all 7 modules."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._lock = threading.RLock()
        self._loader = ArchCaseLoader()
        self._aligner = ShadeChromaAligner()
        self._folder = RankFoldEngine()
        self._gate = TranslucencyGate()
        self._stepper = MillingScoreStepper()
        self._ledger = DentalCheckpointLedger(db_path=db_path)
        self._probe = PuckEquivalenceProbe()

        active = self._ledger.get_active_rule()
        latest_ckpt = self._ledger.get_latest_checkpoint(active.version_id)
        (
            self._fold_acc,
            self._weight_state,
            self._watermark_ts,
            self._moment_registry,
            self._seen_pucks,
        ) = self._restore_from_checkpoint(active.version_id, latest_ckpt)
        self._grad_acc: MicroGradAccumulator = self._stepper.empty_grad_accumulator(active.version_id)

    def _restore_from_checkpoint(
        self,
        rule_version: str,
        checkpoint: MillingCheckpoint | None,
    ) -> tuple[RankFoldAccumulator, MillingWeightState, int, StreamingMomentRegistry, set[tuple[str, str]]]:
        if checkpoint is None:
            return (
                self._folder.empty_accumulator(rule_version),
                self._stepper.initial_state(rule_version),
                0,
                StreamingMomentRegistry(rule_version),
                set(),
            )
        weight_payload = json.loads(checkpoint.weights_json)
        fold_payload = json.loads(checkpoint.fold_snapshot_json)
        weight_state = MillingWeightState.from_dict(weight_payload)
        fold_acc = self._folder.deserialize_accumulator(fold_payload.get("fold", fold_payload))

        moments_payload = fold_payload.get("moment_registry")
        registry = (
            StreamingMomentRegistry.from_dict(moments_payload)
            if isinstance(moments_payload, dict)
            else StreamingMomentRegistry(rule_version)
        )
        registry.rule_version = rule_version

        seen_raw = fold_payload.get("seen_pucks", [])
        seen = {(str(item[0]), str(item[1])) for item in seen_raw} if isinstance(seen_raw, list) else set()
        return fold_acc, weight_state, checkpoint.watermark_ts, registry, seen

    def _build_stage_configs(
        self,
        rule: ShadeRuleVersion,
    ) -> tuple[ShadeAlignConfig, TranslucencyGateConfig, StepScheduleConfig]:
        align_cfg = ShadeAlignConfig(
            rule_version=rule.version_id,
            chroma_offset_bias=rule.chroma_offset_bias,
            # Empirical-Bayes stabilisation for sparse/rare shade buckets; see
            # ShadeVarianceResolver for the strict-vs-borrow trade-off rationale.
            variance_shrinkage_kappa=3.0,
            min_bucket_samples=2,
            borrow_pooled_variance_floor=True,
        )
        gate_cfg = TranslucencyGateConfig(
            rule_version=rule.version_id,
            temp_scale=rule.temp_scale,
            delta_e_limit=rule.delta_e_limit,
        )
        step_cfg = StepScheduleConfig(
            rule_version=rule.version_id,
            lr_base=rule.lr_base,
        )
        return align_cfg, gate_cfg, step_cfg

    def _align_against_global_moments(
        self,
        candidates: Sequence[PuckCandidate],
        align_cfg: ShadeAlignConfig,
    ) -> ChromaBucketReport:
        """Standardizes candidates against the cumulative global shade moments."""

        moments = self._moment_registry.to_moment_states()
        return self._aligner.align_candidates(
            candidates,
            align_cfg,
            precomputed_moments=moments,
        )

    def ingest_batch(
        self,
        batch: ArchCaseBatch,
        expected_lock_seq: int | None = None,
        commit_grad_step: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            rule = self._ledger.get_active_rule()
            lock_seq = rule.lock_seq if expected_lock_seq is None else expected_lock_seq
            align_cfg, gate_cfg, step_cfg = self._build_stage_configs(rule)

            # --- once-only dedup on stable physical blank identity ---------------
            # A re-reported blank (same case_id + puck_id, any timestamp/revision)
            # contributes exactly once; scraps of known blanks retract them and
            # never enter any moment, fold count, or gradient denominator.
            # Snapshot the mutable state first so an idempotent replay rolls back
            # every trial mutation bit-for-bit.
            trial_snapshot = (
                self._fold_acc,
                self._weight_state,
                self._grad_acc,
                self._watermark_ts,
                StreamingMomentRegistry.from_dict(self._moment_registry.to_dict()),
                set(self._seen_pucks),
            )
            fresh: list[PuckCandidate] = []
            duplicate_count = 0
            scrap_removed: list[PuckCandidate] = []
            for item in batch.candidates:
                identity = _puck_identity(item)
                if item.is_scrapped:
                    if identity in self._seen_pucks:
                        scrap_removed.append(item)
                    # Keep scrap records in the stream so loader mask telemetry
                    # still reports them; they are zero-contribution downstream.
                    fresh.append(item)
                    continue
                if identity in self._seen_pucks and not item.is_padding:
                    duplicate_count += 1
                    continue
                fresh.append(item)

            effective_wm = max(self._watermark_ts, batch.watermark_ts)
            filtered = self._loader.filter_and_canonicalize(
                ArchCaseBatch(
                    batch_id=batch.batch_id,
                    commit_key=batch.commit_key,
                    shard_id=batch.shard_id,
                    watermark_ts=batch.watermark_ts,
                    candidates=tuple(fresh),
                ),
                LoaderPolicy(watermark_ts=batch.watermark_ts),
            )

            # Apply late scrap removals against the current global state first.
            scrap_fold = self._fold_acc
            if scrap_removed:
                scrap_notices = self._folder.build_retraction_from_candidates(
                    retraction_id=f"scrap:{batch.commit_key}",
                    candidates=scrap_removed,
                    moments=self._moment_registry.to_moment_states(),
                    shade_config=align_cfg,
                    aligner=self._aligner,
                )
                for notice in scrap_notices:
                    scrap_fold = self._folder.apply_retraction(scrap_fold, notice)
                for removed in scrap_removed:
                    identity = _puck_identity(removed)
                    if identity in self._seen_pucks:
                        self._moment_registry.remove_candidate(removed)
                        self._seen_pucks.discard(identity)

            # Update global moments with only the genuinely new active records.
            for item in filtered.active_candidates:
                self._moment_registry.add_candidate(item)
                self._seen_pucks.add(_puck_identity(item))

            aligned = self._align_against_global_moments(filtered.active_candidates, align_cfg)
            batch_fold = self._folder.fold_features(aligned.aligned_features, rule.version_id)
            next_fold = self._folder.merge_accumulators([scrap_fold, batch_fold])
            global_moments = self._moment_registry.to_moment_states()
            summary = self._folder.summarize(
                next_fold,
                moments=global_moments,
                shade_config=align_cfg,
                selection_coeffs=self._stepper.selection_coefficients(self._weight_state),
            )
            gate_report = self._gate.evaluate_puck_buckets(summary, gate_cfg)

            next_grad = self._stepper.accumulate_gate_report(
                self._weight_state,
                self._grad_acc,
                gate_report,
            )
            if commit_grad_step:
                step_res, cleared_grad = self._stepper.commit_accumulated_step(
                    self._weight_state, next_grad, step_cfg
                )
                next_weight = step_res.state
                final_grad = cleared_grad
                effective_lr = step_res.effective_lr
                was_clipped = step_res.was_clipped
                # Feedback changes the selection coefficients, so the committed
                # ranking/digest must reflect the post-step weights.
                coeffs = self._stepper.selection_coefficients(next_weight)
                summary = self._folder.summarize(
                    next_fold,
                    moments=global_moments,
                    shade_config=align_cfg,
                    selection_coeffs=coeffs,
                )
                gate_report = self._gate.evaluate_puck_buckets(summary, gate_cfg)
            else:
                next_weight = self._weight_state
                final_grad = next_grad
                coeffs = self._stepper.selection_coefficients(next_weight)
                effective_lr = self._stepper.compute_learning_rate(self._weight_state.step_index, step_cfg)
                was_clipped = False

            fold_snapshot = {
                "fold": self._folder.serialize_accumulator(next_fold),
                "moment_registry": self._moment_registry.to_dict(),
                "seen_pucks": sorted(self._seen_pucks),
            }
            ckpt = self._ledger.build_checkpoint_record(
                weight_state=next_weight,
                fold_snapshot=fold_snapshot,
                watermark_ts=effective_wm,
                lock_seq=lock_seq,
            )
            commit_rec = PuckCommitRecord(
                commit_key=batch.commit_key,
                batch_id=batch.batch_id,
                rule_version=rule.version_id,
                shard_id=batch.shard_id,
                watermark_ts=batch.watermark_ts,
                active_count=len(filtered.active_candidates),
                masked_count=filtered.masked_count,
                fenced_count=filtered.future_fenced_count,
                quarantined_count=len(gate_report.quarantined),
                fold_digest=summary.fold_digest,
            )

            replayed, saved_commit, saved_ckpt = self._ledger.commit_puck_batch(
                commit=commit_rec,
                checkpoint=ckpt,
                expected_lock_seq=lock_seq,
            )
            if not replayed:
                self._fold_acc = next_fold
                self._weight_state = next_weight
                self._grad_acc = final_grad
                self._watermark_ts = effective_wm
            else:
                # Idempotent replay: roll back every in-memory trial mutation so the
                # duplicate submission changes nothing.
                (
                    self._fold_acc,
                    self._weight_state,
                    self._grad_acc,
                    self._watermark_ts,
                    self._moment_registry,
                    self._seen_pucks,
                ) = trial_snapshot

            top_pucks = [e.to_dict() for e in summary.ranked_pucks[:5]]
            return {
                "replayed": replayed,
                "commit_key": saved_commit.commit_key,
                "batch_id": saved_commit.batch_id,
                "rule_version": saved_commit.rule_version,
                "lock_seq": saved_ckpt.lock_seq,
                "watermark_ts": self._watermark_ts,
                "active_count": saved_commit.active_count,
                "masked_count": saved_commit.masked_count,
                "future_fenced_count": saved_commit.fenced_count,
                "quarantined_count": saved_commit.quarantined_count,
                "duplicate_puck_count": duplicate_count,
                "scrapped_removed_count": len(scrap_removed),
                "fold_digest": saved_commit.fold_digest,
                "ckpt_digest": saved_ckpt.ckpt_digest,
                "step_index": self._weight_state.step_index,
                "effective_lr": round(effective_lr, 8),
                "grad_clipped": was_clipped,
                "pending_micro_batches": self._grad_acc.micro_batch_count,
                "selection_coefficients": {
                    "lightness": round(coeffs[0], 8),
                    "translucency": round(coeffs[1], 8),
                    "chroma": round(coeffs[2], 8),
                },
                "top_pucks": top_pucks,
            }

    def retract_batch_candidates(
        self,
        commit_key: str,
        retraction_id: str,
        candidates: Sequence[PuckCandidate],
        expected_lock_seq: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            rule = self._ledger.get_active_rule()
            lock_seq = rule.lock_seq if expected_lock_seq is None else expected_lock_seq
            align_cfg, _, _ = self._build_stage_configs(rule)

            aligned = self._align_against_global_moments(candidates, align_cfg)
            notices = self._folder.build_retraction_from_features(
                retraction_id=retraction_id,
                features=aligned.aligned_features,
                rule_version=rule.version_id,
            )
            updated_fold = self._fold_acc
            for notice in notices:
                updated_fold = self._folder.apply_retraction(updated_fold, notice)

            for removed in candidates:
                identity = _puck_identity(removed)
                if identity in self._seen_pucks:
                    self._moment_registry.remove_candidate(removed)
                    self._seen_pucks.discard(identity)

            fold_snapshot = {
                "fold": self._folder.serialize_accumulator(updated_fold),
                "moment_registry": self._moment_registry.to_dict(),
                "seen_pucks": sorted(self._seen_pucks),
            }
            ckpt = self._ledger.build_checkpoint_record(
                weight_state=self._weight_state,
                fold_snapshot=fold_snapshot,
                watermark_ts=self._watermark_ts,
                lock_seq=lock_seq,
            )
            already_retracted, saved_ckpt = self._ledger.record_retraction(
                commit_key=commit_key,
                retraction_id=retraction_id,
                checkpoint=ckpt,
                expected_lock_seq=lock_seq,
            )
            if not already_retracted:
                self._fold_acc = updated_fold

            summary = self._folder.summarize(self._fold_acc)
            return {
                "already_retracted": already_retracted,
                "commit_key": commit_key,
                "retraction_id": retraction_id,
                "rule_version": rule.version_id,
                "lock_seq": saved_ckpt.lock_seq,
                "fold_digest": summary.fold_digest,
                "ckpt_digest": saved_ckpt.ckpt_digest,
                "remaining_active_count": summary.total_active_count,
            }

    def rollback_rule_version(
        self,
        target_version: str,
        expected_lock_seq: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            current_rule = self._ledger.get_active_rule()
            lock_seq = current_rule.lock_seq if expected_lock_seq is None else expected_lock_seq
            new_rule, restored_ckpt = self._ledger.rollback_rule_version(
                target_version=target_version,
                expected_lock_seq=lock_seq,
            )
            restored_fold, restored_weight, restored_wm, restored_registry, restored_seen = (
                self._restore_from_checkpoint(new_rule.version_id, restored_ckpt)
            )
            isolated_weight, fresh_grad = self._stepper.reset_for_rule_version(
                current_state=self._weight_state,
                pending_accumulator=self._grad_acc,
                new_rule_version=new_rule.version_id,
                restored_state=restored_weight if restored_ckpt is not None else None,
            )
            self._fold_acc = restored_fold
            self._weight_state = isolated_weight
            self._grad_acc = fresh_grad
            self._watermark_ts = restored_wm
            self._moment_registry = restored_registry
            self._seen_pucks = restored_seen

            return {
                "previous_version": current_rule.version_id,
                "active_version": new_rule.version_id,
                "lock_seq": new_rule.lock_seq,
                "step_index": self._weight_state.step_index,
                "discarded_stale_batches": self._weight_state.discarded_stale_batches,
                "restored_checkpoint": restored_ckpt.ckpt_id if restored_ckpt is not None else None,
                "weights": self._weight_state.to_dict(),
            }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            rule = self._ledger.get_active_rule()
            align_cfg, _, _ = self._build_stage_configs(rule)
            coeffs = self._stepper.selection_coefficients(self._weight_state)
            summary = self._folder.summarize(
                self._fold_acc,
                moments=self._moment_registry.to_moment_states(),
                shade_config=align_cfg,
                selection_coeffs=coeffs,
            )
            latest_ckpt = self._ledger.get_latest_checkpoint(rule.version_id)
            return {
                "active_rule": rule.to_dict(),
                "watermark_ts": self._watermark_ts,
                "milling_weights": self._weight_state.to_dict(),
                "pending_micro_batches": self._grad_acc.micro_batch_count,
                "fold_digest": summary.fold_digest,
                "total_active_count": summary.total_active_count,
                "bucket_count": summary.bucket_count,
                "latest_checkpoint": latest_ckpt.to_dict() if latest_ckpt is not None else None,
                "selection_coefficients": {
                    "lightness": round(coeffs[0], 8),
                    "translucency": round(coeffs[1], 8),
                    "chroma": round(coeffs[2], 8),
                },
                "top_pucks": [e.to_dict() for e in summary.ranked_pucks[:5]],
            }

    def get_audit(self, limit: int = 25) -> dict[str, Any]:
        with self._lock:
            audit = self._ledger.get_audit_summary(limit=limit)
            return {
                "active_rule": audit.active_rule.to_dict(),
                "rule_versions": [r.to_dict() for r in audit.rule_versions],
                "total_commits": audit.total_commits,
                "retracted_commits": audit.retracted_commits,
                "total_checkpoints": audit.total_checkpoints,
                "latest_checkpoint": audit.latest_checkpoint.to_dict() if audit.latest_checkpoint else None,
                "recent_commits": [c.to_dict() for c in audit.recent_commits],
            }

    def run_demo(self) -> dict[str, Any]:
        batch = build_synthetic_arch_batch(batch_id="demo-arch-001", count=36, seed=42)
        ingest_summary = self.ingest_batch(batch)
        parity = self._probe.verify_five_mode_parity(batch=batch, rule_version=ingest_summary["rule_version"])
        streaming = self._probe.verify_streaming_ingestion_parity(batch.candidates)
        return {
            "mode": "demo",
            "active_rule_version": ingest_summary["rule_version"],
            "watermark_ts": ingest_summary["watermark_ts"],
            "active_count": ingest_summary["active_count"],
            "masked_count": ingest_summary["masked_count"],
            "future_fenced_count": ingest_summary["future_fenced_count"],
            "quarantined_count": ingest_summary["quarantined_count"],
            "duplicate_puck_count": ingest_summary["duplicate_puck_count"],
            "scrapped_removed_count": ingest_summary["scrapped_removed_count"],
            "selection_coefficients": ingest_summary["selection_coefficients"],
            "fold_digest": ingest_summary["fold_digest"],
            "ckpt_digest": ingest_summary["ckpt_digest"],
            "parity_all_passed": parity.all_passed,
            "parity_max_delta": parity.overall_max_delta,
            "streaming_split_parity_passed": streaming["passed"],
            "top_pucks": ingest_summary["top_pucks"],
        }

    def run_bench(self, items: int = 600, batches: int = 12) -> dict[str, Any]:
        metrics = self._probe.run_memory_throughput_benchmark(items=items, batches=batches)
        return {"mode": "bench", **metrics.to_dict()}

    def run_fault_replay(self, seed: int = 42) -> dict[str, Any]:
        report = self._probe.run_fault_replay_suite(seed=seed)
        return {"mode": "fault-replay", **report.to_dict()}

    def close(self) -> None:
        self._ledger.close()
