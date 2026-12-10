from __future__ import annotations

import math
from typing import Sequence

from ..translucency_gate.dto import GateWeightEntry, TranslucencyGateReport
from .dto import (
    DEFAULT_CHROMA_COEFF,
    DEFAULT_LIGHTNESS_COEFF,
    DEFAULT_TRANSLUCENCY_COEFF,
    FEATURE_DIM,
    GRAD_QUANTUM_SCALE,
    MicroGradAccumulator,
    MillingStepResult,
    MillingWeightState,
    StepScheduleConfig,
)

DEFAULT_INITIAL_WEIGHTS: tuple[float, float, float, float] = (0.30, 0.18, 0.14, 0.22)


def _q(val: float) -> int:
    return int(round(val * GRAD_QUANTUM_SCALE))


def _extract_features(entry: GateWeightEntry) -> tuple[float, float, float, float]:
    return (
        1.0,
        entry.mean_z_lightness,
        entry.mean_z_translucency,
        entry.raw_mean_score * 0.1,
    )


class MillingScoreStepper:
    """Batch-invariant micro-batch gradient accumulator with clipping and generational isolation."""

    def initial_state(
        self,
        rule_version: str = "vita-v1",
        weights: tuple[float, float, float, float] | None = None,
        step_index: int = 0,
    ) -> MillingWeightState:
        return MillingWeightState(
            rule_version=rule_version,
            step_index=step_index,
            weights=weights or DEFAULT_INITIAL_WEIGHTS,
            discarded_stale_batches=0,
        )

    def empty_grad_accumulator(self, rule_version: str = "vita-v1") -> MicroGradAccumulator:
        return MicroGradAccumulator(
            rule_version=rule_version,
            grad_sums_q=(0, 0, 0, 0),
            weight_sum_q=0,
            micro_batch_count=0,
            active_entries_seen=0,
        )

    def compute_learning_rate(self, step_index: int, config: StepScheduleConfig) -> float:
        denom = math.sqrt(1.0 + max(0.0, config.decay_rate) * max(0, step_index))
        return max(config.min_lr, config.lr_base / denom)

    def selection_coefficients(
        self,
        state: MillingWeightState,
    ) -> tuple[float, float, float]:
        """Maps learned milling weights onto the ranking composite coefficients.

        The raw rank score keeps its fixed coefficient of 1.0 while the learned
        lightness / translucency feature weights are expressed relative to their
        initial anchors, so effective processing feedback shifts subsequent
        recommendations. At step 0 the ratios are exactly 1.0 and the default
        coefficients (0.35 / 0.25 / 0.15) are reproduced bit-for-bit.
        """

        base = DEFAULT_INITIAL_WEIGHTS
        ratio_l = max(0.0, state.weights[1] / base[1]) if base[1] != 0.0 else 1.0
        ratio_t = max(0.0, state.weights[2] / base[2]) if base[2] != 0.0 else 1.0
        return (
            DEFAULT_LIGHTNESS_COEFF * ratio_l,
            DEFAULT_TRANSLUCENCY_COEFF * ratio_t,
            DEFAULT_CHROMA_COEFF,
        )

    def accumulate_micro_entries(
        self,
        state: MillingWeightState,
        accumulator: MicroGradAccumulator,
        entries: Sequence[GateWeightEntry],
        rule_version: str,
    ) -> MicroGradAccumulator:
        """Accumulates unclipped gradients in fixed-point quanta for exact micro/full parity."""

        if rule_version != state.rule_version or rule_version != accumulator.rule_version:
            raise ValueError(
                f"rule version mismatch during gradient accumulation: "
                f"input={rule_version}, state={state.rule_version}, acc={accumulator.rule_version}"
            )

        g0, g1, g2, g3 = accumulator.grad_sums_q
        w_sum = accumulator.weight_sum_q
        seen = accumulator.active_entries_seen

        ordered = sorted(entries, key=lambda e: (e.shade_group, e.puck_id))
        for entry in ordered:
            if entry.is_quarantined or entry.active_count <= 0 or entry.normalized_weight <= 0.0:
                continue
            feats = _extract_features(entry)
            pred = (
                state.weights[0] * feats[0]
                + state.weights[1] * feats[1]
                + state.weights[2] * feats[2]
                + state.weights[3] * feats[3]
            )
            err = pred - entry.mean_target
            sample_w = entry.normalized_weight
            g0 += _q(sample_w * err * feats[0])
            g1 += _q(sample_w * err * feats[1])
            g2 += _q(sample_w * err * feats[2])
            g3 += _q(sample_w * err * feats[3])
            w_sum += _q(sample_w)
            seen += 1

        return MicroGradAccumulator(
            rule_version=accumulator.rule_version,
            grad_sums_q=(g0, g1, g2, g3),
            weight_sum_q=w_sum,
            micro_batch_count=accumulator.micro_batch_count + 1,
            active_entries_seen=seen,
        )

    def accumulate_gate_report(
        self,
        state: MillingWeightState,
        accumulator: MicroGradAccumulator,
        report: TranslucencyGateReport,
    ) -> MicroGradAccumulator:
        return self.accumulate_micro_entries(
            state=state,
            accumulator=accumulator,
            entries=report.entries,
            rule_version=report.rule_version,
        )

    def commit_accumulated_step(
        self,
        state: MillingWeightState,
        accumulator: MicroGradAccumulator,
        config: StepScheduleConfig,
    ) -> tuple[MillingStepResult, MicroGradAccumulator]:
        """Normalizes accumulated gradient, applies global L2 norm clipping, and updates weights."""

        if state.rule_version != config.rule_version or accumulator.rule_version != config.rule_version:
            raise ValueError(
                f"cannot commit step across mismatched rule versions: "
                f"state={state.rule_version}, acc={accumulator.rule_version}, cfg={config.rule_version}"
            )

        lr = self.compute_learning_rate(state.step_index, config)
        if accumulator.weight_sum_q <= 0 or accumulator.active_entries_seen == 0:
            res = MillingStepResult(
                state=state,
                effective_lr=lr,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                applied_entries=0,
                micro_batches_committed=accumulator.micro_batch_count,
            )
            return res, self.empty_grad_accumulator(state.rule_version)

        denom = accumulator.weight_sum_q / GRAD_QUANTUM_SCALE
        mean_grad = [
            (accumulator.grad_sums_q[i] / GRAD_QUANTUM_SCALE) / denom + config.l2_reg * state.weights[i]
            for i in range(FEATURE_DIM)
        ]
        raw_norm = math.sqrt(sum(g * g for g in mean_grad))

        if raw_norm > config.max_grad_norm and raw_norm > 0.0:
            scale = config.max_grad_norm / raw_norm
            clipped_grad = [g * scale for g in mean_grad]
            clipped_norm = config.max_grad_norm
            was_clipped = True
        else:
            clipped_grad = mean_grad
            clipped_norm = raw_norm
            was_clipped = False

        next_weights = tuple(state.weights[i] - lr * clipped_grad[i] for i in range(FEATURE_DIM))
        next_state = MillingWeightState(
            rule_version=state.rule_version,
            step_index=state.step_index + 1,
            weights=(next_weights[0], next_weights[1], next_weights[2], next_weights[3]),
            discarded_stale_batches=state.discarded_stale_batches,
        )
        result = MillingStepResult(
            state=next_state,
            effective_lr=lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            applied_entries=accumulator.active_entries_seen,
            micro_batches_committed=accumulator.micro_batch_count,
        )
        return result, self.empty_grad_accumulator(state.rule_version)

    def reset_for_rule_version(
        self,
        current_state: MillingWeightState,
        pending_accumulator: MicroGradAccumulator,
        new_rule_version: str,
        restored_state: MillingWeightState | None = None,
    ) -> tuple[MillingWeightState, MicroGradAccumulator]:
        """Discards uncommitted stale gradients when switching or rolling back rule versions."""

        discarded = current_state.discarded_stale_batches + pending_accumulator.micro_batch_count
        if restored_state is not None and restored_state.rule_version == new_rule_version:
            isolated_state = MillingWeightState(
                rule_version=new_rule_version,
                step_index=restored_state.step_index,
                weights=restored_state.weights,
                discarded_stale_batches=discarded,
            )
        else:
            isolated_state = MillingWeightState(
                rule_version=new_rule_version,
                step_index=0,
                weights=DEFAULT_INITIAL_WEIGHTS,
                discarded_stale_batches=discarded,
            )
        return isolated_state, self.empty_grad_accumulator(new_rule_version)
