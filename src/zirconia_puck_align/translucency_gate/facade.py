from __future__ import annotations

import math
from typing import Sequence

from ..puck_rank_fold.dto import FoldRankingSummary, RankedPuckEntry
from .dto import (
    GateWeightEntry,
    QuarantinedPuck,
    TranslucencyGateConfig,
    TranslucencyGateReport,
)


def _compensated_total(values: Sequence[float]) -> float:
    total = 0.0
    comp = 0.0
    for val in values:
        nxt = total + val
        if abs(total) >= abs(val):
            comp += (total - nxt) + val
        else:
            comp += (val - nxt) + total
        total = nxt
    return total + comp


class TranslucencyGate:
    """Monitors chroma/translucency drift and computes overflow/underflow-safe ranking weights."""

    def _quarantine_reason(
        self,
        entry: RankedPuckEntry,
        config: TranslucencyGateConfig,
    ) -> str | None:
        metrics = (
            entry.mean_score,
            entry.mean_delta_e,
            entry.mean_z_lightness,
            entry.mean_z_translucency,
            entry.mean_target,
        )
        if any(not math.isfinite(v) for v in metrics):
            return "non_finite_metric"
        if entry.mean_delta_e > config.delta_e_limit:
            return "delta_e_drift"
        if abs(entry.mean_z_translucency) > config.translucency_z_limit:
            return "translucency_z_drift"
        return None

    def normalize_safe_weights(
        self,
        keyed_scores: Sequence[tuple[tuple[str, str], float]],
        temp_scale: float = 1.0,
        underflow_exp_floor: float = -700.0,
    ) -> tuple[dict[tuple[str, str], float], float]:
        """Computes shifted-max exponential weights safe under extreme +/- magnitudes."""

        if not keyed_scores:
            return {}, 0.0
        safe_temp = max(temp_scale, 1e-6)
        canonical = sorted(keyed_scores, key=lambda pair: pair[0])
        scaled_pairs = [(key, score / safe_temp) for key, score in canonical]
        max_scaled = max(val for _, val in scaled_pairs)

        exp_pairs: list[tuple[tuple[str, str], float]] = []
        for key, scaled in scaled_pairs:
            shifted = scaled - max_scaled
            bounded = max(shifted, underflow_exp_floor)
            exp_pairs.append((key, math.exp(bounded)))

        denom = _compensated_total([val for _, val in exp_pairs])
        if denom <= 0.0 or not math.isfinite(denom):
            uniform = 1.0 / len(exp_pairs)
            return {key: uniform for key, _ in exp_pairs}, max_scaled

        weights = {key: val / denom for key, val in exp_pairs}
        return weights, max_scaled

    def evaluate_puck_buckets(
        self,
        summary: FoldRankingSummary,
        config: TranslucencyGateConfig | None = None,
    ) -> TranslucencyGateReport:
        cfg = config or TranslucencyGateConfig(rule_version=summary.rule_version)
        if summary.rule_version != cfg.rule_version:
            raise ValueError(
                f"gate config version {cfg.rule_version} != fold summary version {summary.rule_version}"
            )

        canonical_entries = sorted(
            (e for e in summary.ranked_pucks if e.active_count > 0),
            key=lambda e: (e.shade_group, e.puck_id),
        )

        eligible: list[RankedPuckEntry] = []
        quarantined_map: dict[tuple[str, str], QuarantinedPuck] = {}
        for item in canonical_entries:
            reason = self._quarantine_reason(item, cfg)
            if reason is not None:
                quarantined_map[(item.shade_group, item.puck_id)] = QuarantinedPuck(
                    shade_group=item.shade_group,
                    puck_id=item.puck_id,
                    mean_delta_e=item.mean_delta_e,
                    mean_z_translucency=item.mean_z_translucency,
                    reason=reason,
                )
            else:
                eligible.append(item)

        keyed_scores = [
            ((e.shade_group, e.puck_id), e.mean_score * cfg.shard_reputation_factor)
            for e in eligible
        ]
        weight_map, max_scaled = self.normalize_safe_weights(
            keyed_scores,
            temp_scale=cfg.temp_scale,
            underflow_exp_floor=cfg.underflow_exp_floor,
        )

        gate_entries: list[GateWeightEntry] = []
        for item in canonical_entries:
            key = (item.shade_group, item.puck_id)
            is_quarantined = key in quarantined_map
            weight = 0.0 if is_quarantined else weight_map.get(key, 0.0)
            gate_entries.append(
                GateWeightEntry(
                    shade_group=item.shade_group,
                    puck_id=item.puck_id,
                    raw_mean_score=item.mean_score,
                    normalized_weight=weight,
                    is_quarantined=is_quarantined,
                    active_count=item.active_count,
                    mean_target=item.mean_target,
                    mean_z_lightness=item.mean_z_lightness,
                    mean_z_translucency=item.mean_z_translucency,
                )
            )

        total_w = _compensated_total([e.normalized_weight for e in gate_entries])
        quarantined_list = tuple(quarantined_map[k] for k in sorted(quarantined_map))

        return TranslucencyGateReport(
            rule_version=cfg.rule_version,
            entries=tuple(gate_entries),
            quarantined=quarantined_list,
            max_scaled_logit=max_scaled,
            weight_sum=total_w,
            active_puck_count=len(eligible),
        )
