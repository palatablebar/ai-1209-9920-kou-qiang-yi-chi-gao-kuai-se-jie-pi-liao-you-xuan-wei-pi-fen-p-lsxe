from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TranslucencyGateConfig:
    """Threshold and temperature settings for translucency drift gating and safe weighting."""

    rule_version: str = "vita-v1"
    temp_scale: float = 1.0
    delta_e_limit: float = 3.2
    translucency_z_limit: float = 4.5
    underflow_exp_floor: float = -700.0
    shard_reputation_factor: float = 1.0


@dataclass(frozen=True)
class QuarantinedPuck:
    """Outlier puck blank isolated due to excessive chroma or translucency drift."""

    shade_group: str
    puck_id: str
    mean_delta_e: float
    mean_z_translucency: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "shade_group": self.shade_group,
            "puck_id": self.puck_id,
            "mean_delta_e": round(self.mean_delta_e, 8),
            "mean_z_translucency": round(self.mean_z_translucency, 8),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GateWeightEntry:
    """Normalized selection weight emitted for a single candidate puck bucket."""

    shade_group: str
    puck_id: str
    raw_mean_score: float
    normalized_weight: float
    is_quarantined: bool
    active_count: int
    mean_target: float
    mean_z_lightness: float
    mean_z_translucency: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "shade_group": self.shade_group,
            "puck_id": self.puck_id,
            "raw_mean_score": round(self.raw_mean_score, 12),
            "normalized_weight": round(self.normalized_weight, 12),
            "is_quarantined": self.is_quarantined,
            "active_count": self.active_count,
        }


@dataclass(frozen=True)
class TranslucencyGateReport:
    """Complete gating output with overflow-safe weights and quarantined anomalies."""

    rule_version: str
    entries: tuple[GateWeightEntry, ...]
    quarantined: tuple[QuarantinedPuck, ...]
    max_scaled_logit: float
    weight_sum: float
    active_puck_count: int
