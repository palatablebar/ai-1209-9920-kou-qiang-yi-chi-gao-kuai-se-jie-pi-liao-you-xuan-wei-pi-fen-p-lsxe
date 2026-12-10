from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from ..selection_policy import (
    DEFAULT_CHROMA_COEFF,
    DEFAULT_LIGHTNESS_COEFF,
    DEFAULT_TRANSLUCENCY_COEFF,
)

__all__ = [
    "DEFAULT_CHROMA_COEFF",
    "DEFAULT_LIGHTNESS_COEFF",
    "DEFAULT_TRANSLUCENCY_COEFF",
]

GRAD_QUANTUM_SCALE = 10**15
FEATURE_DIM = 4


@dataclass(frozen=True)
class StepScheduleConfig:
    """Optimizer step schedule, gradient norm clipping, and version policy."""

    rule_version: str = "vita-v1"
    lr_base: float = 0.05
    decay_rate: float = 0.08
    min_lr: float = 0.002
    max_grad_norm: float = 1.5
    l2_reg: float = 1e-4


@dataclass(frozen=True)
class MillingWeightState:
    """Version-scoped milling adaptation weight vector."""

    rule_version: str
    step_index: int
    weights: tuple[float, float, float, float]
    discarded_stale_batches: int = 0

    def weight_digest(self) -> str:
        payload = {
            "v": self.rule_version,
            "s": self.step_index,
            "w": [f"{val:.11f}" for val in self.weights],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:24]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "step_index": self.step_index,
            "weights": [round(v, 12) for v in self.weights],
            "discarded_stale_batches": self.discarded_stale_batches,
            "weight_digest": self.weight_digest(),
        }

    def to_checkpoint_dict(self) -> dict[str, Any]:
        """Full-precision serialization used inside durable checkpoints so a
        restart restores bit-identical weights and ranking digests."""

        return {
            "rule_version": self.rule_version,
            "step_index": self.step_index,
            "weights": list(self.weights),
            "discarded_stale_batches": self.discarded_stale_batches,
            "weight_digest": self.weight_digest(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> MillingWeightState:
        raw_w = payload.get("weights", [0.25, 0.15, 0.15, 0.25])
        vec = tuple(float(raw_w[i]) for i in range(FEATURE_DIM))
        return cls(
            rule_version=str(payload["rule_version"]),
            step_index=int(payload.get("step_index", 0)),
            weights=(vec[0], vec[1], vec[2], vec[3]),
            discarded_stale_batches=int(payload.get("discarded_stale_batches", 0)),
        )


@dataclass(frozen=True)
class MicroGradAccumulator:
    """Uncommitted fixed-point gradient accumulator isolated by rule version."""

    rule_version: str
    grad_sums_q: tuple[int, int, int, int]
    weight_sum_q: int
    micro_batch_count: int
    active_entries_seen: int


@dataclass(frozen=True)
class MillingStepResult:
    """Outcome of committing accumulated micro-batch gradients into weight state."""

    state: MillingWeightState
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    applied_entries: int
    micro_batches_committed: int
