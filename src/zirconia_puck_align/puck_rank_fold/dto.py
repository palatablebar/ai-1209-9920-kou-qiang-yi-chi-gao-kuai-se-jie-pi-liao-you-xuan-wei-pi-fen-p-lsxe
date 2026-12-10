from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..selection_policy import (
    DEFAULT_CHROMA_COEFF,
    DEFAULT_LIGHTNESS_COEFF,
    DEFAULT_TRANSLUCENCY_COEFF,
)

QUANTUM_SCALE = 10**15

# Fixed selection coefficients used before any milling feedback is available. They
# reproduce the original composite formula exactly, so a fresh system ranks identically
# to the legacy engine; learned feedback only perturbs them around these anchors.
__all__ = [
    "QUANTUM_SCALE",
    "DEFAULT_CHROMA_COEFF",
    "DEFAULT_LIGHTNESS_COEFF",
    "DEFAULT_TRANSLUCENCY_COEFF",
]


@dataclass(frozen=True)
class PuckBucketAggregate:
    """Bounded-memory sufficient aggregate for a single (shade_group, puck_id) key.

    The bucket retains raw telemetry sums alongside the per-record standardized z
    sums. Holding the raw sums lets the engine re-derive z-scores against the global
    cumulative shade moments at summary time, which is what makes split/streaming
    ingestion converge to exactly the full-batch ranking without keeping histories.
    """

    shade_group: str
    puck_id: str
    active_count: int
    rank_sum_q: int
    chroma_sum_q: int
    target_sum_q: int
    z_light_sum_q: int
    z_trans_sum_q: int
    delta_e_sum_q: int
    raw_light_sum_q: int = 0
    raw_trans_sum_q: int = 0

    def _mean(self, total_q: int) -> float:
        return (total_q / QUANTUM_SCALE) / self.active_count if self.active_count > 0 else 0.0

    def mean_rank(self) -> float:
        return self._mean(self.rank_sum_q)

    def mean_chroma(self) -> float:
        return self._mean(self.chroma_sum_q)

    def mean_target(self) -> float:
        return self._mean(self.target_sum_q)

    def mean_z_lightness(self) -> float:
        return self._mean(self.z_light_sum_q)

    def mean_z_translucency(self) -> float:
        return self._mean(self.z_trans_sum_q)

    def mean_delta_e(self) -> float:
        return self._mean(self.delta_e_sum_q)

    def mean_raw_lightness(self) -> float:
        return self._mean(self.raw_light_sum_q)

    def mean_raw_translucency(self) -> float:
        return self._mean(self.raw_trans_sum_q)

    def mean_score(
        self,
        coeff_lightness: float = DEFAULT_LIGHTNESS_COEFF,
        coeff_translucency: float = DEFAULT_TRANSLUCENCY_COEFF,
        coeff_chroma: float = DEFAULT_CHROMA_COEFF,
        z_light_override: float | None = None,
        z_trans_override: float | None = None,
    ) -> float:
        """Adapted composite mean; overrides inject globally re-standardized z-scores."""

        z_l = self.mean_z_lightness() if z_light_override is None else z_light_override
        z_t = self.mean_z_translucency() if z_trans_override is None else z_trans_override
        return (
            self.mean_rank()
            + coeff_lightness * z_l
            + coeff_translucency * z_t
            - coeff_chroma * self.mean_chroma()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "shade_group": self.shade_group,
            "puck_id": self.puck_id,
            "active_count": self.active_count,
            "rank_sum_q": self.rank_sum_q,
            "chroma_sum_q": self.chroma_sum_q,
            "target_sum_q": self.target_sum_q,
            "z_light_sum_q": self.z_light_sum_q,
            "z_trans_sum_q": self.z_trans_sum_q,
            "delta_e_sum_q": self.delta_e_sum_q,
            "raw_light_sum_q": self.raw_light_sum_q,
            "raw_trans_sum_q": self.raw_trans_sum_q,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PuckBucketAggregate":
        # Tolerate legacy snapshots that only stored the composite score sum.
        legacy_score_q = int(payload.get("score_sum_q", 0))
        return cls(
            shade_group=str(payload["shade_group"]),
            puck_id=str(payload["puck_id"]),
            active_count=int(payload["active_count"]),
            rank_sum_q=int(payload.get("rank_sum_q", legacy_score_q)),
            chroma_sum_q=int(payload.get("chroma_sum_q", 0)),
            target_sum_q=int(payload["target_sum_q"]),
            z_light_sum_q=int(payload["z_light_sum_q"]),
            z_trans_sum_q=int(payload["z_trans_sum_q"]),
            delta_e_sum_q=int(payload["delta_e_sum_q"]),
            raw_light_sum_q=int(payload.get("raw_light_sum_q", 0)),
            raw_trans_sum_q=int(payload.get("raw_trans_sum_q", 0)),
        )


@dataclass(frozen=True)
class RankFoldAccumulator:
    """Version-tagged shard/micro-batch fold state with O(unique_pucks) footprint."""

    rule_version: str
    buckets: dict[tuple[str, str], PuckBucketAggregate]
    total_active_count: int
    retracted_ids: frozenset[str] = frozenset()


@dataclass(frozen=True)
class RetractionNotice:
    """Idempotent retraction request for late-detected defective zirconia blanks."""

    retraction_id: str
    rule_version: str
    shade_group: str
    puck_id: str
    retracted_count: int
    rank_sum_q: int
    chroma_sum_q: int
    target_sum_q: int
    z_light_sum_q: int
    z_trans_sum_q: int
    delta_e_sum_q: int
    raw_light_sum_q: int = 0
    raw_trans_sum_q: int = 0


@dataclass(frozen=True)
class RankedPuckEntry:
    """Final ranked puck projection emitted from a canonical fold summary."""

    rank_pos: int
    shade_group: str
    puck_id: str
    active_count: int
    mean_score: float
    mean_target: float
    mean_z_lightness: float
    mean_z_translucency: float
    mean_delta_e: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank_pos": self.rank_pos,
            "shade_group": self.shade_group,
            "puck_id": self.puck_id,
            "active_count": self.active_count,
            "mean_score": round(self.mean_score, 12),
            "mean_target": round(self.mean_target, 12),
            "mean_z_lightness": round(self.mean_z_lightness, 12),
            "mean_z_translucency": round(self.mean_z_translucency, 12),
            "mean_delta_e": round(self.mean_delta_e, 12),
        }


@dataclass(frozen=True)
class FoldRankingSummary:
    """Canonical ranking table and deterministic cryptographic digest."""

    rule_version: str
    ranked_pucks: tuple[RankedPuckEntry, ...]
    total_active_count: int
    bucket_count: int
    fold_digest: str
