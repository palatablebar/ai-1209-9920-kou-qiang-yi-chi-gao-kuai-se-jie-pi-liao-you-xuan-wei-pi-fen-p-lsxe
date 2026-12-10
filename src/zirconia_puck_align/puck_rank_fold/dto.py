from __future__ import annotations

from dataclasses import dataclass
from typing import Any

QUANTUM_SCALE = 10**15


@dataclass(frozen=True)
class PuckBucketAggregate:
    """Bounded-memory sufficient aggregate for a single (shade_group, puck_id) key."""

    shade_group: str
    puck_id: str
    active_count: int
    score_sum_q: int
    target_sum_q: int
    z_light_sum_q: int
    z_trans_sum_q: int
    delta_e_sum_q: int

    def mean_score(self) -> float:
        return (self.score_sum_q / QUANTUM_SCALE) / self.active_count if self.active_count > 0 else 0.0

    def mean_target(self) -> float:
        return (self.target_sum_q / QUANTUM_SCALE) / self.active_count if self.active_count > 0 else 0.0

    def mean_z_lightness(self) -> float:
        return (self.z_light_sum_q / QUANTUM_SCALE) / self.active_count if self.active_count > 0 else 0.0

    def mean_z_translucency(self) -> float:
        return (self.z_trans_sum_q / QUANTUM_SCALE) / self.active_count if self.active_count > 0 else 0.0

    def mean_delta_e(self) -> float:
        return (self.delta_e_sum_q / QUANTUM_SCALE) / self.active_count if self.active_count > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "shade_group": self.shade_group,
            "puck_id": self.puck_id,
            "active_count": self.active_count,
            "score_sum_q": self.score_sum_q,
            "target_sum_q": self.target_sum_q,
            "z_light_sum_q": self.z_light_sum_q,
            "z_trans_sum_q": self.z_trans_sum_q,
            "delta_e_sum_q": self.delta_e_sum_q,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PuckBucketAggregate:
        return cls(
            shade_group=str(payload["shade_group"]),
            puck_id=str(payload["puck_id"]),
            active_count=int(payload["active_count"]),
            score_sum_q=int(payload["score_sum_q"]),
            target_sum_q=int(payload["target_sum_q"]),
            z_light_sum_q=int(payload["z_light_sum_q"]),
            z_trans_sum_q=int(payload["z_trans_sum_q"]),
            delta_e_sum_q=int(payload["delta_e_sum_q"]),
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
    score_sum_q: int
    target_sum_q: int
    z_light_sum_q: int
    z_trans_sum_q: int
    delta_e_sum_q: int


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
