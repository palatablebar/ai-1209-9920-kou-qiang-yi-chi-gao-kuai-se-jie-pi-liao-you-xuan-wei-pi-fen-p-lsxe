from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ShadeAlignConfig:
    """Configuration for high-baseline shade feature centering and variance guards."""

    rule_version: str = "vita-v1"
    chroma_offset_bias: float = 0.0
    var_floor: float = 1e-12
    z_clip_limit: float = 12.0
    # Empirical-Bayes shrinkage strength toward the cross-shade pooled variance.
    # 0.0 preserves the original strict per-shade behavior; >0 stabilizes rare buckets.
    variance_shrinkage_kappa: float = 0.0
    # Minimum active samples required before a bucket's own variance is trusted on its own.
    min_bucket_samples: int = 1
    # When a bucket has no splittable variance at all, borrow the pooled *variance only*
    # (never another shade's mean) so rare-shade pucks stay distinguishable.
    borrow_pooled_variance_floor: bool = False


@dataclass(frozen=True)
class ChromaMomentState:
    """Shifted-anchor sufficient statistics for a single shade bucket."""

    shade_group: str
    count: int
    anchor_l: float
    anchor_t: float
    mean_delta_l: float
    m2_l: float
    mean_delta_t: float
    m2_t: float
    rule_version: str = "vita-v1"

    def mean_l(self) -> float:
        return self.anchor_l + self.mean_delta_l if self.count > 0 else 0.0

    def variance_l(self) -> float:
        return max(0.0, self.m2_l / self.count) if self.count > 0 else 0.0

    def mean_t(self) -> float:
        return self.anchor_t + self.mean_delta_t if self.count > 0 else 0.0

    def variance_t(self) -> float:
        return max(0.0, self.m2_t / self.count) if self.count > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "shade_group": self.shade_group,
            "count": self.count,
            "anchor_l": self.anchor_l,
            "anchor_t": self.anchor_t,
            "mean_delta_l": self.mean_delta_l,
            "m2_l": self.m2_l,
            "mean_delta_t": self.mean_delta_t,
            "m2_t": self.m2_t,
            "rule_version": self.rule_version,
        }


@dataclass(frozen=True)
class AlignedPuckFeature:
    """Normalized candidate feature emitted after shade centering and variance protection."""

    candidate_key: tuple[str, str, str, int, int]
    case_id: str
    puck_id: str
    shade_group: str
    z_lightness: float
    z_translucency: float
    chroma_distance: float
    composite_fit_score: float
    raw_rank_score: float
    delta_e: float
    milling_fit_target: float
    rule_version: str
    bucket_status: str
    # Raw telemetry carried downstream so streaming folds can re-standardize against
    # the global cumulative moments without retaining unbounded per-record history.
    raw_lightness: float = 0.0
    raw_translucency: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "puck_id": self.puck_id,
            "shade_group": self.shade_group,
            "z_lightness": self.z_lightness,
            "z_translucency": self.z_translucency,
            "chroma_distance": self.chroma_distance,
            "composite_fit_score": self.composite_fit_score,
            "raw_rank_score": self.raw_rank_score,
            "delta_e": self.delta_e,
            "milling_fit_target": self.milling_fit_target,
            "rule_version": self.rule_version,
            "bucket_status": self.bucket_status,
            "raw_lightness": self.raw_lightness,
            "raw_translucency": self.raw_translucency,
        }


@dataclass(frozen=True)
class ChromaBucketReport:
    """Aggregated shade alignment output across all active and empty shade buckets."""

    rule_version: str
    moment_states: dict[str, ChromaMomentState]
    aligned_features: tuple[AlignedPuckFeature, ...]
    empty_buckets: tuple[str, ...]
    zero_var_buckets: tuple[str, ...]
