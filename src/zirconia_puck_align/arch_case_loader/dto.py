from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PuckCandidate:
    """Single candidate zirconia puck blank associated with a dental arch case."""

    case_id: str
    puck_id: str
    shade_group: str
    tooth_site: str
    thickness_mm: float
    lightness_l: float
    chroma_a: float
    chroma_b: float
    translucency_pct: float
    delta_e: float
    raw_rank_score: float
    milling_fit_target: float
    event_ts: int
    revision_seq: int = 0
    shard_id: str = "mill-s0"
    is_scrapped: bool = False
    is_padding: bool = False
    packing_group: str = "default"

    def canonical_key(self) -> tuple[str, str, str, int, int]:
        return (
            self.case_id,
            self.shade_group,
            self.puck_id,
            self.event_ts,
            self.revision_seq,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "puck_id": self.puck_id,
            "shade_group": self.shade_group,
            "tooth_site": self.tooth_site,
            "thickness_mm": self.thickness_mm,
            "lightness_l": self.lightness_l,
            "chroma_a": self.chroma_a,
            "chroma_b": self.chroma_b,
            "translucency_pct": self.translucency_pct,
            "delta_e": self.delta_e,
            "raw_rank_score": self.raw_rank_score,
            "milling_fit_target": self.milling_fit_target,
            "event_ts": self.event_ts,
            "revision_seq": self.revision_seq,
            "shard_id": self.shard_id,
            "is_scrapped": self.is_scrapped,
            "is_padding": self.is_padding,
            "packing_group": self.packing_group,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PuckCandidate:
        return cls(
            case_id=str(payload["case_id"]),
            puck_id=str(payload["puck_id"]),
            shade_group=str(payload["shade_group"]),
            tooth_site=str(payload.get("tooth_site", "FDI-11")),
            thickness_mm=float(payload.get("thickness_mm", 16.0)),
            lightness_l=float(payload["lightness_l"]),
            chroma_a=float(payload.get("chroma_a", 1.2)),
            chroma_b=float(payload.get("chroma_b", 12.4)),
            translucency_pct=float(payload["translucency_pct"]),
            delta_e=float(payload.get("delta_e", 0.8)),
            raw_rank_score=float(payload["raw_rank_score"]),
            milling_fit_target=float(payload.get("milling_fit_target", 0.75)),
            event_ts=int(payload["event_ts"]),
            revision_seq=int(payload.get("revision_seq", 0)),
            shard_id=str(payload.get("shard_id", "mill-s0")),
            is_scrapped=bool(payload.get("is_scrapped", False)),
            is_padding=bool(payload.get("is_padding", False)),
            packing_group=str(payload.get("packing_group", "default")),
        )


@dataclass(frozen=True)
class LoaderPolicy:
    """Causal watermark fence and blank-masking configuration."""

    watermark_ts: int
    min_thickness_mm: float = 10.0
    max_thickness_mm: float = 30.0
    sentinel_threshold: float = -900.0
    strict_canonical_order: bool = True
    allow_packing_groups: tuple[str, ...] = ("default",)


@dataclass(frozen=True)
class ArchCaseBatch:
    """Raw candidate batch submitted from dental CAD/CAM nesting queues."""

    batch_id: str
    commit_key: str
    shard_id: str
    watermark_ts: int
    candidates: tuple[PuckCandidate, ...]


@dataclass(frozen=True)
class FilteredBatchResult:
    """Canonicalized active candidate stream with watermark and mask telemetry."""

    batch_id: str
    commit_key: str
    shard_id: str
    watermark_ts: int
    active_candidates: tuple[PuckCandidate, ...]
    masked_count: int
    future_fenced_count: int
    total_received: int
    fenced_ids: tuple[str, ...]
    masked_ids: tuple[str, ...]
