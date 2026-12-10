from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class OptimisticLockError(RuntimeError):
    """Raised when a concurrent transaction modifies the active shade rule lock sequence."""


@dataclass(frozen=True)
class ShadeRuleVersion:
    """Versioned shade-guide rule configuration propagated across alignment and milling stages."""

    version_id: str
    rule_name: str
    temp_scale: float
    delta_e_limit: float
    chroma_offset_bias: float
    lr_base: float
    is_active: bool
    lock_seq: int
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "rule_name": self.rule_name,
            "temp_scale": self.temp_scale,
            "delta_e_limit": self.delta_e_limit,
            "chroma_offset_bias": self.chroma_offset_bias,
            "lr_base": self.lr_base,
            "is_active": self.is_active,
            "lock_seq": self.lock_seq,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class PuckCommitRecord:
    """Idempotent ledger entry for a committed or retracted candidate puck batch."""

    commit_key: str
    batch_id: str
    rule_version: str
    shard_id: str
    watermark_ts: int
    active_count: int
    masked_count: int
    fenced_count: int
    quarantined_count: int
    fold_digest: str
    status: str = "COMMITTED"
    retracted_by: str | None = None
    created_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "commit_key": self.commit_key,
            "batch_id": self.batch_id,
            "rule_version": self.rule_version,
            "shard_id": self.shard_id,
            "watermark_ts": self.watermark_ts,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "fenced_count": self.fenced_count,
            "quarantined_count": self.quarantined_count,
            "fold_digest": self.fold_digest,
            "status": self.status,
            "retracted_by": self.retracted_by,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class MillingCheckpoint:
    """Persisted checkpoint snapshot of milling weights and fold accumulator state."""

    ckpt_id: str
    rule_version: str
    step_index: int
    lock_seq: int
    weights_json: str
    fold_snapshot_json: str
    watermark_ts: int
    ckpt_digest: str
    created_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ckpt_id": self.ckpt_id,
            "rule_version": self.rule_version,
            "step_index": self.step_index,
            "lock_seq": self.lock_seq,
            "watermark_ts": self.watermark_ts,
            "ckpt_digest": self.ckpt_digest,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class LedgerAuditSummary:
    """Structured audit report across rules, commits, retractions, and checkpoints."""

    active_rule: ShadeRuleVersion
    rule_versions: tuple[ShadeRuleVersion, ...]
    recent_commits: tuple[PuckCommitRecord, ...]
    total_commits: int
    retracted_commits: int
    total_checkpoints: int
    latest_checkpoint: MillingCheckpoint | None
