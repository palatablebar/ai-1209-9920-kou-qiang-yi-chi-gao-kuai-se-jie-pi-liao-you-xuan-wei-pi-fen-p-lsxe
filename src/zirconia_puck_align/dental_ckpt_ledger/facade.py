from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import sqlite3
import time
from typing import Iterator

from ..milling_score_step.dto import MillingWeightState
from .dto import (
    LedgerAuditSummary,
    MillingCheckpoint,
    OptimisticLockError,
    PuckCommitRecord,
    ShadeRuleVersion,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS shade_rule_versions (
    version_id TEXT PRIMARY KEY, rule_name TEXT NOT NULL, temp_scale REAL NOT NULL,
    delta_e_limit REAL NOT NULL, chroma_offset_bias REAL NOT NULL, lr_base REAL NOT NULL,
    is_active INTEGER NOT NULL, lock_seq INTEGER NOT NULL, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS puck_commits (
    commit_key TEXT PRIMARY KEY, batch_id TEXT NOT NULL, rule_version TEXT NOT NULL,
    shard_id TEXT NOT NULL, watermark_ts INTEGER NOT NULL, active_count INTEGER NOT NULL,
    masked_count INTEGER NOT NULL, fenced_count INTEGER NOT NULL, quarantined_count INTEGER NOT NULL,
    fold_digest TEXT NOT NULL, status TEXT NOT NULL, retracted_by TEXT, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS milling_checkpoints (
    ckpt_id TEXT PRIMARY KEY, rule_version TEXT NOT NULL, step_index INTEGER NOT NULL,
    lock_seq INTEGER NOT NULL, weights_json TEXT NOT NULL, fold_snapshot_json TEXT NOT NULL,
    watermark_ts INTEGER NOT NULL, ckpt_digest TEXT NOT NULL, created_at REAL NOT NULL
);
"""


class DentalCheckpointLedger:
    """SQLite WAL ledger with BEGIN IMMEDIATE optimistic locking and idempotent replay."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(_SCHEMA_SQL)
        self.ensure_default_rules()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            yield self._conn
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def ensure_default_rules(self) -> None:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM shade_rule_versions;").fetchone()
        if row is not None and int(row["cnt"]) > 0:
            return
        now = time.time()
        sql = (
            "INSERT OR IGNORE INTO shade_rule_versions "
            "(version_id, rule_name, temp_scale, delta_e_limit, chroma_offset_bias, "
            "lr_base, is_active, lock_seq, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        with self._write_tx() as conn:
            conn.execute(sql, ("vita-v1", "VITA Classical Standard", 1.0, 3.2, 0.0, 0.05, 1, 1, now))
            conn.execute(sql, ("vita-v2", "VITA 3D High-Translucency", 0.85, 2.6, 0.25, 0.035, 0, 1, now))

    def _to_rule(self, r: sqlite3.Row) -> ShadeRuleVersion:
        return ShadeRuleVersion(
            str(r["version_id"]), str(r["rule_name"]), float(r["temp_scale"]),
            float(r["delta_e_limit"]), float(r["chroma_offset_bias"]), float(r["lr_base"]),
            bool(r["is_active"]), int(r["lock_seq"]), float(r["created_at"]),
        )

    def _to_commit(self, r: sqlite3.Row) -> PuckCommitRecord:
        return PuckCommitRecord(
            str(r["commit_key"]), str(r["batch_id"]), str(r["rule_version"]),
            str(r["shard_id"]), int(r["watermark_ts"]), int(r["active_count"]),
            int(r["masked_count"]), int(r["fenced_count"]), int(r["quarantined_count"]),
            str(r["fold_digest"]), str(r["status"]),
            str(r["retracted_by"]) if r["retracted_by"] is not None else None,
            float(r["created_at"]),
        )

    def _to_ckpt(self, r: sqlite3.Row) -> MillingCheckpoint:
        return MillingCheckpoint(
            str(r["ckpt_id"]), str(r["rule_version"]), int(r["step_index"]),
            int(r["lock_seq"]), str(r["weights_json"]), str(r["fold_snapshot_json"]),
            int(r["watermark_ts"]), str(r["ckpt_digest"]), float(r["created_at"]),
        )

    def _save_ckpt(self, conn: sqlite3.Connection, ckpt: MillingCheckpoint) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO milling_checkpoints "
            "(ckpt_id, rule_version, step_index, lock_seq, weights_json, "
            "fold_snapshot_json, watermark_ts, ckpt_digest, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                ckpt.ckpt_id, ckpt.rule_version, ckpt.step_index, ckpt.lock_seq,
                ckpt.weights_json, ckpt.fold_snapshot_json, ckpt.watermark_ts,
                ckpt.ckpt_digest, ckpt.created_at,
            ),
        )

    def register_rule_version(self, rule: ShadeRuleVersion) -> ShadeRuleVersion:
        with self._write_tx() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO shade_rule_versions "
                "(version_id, rule_name, temp_scale, delta_e_limit, chroma_offset_bias, "
                "lr_base, is_active, lock_seq, created_at) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)",
                (
                    rule.version_id, rule.rule_name, rule.temp_scale, rule.delta_e_limit,
                    rule.chroma_offset_bias, rule.lr_base, rule.lock_seq, rule.created_at or time.time(),
                ),
            )
            row = conn.execute("SELECT * FROM shade_rule_versions WHERE version_id = ?;", (rule.version_id,)).fetchone()
            assert row is not None
            return self._to_rule(row)

    def get_active_rule(self) -> ShadeRuleVersion:
        row = self._conn.execute("SELECT * FROM shade_rule_versions WHERE is_active = 1 LIMIT 1;").fetchone()
        if row is None:
            raise RuntimeError("no active shade rule version configured in ledger")
        return self._to_rule(row)

    def list_rule_versions(self) -> list[ShadeRuleVersion]:
        rows = self._conn.execute("SELECT * FROM shade_rule_versions ORDER BY version_id ASC;").fetchall()
        return [self._to_rule(r) for r in rows]

    def build_checkpoint_record(
        self,
        weight_state: MillingWeightState,
        fold_snapshot: dict[str, object],
        watermark_ts: int,
        lock_seq: int,
        ckpt_id: str | None = None,
    ) -> MillingCheckpoint:
        w_json = json.dumps(weight_state.to_checkpoint_dict(), sort_keys=True, separators=(",", ":"))
        f_json = json.dumps(fold_snapshot, sort_keys=True, separators=(",", ":"))
        digest_src = f"{weight_state.rule_version}|{weight_state.step_index}|{lock_seq}|{w_json}|{f_json}"
        digest = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:24]
        return MillingCheckpoint(
            ckpt_id=ckpt_id or f"ckpt-{weight_state.rule_version}-s{weight_state.step_index}-l{lock_seq}",
            rule_version=weight_state.rule_version,
            step_index=weight_state.step_index,
            lock_seq=lock_seq,
            weights_json=w_json,
            fold_snapshot_json=f_json,
            watermark_ts=watermark_ts,
            ckpt_digest=digest,
            created_at=time.time(),
        )

    def commit_puck_batch(
        self,
        commit: PuckCommitRecord,
        checkpoint: MillingCheckpoint,
        expected_lock_seq: int,
    ) -> tuple[bool, PuckCommitRecord, MillingCheckpoint]:
        """Commits batch and checkpoint atomically with optimistic lock and idempotent replay."""

        now = time.time()
        with self._write_tx() as conn:
            existing = conn.execute("SELECT * FROM puck_commits WHERE commit_key = ?;", (commit.commit_key,)).fetchone()
            if existing is not None:
                latest_row = conn.execute(
                    "SELECT * FROM milling_checkpoints WHERE rule_version = ? ORDER BY lock_seq DESC, step_index DESC LIMIT 1;",
                    (existing["rule_version"],),
                ).fetchone()
                return True, self._to_commit(existing), (self._to_ckpt(latest_row) if latest_row else checkpoint)

            active = conn.execute("SELECT * FROM shade_rule_versions WHERE is_active = 1 LIMIT 1;").fetchone()
            if active is None:
                raise RuntimeError("active shade rule missing")
            if str(active["version_id"]) != commit.rule_version or int(active["lock_seq"]) != expected_lock_seq:
                raise OptimisticLockError(
                    f"commit conflict: expected ({commit.rule_version}, {expected_lock_seq}), "
                    f"active ({active['version_id']}, {active['lock_seq']})"
                )

            next_seq = expected_lock_seq + 1
            conn.execute("UPDATE shade_rule_versions SET lock_seq = ? WHERE version_id = ?;", (next_seq, commit.rule_version))
            created_ts = commit.created_at or now
            conn.execute(
                "INSERT INTO puck_commits (commit_key, batch_id, rule_version, shard_id, watermark_ts, "
                "active_count, masked_count, fenced_count, quarantined_count, fold_digest, status, retracted_by, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'COMMITTED', NULL, ?)",
                (
                    commit.commit_key, commit.batch_id, commit.rule_version, commit.shard_id,
                    commit.watermark_ts, commit.active_count, commit.masked_count, commit.fenced_count,
                    commit.quarantined_count, commit.fold_digest, created_ts,
                ),
            )
            persisted = MillingCheckpoint(
                f"ckpt-{checkpoint.rule_version}-s{checkpoint.step_index}-l{next_seq}",
                checkpoint.rule_version, checkpoint.step_index, next_seq,
                checkpoint.weights_json, checkpoint.fold_snapshot_json,
                checkpoint.watermark_ts, checkpoint.ckpt_digest, checkpoint.created_at or now,
            )
            self._save_ckpt(conn, persisted)
            saved = PuckCommitRecord(
                commit.commit_key, commit.batch_id, commit.rule_version, commit.shard_id,
                commit.watermark_ts, commit.active_count, commit.masked_count, commit.fenced_count,
                commit.quarantined_count, commit.fold_digest, "COMMITTED", None, created_ts,
            )
            return False, saved, persisted

    def record_retraction(
        self,
        commit_key: str,
        retraction_id: str,
        checkpoint: MillingCheckpoint,
        expected_lock_seq: int,
    ) -> tuple[bool, MillingCheckpoint]:
        """Marks an earlier batch commit as RETRACTED and saves reconciled checkpoint."""

        with self._write_tx() as conn:
            row = conn.execute("SELECT * FROM puck_commits WHERE commit_key = ?;", (commit_key,)).fetchone()
            if row is None:
                raise KeyError(f"commit_key not found: {commit_key}")
            if str(row["status"]) == "RETRACTED":
                latest = conn.execute(
                    "SELECT * FROM milling_checkpoints WHERE rule_version = ? ORDER BY lock_seq DESC LIMIT 1;",
                    (row["rule_version"],),
                ).fetchone()
                return True, self._to_ckpt(latest) if latest is not None else checkpoint

            active = conn.execute("SELECT * FROM shade_rule_versions WHERE is_active = 1 LIMIT 1;").fetchone()
            if active is None or int(active["lock_seq"]) != expected_lock_seq:
                raise OptimisticLockError("optimistic lock conflict during retraction")

            next_seq = expected_lock_seq + 1
            conn.execute("UPDATE shade_rule_versions SET lock_seq = ? WHERE version_id = ?;", (next_seq, active["version_id"]))
            conn.execute(
                "UPDATE puck_commits SET status = 'RETRACTED', retracted_by = ? WHERE commit_key = ?;",
                (retraction_id, commit_key),
            )
            persisted = MillingCheckpoint(
                f"ckpt-retract-{checkpoint.rule_version}-l{next_seq}",
                checkpoint.rule_version, checkpoint.step_index, next_seq,
                checkpoint.weights_json, checkpoint.fold_snapshot_json,
                checkpoint.watermark_ts, checkpoint.ckpt_digest, time.time(),
            )
            self._save_ckpt(conn, persisted)
            return False, persisted

    def rollback_rule_version(
        self,
        target_version: str,
        expected_lock_seq: int,
    ) -> tuple[ShadeRuleVersion, MillingCheckpoint | None]:
        """Switches or rolls back active rule version under optimistic lock control."""

        with self._write_tx() as conn:
            active = conn.execute("SELECT * FROM shade_rule_versions WHERE is_active = 1 LIMIT 1;").fetchone()
            if active is None:
                raise RuntimeError("no active shade rule version")
            if int(active["lock_seq"]) != expected_lock_seq:
                raise OptimisticLockError(
                    f"rollback lock conflict: expected {expected_lock_seq}, actual {active['lock_seq']}"
                )
            target = conn.execute("SELECT * FROM shade_rule_versions WHERE version_id = ?;", (target_version,)).fetchone()
            if target is None:
                raise KeyError(f"unknown shade rule version: {target_version}")

            next_seq = max(int(active["lock_seq"]), int(target["lock_seq"])) + 1
            conn.execute("UPDATE shade_rule_versions SET is_active = 0;")
            conn.execute("UPDATE shade_rule_versions SET is_active = 1, lock_seq = ? WHERE version_id = ?;", (next_seq, target_version))
            updated = conn.execute("SELECT * FROM shade_rule_versions WHERE version_id = ?;", (target_version,)).fetchone()
            ckpt = conn.execute(
                "SELECT * FROM milling_checkpoints WHERE rule_version = ? ORDER BY lock_seq DESC, step_index DESC LIMIT 1;",
                (target_version,),
            ).fetchone()
            assert updated is not None
            return self._to_rule(updated), (self._to_ckpt(ckpt) if ckpt is not None else None)

    def get_latest_checkpoint(self, rule_version: str | None = None) -> MillingCheckpoint | None:
        if rule_version is None:
            row = self._conn.execute("SELECT * FROM milling_checkpoints ORDER BY lock_seq DESC, created_at DESC LIMIT 1;").fetchone()
        else:
            row = self._conn.execute(
                "SELECT * FROM milling_checkpoints WHERE rule_version = ? ORDER BY lock_seq DESC, step_index DESC LIMIT 1;",
                (rule_version,),
            ).fetchone()
        return self._to_ckpt(row) if row is not None else None

    def get_audit_summary(self, limit: int = 25) -> LedgerAuditSummary:
        active = self.get_active_rule()
        rules = tuple(self.list_rule_versions())
        commits = self._conn.execute(
            "SELECT * FROM puck_commits ORDER BY created_at DESC, commit_key DESC LIMIT ?;", (limit,)
        ).fetchall()
        counts = self._conn.execute(
            "SELECT COUNT(*) AS total_c, SUM(CASE WHEN status = 'RETRACTED' THEN 1 ELSE 0 END) AS retracted_c FROM puck_commits;"
        ).fetchone()
        ckpt_cnt = self._conn.execute("SELECT COUNT(*) AS cnt FROM milling_checkpoints;").fetchone()
        return LedgerAuditSummary(
            active_rule=active,
            rule_versions=rules,
            recent_commits=tuple(self._to_commit(r) for r in commits),
            total_commits=int(counts["total_c"]) if counts is not None else 0,
            retracted_commits=int(counts["retracted_c"] or 0) if counts is not None else 0,
            total_checkpoints=int(ckpt_cnt["cnt"]) if ckpt_cnt is not None else 0,
            latest_checkpoint=self.get_latest_checkpoint(active.version_id),
        )

    def close(self) -> None:
        self._conn.close()
