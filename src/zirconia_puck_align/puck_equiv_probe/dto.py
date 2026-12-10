from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParityCaseResult:
    """Numerical equivalence telemetry comparing an execution mode against full-batch baseline."""

    mode_name: str
    max_score_delta: float
    max_weight_delta: float
    max_param_delta: float
    digest_match: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode_name": self.mode_name,
            "max_score_delta": self.max_score_delta,
            "max_weight_delta": self.max_weight_delta,
            "max_param_delta": self.max_param_delta,
            "digest_match": self.digest_match,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class FiveModeParityReport:
    """Aggregated report covering single, micro-batch, full, shuffled, sharded, and padded modes."""

    rule_version: str
    baseline_digest: str
    cases: tuple[ParityCaseResult, ...]
    overall_max_delta: float
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "baseline_digest": self.baseline_digest,
            "overall_max_delta": self.overall_max_delta,
            "all_passed": self.all_passed,
            "cases": [c.to_dict() for c in self.cases],
        }


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Streaming throughput, P95 latency, and tracemalloc O(N) peak memory benchmark."""

    total_items: int
    batch_count: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    bytes_per_item: float
    scaling_ratio_2n_over_n: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_items": self.total_items,
            "batch_count": self.batch_count,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 3),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "bytes_per_item": round(self.bytes_per_item, 2),
            "scaling_ratio_2n_over_n": round(self.scaling_ratio_2n_over_n, 3),
        }


@dataclass(frozen=True)
class FaultReplayCase:
    """Outcome of a single fault-injection replay scenario."""

    fault_name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "fault_name": self.fault_name,
            "passed": self.passed,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Combined five-mode parity and fault-replay verification report."""

    parity_report: FiveModeParityReport
    fault_cases: tuple[FaultReplayCase, ...]
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "parity_report": self.parity_report.to_dict(),
            "fault_cases": [c.to_dict() for c in self.fault_cases],
        }
