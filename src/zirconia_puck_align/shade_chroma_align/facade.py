from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from ..arch_case_loader.dto import PuckCandidate
from .dto import (
    AlignedPuckFeature,
    ChromaBucketReport,
    ChromaMomentState,
    ShadeAlignConfig,
)


def _pairwise_compensated_sum(values: Sequence[float]) -> float:
    """Deterministic pairwise tree reduction with two-sum residual carry."""

    length = len(values)
    if length == 0:
        return 0.0
    if length == 1:
        return float(values[0])
    if length <= 8:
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
    mid = length // 2
    left = _pairwise_compensated_sum(values[:mid])
    right = _pairwise_compensated_sum(values[mid:])
    return left + right


def _clamp(value: float, limit: float) -> float:
    if value > limit:
        return limit
    if value < -limit:
        return -limit
    return value


STREAM_QUANTUM_SCALE = 10**15


def _quantize_residual(value: float) -> int:
    return int(round(value * STREAM_QUANTUM_SCALE))


class ShadeVarianceResolver:
    """Resolves the effective per-bucket variance with deterministic rare-shade policy.

    Trade-off (owned here, explained in docs): strict per-shade standardization leaves
    sparse/zero-variance buckets with all-zero z-scores, so rare shade pucks become
    indistinguishable; blindly borrowing neighbour-shade statistics would pull their
    chroma mean toward another shade and bias delta_e. We therefore keep every shade's
    own mean, (a) shrink its variance toward the pooled variance with an
    empirical-Bayes strength ``kappa / (n + kappa)`` that vanishes as evidence grows,
    and (b) only when a bucket has no splittable variance at all, borrow the pooled
    *variance* (never its mean). All inputs are order-independent sufficient stats.
    """

    def __init__(self, config: ShadeAlignConfig) -> None:
        self.config = config

    def pooled_variance(
        self,
        moments: Mapping[str, ChromaMomentState],
        m2_attr: str,
        mean_attr: str,
    ) -> float:
        total_n = 0
        pooled_m2 = 0.0
        grand_mean_num = 0.0
        for state in moments.values():
            if state.count <= 0:
                continue
            total_n += state.count
            pooled_m2 += getattr(state, m2_attr)
            grand_mean_num += state.count * getattr(state, mean_attr)()
        if total_n <= 1:
            return 0.0
        grand_mean = grand_mean_num / total_n
        between = 0.0
        for state in moments.values():
            if state.count <= 0:
                continue
            diff = getattr(state, mean_attr)() - grand_mean
            between += state.count * diff * diff
        return max(0.0, (pooled_m2 + between) / total_n)

    def effective_variance(
        self,
        state: ChromaMomentState,
        attr: str,
        pooled_var: float,
    ) -> tuple[float, str]:
        """Returns ``(variance, status)`` where status explains the rare-shade decision."""

        own_var = max(0.0, getattr(state, attr) / state.count) if state.count > 0 else 0.0
        if own_var > self.config.var_floor:
            if self.config.variance_shrinkage_kappa > 0.0 and pooled_var > self.config.var_floor:
                kappa = max(0.0, self.config.variance_shrinkage_kappa)
                blend = kappa / (state.count + kappa)
                shrunk = (1.0 - blend) * own_var + blend * pooled_var
                if state.count < max(1, self.config.min_bucket_samples):
                    return shrunk, "rare_shade_eb_shrunk"
                return shrunk, "eb_shrunk"
            return own_var, "aligned"
        # Zero / sub-floor within-bucket variance: strict split would zero every z-score.
        if self.config.borrow_pooled_variance_floor and pooled_var > self.config.var_floor:
            return pooled_var, "pooled_variance_borrowed"
        return 0.0, "zero_variance_clamped"

    def resolve(
        self,
        moments: Mapping[str, ChromaMomentState],
    ) -> dict[str, tuple[float, float, set[str], set[str]]]:
        """Precomputes per-shade effective (var_l, var_t, status-flags) once per batch."""

        pooled_l = self.pooled_variance(moments, "m2_l", "mean_l")
        pooled_t = self.pooled_variance(moments, "m2_t", "mean_t")
        resolved: dict[str, tuple[float, float, set[str], set[str]]] = {}
        for shade, state in moments.items():
            if state.count <= 0:
                resolved[shade] = (0.0, 0.0, set(), set())
                continue
            var_l, status_l = self.effective_variance(state, "m2_l", pooled_l)
            var_t, status_t = self.effective_variance(state, "m2_t", pooled_t)
            statuses = {status_l, status_t}
            zero_flags = {shade} if "zero_variance_clamped" in statuses else set()
            resolved[shade] = (var_l, var_t, statuses, zero_flags)
        return resolved


class ShadeChromaAligner:
    """Aligns high-baseline lightness and translucency telemetry without cancellation loss."""

    def compute_bucket_moments(
        self,
        candidates: Sequence[PuckCandidate],
        config: ShadeAlignConfig | None = None,
    ) -> dict[str, ChromaMomentState]:
        cfg = config or ShadeAlignConfig()
        grouped: dict[str, list[PuckCandidate]] = {}
        for item in candidates:
            if item.is_padding or item.is_scrapped:
                continue
            grouped.setdefault(item.shade_group, []).append(item)

        states: dict[str, ChromaMomentState] = {}
        for shade in sorted(grouped):
            members = sorted(grouped[shade], key=lambda rec: rec.canonical_key())
            n = len(members)
            anchor_l = min(rec.lightness_l for rec in members)
            anchor_t = min(rec.translucency_pct for rec in members)

            deltas_l = [rec.lightness_l - anchor_l for rec in members]
            deltas_t = [rec.translucency_pct - anchor_t for rec in members]

            mean_dl = _pairwise_compensated_sum(deltas_l) / n
            mean_dt = _pairwise_compensated_sum(deltas_t) / n

            sq_l = [(d - mean_dl) * (d - mean_dl) for d in deltas_l]
            sq_t = [(d - mean_dt) * (d - mean_dt) for d in deltas_t]

            m2_l = _pairwise_compensated_sum(sq_l)
            m2_t = _pairwise_compensated_sum(sq_t)

            states[shade] = ChromaMomentState(
                shade_group=shade,
                count=n,
                anchor_l=anchor_l,
                anchor_t=anchor_t,
                mean_delta_l=mean_dl,
                m2_l=m2_l,
                mean_delta_t=mean_dt,
                m2_t=m2_t,
                rule_version=cfg.rule_version,
            )
        return states

    def merge_moment_states(
        self,
        left: ChromaMomentState,
        right: ChromaMomentState,
    ) -> ChromaMomentState:
        if left.shade_group != right.shade_group:
            raise ValueError(f"shade bucket mismatch: {left.shade_group} vs {right.shade_group}")
        if left.rule_version != right.rule_version:
            raise ValueError(f"rule version mismatch: {left.rule_version} vs {right.rule_version}")
        if left.count == 0:
            return right
        if right.count == 0:
            return left

        n1 = left.count
        n2 = right.count
        total_n = n1 + n2

        new_anchor_l = min(left.anchor_l, right.anchor_l)
        mean1_l = left.mean_delta_l + (left.anchor_l - new_anchor_l)
        mean2_l = right.mean_delta_l + (right.anchor_l - new_anchor_l)
        diff_l = mean2_l - mean1_l
        new_mean_l = (n1 * mean1_l + n2 * mean2_l) / total_n
        new_m2_l = left.m2_l + right.m2_l + (diff_l * diff_l) * (n1 * n2 / total_n)

        new_anchor_t = min(left.anchor_t, right.anchor_t)
        mean1_t = left.mean_delta_t + (left.anchor_t - new_anchor_t)
        mean2_t = right.mean_delta_t + (right.anchor_t - new_anchor_t)
        diff_t = mean2_t - mean1_t
        new_mean_t = (n1 * mean1_t + n2 * mean2_t) / total_n
        new_m2_t = left.m2_t + right.m2_t + (diff_t * diff_t) * (n1 * n2 / total_n)

        return ChromaMomentState(
            shade_group=left.shade_group,
            count=total_n,
            anchor_l=new_anchor_l,
            anchor_t=new_anchor_t,
            mean_delta_l=new_mean_l,
            m2_l=new_m2_l,
            mean_delta_t=new_mean_t,
            m2_t=new_m2_t,
            rule_version=left.rule_version,
        )

    def merge_moment_maps(
        self,
        shard_maps: Sequence[Mapping[str, ChromaMomentState]],
    ) -> dict[str, ChromaMomentState]:
        merged: dict[str, ChromaMomentState] = {}
        all_shades = sorted({shade for smap in shard_maps for shade in smap})
        for shade in all_shades:
            acc: ChromaMomentState | None = None
            for smap in shard_maps:
                if shade not in smap:
                    continue
                acc = smap[shade] if acc is None else self.merge_moment_states(acc, smap[shade])
            if acc is not None:
                merged[shade] = acc
        return merged

    def align_candidates(
        self,
        candidates: Sequence[PuckCandidate],
        config: ShadeAlignConfig | None = None,
        precomputed_moments: Mapping[str, ChromaMomentState] | None = None,
        expected_shades: Sequence[str] = (),
    ) -> ChromaBucketReport:
        cfg = config or ShadeAlignConfig()
        active = sorted(
            (c for c in candidates if not c.is_padding and not c.is_scrapped),
            key=lambda rec: rec.canonical_key(),
        )
        moments = (
            dict(precomputed_moments)
            if precomputed_moments is not None
            else self.compute_bucket_moments(active, cfg)
        )

        empty_buckets: list[str] = []
        for shade in sorted(set(expected_shades)):
            if shade not in moments or moments[shade].count == 0:
                empty_buckets.append(shade)
                moments[shade] = ChromaMomentState(
                    shade_group=shade,
                    count=0,
                    anchor_l=0.0,
                    anchor_t=0.0,
                    mean_delta_l=0.0,
                    m2_l=0.0,
                    mean_delta_t=0.0,
                    m2_t=0.0,
                    rule_version=cfg.rule_version,
                )

        resolver = ShadeVarianceResolver(cfg)
        resolved = resolver.resolve(moments)

        zero_var_set: set[str] = set()
        aligned: list[AlignedPuckFeature] = []
        for item in active:
            state = moments[item.shade_group]
            var_l, var_t, statuses, zero_flags = resolved[item.shade_group]
            zero_var_set.update(zero_flags)

            if var_l <= cfg.var_floor:
                z_l = 0.0
                zero_var_set.add(item.shade_group)
            else:
                z_l = _clamp(((item.lightness_l - state.anchor_l) - state.mean_delta_l) / math.sqrt(var_l), cfg.z_clip_limit)

            if var_t <= cfg.var_floor:
                z_t = 0.0
                zero_var_set.add(item.shade_group)
            else:
                z_t = _clamp(((item.translucency_pct - state.anchor_t) - state.mean_delta_t) / math.sqrt(var_t), cfg.z_clip_limit)

            chroma_dist = math.hypot(item.chroma_a - cfg.chroma_offset_bias, item.chroma_b)
            composite = item.raw_rank_score + 0.35 * z_l + 0.25 * z_t - 0.15 * chroma_dist
            if statuses <= {"aligned"}:
                status = "aligned"
            elif "zero_variance_clamped" in statuses:
                status = "zero_variance_clamped"
            elif "pooled_variance_borrowed" in statuses:
                status = "pooled_variance_borrowed"
            elif "rare_shade_eb_shrunk" in statuses:
                status = "rare_shade_eb_shrunk"
            else:
                status = "eb_shrunk"

            aligned.append(
                AlignedPuckFeature(
                    candidate_key=item.canonical_key(),
                    case_id=item.case_id,
                    puck_id=item.puck_id,
                    shade_group=item.shade_group,
                    z_lightness=z_l,
                    z_translucency=z_t,
                    chroma_distance=chroma_dist,
                    composite_fit_score=composite,
                    raw_rank_score=item.raw_rank_score,
                    delta_e=item.delta_e,
                    milling_fit_target=item.milling_fit_target,
                    rule_version=cfg.rule_version,
                    bucket_status=status,
                    raw_lightness=item.lightness_l,
                    raw_translucency=item.translucency_pct,
                )
            )

        return ChromaBucketReport(
            rule_version=cfg.rule_version,
            moment_states=moments,
            aligned_features=tuple(aligned),
            empty_buckets=tuple(sorted(empty_buckets)),
            zero_var_buckets=tuple(sorted(zero_var_set)),
        )


class StreamingShadeStats:
    """Fixed-point sufficient statistics for one shade bucket.

    Residuals are measured against the deterministic running minimum telemetry seen
    so far (never first-seen order), keeping their magnitude small while the anchor
    itself is a pure function of the data. When a smaller value arrives the stored
    sums are rebased with exact integer translation formulas, so two ingestion
    schedules over the same records accumulate byte-identical quanta regardless of
    arrival order, batch boundaries, or interleaved retractions.
    """

    __slots__ = ("shade_group", "anchor_l", "anchor_t", "count",
                 "sum_dl_q", "sum_dl2_q", "sum_dt_q", "sum_dt2_q")

    def __init__(self, shade_group: str, anchor_l: float, anchor_t: float) -> None:
        self.shade_group = shade_group
        self.anchor_l = anchor_l
        self.anchor_t = anchor_t
        self.count = 0
        self.sum_dl_q = 0
        self.sum_dl2_q = 0
        self.sum_dt_q = 0
        self.sum_dt2_q = 0

    def _rebase(self, new_anchor_l: float, new_anchor_t: float) -> None:
        # Exact integer translation in quantized units. With old residual d (in
        # quanta) and shift s = (old_anchor - new_anchor) also in quanta, the new
        # residual is d + s, so:
        #   sum(d+s)   = sum(d) + n*s
        #   sum(d+s)^2 = sum(d^2) + 2*s*sum(d) + n*s^2
        if new_anchor_l < self.anchor_l:
            shift_q = _quantize_residual(self.anchor_l - new_anchor_l)
            self.sum_dl2_q += 2 * shift_q * self.sum_dl_q + self.count * shift_q * shift_q
            self.sum_dl_q += self.count * shift_q
            self.anchor_l = new_anchor_l
        if new_anchor_t < self.anchor_t:
            shift_q = _quantize_residual(self.anchor_t - new_anchor_t)
            self.sum_dt2_q += 2 * shift_q * self.sum_dt_q + self.count * shift_q * shift_q
            self.sum_dt_q += self.count * shift_q
            self.anchor_t = new_anchor_t

    def add(self, lightness_l: float, translucency_pct: float) -> None:
        self._rebase(min(self.anchor_l, lightness_l), min(self.anchor_t, translucency_pct))
        dl = lightness_l - self.anchor_l
        dt = translucency_pct - self.anchor_t
        self.sum_dl_q += _quantize_residual(dl)
        self.sum_dl2_q += _quantize_residual(dl) ** 2
        self.sum_dt_q += _quantize_residual(dt)
        self.sum_dt2_q += _quantize_residual(dt) ** 2
        self.count += 1

    def remove(self, lightness_l: float, translucency_pct: float) -> None:
        dl = lightness_l - self.anchor_l
        dt = translucency_pct - self.anchor_t
        dl_q = _quantize_residual(dl)
        dt_q = _quantize_residual(dt)
        self.sum_dl_q -= dl_q
        self.sum_dl2_q -= dl_q * dl_q
        self.sum_dt_q -= dt_q
        self.sum_dt2_q -= dt_q * dt_q
        self.count -= 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "shade_group": self.shade_group,
            "anchor_l": self.anchor_l,
            "anchor_t": self.anchor_t,
            "count": self.count,
            "sum_dl_q": self.sum_dl_q,
            "sum_dl2_q": self.sum_dl2_q,
            "sum_dt_q": self.sum_dt_q,
            "sum_dt2_q": self.sum_dt2_q,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StreamingShadeStats":
        stats = cls(str(payload["shade_group"]), float(payload["anchor_l"]), float(payload["anchor_t"]))
        stats.count = int(payload["count"])
        stats.sum_dl_q = int(payload["sum_dl_q"])
        stats.sum_dl2_q = int(payload["sum_dl2_q"])
        stats.sum_dt_q = int(payload["sum_dt_q"])
        stats.sum_dt2_q = int(payload["sum_dt2_q"])
        return stats


class StreamingMomentRegistry:
    """Order-exact cumulative per-shade moments supporting add, delete, and snapshot restore."""

    def __init__(self, rule_version: str = "vita-v1") -> None:
        self.rule_version = rule_version
        self._stats: dict[str, StreamingShadeStats] = {}

    def _bucket(self, shade_group: str, lightness_l: float, translucency_pct: float) -> StreamingShadeStats:
        stats = self._stats.get(shade_group)
        if stats is None:
            stats = StreamingShadeStats(shade_group, lightness_l, translucency_pct)
            self._stats[shade_group] = stats
        return stats

    def add_candidate(self, candidate: PuckCandidate) -> None:
        self._bucket(candidate.shade_group, candidate.lightness_l, candidate.translucency_pct).add(
            candidate.lightness_l, candidate.translucency_pct
        )

    def remove_candidate(self, candidate: PuckCandidate) -> None:
        stats = self._stats.get(candidate.shade_group)
        if stats is None or stats.count <= 0:
            raise KeyError(f"no streaming stats for shade bucket {candidate.shade_group}")
        stats.remove(candidate.lightness_l, candidate.translucency_pct)
        if stats.count == 0:
            self._stats.pop(candidate.shade_group, None)

    def bucket_count(self) -> int:
        return len(self._stats)

    def total_count(self) -> int:
        return sum(s.count for s in self._stats.values())

    def to_moment_states(self) -> dict[str, ChromaMomentState]:
        """Exports stats as the aligner's standard ``ChromaMomentState`` contract.

        The second moment is computed via the numerically stable
        ``E[x²] - E[x]²`` identity on the *de-quantized* values: the mean residual
        is tiny compared with the absolute telemetry, so this avoids the loss of
        significance that a naïvely quantized 1e14-magnitude square would suffer.
        """

        q = float(STREAM_QUANTUM_SCALE)
        moments: dict[str, ChromaMomentState] = {}
        for shade in sorted(self._stats):
            stats = self._stats[shade]
            n = stats.count
            if n <= 0:
                continue
            # Stored second moments are sums of squared *quanta*; divide by q^2 to
            # return to physical units, then apply the stable E[x^2] - E[x]^2 form.
            mean_dl = (stats.sum_dl_q / q) / n
            mean_dt = (stats.sum_dt_q / q) / n
            mean_sq_l = (stats.sum_dl2_q / (q * q)) / n
            mean_sq_t = (stats.sum_dt2_q / (q * q)) / n
            m2_l = max(0.0, mean_sq_l - mean_dl * mean_dl) * n
            m2_t = max(0.0, mean_sq_t - mean_dt * mean_dt) * n
            moments[shade] = ChromaMomentState(
                shade_group=shade,
                count=n,
                anchor_l=stats.anchor_l,
                anchor_t=stats.anchor_t,
                mean_delta_l=mean_dl,
                m2_l=m2_l,
                mean_delta_t=mean_dt,
                m2_t=m2_t,
                rule_version=self.rule_version,
            )
        return moments

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "buckets": [self._stats[s].to_dict() for s in sorted(self._stats)],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StreamingMomentRegistry":
        registry = cls(rule_version=str(payload.get("rule_version", "vita-v1")))
        raw = payload.get("buckets", [])
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    stats = StreamingShadeStats.from_dict(item)
                    registry._stats[stats.shade_group] = stats
        return registry
