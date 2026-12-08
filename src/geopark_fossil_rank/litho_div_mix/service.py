"""Lithology/era sliding-window anti-streak mixer and Largest Remainder quota allocator."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from ..outcrop_match_ranker.contracts import CalibratedOutcropScore
from .contracts import (
    DiversifiedStopSlot,
    LithoDivError,
    LithologyQuotaRule,
    LithoMixPlan,
    QuotaAllocationReport,
)


class LithoDivMixer:
    """Balances shale/limestone/sandstone exposure using Hare-Niemeyer quotas and anti-streak windows."""

    def allocate_quotas_largest_remainder(
        self,
        total_slots: int,
        target_ratios: Mapping[str, float],
    ) -> tuple[dict[str, int], dict[str, float]]:
        """Allocate integer slot quotas summing strictly to total_slots via Largest Remainder."""
        if total_slots < 0:
            raise LithoDivError(f"total_slots must be >= 0, got {total_slots}")
        if not target_ratios:
            raise LithoDivError("target_ratios must not be empty.")

        cleaned: dict[str, float] = {}
        for key, val in target_ratios.items():
            num = float(val)
            if not math.isfinite(num) or num < 0.0:
                raise LithoDivError(f"Invalid target ratio for {key!r}: {val!r}")
            if num > 0.0:
                cleaned[str(key)] = num

        weight_sum = sum(cleaned.values())
        if weight_sum <= 0.0:
            raise LithoDivError("Sum of target_ratios must be positive.")

        if total_slots == 0:
            return {k: 0 for k in cleaned}, {k: 0.0 for k in cleaned}

        raw_quotas: dict[str, float] = {}
        floor_quotas: dict[str, int] = {}
        remainders: list[tuple[float, float, str]] = []

        for key, weight in cleaned.items():
            exact = total_slots * (weight / weight_sum)
            base = math.floor(exact)
            raw_quotas[key] = round(exact, 9)
            floor_quotas[key] = base
            remainders.append((exact - base, weight / weight_sum, key))

        deficit = total_slots - sum(floor_quotas.values())
        remainders.sort(key=lambda item: (-item[0], -item[1], item[2]))
        for idx in range(deficit):
            _, _, key = remainders[idx]
            floor_quotas[key] += 1

        if sum(floor_quotas.values()) != total_slots:
            raise LithoDivError("Largest remainder quota conservation invariant failed.")
        return floor_quotas, raw_quotas

    @staticmethod
    def compute_max_streak(labels: Sequence[str]) -> int:
        """Compute longest consecutive run of identical labels in a sequence."""
        if not labels:
            return 0
        best = 1
        current = 1
        for idx in range(1, len(labels)):
            if labels[idx] == labels[idx - 1]:
                current += 1
                if current > best:
                    best = current
            else:
                current = 1
        return best

    @staticmethod
    def compute_lithology_ild(stops: Sequence[DiversifiedStopSlot]) -> float:
        """Compute pairwise Intra-List Diversity across lithology and geologic era."""
        n = len(stops)
        if n < 2:
            return 0.0
        total_pairs = 0
        diverse_score = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                total_pairs += 1
                lith_diff = 1.0 if stops[i].lithology != stops[j].lithology else 0.0
                era_diff = 1.0 if stops[i].geologic_era != stops[j].geologic_era else 0.0
                diverse_score += 0.65 * lith_diff + 0.35 * era_diff
        return round(diverse_score / total_pairs, 6)

    @staticmethod
    def _window_allows(
        chosen: Sequence[DiversifiedStopSlot],
        candidate: CalibratedOutcropScore,
        rule: LithologyQuotaRule,
    ) -> tuple[bool, bool]:
        """Check whether appending candidate satisfies lithology window and era streak bounds."""
        window_lookback = max(0, rule.sliding_window_size - 1)
        recent = chosen[-window_lookback:] if window_lookback > 0 else []
        lith_count = sum(1 for item in recent if item.lithology == candidate.lithology)
        lith_ok = lith_count < rule.max_lithology_per_window

        era_streak = 0
        for item in reversed(chosen):
            if item.geologic_era == candidate.geologic_era:
                era_streak += 1
            else:
                break
        era_ok = era_streak < rule.max_consecutive_era
        return lith_ok, era_ok

    def diversify(
        self,
        candidates: Sequence[CalibratedOutcropScore],
        top_k: int,
        rule: LithologyQuotaRule,
    ) -> LithoMixPlan:
        """Select up to top_k outcrops balancing composite utility, quotas, and anti-streak."""
        if top_k < 1:
            raise LithoDivError(f"top_k must be >= 1, got {top_k}")
        if rule.sliding_window_size < 1 or rule.max_lithology_per_window < 1:
            raise LithoDivError("sliding_window_size and max_lithology_per_window must be >= 1.")
        if rule.max_consecutive_era < 1:
            raise LithoDivError("max_consecutive_era must be >= 1.")

        pool = list(candidates)
        effective_k = min(top_k, len(pool))
        allocated, raw_quotas = self.allocate_quotas_largest_remainder(effective_k, rule.target_ratios)
        remaining_quota = dict(allocated)

        chosen: list[DiversifiedStopSlot] = []
        relaxed_positions: list[int] = []
        actual_counts: dict[str, int] = {}

        while pool and len(chosen) < effective_k:
            pos = len(chosen) + 1
            best_idx = -1
            best_tier = 99
            best_key = (-float("inf"), "")
            best_note = "quota_and_window_matched"
            best_window_ok = True

            for idx, cand in enumerate(pool):
                lith_ok, era_ok = self._window_allows(chosen, cand, rule)
                window_ok = lith_ok and era_ok
                quota_rem = remaining_quota.get(cand.lithology, 0)
                quota_need = quota_rem > 0

                if window_ok and quota_need:
                    tier = 0
                    note = "quota_and_window_matched"
                elif window_ok:
                    tier = 1
                    note = "window_matched_surplus_lithology"
                elif quota_need:
                    tier = 2
                    note = "quota_matched_window_relaxed"
                else:
                    tier = 3
                    note = "fallback_window_relaxed"

                adj_score = cand.composite_score
                if quota_need:
                    adj_score += 0.30 * quota_rem
                if not lith_ok:
                    adj_score -= rule.diversity_penalty_weight
                if not era_ok:
                    adj_score -= 0.25 * rule.diversity_penalty_weight

                sort_key = (adj_score, cand.stop_id)
                if tier < best_tier or (tier == best_tier and (
                    sort_key[0] > best_key[0] or (sort_key[0] == best_key[0] and sort_key[1] < best_key[1])
                )):
                    best_tier = tier
                    best_key = sort_key
                    best_idx = idx
                    best_note = note
                    best_window_ok = window_ok

            picked = pool.pop(best_idx)
            if not best_window_ok:
                relaxed_positions.append(pos)
            if remaining_quota.get(picked.lithology, 0) > 0:
                remaining_quota[picked.lithology] -= 1
                quota_bucket = picked.lithology
            else:
                quota_bucket = "surplus"

            actual_counts[picked.lithology] = actual_counts.get(picked.lithology, 0) + 1
            chosen.append(
                DiversifiedStopSlot(
                    position=pos,
                    stop_id=picked.stop_id,
                    outcrop_name=picked.outcrop_name,
                    lithology=picked.lithology,
                    geologic_era=picked.geologic_era,
                    composite_score=picked.composite_score,
                    calibrated_confidence=picked.calibrated_confidence,
                    window_rule_satisfied=best_window_ok,
                    quota_bucket_used=quota_bucket,
                    selection_note=best_note,
                )
            )

        unmet = {k: v for k, v in remaining_quota.items() if v > 0}
        quota_report = QuotaAllocationReport(
            total_slots=effective_k,
            raw_quotas=raw_quotas,
            allocated_quotas=allocated,
            actual_counts=actual_counts,
            conserved_total=sum(allocated.values()),
            unmet_quotas=unmet,
        )
        max_lith_streak = self.compute_max_streak([s.lithology for s in chosen])
        max_era_streak = self.compute_max_streak([s.geologic_era for s in chosen])
        ild = self.compute_lithology_ild(chosen)

        return LithoMixPlan(
            selected_stops=tuple(chosen),
            quota_report=quota_report,
            max_lithology_streak=max_lith_streak,
            max_era_streak=max_era_streak,
            lithology_ild=ild,
            relaxed_positions=tuple(relaxed_positions),
        )
