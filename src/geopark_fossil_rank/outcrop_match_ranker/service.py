"""Batch-invariant outcrop match ranker with shifted LogSumExp/Softmax and Helmholtz OOD rejection."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, getcontext
from typing import Sequence

from ..geologist_pref_prep.contracts import PreparedFieldIntent
from .contracts import (
    OOD_REJECTED_REASON,
    CalibratedOutcropScore,
    OutcropRankBatchResult,
    OutcropRankerError,
    OutcropScoreInput,
    RankerModelWeights,
)


class OutcropMatchRanker:
    """Scores outcrops invariantly across batch sizes, calibrated by temperature and Helmholtz energy."""

    def __init__(self, weights: RankerModelWeights | None = None) -> None:
        self._weights = weights or RankerModelWeights()
        self._validate_weights(self._weights)
        self._cache: dict[str, OutcropRankBatchResult] = {}
        self._active_config_hash: str = "bootstrap"
        self._cache_hits = 0
        self._cache_misses = 0
        self._invalidations = 0

    @staticmethod
    def _validate_weights(weights: RankerModelWeights) -> None:
        if weights.temperature <= 0.0 or not math.isfinite(weights.temperature):
            raise OutcropRankerError(f"temperature must be > 0, got {weights.temperature!r}")
        if not math.isfinite(weights.ood_energy_threshold):
            raise OutcropRankerError("ood_energy_threshold must be finite.")
        if weights.ood_feature_norm_limit <= 0.0 or not math.isfinite(weights.ood_feature_norm_limit):
            raise OutcropRankerError("ood_feature_norm_limit must be positive and finite.")

    @property
    def weights(self) -> RankerModelWeights:
        """Return active scoring and calibration weights."""
        return self._weights

    @property
    def cache_stats(self) -> dict[str, int | str]:
        """Return cache telemetry including hits, misses, invalidations, and size."""
        return {
            "active_config_hash": self._active_config_hash,
            "cache_entries": len(self._cache),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "invalidations": self._invalidations,
        }

    def update_weights(self, weights: RankerModelWeights, config_hash: str) -> None:
        """Replace ranker weights and invalidate stale cached results."""
        self._validate_weights(weights)
        self._weights = weights
        self.invalidate_cache(config_hash)

    def invalidate_cache(self, new_config_hash: str) -> int:
        """Clear cached scoring batches when upstream policy configuration changes."""
        cleared = len(self._cache)
        self._cache.clear()
        self._active_config_hash = new_config_hash
        self._invalidations += 1
        return cleared

    @staticmethod
    def shifted_logsumexp(logits: Sequence[float]) -> float:
        """Compute log(sum(exp(x_i))) safely using max-shift without overflow or underflow."""
        if not logits:
            raise OutcropRankerError("logits must be non-empty.")
        vals = [float(v) for v in logits]
        for v in vals:
            if not math.isfinite(v):
                raise OutcropRankerError(f"Non-finite logit encountered: {v!r}")
        max_val = max(vals)
        shifted_sum = sum(math.exp(v - max_val) for v in vals)
        return max_val + math.log(shifted_sum)

    @staticmethod
    def shifted_softmax(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
        """Compute temperature-scaled softmax probabilities stably via max-logit shift."""
        if not logits:
            raise OutcropRankerError("logits must be non-empty.")
        if temperature <= 0.0 or not math.isfinite(temperature):
            raise OutcropRankerError(f"temperature must be > 0, got {temperature!r}")
        scaled = [float(v) / temperature for v in logits]
        for v in scaled:
            if not math.isfinite(v):
                raise OutcropRankerError(f"Non-finite scaled logit encountered: {v!r}")
        max_val = max(scaled)
        exps = [math.exp(v - max_val) for v in scaled]
        denom = sum(exps)
        if denom <= 0.0 or not math.isfinite(denom):
            raise OutcropRankerError("Softmax normalization denominator underflowed.")
        return tuple(e / denom for e in exps)

    @staticmethod
    def decimal_softmax_oracle(
        logits: Sequence[float], temperature: float = 1.0, precision: int = 50
    ) -> tuple[float, ...]:
        """High-precision 50-digit Decimal reference oracle for shifted Softmax verification."""
        getcontext().prec = precision
        dec_temp = Decimal(str(temperature))
        scaled = [Decimal(str(float(v))) / dec_temp for v in logits]
        max_val = max(scaled)
        exps = [(s - max_val).exp() for s in scaled]
        total = sum(exps)
        return tuple(float(e / total) for e in exps)

    @staticmethod
    def compute_helmholtz_energy(
        logits: Sequence[float],
        temperature: float,
        feature_l2_norm: float,
        norm_limit: float,
    ) -> tuple[float, float]:
        """Compute Helmholtz free energy -T * LogSumExp(z/T) plus out-of-distribution norm penalty."""
        scaled = [float(v) / temperature for v in logits]
        lse = OutcropMatchRanker.shifted_logsumexp(scaled)
        base_energy = -temperature * lse
        excess_norm = max(0.0, feature_l2_norm - norm_limit)
        penalty = excess_norm * 1.25
        return base_energy + penalty, lse

    @staticmethod
    def expected_calibration_error(
        confidences: Sequence[float], correctness: Sequence[int], num_bins: int = 10
    ) -> float:
        """Compute Expected Calibration Error (ECE) over uniformly spaced probability bins."""
        if len(confidences) != len(correctness):
            raise OutcropRankerError("confidences and correctness must have identical length.")
        if not confidences:
            return 0.0
        n = len(confidences)
        ece = 0.0
        for b in range(num_bins):
            low = b / num_bins
            high = (b + 1) / num_bins
            members = [
                (p, y)
                for p, y in zip(confidences, correctness)
                if (low <= p < high) or (b == num_bins - 1 and p == 1.0)
            ]
            if not members:
                continue
            avg_conf = sum(p for p, _ in members) / len(members)
            avg_acc = sum(y for _, y in members) / len(members)
            ece += (len(members) / n) * abs(avg_acc - avg_conf)
        return ece

    def score_single(
        self,
        item: OutcropScoreInput,
        intent: PreparedFieldIntent | None = None,
    ) -> CalibratedOutcropScore:
        """Score one candidate strictly from its own features and locked policy weights (batch-invariant)."""
        if item.is_padding:
            raise OutcropRankerError("Padding item cannot be scored as a real outcrop candidate.")
        w = self._weights
        z = item.terrain_row.z_scores
        raw_utility = (
            w.horizon_alignment * item.horizon_alignment
            + w.visibility_bonus * item.visibility_score
            + w.slope_dip_penalty * z.get("slope_dip_deg", 0.0)
            + w.moisture_penalty * z.get("cliff_moisture_pct", 0.0)
            + w.elevation_comfort * abs(z.get("trail_elevation_m", 0.0))
            + w.scree_penalty * z.get("scree_index", 0.0)
        )
        if not item.safety_fit:
            raw_utility -= 1.5
        if intent is not None and item.lithology in intent.preferred_lithologies:
            raw_utility += 0.35

        probs = self.shifted_softmax(item.aspect_logits, temperature=w.temperature)
        calibrated_confidence = max(probs)
        energy, lse = self.compute_helmholtz_energy(
            item.aspect_logits,
            temperature=w.temperature,
            feature_l2_norm=item.terrain_row.l2_norm,
            norm_limit=w.ood_feature_norm_limit,
        )
        is_ood = energy > w.ood_energy_threshold
        ood_reason = OOD_REJECTED_REASON if is_ood else None
        composite_score = raw_utility + 1.8 * calibrated_confidence - 0.15 * max(0.0, energy + 3.0)

        return CalibratedOutcropScore(
            stop_id=item.stop_id,
            outcrop_name=item.outcrop_name,
            lithology=item.lithology,
            geologic_era=item.geologic_era,
            raw_utility=round(raw_utility, 9),
            calibrated_confidence=round(calibrated_confidence, 9),
            softmax_probs=tuple(round(p, 9) for p in probs),
            logsumexp_value=round(lse, 9),
            helmholtz_energy=round(energy, 9),
            composite_score=round(composite_score, 9),
            is_ood=is_ood,
            ood_reason=ood_reason,
            safety_fit=item.safety_fit,
        )

    def _build_cache_key(
        self,
        config_hash: str,
        intent: PreparedFieldIntent,
        candidates: Sequence[OutcropScoreInput],
    ) -> str:
        payload = {
            "config_hash": config_hash,
            "leader_id": intent.leader_id,
            "age_tier": intent.age_tier.value,
            "horizon": intent.horizon_spec.horizon_code,
            "prefs": intent.preferred_lithologies,
            "candidates": [
                {
                    "stop_id": c.stop_id,
                    "is_padding": c.is_padding,
                    "alignment": c.horizon_alignment,
                    "vis": c.visibility_score,
                    "safety": c.safety_fit,
                    "logits": c.aspect_logits,
                    "z": c.terrain_row.z_scores,
                    "l2": round(c.terrain_row.l2_norm, 9),
                }
                for c in candidates
                if not c.is_padding
            ],
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def rank_batch(
        self,
        candidates: Sequence[OutcropScoreInput],
        intent: PreparedFieldIntent,
        config_hash: str | None = None,
    ) -> OutcropRankBatchResult:
        """Score and rank non-padding candidates invariantly, caching by active config_hash."""
        effective_hash = config_hash or self._active_config_hash
        if effective_hash != self._active_config_hash:
            self.invalidate_cache(effective_hash)

        cache_key = self._build_cache_key(effective_hash, intent, candidates)
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._cache_hits += 1
            return OutcropRankBatchResult(
                config_hash=cached.config_hash,
                cache_status="HIT",
                intent_leader_id=cached.intent_leader_id,
                scored_candidates=cached.scored_candidates,
                ood_rejected=cached.ood_rejected,
                padding_ignored_count=cached.padding_ignored_count,
                weights_snapshot=cached.weights_snapshot,
            )

        self._cache_misses += 1
        in_dist: list[CalibratedOutcropScore] = []
        ood_items: list[CalibratedOutcropScore] = []
        pad_count = 0

        for item in candidates:
            if item.is_padding:
                pad_count += 1
                continue
            scored = self.score_single(item, intent=intent)
            if scored.is_ood:
                ood_items.append(scored)
            else:
                in_dist.append(scored)

        in_dist.sort(key=lambda row: (-row.composite_score, -row.calibrated_confidence, row.stop_id))
        ood_items.sort(key=lambda row: (-row.helmholtz_energy, row.stop_id))

        result = OutcropRankBatchResult(
            config_hash=effective_hash,
            cache_status="MISS",
            intent_leader_id=intent.leader_id,
            scored_candidates=tuple(in_dist),
            ood_rejected=tuple(ood_items),
            padding_ignored_count=pad_count,
            weights_snapshot=self._weights,
        )
        self._cache[cache_key] = result
        return result
