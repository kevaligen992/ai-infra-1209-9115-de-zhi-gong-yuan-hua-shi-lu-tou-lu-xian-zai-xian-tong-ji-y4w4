"""Data contracts for outcrop scoring, calibration, OOD energy rejection, and batch invariance."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..geologist_pref_prep.contracts import PreparedFieldIntent
from ..stratum_welford_norm.contracts import StandardizedTerrainRow


OOD_REJECTED_REASON = "helmholtz_energy_ood_rejected"
CACHE_HIT_STATUS = ("HIT", "MISS")


class OutcropRankerError(ValueError):
    """Raised when outcrop ranking receives malformed logits, weights, or invalid parameters."""


@dataclass(frozen=True)
class RankerModelWeights:
    """Linear scoring weights and calibration thresholds for outcrop suitability."""

    horizon_alignment: float = 2.4
    visibility_bonus: float = 1.6
    slope_dip_penalty: float = -0.85
    moisture_penalty: float = -0.75
    elevation_comfort: float = -0.35
    scree_penalty: float = -1.15
    temperature: float = 1.25
    ood_energy_threshold: float = -0.35
    ood_feature_norm_limit: float = 4.2


@dataclass(frozen=True)
class OutcropScoreInput:
    """Single candidate input row for invariant outcrop match scoring."""

    stop_id: str
    outcrop_name: str
    lithology: str
    geologic_era: str
    fossil_horizon: str
    horizon_alignment: float
    visibility_score: float
    safety_fit: bool
    aspect_logits: tuple[float, ...]
    terrain_row: StandardizedTerrainRow
    is_padding: bool = False


@dataclass(frozen=True)
class CalibratedOutcropScore:
    """Calibrated match score, shifted softmax probabilities, and OOD decision for one stop."""

    stop_id: str
    outcrop_name: str
    lithology: str
    geologic_era: str
    raw_utility: float
    calibrated_confidence: float
    softmax_probs: tuple[float, ...]
    logsumexp_value: float
    helmholtz_energy: float
    composite_score: float
    is_ood: bool
    ood_reason: str | None = None
    safety_fit: bool = True


@dataclass(frozen=True)
class OutcropRankBatchResult:
    """Batch scoring output with OOD rejections, cache status, and active config hash."""

    config_hash: str
    cache_status: str
    intent_leader_id: str
    scored_candidates: tuple[CalibratedOutcropScore, ...]
    ood_rejected: tuple[CalibratedOutcropScore, ...]
    padding_ignored_count: int = 0
    weights_snapshot: RankerModelWeights = field(default_factory=RankerModelWeights)
