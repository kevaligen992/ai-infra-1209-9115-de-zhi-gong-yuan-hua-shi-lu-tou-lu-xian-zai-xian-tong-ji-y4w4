"""Data contracts and domain constraints for field-trip geologist query parsing."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class LeaderPrepError(ValueError):
    """Raised when a field-trip leader request or outcrop payload fails structural validation."""


class AgeTier(str, Enum):
    """Supported field-trip participant age tiers with progressive terrain limits."""

    ELEMENTARY = "elementary"
    MIDDLE_SCHOOL = "middle_school"
    UNIVERSITY = "university"
    RESEARCH = "research"


@dataclass(frozen=True)
class TierSafetyProfile:
    """Terrain and cohort capacity limits assigned to each age tier."""

    tier: AgeTier
    rank_level: int
    max_slope_dip_deg: float
    max_scree_index: float
    recommended_max_group: int


AGE_TIER_LIMITS: dict[AgeTier, TierSafetyProfile] = {
    AgeTier.ELEMENTARY: TierSafetyProfile(
        tier=AgeTier.ELEMENTARY,
        rank_level=1,
        max_slope_dip_deg=28.0,
        max_scree_index=0.25,
        recommended_max_group=35,
    ),
    AgeTier.MIDDLE_SCHOOL: TierSafetyProfile(
        tier=AgeTier.MIDDLE_SCHOOL,
        rank_level=2,
        max_slope_dip_deg=35.0,
        max_scree_index=0.35,
        recommended_max_group=45,
    ),
    AgeTier.UNIVERSITY: TierSafetyProfile(
        tier=AgeTier.UNIVERSITY,
        rank_level=3,
        max_slope_dip_deg=48.0,
        max_scree_index=0.55,
        recommended_max_group=50,
    ),
    AgeTier.RESEARCH: TierSafetyProfile(
        tier=AgeTier.RESEARCH,
        rank_level=4,
        max_slope_dip_deg=65.0,
        max_scree_index=0.75,
        recommended_max_group=25,
    ),
}


@dataclass(frozen=True)
class FossilHorizonSpec:
    """Canonical geological stratum and fossil horizon target."""

    horizon_code: str
    geologic_era: str
    lithology: str
    target_taxon: str


@dataclass(frozen=True)
class LeaderFieldRequest:
    """Raw structured request submitted by a geopark field-trip leader."""

    leader_id: str
    group_size: int
    age_tier: str
    target_horizon: str
    inspection_utc: str
    top_k: int = 6
    preferred_lithologies: tuple[str, ...] = ()
    strict_capacity_filter: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PrefValidationDiagnostic:
    """Non-fatal normalization note or cohort warning emitted during request preparation."""

    code: str
    message: str
    field_name: str


@dataclass(frozen=True)
class PreparedFieldIntent:
    """Validated and canonicalized field-trip intent passed to downstream rankers."""

    leader_id: str
    group_size: int
    age_tier: AgeTier
    tier_profile: TierSafetyProfile
    horizon_spec: FossilHorizonSpec
    inspection_utc: str
    top_k: int
    preferred_lithologies: tuple[str, ...]
    split_cohort_recommended: bool
    cohort_count: int
    diagnostics: tuple[PrefValidationDiagnostic, ...] = ()


@dataclass(frozen=True)
class ParsedOutcropCandidate:
    """Canonicalized candidate fossil outcrop entry ready for normalization and scoring."""

    stop_id: str
    outcrop_name: str
    lithology: str
    geologic_era: str
    fossil_horizon: str
    difficulty_tier: AgeTier
    max_group_capacity: int
    slope_dip_deg: float
    cliff_moisture_pct: float
    trail_elevation_m: float
    scree_index: float
    visibility_score: float
    aspect_logits: tuple[float, ...]
    horizon_alignment: float
    capacity_fit: bool
    safety_fit: bool
    closures: tuple[dict[str, Any], ...] = ()
