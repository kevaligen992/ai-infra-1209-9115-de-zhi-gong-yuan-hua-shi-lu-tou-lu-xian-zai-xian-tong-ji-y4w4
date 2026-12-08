"""Data contracts for sliding-window lithology/era anti-streak and quota conservation."""

from __future__ import annotations

from dataclasses import dataclass, field


DEFAULT_LITHOLOGY_TYPES: tuple[str, ...] = (
    "shale",
    "limestone",
    "sandstone",
    "dolostone",
)


class LithoDivError(ValueError):
    """Raised when quota weights or sliding-window diversification parameters are invalid."""


@dataclass(frozen=True)
class LithologyQuotaRule:
    """Configuration controlling sliding-window diversity and lithology target proportions."""

    target_ratios: dict[str, float]
    sliding_window_size: int = 3
    max_lithology_per_window: int = 1
    max_consecutive_era: int = 2
    diversity_penalty_weight: float = 0.45


@dataclass(frozen=True)
class QuotaAllocationReport:
    """Largest-remainder integer quota breakdown with exact total slot conservation."""

    total_slots: int
    raw_quotas: dict[str, float]
    allocated_quotas: dict[str, int]
    actual_counts: dict[str, int]
    conserved_total: int
    unmet_quotas: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class DiversifiedStopSlot:
    """Single selected stop position annotated with diversity rule satisfaction."""

    position: int
    stop_id: str
    outcrop_name: str
    lithology: str
    geologic_era: str
    composite_score: float
    calibrated_confidence: float
    window_rule_satisfied: bool
    quota_bucket_used: str
    selection_note: str


@dataclass(frozen=True)
class LithoMixPlan:
    """Final diversified sequence of outcrop stops and lithology distribution telemetry."""

    selected_stops: tuple[DiversifiedStopSlot, ...]
    quota_report: QuotaAllocationReport
    max_lithology_streak: int
    max_era_streak: int
    lithology_ild: float
    relaxed_positions: tuple[int, ...] = ()
