"""Data contracts for half-open UTC rockfall hazard window exclusion and reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


HAZARD_REASON_CODES: tuple[str, ...] = (
    "post_rain_rockfall",
    "scree_slip",
    "flash_runoff",
    "cliff_spalling",
    "corrupt_closure_fail_safe",
)


class RockfallRerankError(ValueError):
    """Raised when inspection timestamps or closure window inputs are malformed."""


@dataclass(frozen=True)
class ClosureWindow:
    """Half-open UTC hazard interval [start_utc, end_utc) for an outcrop stop."""

    stop_id: str
    start_utc: datetime
    end_utc: datetime
    reason: str
    source: str = "park_sensor"


@dataclass(frozen=True)
class QuarantinedClosureRecord:
    """Dirty or inverted closure payload quarantined during schedule normalization."""

    stop_id: str
    raw_start: str
    raw_end: str
    diagnostic_code: str
    detail: str


@dataclass(frozen=True)
class OutcropHazardAssessment:
    """Per-stop hazard clearance decision at the requested UTC inspection timestamp."""

    stop_id: str
    is_excluded: bool
    reason_code: str | None
    matched_window_start: str | None = None
    matched_window_end: str | None = None
    effective_buffer_minutes: int = 0


@dataclass(frozen=True)
class RockfallRerankResult:
    """Filtered safe outcrop candidates plus excluded stops and quarantined closure records."""

    config_hash: str
    cache_status: str
    inspection_utc: str
    safe_candidates: tuple = field(default_factory=tuple)
    excluded_assessments: tuple[OutcropHazardAssessment, ...] = ()
    quarantined_closures: tuple[QuarantinedClosureRecord, ...] = ()
