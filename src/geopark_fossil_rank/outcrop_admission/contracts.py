"""Data contracts for the field-recon outcrop admission gate.

The admission gate runs *before* scoring and enforces hard safety / provenance /
record-lifecycle rules that the calibrated ranker is never allowed to override:

* slope red-line (per age-tier maximum dip) is a hard reject, not a soft penalty;
* reconnaissance records that were revoked/withdrawn, or that still await a
  countersignature, can never back an admitted outcrop;
* measurements borrowed from a neighboring valley (or any external provenance that
  does not match the outcrop's own valley) are rejected so that local slope hazards
  cannot be masked by someone else's readings;
* mixed-unit telemetry (degrees/radians, percent/fraction, metres/feet) is
  canonicalized to the engine's canonical units before any downstream math, so a
  physically identical measurement always yields the identical decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


# Reason codes are stable API contract strings; do not rename without a migration.
SLOPE_RED_LINE_REASON = "SLOPE_RED_LINE_EXCEEDED"
RECON_REVOKED_REASON = "RECON_RECORD_REVOKED"
SIGNATURE_PENDING_REASON = "RECON_SIGNATURE_PENDING"
BORROWED_PROVENANCE_REASON = "BORROWED_VALLEY_READING"
UNSUPPORTED_UNIT_REASON = "UNSUPPORTED_MEASUREMENT_UNIT"
MALFORMED_ADMISSION_REASON = "MALFORMED_ADMISSION_RECORD"

ADMISSION_REJECT_REASONS: tuple[str, ...] = (
    SLOPE_RED_LINE_REASON,
    RECON_REVOKED_REASON,
    SIGNATURE_PENDING_REASON,
    BORROWED_PROVENANCE_REASON,
    UNSUPPORTED_UNIT_REASON,
    MALFORMED_ADMISSION_REASON,
)

# Canonical engine units.
CANONICAL_SLOPE_UNIT = "degree"
CANONICAL_MOISTURE_UNIT = "percent"
CANONICAL_ELEVATION_UNIT = "metre"

SLOPE_UNIT_ALIASES: dict[str, str] = {
    "degree": "degree",
    "deg": "degree",
    "degrees": "degree",
    "°": "degree",
    "radian": "radian",
    "rad": "radian",
    "radians": "radian",
    "弧度": "radian",
    "度": "degree",
    "角度": "degree",
}
MOISTURE_UNIT_ALIASES: dict[str, str] = {
    "percent": "percent",
    "pct": "percent",
    "%": "percent",
    "百分比": "percent",
    "fraction": "fraction",
    "ratio": "fraction",
    "unit_interval": "fraction",
    "小数": "fraction",
    "比例": "fraction",
}
ELEVATION_UNIT_ALIASES: dict[str, str] = {
    "metre": "metre",
    "meter": "metre",
    "m": "metre",
    "metres": "metre",
    "meters": "metre",
    "米": "metre",
    "foot": "foot",
    "feet": "foot",
    "ft": "foot",
    "英尺": "foot",
}

# Record lifecycle states that disqualify a reconnaissance observation.
_REVOKED_STATES = frozenset(
    {"revoked", "withdrawn", "cancelled", "canceled", "void", "invalid", "撤回", "已撤回", "撤销", "作废"}
)
_PENDING_SIGNATURE_STATES = frozenset(
    {"pending", "pending_signature", "unsigned", "awaiting_signature", "draft", "待签", "待签名", "未签", "草签"}
)
_ACTIVE_SIGNATURE_STATES = frozenset(
    {"signed", "approved", "active", "valid", "confirmed", "countersigned", "已签", "已签名", "批准", "生效"}
)
_BORROWED_PROVENANCE_STATES = frozenset(
    {"borrowed", "external", "third_party", "neighbor_valley", "proxy", "借用", "外谷", "邻谷", "代测"}
)


class AdmissionGateError(ValueError):
    """Raised when the admission gate itself is invoked with invalid configuration."""


@dataclass(frozen=True)
class AdmissionRejection:
    """A hard rejection decided at the admission gate with an auditable reason."""

    stop_id: str
    reason_code: str
    detail: str
    field_name: str | None = None


@dataclass(frozen=True)
class AdmissionClearance:
    """The immutable admission verdict attached to every outcrop that enters ranking."""

    stop_id: str
    admitted: bool
    slope_dip_deg: float
    cliff_moisture_pct: float
    trail_elevation_m: float
    slope_unit_resolved: str
    moisture_unit_resolved: str
    elevation_unit_resolved: str
    recon_status: str
    signature_status: str
    provenance: str
    measurement_valley_id: str | None
    outcrop_valley_id: str | None
    release_basis: tuple[str, ...] = field(default_factory=tuple)
    rejection: AdmissionRejection | None = None


@dataclass(frozen=True)
class AdmissionGateReport:
    """Aggregate outcome of running the admission gate over a candidate batch."""

    admitted: tuple[AdmissionClearance, ...]
    rejected: tuple[AdmissionRejection, ...]
    canonical_units: Mapping[str, str] = field(default_factory=dict)
