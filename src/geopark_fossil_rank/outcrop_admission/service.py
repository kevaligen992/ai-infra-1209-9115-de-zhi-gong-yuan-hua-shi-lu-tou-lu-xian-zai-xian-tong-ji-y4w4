"""Field-recon outcrop admission gate.

Deterministic, side-effect-free hard gate executed before normalization/scoring.
Every verdict carries an explicit, auditable release basis so that downstream
consumers can explain *why* an outcrop was admitted or rejected.

Hard rules (any one failure rejects the outcrop before it can be scored):

1. ``SLOPE_RED_LINE_EXCEEDED`` -- the canonicalized dip is strictly above the
   age-tier red line. The calibrated ranker can never soft-penalty a red-line
   outcrop back onto the form.
2. ``RECON_RECORD_REVOKED`` -- the backing reconnaissance record was revoked /
   withdrawn. A late withdrawal invalidates the observation even if it had
   previously been used to provisionally sign a form.
3. ``RECON_SIGNATURE_PENDING`` -- the reconnaissance record has not completed
   its countersignature workflow; unsigned / pending records carry no authority.
4. ``BORROWED_VALLEY_READING`` -- telemetry provenance points at a different
   valley than the outcrop itself (e.g. neighbor-valley proxy readings). Deep
   valley slope hazards must not be hidden behind borrowed data; the local
   measurement has to be re-taken before admission.
5. ``UNSUPPORTED_MEASUREMENT_UNIT`` / ``MALFORMED_ADMISSION_RECORD`` -- unknown
   unit tags or non-finite / missing telemetry. Mixed units are normalized to
   canonical degrees / percent / metres first, so physically identical feeds
   expressed in different units always converge on the same verdict.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from ..geologist_pref_prep.contracts import AGE_TIER_LIMITS, AgeTier
from .contracts import (
    _BORROWED_PROVENANCE_STATES,
    _PENDING_SIGNATURE_STATES,
    _REVOKED_STATES,
    ADMISSION_REJECT_REASONS,
    AdmissionClearance,
    AdmissionGateError,
    AdmissionGateReport,
    AdmissionRejection,
    BORROWED_PROVENANCE_REASON,
    CANONICAL_ELEVATION_UNIT,
    CANONICAL_MOISTURE_UNIT,
    CANONICAL_SLOPE_UNIT,
    ELEVATION_UNIT_ALIASES,
    MALFORMED_ADMISSION_REASON,
    MOISTURE_UNIT_ALIASES,
    RECON_REVOKED_REASON,
    SIGNATURE_PENDING_REASON,
    SLOPE_RED_LINE_REASON,
    SLOPE_UNIT_ALIASES,
    UNSUPPORTED_UNIT_REASON,
)

_RADIANS_PER_DEGREE = math.pi / 180.0
_FEET_PER_METRE = 3.2808398950131235


def _normalize_token(value: Any) -> str:
    return str(value if value is not None else "").strip().lower().replace("-", "_").replace(" ", "_")


class OutcropAdmissionGate:
    """Stateless hard admission gate producing canonicalized, auditable verdicts."""

    def __init__(self, reject_on_borrowed_provenance: bool = True) -> None:
        self._reject_on_borrowed = bool(reject_on_borrowed_provenance)

    # ------------------------------------------------------------------ units
    @staticmethod
    def _resolve_unit(
        raw_unit: Any,
        aliases: Mapping[str, str],
        canonical: str,
        field_name: str,
        stop_id: str,
    ) -> str:
        token = _normalize_token(raw_unit)
        if token == "":
            return canonical
        resolved = aliases.get(token)
        if resolved is None:
            raise AdmissionGateError(
                f"{UNSUPPORTED_UNIT_REASON}: stop={stop_id} field={field_name} unit={raw_unit!r}"
            )
        return resolved

    @staticmethod
    def _canonicalize_slope(value: float, unit: str) -> float:
        if unit == "radian":
            return value / _RADIANS_PER_DEGREE
        return value

    @staticmethod
    def _canonicalize_moisture(value: float, unit: str) -> float:
        if unit == "fraction":
            return value * 100.0
        return value

    @staticmethod
    def _canonicalize_elevation(value: float, unit: str) -> float:
        if unit == "foot":
            return value / _FEET_PER_METRE
        return value

    # ------------------------------------------------------------- lifecycle
    @staticmethod
    def _extract_recon_status(item: Mapping[str, Any]) -> str:
        for key in ("recon_status", "reconnaissance_status", "record_status", "status"):
            if key in item and str(item[key]).strip():
                return _normalize_token(item[key])
        # Default: an un-tagged legacy record is treated as an active, signed observation.
        return "active"

    @staticmethod
    def _extract_signature_status(item: Mapping[str, Any]) -> str:
        for key in ("signature_status", "countersign_status", "signoff_status"):
            if key in item and str(item[key]).strip():
                return _normalize_token(item[key])
        return "signed"

    @staticmethod
    def _extract_provenance(item: Mapping[str, Any]) -> str:
        for key in ("data_provenance", "provenance", "measurement_source", "source"):
            if key in item and str(item[key]).strip():
                return _normalize_token(item[key])
        return "local"

    @staticmethod
    def _extract_valley_ids(item: Mapping[str, Any]) -> tuple[str | None, str | None]:
        outcrop_valley = item.get("outcrop_valley_id") or item.get("valley_id")
        measurement_valley = item.get("measurement_valley_id") or item.get("source_valley_id")
        ov = str(outcrop_valley).strip() if outcrop_valley is not None and str(outcrop_valley).strip() else None
        mv = (
            str(measurement_valley).strip()
            if measurement_valley is not None and str(measurement_valley).strip()
            else None
        )
        return ov, mv

    # ------------------------------------------------------------ one record
    def evaluate(
        self,
        item: Mapping[str, Any],
        age_tier: AgeTier,
    ) -> AdmissionClearance:
        """Evaluate a single raw outcrop mapping and return its admission verdict."""
        stop_id = str(item.get("stop_id", "")).strip() or "UNKNOWN"
        profile = AGE_TIER_LIMITS[age_tier]

        recon_status = self._extract_recon_status(item)
        signature_status = self._extract_signature_status(item)
        provenance = self._extract_provenance(item)
        outcrop_valley, measurement_valley = self._extract_valley_ids(item)

        try:
            slope_unit = self._resolve_unit(
                item.get("slope_dip_unit"), SLOPE_UNIT_ALIASES, CANONICAL_SLOPE_UNIT,
                "slope_dip_deg", stop_id,
            )
            moisture_unit = self._resolve_unit(
                item.get("cliff_moisture_unit"), MOISTURE_UNIT_ALIASES, CANONICAL_MOISTURE_UNIT,
                "cliff_moisture_pct", stop_id,
            )
            elevation_unit = self._resolve_unit(
                item.get("trail_elevation_unit"), ELEVATION_UNIT_ALIASES, CANONICAL_ELEVATION_UNIT,
                "trail_elevation_m", stop_id,
            )
            raw_slope = float(item["slope_dip_deg"])
            raw_moisture = float(item["cliff_moisture_pct"])
            raw_elevation = float(item["trail_elevation_m"])
            if not all(math.isfinite(v) for v in (raw_slope, raw_moisture, raw_elevation)):
                raise ValueError("non-finite telemetry")
        except (AdmissionGateError, KeyError, TypeError, ValueError) as exc:
            return self._reject(
                stop_id, item,
                reason=UNSUPPORTED_UNIT_REASON if isinstance(exc, AdmissionGateError) else MALFORMED_ADMISSION_REASON,
                detail=f"Telemetry/unit validation failed: {exc}",
                field_name="terrain_telemetry",
                recon_status=recon_status,
                signature_status=signature_status,
                provenance=provenance,
                measurement_valley=measurement_valley,
                outcrop_valley=outcrop_valley,
                slope_unit=slope_unit if "slope_unit" in locals() else CANONICAL_SLOPE_UNIT,
                moisture_unit=moisture_unit if "moisture_unit" in locals() else CANONICAL_MOISTURE_UNIT,
                elevation_unit=elevation_unit if "elevation_unit" in locals() else CANONICAL_ELEVATION_UNIT,
                slope=float("nan"), moisture=float("nan"), elevation=float("nan"),
            )

        slope = self._canonicalize_slope(raw_slope, slope_unit)
        moisture = self._canonicalize_moisture(raw_moisture, moisture_unit)
        elevation = self._canonicalize_elevation(raw_elevation, elevation_unit)

        # Rule 1: revoked reconnaissance record (late withdrawal still invalidates).
        if recon_status in _REVOKED_STATES:
            return self._reject(
                stop_id, item, RECON_REVOKED_REASON,
                f"Reconnaissance record status {recon_status!r} has been withdrawn; it cannot back an admission form.",
                "recon_status", recon_status, signature_status, provenance,
                measurement_valley, outcrop_valley, slope_unit, moisture_unit, elevation_unit,
                slope, moisture, elevation,
            )

        # Rule 2: unsigned / pending countersignature.
        if signature_status in _PENDING_SIGNATURE_STATES or recon_status in _PENDING_SIGNATURE_STATES:
            return self._reject(
                stop_id, item, SIGNATURE_PENDING_REASON,
                f"Reconnaissance record signature status {signature_status!r} is not countersigned; "
                "pending records carry no admission authority.",
                "signature_status", recon_status, signature_status, provenance,
                measurement_valley, outcrop_valley, slope_unit, moisture_unit, elevation_unit,
                slope, moisture, elevation,
            )

        # Rule 3: borrowed / cross-valley proxy telemetry.
        cross_valley = (
            outcrop_valley is not None
            and measurement_valley is not None
            and outcrop_valley != measurement_valley
        )
        if self._reject_on_borrowed and (provenance in _BORROWED_PROVENANCE_STATES or cross_valley):
            detail = (
                f"Telemetry provenance {provenance!r} measurement_valley={measurement_valley!r} does not "
                f"belong to outcrop valley {outcrop_valley!r}; neighbor-valley readings may mask local slope hazards."
            )
            return self._reject(
                stop_id, item, BORROWED_PROVENANCE_REASON, detail,
                "data_provenance", recon_status, signature_status, provenance,
                measurement_valley, outcrop_valley, slope_unit, moisture_unit, elevation_unit,
                slope, moisture, elevation,
            )

        # Rule 4: hard slope red line for the requesting age tier.
        if slope > profile.max_slope_dip_deg:
            return self._reject(
                stop_id, item, SLOPE_RED_LINE_REASON,
                f"Canonical slope {slope:.4f} deg exceeds {age_tier.value} red line "
                f"{profile.max_slope_dip_deg:.4f} deg; outcrop is barred from the admission form.",
                "slope_dip_deg", recon_status, signature_status, provenance,
                measurement_valley, outcrop_valley, slope_unit, moisture_unit, elevation_unit,
                slope, moisture, elevation,
            )

        basis = (
            f"slope={slope:.4f}deg<=red_line[{age_tier.value}]={profile.max_slope_dip_deg:.4f}deg",
            f"recon_status={recon_status or 'active'} not revoked",
            f"signature_status={signature_status or 'signed'} countersigned",
            f"provenance={provenance} valley_match={not cross_valley}",
            f"units canonicalized=({CANONICAL_SLOPE_UNIT},{CANONICAL_MOISTURE_UNIT},{CANONICAL_ELEVATION_UNIT})",
        )
        return AdmissionClearance(
            stop_id=stop_id,
            admitted=True,
            slope_dip_deg=slope,
            cliff_moisture_pct=moisture,
            trail_elevation_m=elevation,
            slope_unit_resolved=slope_unit,
            moisture_unit_resolved=moisture_unit,
            elevation_unit_resolved=elevation_unit,
            recon_status=recon_status,
            signature_status=signature_status,
            provenance=provenance,
            measurement_valley_id=measurement_valley,
            outcrop_valley_id=outcrop_valley,
            release_basis=basis,
            rejection=None,
        )

    def evaluate_batch(
        self,
        items: Sequence[Mapping[str, Any]],
        age_tier: AgeTier,
    ) -> AdmissionGateReport:
        """Evaluate every candidate; admission order follows input order deterministically."""
        admitted: list[AdmissionClearance] = []
        rejected: list[AdmissionRejection] = []
        for item in items:
            verdict = self.evaluate(item, age_tier)
            if verdict.admitted:
                admitted.append(verdict)
            elif verdict.rejection is not None:
                rejected.append(verdict.rejection)
        return AdmissionGateReport(
            admitted=tuple(admitted),
            rejected=tuple(rejected),
            canonical_units={
                "slope_dip_deg": CANONICAL_SLOPE_UNIT,
                "cliff_moisture_pct": CANONICAL_MOISTURE_UNIT,
                "trail_elevation_m": CANONICAL_ELEVATION_UNIT,
            },
        )

    # ---------------------------------------------------------------- helper
    @staticmethod
    def _reject(
        stop_id: str,
        item: Mapping[str, Any],
        reason: str,
        detail: str,
        field_name: str | None,
        recon_status: str,
        signature_status: str,
        provenance: str,
        measurement_valley: str | None,
        outcrop_valley: str | None,
        slope_unit: str,
        moisture_unit: str,
        elevation_unit: str,
        slope: float,
        moisture: float,
        elevation: float,
    ) -> AdmissionClearance:
        rejection = AdmissionRejection(
            stop_id=stop_id, reason_code=reason, detail=detail, field_name=field_name
        )
        return AdmissionClearance(
            stop_id=stop_id,
            admitted=False,
            slope_dip_deg=slope,
            cliff_moisture_pct=moisture,
            trail_elevation_m=elevation,
            slope_unit_resolved=slope_unit,
            moisture_unit_resolved=moisture_unit,
            elevation_unit_resolved=elevation_unit,
            recon_status=recon_status,
            signature_status=signature_status,
            provenance=provenance,
            measurement_valley_id=measurement_valley,
            outcrop_valley_id=outcrop_valley,
            release_basis=(),
            rejection=rejection,
        )
