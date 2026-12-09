"""Unit tests for the field-recon outcrop admission gate hard rules."""

from __future__ import annotations

import math
import unittest

from geopark_fossil_rank.geologist_pref_prep import AgeTier
from geopark_fossil_rank.outcrop_admission import (
    BORROWED_PROVENANCE_REASON,
    MALFORMED_ADMISSION_REASON,
    OutcropAdmissionGate,
    RECON_REVOKED_REASON,
    SIGNATURE_PENDING_REASON,
    SLOPE_RED_LINE_REASON,
    UNSUPPORTED_UNIT_REASON,
)


def _base_payload(**overrides):
    payload = {
        "stop_id": "OUT-1",
        "slope_dip_deg": 24.5,
        "cliff_moisture_pct": 18.2,
        "trail_elevation_m": 420.0,
        "recon_status": "signed",
        "signature_status": "countersigned",
        "data_provenance": "local",
    }
    payload.update(overrides)
    return payload


class TestOutcropAdmissionGate(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = OutcropAdmissionGate()

    def test_clean_local_signed_record_is_admitted_with_basis(self) -> None:
        verdict = self.gate.evaluate(_base_payload(), AgeTier.MIDDLE_SCHOOL)
        self.assertTrue(verdict.admitted)
        self.assertIsNone(verdict.rejection)
        self.assertTrue(any("red_line" in b for b in verdict.release_basis))
        self.assertTrue(any("units canonicalized" in b for b in verdict.release_basis))

    def test_revoked_and_withdrawn_recon_are_rejected_even_after_late_arrival(self) -> None:
        for state in ("revoked", "withdrawn", "撤回", "作废"):
            verdict = self.gate.evaluate(_base_payload(recon_status=state), AgeTier.RESEARCH)
            self.assertFalse(verdict.admitted, state)
            self.assertEqual(verdict.rejection.reason_code, RECON_REVOKED_REASON)

    def test_pending_signature_records_carry_no_authority(self) -> None:
        for state in ("pending", "unsigned", "待签", "draft"):
            verdict = self.gate.evaluate(_base_payload(signature_status=state), AgeTier.RESEARCH)
            self.assertFalse(verdict.admitted)
            self.assertEqual(verdict.rejection.reason_code, SIGNATURE_PENDING_REASON)

    def test_borrowed_neighbor_valley_readings_are_rejected(self) -> None:
        # Explicit borrowed provenance tag.
        v1 = self.gate.evaluate(
            _base_payload(data_provenance="neighbor_valley", outcrop_valley_id="V1",
                          measurement_valley_id="V2"),
            AgeTier.RESEARCH,
        )
        self.assertEqual(v1.rejection.reason_code, BORROWED_PROVENANCE_REASON)
        # Cross-valley id mismatch even without a textual provenance tag.
        v2 = self.gate.evaluate(
            _base_payload(outcrop_valley_id="DEEP", measurement_valley_id="NEIGHBOR"),
            AgeTier.RESEARCH,
        )
        self.assertEqual(v2.rejection.reason_code, BORROWED_PROVENANCE_REASON)
        # Same-valley local measurement is admitted.
        v3 = self.gate.evaluate(
            _base_payload(outcrop_valley_id="DEEP", measurement_valley_id="DEEP"),
            AgeTier.RESEARCH,
        )
        self.assertTrue(v3.admitted)

    def test_slope_red_line_is_hard_reject_per_age_tier(self) -> None:
        # Research red line is 65 deg.
        over = self.gate.evaluate(_base_payload(slope_dip_deg=65.001), AgeTier.RESEARCH)
        self.assertEqual(over.rejection.reason_code, SLOPE_RED_LINE_REASON)
        # Exactly at the red line is admitted.
        at_line = self.gate.evaluate(_base_payload(slope_dip_deg=65.0), AgeTier.RESEARCH)
        self.assertTrue(at_line.admitted)
        # Elementary red line is 28 deg.
        elementary = self.gate.evaluate(_base_payload(slope_dip_deg=28.1), AgeTier.ELEMENTARY)
        self.assertEqual(elementary.rejection.reason_code, SLOPE_RED_LINE_REASON)

    def test_radian_slope_above_red_line_is_still_caught_after_unit_canonicalization(self) -> None:
        radian_payload = _base_payload(
            slope_dip_deg=math.radians(70.0), slope_dip_unit="radian"
        )
        verdict = self.gate.evaluate(radian_payload, AgeTier.RESEARCH)
        self.assertFalse(verdict.admitted)
        self.assertEqual(verdict.rejection.reason_code, SLOPE_RED_LINE_REASON)
        self.assertAlmostEqual(verdict.slope_dip_deg, 70.0, places=9)

    def test_mixed_units_canonicalize_to_identical_physical_values(self) -> None:
        degree = self.gate.evaluate(_base_payload(), AgeTier.MIDDLE_SCHOOL)
        converted = self.gate.evaluate(
            _base_payload(
                slope_dip_deg=math.radians(24.5),
                slope_dip_unit="radian",
                cliff_moisture_pct=0.182,
                cliff_moisture_unit="fraction",
                trail_elevation_m=420.0 * 3.2808398950131235,
                trail_elevation_unit="foot",
            ),
            AgeTier.MIDDLE_SCHOOL,
        )
        self.assertTrue(converted.admitted)
        self.assertAlmostEqual(degree.slope_dip_deg, converted.slope_dip_deg, places=9)
        self.assertAlmostEqual(degree.cliff_moisture_pct, converted.cliff_moisture_pct, places=9)
        self.assertAlmostEqual(degree.trail_elevation_m, converted.trail_elevation_m, places=6)

    def test_unknown_unit_and_malformed_telemetry_are_quarantined(self) -> None:
        bad_unit = self.gate.evaluate(
            _base_payload(slope_dip_unit="furlong"), AgeTier.RESEARCH
        )
        self.assertEqual(bad_unit.rejection.reason_code, UNSUPPORTED_UNIT_REASON)
        missing = _base_payload()
        del missing["cliff_moisture_pct"]
        malformed = self.gate.evaluate(missing, AgeTier.RESEARCH)
        self.assertEqual(malformed.rejection.reason_code, MALFORMED_ADMISSION_REASON)

    def test_batch_report_is_deterministic_and_partitions_all_records(self) -> None:
        items = [
            _base_payload(stop_id="A"),
            _base_payload(stop_id="B", recon_status="revoked"),
            _base_payload(stop_id="C", slope_dip_deg=80.0),
        ]
        r1 = self.gate.evaluate_batch(items, AgeTier.RESEARCH)
        r2 = self.gate.evaluate_batch(items, AgeTier.RESEARCH)
        self.assertEqual([v.stop_id for v in r1.admitted], [v.stop_id for v in r2.admitted])
        self.assertEqual(len(r1.admitted) + len(r1.rejected), len(items))
        self.assertEqual({r.stop_id for r in r1.rejected}, {"B", "C"})


if __name__ == "__main__":
    unittest.main()
