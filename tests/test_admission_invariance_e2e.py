"""End-to-end tests for admission-gated, batch-invariant expedition ranking."""

from __future__ import annotations

import concurrent.futures
import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

from geopark_fossil_rank.pipeline import GeoparkRankingPipeline

REPO_ROOT = Path(__file__).resolve().parents[1]


def _query(**overrides):
    base = {
        "leader_id": "INV-LEAD",
        "group_size": 20,
        "age_tier": "university",
        "target_horizon": "jurassic_ammonite_limestone",
        "inspection_utc": "2026-06-15T20:00:00Z",
        "top_k": 8,
        "strict_capacity_filter": False,
    }
    base.update(overrides)
    return base


class TestAdmissionInvarianceEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.pipeline = GeoparkRankingPipeline(
            db_path=Path(self.tmp.name) / "inv.sqlite",
            config_dir=REPO_ROOT / "configs",
        )
        self.outcrops = copy.deepcopy(self.pipeline._seed_outcrops)

    def tearDown(self) -> None:
        self.pipeline.close()
        self.tmp.cleanup()

    def _score_map(self, outcrops):
        res = self.pipeline.rank_expedition(
            _query(), outcrops=outcrops, record_journal=False
        )
        return {s["stop_id"]: s["composite_score"] for s in res["selected_stops"]}, res

    def test_single_lookup_matches_concurrent_split_batches(self) -> None:
        full_scores, _ = self._score_map(self.outcrops)
        target_id = "OUTCROP-J02"
        target = next(o for o in self.outcrops if o["stop_id"] == target_id)
        others = [o for o in self.outcrops if o["stop_id"] != target_id]
        splits = [others[:3], others[3:6], others[6:], others[:1], [others[0]], []]

        def score_split(extra):
            scores, _ = self._score_map([target] + extra)
            return scores.get(target_id)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            split_scores = list(pool.map(score_split, splits))
        expected = full_scores[target_id]
        for value in split_scores:
            self.assertIsNotNone(value)
            self.assertLess(abs(value - expected), 1e-9)

    def test_large_elevation_offset_preserves_scores_and_risk(self) -> None:
        base_scores, base_res = self._score_map(self.outcrops)
        shifted = copy.deepcopy(self.outcrops)
        for o in shifted:
            o["trail_elevation_m"] += 100000.0
        shift_scores, shift_res = self._score_map(shifted)
        self.assertEqual(
            [s["stop_id"] for s in base_res["selected_stops"]],
            [s["stop_id"] for s in shift_res["selected_stops"]],
        )
        for sid, value in base_scores.items():
            self.assertLess(abs(value - shift_scores[sid]), 1e-9)
        self.assertEqual(
            {o["stop_id"] for o in base_res["ood_rejected"]},
            {o["stop_id"] for o in shift_res["ood_rejected"]},
        )

    def test_unit_converted_feed_produces_identical_form(self) -> None:
        base_scores, base_res = self._score_map(self.outcrops)
        converted = copy.deepcopy(self.outcrops)
        for o in converted:
            o["slope_dip_deg"] = math.radians(o["slope_dip_deg"])
            o["slope_dip_unit"] = "radian"
            o["cliff_moisture_pct"] = o["cliff_moisture_pct"] / 100.0
            o["cliff_moisture_unit"] = "fraction"
        conv_scores, conv_res = self._score_map(converted)
        self.assertEqual(
            [s["stop_id"] for s in base_res["selected_stops"]],
            [s["stop_id"] for s in conv_res["selected_stops"]],
        )
        for sid, value in base_scores.items():
            self.assertLess(abs(value - conv_scores[sid]), 1e-9)

    def test_revoked_pending_borrowed_and_red_line_are_barred(self) -> None:
        revoked = copy.deepcopy(self.outcrops[0])
        revoked["stop_id"] = "E-REVOKED"
        revoked["recon_status"] = "withdrawn"

        pending = copy.deepcopy(self.outcrops[1])
        pending["stop_id"] = "E-PENDING"
        pending["signature_status"] = "pending"

        borrowed = copy.deepcopy(self.outcrops[2])
        borrowed["stop_id"] = "E-BORROW"
        borrowed["data_provenance"] = "neighbor_valley"
        borrowed["outcrop_valley_id"] = "DEEP"
        borrowed["measurement_valley_id"] = "NEIGHBOR"

        redline = copy.deepcopy(self.outcrops[3])
        redline["stop_id"] = "E-REDLINE"
        redline["slope_dip_deg"] = 70.0

        _, res = self._score_map(self.outcrops + [revoked, pending, borrowed, redline])
        codes = {r["stop_id"]: r["reason"].split(":")[0] for r in res["admission_rejected"]}
        selected = {s["stop_id"] for s in res["selected_stops"]}
        self.assertEqual(codes["E-REVOKED"], "RECON_RECORD_REVOKED")
        self.assertEqual(codes["E-PENDING"], "RECON_SIGNATURE_PENDING")
        self.assertEqual(codes["E-BORROW"], "BORROWED_VALLEY_READING")
        self.assertEqual(codes["E-REDLINE"], "SLOPE_RED_LINE_EXCEEDED")
        self.assertTrue(selected.isdisjoint(codes))
        # Every admitted stop carries an auditable release basis.
        self.assertTrue(all(c["release_basis"] for c in res["admission_clearances"]))

    def test_late_withdrawal_invalidates_previously_admissible_record(self) -> None:
        record = copy.deepcopy(self.outcrops[0])
        record["stop_id"] = "E-LATE"
        _, first = self._score_map(self.outcrops + [record])
        self.assertIn("E-LATE", {s["stop_id"] for s in first["selected_stops"]})

        record["recon_status"] = "revoked"
        _, second = self._score_map(self.outcrops + [record])
        codes = {r["stop_id"]: r["reason"].split(":")[0] for r in second["admission_rejected"]}
        self.assertEqual(codes.get("E-LATE"), "RECON_RECORD_REVOKED")
        self.assertNotIn("E-LATE", {s["stop_id"] for s in second["selected_stops"]})

    def test_response_exposes_locked_baseline_diagnostics(self) -> None:
        _, res = self._score_map(self.outcrops)
        self.assertTrue(res["normalization_diagnostics"]["locked_baseline"])
        self.assertTrue(res["normalization_baseline"]["locked"])
        self.assertIn("trail_elevation_m", res["normalization_baseline"]["stats_by_feature"])


if __name__ == "__main__":
    unittest.main()
