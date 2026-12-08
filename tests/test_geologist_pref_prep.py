"""Unit tests for geologist_pref_prep request parsing and candidate validation."""

from __future__ import annotations

import unittest

from geopark_fossil_rank.geologist_pref_prep import (
    AgeTier,
    GeologistPrefService,
    LeaderFieldRequest,
    LeaderPrepError,
)


class TestGeologistPrefService(unittest.TestCase):
    def setUp(self) -> None:
        self.service = GeologistPrefService()

    def test_resolve_age_tier_aliases_and_invalid_raises(self) -> None:
        self.assertEqual(self.service.resolve_age_tier("小学"), AgeTier.ELEMENTARY)
        self.assertEqual(self.service.resolve_age_tier("high_school"), AgeTier.MIDDLE_SCHOOL)
        self.assertEqual(self.service.resolve_age_tier("undergrad"), AgeTier.UNIVERSITY)
        self.assertEqual(self.service.resolve_age_tier("科考"), AgeTier.RESEARCH)
        with self.assertRaises(LeaderPrepError):
            self.service.resolve_age_tier("unknown_cohort")

    def test_parse_fossil_horizon_bilingual(self) -> None:
        spec_zh = self.service.parse_fossil_horizon("寒武纪三叶虫页岩")
        self.assertEqual(spec_zh.geologic_era, "cambrian")
        self.assertEqual(spec_zh.lithology, "shale")
        self.assertEqual(spec_zh.target_taxon, "trilobite")

        spec_en = self.service.parse_fossil_horizon("jurassic_ammonite_limestone")
        self.assertEqual(spec_en.geologic_era, "jurassic")
        self.assertEqual(spec_en.lithology, "limestone")
        self.assertEqual(spec_en.target_taxon, "ammonite")

    def test_prepare_request_flags_oversized_cohort_split(self) -> None:
        req = LeaderFieldRequest(
            leader_id="L-101",
            group_size=75,
            age_tier="elementary",
            target_horizon="cambrian_trilobite_shale",
            inspection_utc="2026-06-15T07:00:00Z",
            top_k=5,
        )
        intent = self.service.prepare_request(req)
        self.assertTrue(intent.split_cohort_recommended)
        self.assertEqual(intent.cohort_count, 3)
        self.assertEqual(intent.diagnostics[0].code, "COHORT_SPLIT_RECOMMENDED")
        self.assertEqual(intent.preferred_lithologies, ("shale",))

    def test_prepare_request_rejects_invalid_bounds(self) -> None:
        with self.assertRaises(LeaderPrepError):
            self.service.prepare_request(
                {
                    "leader_id": "L-102",
                    "group_size": 0,
                    "age_tier": "university",
                    "target_horizon": "jurassic_limestone",
                    "inspection_utc": "2026-06-15T07:00:00Z",
                }
            )
        with self.assertRaises(LeaderPrepError):
            self.service.prepare_request(
                {
                    "leader_id": "L-102",
                    "group_size": 10,
                    "age_tier": "university",
                    "target_horizon": "jurassic_limestone",
                    "inspection_utc": "2026-06-15T07:00:00Z",
                    "top_k": 99,
                }
            )

    def test_parse_candidates_filters_capacity_and_malformed_rows(self) -> None:
        intent = self.service.prepare_request(
            {
                "leader_id": "L-103",
                "group_size": 40,
                "age_tier": "elementary",
                "target_horizon": "cambrian_trilobite_shale",
                "inspection_utc": "2026-06-15T07:00:00Z",
            }
        )
        raw = [
            {
                "stop_id": "S1",
                "outcrop_name": "Valid Shale",
                "lithology": "页岩",
                "geologic_era": "cambrian",
                "fossil_horizon": "cambrian_trilobite_shale",
                "difficulty_tier": "elementary",
                "max_group_capacity": 45,
                "slope_dip_deg": 20.0,
                "cliff_moisture_pct": 15.0,
                "trail_elevation_m": 400.0,
                "scree_index": 0.15,
                "visibility_score": 0.9,
                "aspect_logits": [3.0, 2.0, 1.0],
            },
            {
                "stop_id": "S2",
                "outcrop_name": "Small Capacity",
                "lithology": "limestone",
                "geologic_era": "jurassic",
                "max_group_capacity": 20,
                "slope_dip_deg": 18.0,
                "cliff_moisture_pct": 12.0,
                "trail_elevation_m": 350.0,
            },
            {
                "stop_id": "S3",
                "outcrop_name": "NaN Slope",
                "lithology": "sandstone",
                "geologic_era": "devonian",
                "max_group_capacity": 50,
                "slope_dip_deg": float("nan"),
                "cliff_moisture_pct": 12.0,
                "trail_elevation_m": 350.0,
            },
        ]
        parsed, rejected = self.service.parse_candidates(intent, raw, strict_capacity_filter=True)
        self.assertEqual([c.stop_id for c in parsed], ["S1"])
        self.assertEqual(parsed[0].horizon_alignment, 1.0)
        self.assertEqual(len(rejected), 2)
        self.assertIn("CAPACITY_EXCEEDED", rejected[0]["reason"])
        self.assertIn("MALFORMED_CANDIDATE", rejected[1]["reason"])

    def test_safety_fit_marks_steep_outcrops_for_elementary(self) -> None:
        intent = self.service.prepare_request(
            {
                "leader_id": "L-104",
                "group_size": 20,
                "age_tier": "elementary",
                "target_horizon": "devonian_flora_sandstone",
                "inspection_utc": "2026-06-15T07:00:00Z",
            }
        )
        raw = [
            {
                "stop_id": "S-STEEP",
                "outcrop_name": "Steep Cliff",
                "lithology": "sandstone",
                "geologic_era": "devonian",
                "fossil_horizon": "devonian_flora_sandstone",
                "difficulty_tier": "research",
                "max_group_capacity": 30,
                "slope_dip_deg": 45.0,
                "cliff_moisture_pct": 14.0,
                "trail_elevation_m": 520.0,
                "scree_index": 0.42,
                "visibility_score": 0.88,
                "aspect_logits": [2.8, 2.0, 1.0],
            }
        ]
        parsed, rejected = self.service.parse_candidates(intent, raw)
        self.assertEqual(len(rejected), 0)
        self.assertFalse(parsed[0].safety_fit)


if __name__ == "__main__":
    unittest.main()
