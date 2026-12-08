"""Unit tests for outcrop_match_ranker numerical stability, OOD, and batch invariance."""

from __future__ import annotations

import math
import unittest

from geopark_fossil_rank.geologist_pref_prep import GeologistPrefService
from geopark_fossil_rank.outcrop_match_ranker import (
    OOD_REJECTED_REASON,
    OutcropMatchRanker,
    OutcropRankerError,
    OutcropScoreInput,
    RankerModelWeights,
)
from geopark_fossil_rank.stratum_welford_norm import StandardizedTerrainRow


def _make_terrain(stop_id: str, scale: float = 0.2) -> StandardizedTerrainRow:
    z = {
        "slope_dip_deg": scale,
        "cliff_moisture_pct": -scale,
        "trail_elevation_m": scale * 0.5,
        "scree_index": -scale * 0.5,
    }
    inv = {k: 1.0 for k in z}
    l2 = math.sqrt(sum(v * v for v in z.values()))
    return StandardizedTerrainRow(stop_id=stop_id, z_scores=z, inv_std=inv, l2_norm=l2)


class TestOutcropMatchRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.pref = GeologistPrefService()
        self.intent = self.pref.prepare_request(
            {
                "leader_id": "L-RANK-01",
                "group_size": 25,
                "age_tier": "middle_school",
                "target_horizon": "cambrian_trilobite_shale",
                "inspection_utc": "2026-06-15T07:00:00Z",
                "top_k": 5,
            }
        )

    def test_extreme_logits_match_decimal_oracle(self) -> None:
        logits = (500.0, 498.5, -500.0, 0.0)
        probs = OutcropMatchRanker.shifted_softmax(logits, temperature=1.25)
        oracle = OutcropMatchRanker.decimal_softmax_oracle(logits, temperature=1.25, precision=50)
        lse = OutcropMatchRanker.shifted_logsumexp(logits)

        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        for p, ref in zip(probs, oracle):
            self.assertTrue(math.isfinite(p))
            self.assertLess(abs(p - ref), 1e-6)

    def test_helmholtz_energy_rejects_low_evidence_and_high_norm_ood(self) -> None:
        ranker = OutcropMatchRanker(
            RankerModelWeights(temperature=1.25, ood_energy_threshold=-0.35, ood_feature_norm_limit=4.2)
        )
        in_dist = OutcropScoreInput(
            stop_id="IN-01",
            outcrop_name="Cambrian Shale",
            lithology="shale",
            geologic_era="cambrian",
            fossil_horizon="cambrian_trilobite_shale",
            horizon_alignment=1.0,
            visibility_score=0.92,
            safety_fit=True,
            aspect_logits=(3.8, 2.9, 1.4, 0.8),
            terrain_row=_make_terrain("IN-01", 0.3),
        )
        ood_low_logits = OutcropScoreInput(
            stop_id="OOD-LOW",
            outcrop_name="Unknown Basalt Dykes",
            lithology="sandstone",
            geologic_era="devonian",
            fossil_horizon="unknown",
            horizon_alignment=0.1,
            visibility_score=0.4,
            safety_fit=True,
            aspect_logits=(-1.8, -2.0, -2.1, -2.5),
            terrain_row=_make_terrain("OOD-LOW", 0.2),
        )
        ood_high_norm = OutcropScoreInput(
            stop_id="OOD-NORM",
            outcrop_name="Collapsed Karst Fault",
            lithology="limestone",
            geologic_era="jurassic",
            fossil_horizon="jurassic_limestone",
            horizon_alignment=0.6,
            visibility_score=0.8,
            safety_fit=False,
            aspect_logits=(2.4, 1.8, 1.0, 0.5),
            terrain_row=_make_terrain("OOD-NORM", 4.5),
        )

        res = ranker.rank_batch([in_dist, ood_low_logits, ood_high_norm], self.intent, config_hash="cfg-v1")
        self.assertEqual([c.stop_id for c in res.scored_candidates], ["IN-01"])
        ood_ids = {c.stop_id: c for c in res.ood_rejected}
        self.assertIn("OOD-LOW", ood_ids)
        self.assertIn("OOD-NORM", ood_ids)
        self.assertEqual(ood_ids["OOD-LOW"].ood_reason, OOD_REJECTED_REASON)
        self.assertEqual(ood_ids["OOD-NORM"].ood_reason, OOD_REJECTED_REASON)

    def test_batch_invariance_single_vs_padded_batch(self) -> None:
        ranker = OutcropMatchRanker()
        target = OutcropScoreInput(
            stop_id="TARGET",
            outcrop_name="Target Outcrop",
            lithology="shale",
            geologic_era="cambrian",
            fossil_horizon="cambrian_trilobite_shale",
            horizon_alignment=0.95,
            visibility_score=0.90,
            safety_fit=True,
            aspect_logits=(3.6, 2.5, 1.3, 0.7),
            terrain_row=_make_terrain("TARGET", 0.4),
        )
        single_res = ranker.rank_batch([target], self.intent, config_hash="cfg-inv")
        single_score = single_res.scored_candidates[0]

        mixed_batch = [
            OutcropScoreInput(
                stop_id=f"OTHER-{i}",
                outcrop_name=f"Other {i}",
                lithology="limestone",
                geologic_era="jurassic",
                fossil_horizon="jurassic_limestone",
                horizon_alignment=0.5,
                visibility_score=0.7,
                safety_fit=True,
                aspect_logits=(2.9 + 0.1 * i, 2.0, 1.1, 0.4),
                terrain_row=_make_terrain(f"OTHER-{i}", 0.1 * (i + 1)),
            )
            for i in range(5)
        ]
        padding_items = [
            OutcropScoreInput(
                stop_id=f"PAD-{i}",
                outcrop_name="PAD",
                lithology="shale",
                geologic_era="cambrian",
                fossil_horizon="pad",
                horizon_alignment=0.0,
                visibility_score=0.0,
                safety_fit=False,
                aspect_logits=(0.0,),
                terrain_row=_make_terrain(f"PAD-{i}", 0.0),
                is_padding=True,
            )
            for i in range(2)
        ]
        batch_res = ranker.rank_batch([*mixed_batch, target, *padding_items], self.intent, config_hash="cfg-inv")
        self.assertEqual(batch_res.padding_ignored_count, 2)
        batch_target = next(c for c in batch_res.scored_candidates if c.stop_id == "TARGET")

        self.assertLess(abs(single_score.composite_score - batch_target.composite_score), 1e-6)
        self.assertLess(abs(single_score.helmholtz_energy - batch_target.helmholtz_energy), 1e-6)
        self.assertEqual(single_score.softmax_probs, batch_target.softmax_probs)

    def test_config_hash_cache_hit_and_invalidation(self) -> None:
        ranker = OutcropMatchRanker()
        item = OutcropScoreInput(
            stop_id="C1",
            outcrop_name="C1",
            lithology="shale",
            geologic_era="cambrian",
            fossil_horizon="cambrian_trilobite_shale",
            horizon_alignment=0.8,
            visibility_score=0.9,
            safety_fit=True,
            aspect_logits=(3.2, 2.1, 1.0),
            terrain_row=_make_terrain("C1", 0.2),
        )
        first = ranker.rank_batch([item], self.intent, config_hash="hash-v1")
        second = ranker.rank_batch([item], self.intent, config_hash="hash-v1")
        self.assertEqual(first.cache_status, "MISS")
        self.assertEqual(second.cache_status, "HIT")

        cleared = ranker.invalidate_cache("hash-v2")
        self.assertEqual(cleared, 1)
        third = ranker.rank_batch([item], self.intent, config_hash="hash-v2")
        self.assertEqual(third.cache_status, "MISS")

    def test_ece_decreases_with_calibrated_temperature(self) -> None:
        logits_list = [(4.0, 0.2), (3.5, 0.5), (1.8, 1.1), (2.2, 1.3)]
        labels = [1, 1, 0, 0]
        raw_confs = [max(OutcropMatchRanker.shifted_softmax(lg, temperature=0.3)) for lg in logits_list]
        cal_confs = [max(OutcropMatchRanker.shifted_softmax(lg, temperature=2.2)) for lg in logits_list]
        raw_ece = OutcropMatchRanker.expected_calibration_error(raw_confs, labels, num_bins=5)
        cal_ece = OutcropMatchRanker.expected_calibration_error(cal_confs, labels, num_bins=5)
        self.assertLess(cal_ece, raw_ece)

    def test_invalid_weights_or_empty_logits_raise(self) -> None:
        with self.assertRaises(OutcropRankerError):
            OutcropMatchRanker(RankerModelWeights(temperature=0.0))
        with self.assertRaises(OutcropRankerError):
            OutcropMatchRanker.shifted_softmax(())


if __name__ == "__main__":
    unittest.main()
