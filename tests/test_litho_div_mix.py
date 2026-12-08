"""Unit tests for litho_div_mix quota conservation and sliding-window anti-streak."""

from __future__ import annotations

import unittest

from geopark_fossil_rank.litho_div_mix import (
    LithoDivError,
    LithoDivMixer,
    LithologyQuotaRule,
)
from geopark_fossil_rank.outcrop_match_ranker import CalibratedOutcropScore


def _cand(stop_id: str, lith: str, era: str, score: float) -> CalibratedOutcropScore:
    return CalibratedOutcropScore(
        stop_id=stop_id,
        outcrop_name=f"Outcrop {stop_id}",
        lithology=lith,
        geologic_era=era,
        raw_utility=score,
        calibrated_confidence=0.85,
        softmax_probs=(0.85, 0.15),
        logsumexp_value=3.0,
        helmholtz_energy=-3.0,
        composite_score=score,
        is_ood=False,
    )


class TestLithoDivMixer(unittest.TestCase):
    def setUp(self) -> None:
        self.mixer = LithoDivMixer()

    def test_largest_remainder_quota_conservation(self) -> None:
        ratios = {"shale": 0.35, "limestone": 0.35, "sandstone": 0.20, "dolostone": 0.10}
        for total in (1, 3, 5, 7, 10, 13):
            allocated, _ = self.mixer.allocate_quotas_largest_remainder(total, ratios)
            self.assertEqual(sum(allocated.values()), total)
            self.assertTrue(all(v >= 0 for v in allocated.values()))

    def test_sliding_window_prevents_consecutive_shale_streak(self) -> None:
        pool = [
            _cand("SH-1", "shale", "cambrian", 9.9),
            _cand("SH-2", "shale", "cambrian", 9.8),
            _cand("SH-3", "shale", "cambrian", 9.7),
            _cand("LM-1", "limestone", "jurassic", 9.2),
            _cand("LM-2", "limestone", "jurassic", 8.9),
            _cand("SD-1", "sandstone", "devonian", 8.6),
            _cand("DL-1", "dolostone", "ordovician", 8.4),
        ]
        rule = LithologyQuotaRule(
            target_ratios={"shale": 0.35, "limestone": 0.35, "sandstone": 0.20, "dolostone": 0.10},
            sliding_window_size=3,
            max_lithology_per_window=1,
            max_consecutive_era=2,
        )
        plan = self.mixer.diversify(pool, top_k=6, rule=rule)
        self.assertEqual(len(plan.selected_stops), 6)
        self.assertEqual(plan.max_lithology_streak, 1)
        self.assertEqual(plan.quota_report.conserved_total, 6)
        self.assertGreater(plan.lithology_ild, 0.5)

    def test_quota_conservation_with_sufficient_diverse_pool(self) -> None:
        pool = [
            _cand("S1", "shale", "cambrian", 8.0),
            _cand("S2", "shale", "cambrian", 7.8),
            _cand("S3", "shale", "cambrian", 7.5),
            _cand("L1", "limestone", "jurassic", 7.9),
            _cand("L2", "limestone", "jurassic", 7.7),
            _cand("L3", "limestone", "jurassic", 7.4),
            _cand("D1", "sandstone", "devonian", 7.6),
            _cand("O1", "dolostone", "ordovician", 7.3),
        ]
        rule = LithologyQuotaRule(
            target_ratios={"shale": 0.35, "limestone": 0.35, "sandstone": 0.20, "dolostone": 0.10},
            sliding_window_size=3,
            max_lithology_per_window=1,
        )
        plan = self.mixer.diversify(pool, top_k=7, rule=rule)
        self.assertEqual(plan.quota_report.conserved_total, 7)
        self.assertEqual(sum(plan.quota_report.actual_counts.values()), 7)
        self.assertEqual(plan.quota_report.unmet_quotas, {})

    def test_constrained_pool_relaxes_window_with_explicit_positions(self) -> None:
        pool = [
            _cand("ONLY-SH-1", "shale", "cambrian", 8.0),
            _cand("ONLY-SH-2", "shale", "cambrian", 7.5),
            _cand("ONLY-SH-3", "shale", "cambrian", 7.0),
        ]
        rule = LithologyQuotaRule(
            target_ratios={"shale": 0.5, "limestone": 0.5},
            sliding_window_size=3,
            max_lithology_per_window=1,
        )
        plan = self.mixer.diversify(pool, top_k=3, rule=rule)
        self.assertEqual(len(plan.selected_stops), 3)
        self.assertEqual(plan.relaxed_positions, (2, 3))
        self.assertFalse(plan.selected_stops[1].window_rule_satisfied)

    def test_compute_lithology_ild_zero_for_monolith_and_high_for_varied(self) -> None:
        pool = [
            _cand("A", "shale", "cambrian", 5.0),
            _cand("B", "limestone", "jurassic", 4.9),
            _cand("C", "sandstone", "devonian", 4.8),
        ]
        rule = LithologyQuotaRule(target_ratios={"shale": 0.34, "limestone": 0.33, "sandstone": 0.33})
        varied = self.mixer.diversify(pool, top_k=3, rule=rule)
        self.assertAlmostEqual(varied.lithology_ild, 1.0, places=6)

        mono_pool = [_cand("M1", "shale", "cambrian", 5.0), _cand("M2", "shale", "cambrian", 4.0)]
        mono = self.mixer.diversify(mono_pool, top_k=2, rule=rule)
        self.assertEqual(mono.lithology_ild, 0.0)

    def test_invalid_ratios_or_top_k_raise(self) -> None:
        with self.assertRaises(LithoDivError):
            self.mixer.allocate_quotas_largest_remainder(5, {"shale": 0.0})
        with self.assertRaises(LithoDivError):
            self.mixer.diversify(
                [_cand("A", "shale", "cambrian", 5.0)],
                top_k=0,
                rule=LithologyQuotaRule(target_ratios={"shale": 1.0}),
            )


if __name__ == "__main__":
    unittest.main()
