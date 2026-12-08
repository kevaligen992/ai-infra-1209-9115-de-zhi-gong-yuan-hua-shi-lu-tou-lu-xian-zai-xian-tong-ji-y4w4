"""Unit tests for stratum_ranking_eval offline IR, diversity, and closure safety metrics."""

from __future__ import annotations

import unittest

from geopark_fossil_rank.stratum_ranking_eval import (
    EvalQueryCase,
    StratumEvalError,
    StratumRankingEvaluator,
)


class TestStratumRankingEvaluator(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = StratumRankingEvaluator()

    def test_ndcg_and_mrr_perfect_ranking(self) -> None:
        case = EvalQueryCase(
            query_id="Q-PERF",
            ranked_stop_ids=("A", "B", "C"),
            relevance_grades={"A": 3.0, "B": 2.0, "C": 1.0},
            lithologies_by_stop={"A": "shale", "B": "limestone", "C": "sandstone"},
            eras_by_stop={"A": "cambrian", "B": "jurassic", "C": "devonian"},
            top_k=3,
        )
        bd = self.evaluator.evaluate_case(case)
        self.assertAlmostEqual(bd.ndcg_at_k, 1.0, places=6)
        self.assertAlmostEqual(bd.mrr, 1.0, places=6)
        self.assertAlmostEqual(bd.lithology_ild, 1.0, places=6)
        self.assertEqual(bd.max_lithology_streak, 1)
        self.assertTrue(bd.closure_exclusion_passed)

    def test_empty_relevance_set_returns_zero_without_div_zero(self) -> None:
        case = EvalQueryCase(
            query_id="Q-EMPTY",
            ranked_stop_ids=("A", "B"),
            relevance_grades={},
            lithologies_by_stop={"A": "shale", "B": "limestone"},
            top_k=2,
        )
        bd = self.evaluator.evaluate_case(case)
        self.assertEqual(bd.ndcg_at_k, 0.0)
        self.assertEqual(bd.mrr, 0.0)
        self.assertTrue(bd.has_empty_relevance)

    def test_closure_violation_detected_and_penalizes_exclusion_rate(self) -> None:
        case_viol = EvalQueryCase(
            query_id="Q-VIOL",
            ranked_stop_ids=("C-CLOSED", "SAFE-1"),
            relevance_grades={"SAFE-1": 2.0},
            lithologies_by_stop={"C-CLOSED": "shale", "SAFE-1": "limestone"},
            closed_stop_ids=("C-CLOSED", "C-OTHER"),
            top_k=2,
        )
        suite = self.evaluator.evaluate_suite([case_viol])
        self.assertEqual(suite.total_closure_violations, 1)
        self.assertFalse(suite.case_breakdowns[0].closure_exclusion_passed)
        self.assertEqual(suite.case_breakdowns[0].closure_violations, ("C-CLOSED",))
        self.assertAlmostEqual(suite.closure_exclusion_rate, 0.5, places=6)

    def test_lithology_streak_and_ild_measurement(self) -> None:
        case = EvalQueryCase(
            query_id="Q-STREAK",
            ranked_stop_ids=("S1", "S2", "S3", "L1"),
            relevance_grades={"S1": 2.0, "L1": 1.0},
            lithologies_by_stop={"S1": "shale", "S2": "shale", "S3": "shale", "L1": "limestone"},
            top_k=4,
        )
        bd = self.evaluator.evaluate_case(case)
        self.assertEqual(bd.max_lithology_streak, 3)
        self.assertAlmostEqual(bd.lithology_ild, 0.5, places=6)

    def test_suite_aggregates_ece_and_ignores_empty_rel_in_mean_ndcg(self) -> None:
        c1 = EvalQueryCase(
            query_id="Q1",
            ranked_stop_ids=("A", "B"),
            relevance_grades={"A": 2.0, "B": 0.0},
            lithologies_by_stop={"A": "shale", "B": "limestone"},
            confidences_by_stop={"A": 0.9, "B": 0.2},
            top_k=2,
        )
        c2 = EvalQueryCase(
            query_id="Q2",
            ranked_stop_ids=("C",),
            relevance_grades={},
            lithologies_by_stop={"C": "sandstone"},
            confidences_by_stop={"C": 0.4},
            top_k=1,
        )
        report = self.evaluator.evaluate_suite([c1, c2])
        self.assertEqual(report.total_queries, 2)
        self.assertEqual(report.empty_relevance_queries, 1)
        self.assertAlmostEqual(report.mean_ndcg_at_k, 1.0, places=6)
        self.assertGreaterEqual(report.expected_calibration_error, 0.0)

    def test_empty_suite_or_invalid_cutoff_raises(self) -> None:
        with self.assertRaises(StratumEvalError):
            self.evaluator.evaluate_suite([])
        with self.assertRaises(StratumEvalError):
            self.evaluator.compute_dcg_at_k(["A"], {"A": 1.0}, k=0)


if __name__ == "__main__":
    unittest.main()
