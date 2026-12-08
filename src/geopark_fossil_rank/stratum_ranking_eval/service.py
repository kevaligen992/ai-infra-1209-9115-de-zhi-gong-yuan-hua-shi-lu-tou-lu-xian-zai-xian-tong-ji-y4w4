"""Offline evaluator for NDCG@k, MRR, lithology ILD, calibration ECE, and closure exclusion."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from ..litho_div_mix.contracts import DiversifiedStopSlot
from ..outcrop_match_ranker.contracts import CalibratedOutcropScore
from ..rockfall_win_rerank.contracts import RockfallRerankResult
from .contracts import (
    EvalCaseBreakdown,
    EvalQueryCase,
    EvalSuiteReport,
    StratumEvalError,
)


class StratumRankingEvaluator:
    """Computes offline ranking, diversity, calibration, and rockfall safety metrics."""

    @staticmethod
    def compute_dcg_at_k(ranked_ids: Sequence[str], relevance: Mapping[str, float], k: int) -> float:
        """Compute standard base-2 Discounted Cumulative Gain at cutoff k."""
        if k < 1:
            raise StratumEvalError(f"cutoff k must be >= 1, got {k}")
        dcg = 0.0
        for rank_idx, stop_id in enumerate(ranked_ids[:k]):
            rel = float(relevance.get(stop_id, 0.0))
            if rel > 0.0:
                gain = (2.0 ** rel) - 1.0
                dcg += gain / math.log2(rank_idx + 2.0)
        return dcg

    def compute_ndcg_at_k(
        self,
        ranked_ids: Sequence[str],
        relevance: Mapping[str, float],
        k: int,
    ) -> tuple[float, bool]:
        """Compute NDCG@k safely, returning (0.0, True) when no relevant items exist."""
        positive_rels = sorted((float(v) for v in relevance.values() if float(v) > 0.0), reverse=True)
        if not positive_rels:
            return 0.0, True
        idcg = 0.0
        for rank_idx, rel in enumerate(positive_rels[:k]):
            idcg += ((2.0 ** rel) - 1.0) / math.log2(rank_idx + 2.0)
        if idcg <= 0.0:
            return 0.0, True
        dcg = self.compute_dcg_at_k(ranked_ids, relevance, k)
        return round(dcg / idcg, 6), False

    @staticmethod
    def compute_mrr(ranked_ids: Sequence[str], relevance: Mapping[str, float]) -> float:
        """Compute Reciprocal Rank of the first positively graded outcrop."""
        for idx, stop_id in enumerate(ranked_ids):
            if float(relevance.get(stop_id, 0.0)) > 0.0:
                return round(1.0 / (idx + 1.0), 6)
        return 0.0

    @staticmethod
    def compute_lithology_ild(
        ranked_ids: Sequence[str],
        lithologies_by_stop: Mapping[str, str],
        eras_by_stop: Mapping[str, str],
    ) -> float:
        """Compute pairwise Intra-List Diversity for ranked stop IDs."""
        n = len(ranked_ids)
        if n < 2:
            return 0.0
        pairs = 0
        acc = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                pairs += 1
                s_i, s_j = ranked_ids[i], ranked_ids[j]
                lith_diff = 1.0 if lithologies_by_stop.get(s_i) != lithologies_by_stop.get(s_j) else 0.0
                if eras_by_stop:
                    era_diff = 1.0 if eras_by_stop.get(s_i) != eras_by_stop.get(s_j) else 0.0
                    acc += 0.65 * lith_diff + 0.35 * era_diff
                else:
                    acc += lith_diff
        return round(acc / pairs, 6)

    @staticmethod
    def compute_max_streak(
        ranked_ids: Sequence[str],
        lithologies_by_stop: Mapping[str, str],
    ) -> int:
        """Compute maximum consecutive run of identical lithology in ranked list."""
        if not ranked_ids:
            return 0
        best = 1
        cur = 1
        prev = lithologies_by_stop.get(ranked_ids[0], "")
        for stop_id in ranked_ids[1:]:
            cur_lith = lithologies_by_stop.get(stop_id, "")
            if cur_lith and cur_lith == prev:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 1
            prev = cur_lith
        return best

    @staticmethod
    def compute_ece(
        confidences: Sequence[float],
        labels: Sequence[int],
        num_bins: int = 10,
    ) -> float:
        """Compute Expected Calibration Error across confidence bins."""
        if len(confidences) != len(labels):
            raise StratumEvalError("confidences and labels must have equal length.")
        if not confidences:
            return 0.0
        n = len(confidences)
        ece = 0.0
        for b in range(num_bins):
            low = b / num_bins
            high = (b + 1) / num_bins
            bucket = [
                (p, y)
                for p, y in zip(confidences, labels)
                if (low <= p < high) or (b == num_bins - 1 and p >= 1.0)
            ]
            if not bucket:
                continue
            avg_p = sum(p for p, _ in bucket) / len(bucket)
            avg_y = sum(y for _, y in bucket) / len(bucket)
            ece += (len(bucket) / n) * abs(avg_y - avg_p)
        return round(ece, 6)

    def evaluate_case(self, case: EvalQueryCase) -> EvalCaseBreakdown:
        """Evaluate a single query case on relevance, diversity, and closure exclusion."""
        if not case.query_id:
            raise StratumEvalError("query_id must not be empty.")
        cutoff = case.top_k
        ranked_slice = list(case.ranked_stop_ids[:cutoff])
        ndcg, empty_rel = self.compute_ndcg_at_k(ranked_slice, case.relevance_grades, cutoff)
        mrr = self.compute_mrr(ranked_slice, case.relevance_grades)
        ild = self.compute_lithology_ild(
            ranked_slice,
            case.lithologies_by_stop,
            case.eras_by_stop,
        )
        max_streak = self.compute_max_streak(ranked_slice, case.lithologies_by_stop)

        closed_set = set(case.closed_stop_ids)
        violations = tuple(stop_id for stop_id in ranked_slice if stop_id in closed_set)
        return EvalCaseBreakdown(
            query_id=case.query_id,
            ndcg_at_k=ndcg,
            mrr=mrr,
            lithology_ild=ild,
            max_lithology_streak=max_streak,
            closure_violations=violations,
            closure_exclusion_passed=len(violations) == 0,
            has_empty_relevance=empty_rel,
        )

    def evaluate_suite(self, cases: Sequence[EvalQueryCase]) -> EvalSuiteReport:
        """Aggregate offline evaluation metrics across a benchmark suite of queries."""
        if not cases:
            raise StratumEvalError("Evaluation suite requires at least one EvalQueryCase.")
        breakdowns: list[EvalCaseBreakdown] = []
        conf_samples: list[float] = []
        rel_labels: list[int] = []

        total_closed_candidates = 0
        total_violations = 0

        for case in cases:
            bd = self.evaluate_case(case)
            breakdowns.append(bd)
            total_closed_candidates += len(set(case.closed_stop_ids))
            total_violations += len(bd.closure_violations)
            for stop_id in case.ranked_stop_ids[:case.top_k]:
                if stop_id in case.confidences_by_stop:
                    conf_samples.append(float(case.confidences_by_stop[stop_id]))
                    rel_labels.append(1 if float(case.relevance_grades.get(stop_id, 0.0)) > 0.0 else 0)

        non_empty = [b for b in breakdowns if not b.has_empty_relevance]
        denom_rel = len(non_empty) if non_empty else 1
        mean_ndcg = round(sum(b.ndcg_at_k for b in non_empty) / denom_rel, 6) if non_empty else 0.0
        mean_mrr = round(sum(b.mrr for b in non_empty) / denom_rel, 6) if non_empty else 0.0
        mean_ild = round(sum(b.lithology_ild for b in breakdowns) / len(breakdowns), 6)
        worst_streak = max((b.max_lithology_streak for b in breakdowns), default=0)

        if total_closed_candidates == 0:
            exclusion_rate = 1.0
        else:
            exclusion_rate = round(
                max(0.0, 1.0 - (total_violations / total_closed_candidates)),
                6,
            )

        ece = self.compute_ece(conf_samples, rel_labels) if conf_samples else 0.0
        return EvalSuiteReport(
            total_queries=len(cases),
            empty_relevance_queries=sum(1 for b in breakdowns if b.has_empty_relevance),
            mean_ndcg_at_k=mean_ndcg,
            mean_mrr=mean_mrr,
            mean_lithology_ild=mean_ild,
            worst_lithology_streak=worst_streak,
            total_closure_violations=total_violations,
            closure_exclusion_rate=exclusion_rate,
            expected_calibration_error=ece,
            case_breakdowns=tuple(breakdowns),
        )

    @staticmethod
    def build_case_from_pipeline_outputs(
        query_id: str,
        selected_slots: Sequence[DiversifiedStopSlot],
        scored_pool: Sequence[CalibratedOutcropScore],
        rerank_result: RockfallRerankResult,
        relevance_grades: Mapping[str, float],
        top_k: int = 6,
    ) -> EvalQueryCase:
        """Build an EvalQueryCase directly from pipeline slot, score, and closure outputs."""
        lith_map = {s.stop_id: s.lithology for s in scored_pool}
        era_map = {s.stop_id: s.geologic_era for s in scored_pool}
        conf_map = {s.stop_id: s.calibrated_confidence for s in scored_pool}
        for slot in selected_slots:
            lith_map.setdefault(slot.stop_id, slot.lithology)
            era_map.setdefault(slot.stop_id, slot.geologic_era)
            conf_map.setdefault(slot.stop_id, slot.calibrated_confidence)
        closed_ids = tuple(a.stop_id for a in rerank_result.excluded_assessments if a.is_excluded)
        return EvalQueryCase(
            query_id=query_id,
            ranked_stop_ids=tuple(slot.stop_id for slot in selected_slots),
            relevance_grades=dict(relevance_grades),
            lithologies_by_stop=lith_map,
            eras_by_stop=era_map,
            closed_stop_ids=closed_ids,
            confidences_by_stop=conf_map,
            top_k=top_k,
        )
