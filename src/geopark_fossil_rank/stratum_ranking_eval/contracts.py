"""Data contracts for offline NDCG@k, MRR, lithology ILD, and closure exclusion checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


DEFAULT_EVAL_CUTOFF = 6
DEFAULT_ECE_BINS = 10


class StratumEvalError(ValueError):
    """Raised when evaluation query benchmarks or ranked predictions are invalid."""


@dataclass(frozen=True)
class EvalQueryCase:
    """Single offline evaluation benchmark query with relevance grades and active closures."""

    query_id: str
    ranked_stop_ids: tuple[str, ...]
    relevance_grades: dict[str, float]
    lithologies_by_stop: dict[str, str]
    eras_by_stop: dict[str, str] = field(default_factory=dict)
    closed_stop_ids: tuple[str, ...] = ()
    confidences_by_stop: dict[str, float] = field(default_factory=dict)
    top_k: int = DEFAULT_EVAL_CUTOFF

    def has_positive_relevance(self) -> bool:
        """Return True if at least one candidate has positive relevance grade."""
        return any(float(v) > 0.0 for v in self.relevance_grades.values())


@dataclass(frozen=True)
class EvalCaseBreakdown:
    """Per-query offline evaluation metrics and closure safety verification."""

    query_id: str
    ndcg_at_k: float
    mrr: float
    lithology_ild: float
    max_lithology_streak: int
    closure_violations: tuple[str, ...]
    closure_exclusion_passed: bool
    has_empty_relevance: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert case breakdown into a JSON-serializable summary mapping."""
        return {
            "query_id": self.query_id,
            "ndcg_at_k": self.ndcg_at_k,
            "mrr": self.mrr,
            "lithology_ild": self.lithology_ild,
            "max_lithology_streak": self.max_lithology_streak,
            "closure_violations": list(self.closure_violations),
            "closure_exclusion_passed": self.closure_exclusion_passed,
            "has_empty_relevance": self.has_empty_relevance,
        }


@dataclass(frozen=True)
class EvalSuiteReport:
    """Aggregated offline benchmark metrics across all field-trip queries."""

    total_queries: int
    empty_relevance_queries: int
    mean_ndcg_at_k: float
    mean_mrr: float
    mean_lithology_ild: float
    worst_lithology_streak: int
    total_closure_violations: int
    closure_exclusion_rate: float
    expected_calibration_error: float
    case_breakdowns: tuple[EvalCaseBreakdown, ...]

    def passes_safety_gate(self) -> bool:
        """Return True when zero closed stops appear across all evaluated queries."""
        return self.total_closure_violations == 0 and self.closure_exclusion_rate >= 1.0
