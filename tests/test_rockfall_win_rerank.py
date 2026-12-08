"""Unit tests for rockfall_win_rerank half-open UTC exclusion and dirty closure handling."""

from __future__ import annotations

import unittest

from geopark_fossil_rank.outcrop_match_ranker import CalibratedOutcropScore
from geopark_fossil_rank.rockfall_win_rerank import (
    RockfallRerankError,
    RockfallWinReranker,
)


def _scored(stop_id: str, score: float = 7.5) -> CalibratedOutcropScore:
    return CalibratedOutcropScore(
        stop_id=stop_id,
        outcrop_name=f"Outcrop {stop_id}",
        lithology="shale",
        geologic_era="cambrian",
        raw_utility=score,
        calibrated_confidence=0.88,
        softmax_probs=(0.88, 0.12),
        logsumexp_value=3.1,
        helmholtz_energy=-3.2,
        composite_score=score,
        is_ood=False,
    )


class TestRockfallWinReranker(unittest.TestCase):
    def test_half_open_boundary_and_adjacent_windows(self) -> None:
        reranker = RockfallWinReranker(post_rain_buffer_minutes=0)
        closures = [
            {
                "stop_id": "S-ADJ",
                "closure_start_utc": "2026-06-15T06:00:00Z",
                "closure_end_utc": "2026-06-15T08:00:00Z",
                "reason": "post_rain_rockfall",
            },
            {
                "stop_id": "S-ADJ",
                "closure_start_utc": "2026-06-15T08:00:00Z",
                "closure_end_utc": "2026-06-15T10:00:00Z",
                "reason": "scree_slip",
            },
            {
                "stop_id": "S-SINGLE",
                "closure_start_utc": "2026-06-15T06:00:00Z",
                "closure_end_utc": "2026-06-15T08:00:00Z",
                "reason": "post_rain_rockfall",
            },
        ]
        cands = [_scored("S-ADJ"), _scored("S-SINGLE")]

        at_start = reranker.filter_and_rerank(cands, "2026-06-15T06:00:00Z", closures, config_hash="h1")
        self.assertEqual(len(at_start.safe_candidates), 0)
        self.assertEqual({a.stop_id for a in at_start.excluded_assessments}, {"S-ADJ", "S-SINGLE"})

        at_boundary = reranker.filter_and_rerank(cands, "2026-06-15T08:00:00Z", closures, config_hash="h1")
        self.assertEqual([c.stop_id for c in at_boundary.safe_candidates], ["S-SINGLE"])
        self.assertEqual(len(at_boundary.excluded_assessments), 1)
        self.assertEqual(at_boundary.excluded_assessments[0].stop_id, "S-ADJ")
        self.assertEqual(at_boundary.excluded_assessments[0].reason_code, "scree_slip")

        after_all = reranker.filter_and_rerank(cands, "2026-06-15T10:00:00Z", closures, config_hash="h1")
        self.assertEqual({c.stop_id for c in after_all.safe_candidates}, {"S-ADJ", "S-SINGLE"})

    def test_timezone_offset_normalized_to_utc(self) -> None:
        reranker = RockfallWinReranker(post_rain_buffer_minutes=0)
        closures = [
            {
                "stop_id": "S-TZ",
                "closure_start_utc": "2026-06-15T15:00:00+08:00",
                "closure_end_utc": "2026-06-15T16:30:00+08:00",
                "reason": "flash_runoff",
            }
        ]
        res = reranker.filter_and_rerank([_scored("S-TZ")], "2026-06-15T07:30:00Z", closures)
        self.assertEqual(len(res.safe_candidates), 0)
        self.assertEqual(res.excluded_assessments[0].reason_code, "flash_runoff")

    def test_post_rain_buffer_extends_right_endpoint(self) -> None:
        reranker = RockfallWinReranker(post_rain_buffer_minutes=15)
        closures = [
            {
                "stop_id": "S-BUF",
                "closure_start_utc": "2026-06-15T06:00:00Z",
                "closure_end_utc": "2026-06-15T08:00:00Z",
                "reason": "post_rain_rockfall",
            }
        ]
        inside_buf = reranker.filter_and_rerank([_scored("S-BUF")], "2026-06-15T08:10:00Z", closures)
        self.assertEqual(len(inside_buf.safe_candidates), 0)
        at_buf_end = reranker.filter_and_rerank([_scored("S-BUF")], "2026-06-15T08:15:00Z", closures)
        self.assertEqual([c.stop_id for c in at_buf_end.safe_candidates], ["S-BUF"])

    def test_dirty_and_inverted_closures_quarantined_and_fail_safe_blocked(self) -> None:
        reranker = RockfallWinReranker()
        dirty = [
            {
                "stop_id": "S-BAD-TS",
                "closure_start_utc": "bad-timestamp",
                "closure_end_utc": "2026-06-15T09:00:00Z",
            },
            {
                "stop_id": "S-INV",
                "closure_start_utc": "2026-06-15T12:00:00Z",
                "closure_end_utc": "2026-06-15T10:00:00Z",
            },
        ]
        res = reranker.filter_and_rerank(
            [_scored("S-BAD-TS"), _scored("S-INV"), _scored("S-CLEAN")],
            "2026-06-15T07:00:00Z",
            dirty,
        )
        self.assertEqual([c.stop_id for c in res.safe_candidates], ["S-CLEAN"])
        self.assertEqual(len(res.quarantined_closures), 2)
        reasons = {a.stop_id: a.reason_code for a in res.excluded_assessments}
        self.assertEqual(reasons["S-BAD-TS"], "corrupt_closure_fail_safe")
        self.assertEqual(reasons["S-INV"], "corrupt_closure_fail_safe")

    def test_cache_hit_and_config_hash_invalidation(self) -> None:
        reranker = RockfallWinReranker()
        cands = [_scored("S1")]
        first = reranker.filter_and_rerank(cands, "2026-06-15T07:00:00Z", [], config_hash="h-a")
        second = reranker.filter_and_rerank(cands, "2026-06-15T07:00:00Z", [], config_hash="h-a")
        self.assertEqual(first.cache_status, "MISS")
        self.assertEqual(second.cache_status, "HIT")

        reranker.invalidate_cache("h-b")
        third = reranker.filter_and_rerank(cands, "2026-06-15T07:00:00Z", [], config_hash="h-b")
        self.assertEqual(third.cache_status, "MISS")

    def test_invalid_inspection_timestamp_raises(self) -> None:
        reranker = RockfallWinReranker()
        with self.assertRaises(RockfallRerankError):
            reranker.filter_and_rerank([_scored("S1")], "not-a-date", [])


if __name__ == "__main__":
    unittest.main()
