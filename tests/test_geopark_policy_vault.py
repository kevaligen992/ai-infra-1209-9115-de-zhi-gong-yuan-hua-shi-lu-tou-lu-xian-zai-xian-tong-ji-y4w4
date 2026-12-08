"""Unit tests for geopark_policy_vault optimistic locking and invalidation broadcasts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from geopark_fossil_rank.fossil_rank_journal import FossilRankJournal
from geopark_fossil_rank.geologist_pref_prep import GeologistPrefService
from geopark_fossil_rank.geopark_policy_vault import (
    GeoparkPolicyVault,
    PolicyConflictError,
    PolicyNotFoundError,
    PolicyPublishRequest,
    PolicyRollbackRequest,
    PolicyValidationError,
)
from geopark_fossil_rank.geopark_wal_db import GeoparkWalDatabase
from geopark_fossil_rank.outcrop_match_ranker import OutcropMatchRanker, OutcropScoreInput
from geopark_fossil_rank.rockfall_win_rerank import RockfallWinReranker
from geopark_fossil_rank.stratum_welford_norm import StandardizedTerrainRow


def _base_policy() -> dict:
    return {
        "policy_name": "trail_v1",
        "temperature": 1.25,
        "ood_energy_threshold": -0.35,
        "sliding_window_size": 3,
        "max_lithology_per_window": 1,
        "lithology_target_ratios": {"shale": 0.5, "limestone": 0.5},
        "post_rain_buffer_minutes": 15,
    }


class TestGeoparkPolicyVault(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "vault.sqlite"
        self.db = GeoparkWalDatabase(self.db_path)
        self.ranker = OutcropMatchRanker()
        self.rockfall = RockfallWinReranker()
        self.journal = FossilRankJournal(self.db)
        self.vault = GeoparkPolicyVault(
            self.db,
            ranker=self.ranker,
            rockfall_reranker=self.rockfall,
            journal=self.journal,
        )
        self.v1 = self.vault.ensure_bootstrap_policy(_base_policy())

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_wal_mode_enabled_on_file_database(self) -> None:
        self.assertTrue(self.db.status.wal_enabled)
        self.assertFalse(self.db.status.fallback_active)

    def test_optimistic_lock_and_invalidation_broadcast(self) -> None:
        intent = GeologistPrefService().prepare_request(
            {
                "leader_id": "L-V",
                "group_size": 20,
                "age_tier": "university",
                "target_horizon": "cambrian_trilobite_shale",
                "inspection_utc": "2026-06-15T07:00:00Z",
            }
        )
        terrain = StandardizedTerrainRow(
            stop_id="S1",
            z_scores={"slope_dip_deg": 0.1, "cliff_moisture_pct": 0.1, "trail_elevation_m": 0.0, "scree_index": 0.0},
            inv_std={"slope_dip_deg": 1.0, "cliff_moisture_pct": 1.0, "trail_elevation_m": 1.0, "scree_index": 1.0},
            l2_norm=0.14,
        )
        score_in = OutcropScoreInput(
            stop_id="S1",
            outcrop_name="S1",
            lithology="shale",
            geologic_era="cambrian",
            fossil_horizon="cambrian_trilobite_shale",
            horizon_alignment=0.9,
            visibility_score=0.9,
            safety_fit=True,
            aspect_logits=(3.2, 2.0, 1.0),
            terrain_row=terrain,
        )
        first_rank = self.ranker.rank_batch([score_in], intent, config_hash=self.v1.config_hash)
        self.assertEqual(first_rank.cache_status, "MISS")
        self.assertEqual(self.ranker.cache_stats["cache_entries"], 1)

        self.rockfall.filter_and_rerank(first_rank.scored_candidates, "2026-06-15T07:00:00Z", [], config_hash=self.v1.config_hash)
        self.assertEqual(self.rockfall.cache_stats["cache_entries"], 1)

        v2_payload = _base_policy()
        v2_payload["post_rain_buffer_minutes"] = 30
        outcome = self.vault.publish_policy(
            PolicyPublishRequest(expected_version=1, payload=v2_payload, author="safety_lead", change_note="heavy_rain")
        )
        self.assertEqual(outcome.snapshot.version_num, 2)
        self.assertNotEqual(outcome.snapshot.config_hash, self.v1.config_hash)
        self.assertEqual(self.ranker.cache_stats["cache_entries"], 0)
        self.assertEqual(self.rockfall.cache_stats["cache_entries"], 0)
        self.assertEqual(self.journal.active_config_hash, outcome.snapshot.config_hash)
        targets = {rec.target_subsystem for rec in outcome.invalidations}
        self.assertEqual(targets, {"outcrop_match_ranker", "rockfall_win_rerank", "fossil_rank_journal"})

        with self.assertRaises(PolicyConflictError):
            self.vault.publish_policy(PolicyPublishRequest(expected_version=1, payload=v2_payload))

    def test_rollback_creates_monotonic_revision_and_restores_hash(self) -> None:
        v2_payload = _base_policy()
        v2_payload["temperature"] = 1.6
        v2 = self.vault.publish_policy(PolicyPublishRequest(expected_version=1, payload=v2_payload)).snapshot
        self.assertEqual(v2.version_num, 2)

        rb = self.vault.rollback_policy(
            PolicyRollbackRequest(expected_version=2, target_version=1, reason="revert_temp")
        )
        self.assertEqual(rb.snapshot.version_num, 3)
        self.assertEqual(rb.snapshot.config_hash, self.v1.config_hash)
        self.assertEqual(self.vault.get_active_policy().version_num, 3)
        self.assertEqual(self.vault.get_policy_version(2).status, "ROLLED_BACK")

    def test_rollback_conflict_and_missing_target_raise(self) -> None:
        with self.assertRaises(PolicyConflictError):
            self.vault.rollback_policy(PolicyRollbackRequest(expected_version=99, target_version=1))
        with self.assertRaises(PolicyNotFoundError):
            self.vault.rollback_policy(PolicyRollbackRequest(expected_version=1, target_version=42))

    def test_invalid_policy_payload_rejected(self) -> None:
        bad = _base_policy()
        bad["temperature"] = -0.5
        with self.assertRaises(PolicyValidationError):
            self.vault.publish_policy(PolicyPublishRequest(expected_version=1, payload=bad))

        bad_ratios = _base_policy()
        bad_ratios["lithology_target_ratios"] = {"shale": 0.0}
        with self.assertRaises(PolicyValidationError):
            self.vault.publish_policy(PolicyPublishRequest(expected_version=1, payload=bad_ratios))

    def test_invalidation_events_persisted_in_sqlite(self) -> None:
        v2_payload = _base_policy()
        v2_payload["sliding_window_size"] = 4
        self.vault.publish_policy(PolicyPublishRequest(expected_version=1, payload=v2_payload))
        events = self.vault.list_invalidation_events()
        self.assertEqual(len(events), 3)
        self.assertTrue(all(ev.old_config_hash == self.v1.config_hash for ev in events))
        self.assertEqual(len(self.vault.list_revisions()), 2)


if __name__ == "__main__":
    unittest.main()
