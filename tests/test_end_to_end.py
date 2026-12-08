"""End-to-end integration tests covering pipeline, CLI, HTTP dispatch, and DB fallback."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from geopark_fossil_rank.cli import main as cli_main
from geopark_fossil_rank.pipeline import GeoparkRankingPipeline
from geopark_fossil_rank.server import create_app


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestEndToEndPipeline(unittest.TestCase):
    def test_full_pipeline_excludes_active_rockfall_and_diversifies_lithology(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "geopark.sqlite"
            pipeline = GeoparkRankingPipeline(db_path=db_path, config_dir=REPO_ROOT / "configs")
            try:
                res = pipeline.rank_expedition(
                    {
                        "leader_id": "E2E-LEAD-01",
                        "group_size": 25,
                        "age_tier": "middle_school",
                        "target_horizon": "cambrian_trilobite_shale",
                        "inspection_utc": "2026-06-15T07:00:00Z",
                        "top_k": 5,
                    }
                )
                selected_ids = [s["stop_id"] for s in res["selected_stops"]]
                excluded_ids = [e["stop_id"] for e in res["excluded_by_rockfall"]]
                self.assertIn("OUTCROP-C01", excluded_ids)
                self.assertNotIn("OUTCROP-C01", selected_ids)
                self.assertEqual(len(selected_ids), 5)
                self.assertEqual(res["diversity_metrics"]["max_lithology_streak"], 1)
                self.assertEqual(res["quota_report"]["conserved_total"], 5)
                self.assertTrue(pipeline.journal.verify_chain().valid)
            finally:
                pipeline.close()

    def test_http_dispatch_lifecycle_rank_publish_conflict_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_app(
                db_path=Path(tmp_dir) / "api.sqlite",
                config_dir=REPO_ROOT / "configs",
            )
            try:
                status, health = app.dispatch("GET", "/healthz")
                self.assertEqual(status, 200)
                self.assertEqual(health["active_version"], 1)

                status, rank_resp = app.dispatch(
                    "POST",
                    "/api/v1/geopark/expeditions/rank",
                    payload={
                        "query": {
                            "leader_id": "API-01",
                            "group_size": 20,
                            "age_tier": "university",
                            "target_horizon": "jurassic_ammonite_limestone",
                            "inspection_utc": "2026-06-15T08:15:00Z",
                            "top_k": 5,
                        }
                    },
                )
                self.assertEqual(status, 200)
                self.assertEqual(rank_resp["ranker_cache_status"], "MISS")

                status, rank_cached = app.dispatch(
                    "POST",
                    "/api/v1/geopark/expeditions/rank",
                    payload={
                        "query": {
                            "leader_id": "API-01",
                            "group_size": 20,
                            "age_tier": "university",
                            "target_horizon": "jurassic_ammonite_limestone",
                            "inspection_utc": "2026-06-15T08:15:00Z",
                            "top_k": 5,
                        }
                    },
                )
                self.assertEqual(status, 200)
                self.assertEqual(rank_cached["ranker_cache_status"], "HIT")

                new_policy = json.loads((REPO_ROOT / "configs" / "geopark_trail_policy.json").read_text(encoding="utf-8"))
                new_policy["post_rain_buffer_minutes"] = 45
                pub_status, pub_resp = app.dispatch(
                    "POST",
                    "/api/v1/geopark/policy/publish",
                    payload={"expected_version": 1, "payload": new_policy, "author": "park_chief"},
                )
                self.assertEqual(pub_status, 200)
                self.assertEqual(pub_resp["snapshot"]["version_num"], 2)

                conflict_status, _ = app.dispatch(
                    "POST",
                    "/api/v1/geopark/policy/publish",
                    payload={"expected_version": 1, "payload": new_policy},
                )
                self.assertEqual(conflict_status, 409)

                rb_status, rb_resp = app.dispatch(
                    "POST",
                    "/api/v1/geopark/policy/rollback",
                    payload={"expected_version": 2, "target_version": 1, "reason": "restore_v1"},
                )
                self.assertEqual(rb_status, 200)
                self.assertEqual(rb_resp["snapshot"]["version_num"], 3)
                self.assertEqual(rb_resp["snapshot"]["config_hash"], health["config_hash"])
            finally:
                app.close()

    def test_unwritable_db_path_falls_back_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            blocker_file = Path(tmp_dir) / "blocker_file"
            blocker_file.write_text("not a directory", encoding="utf-8")
            unwritable_db = blocker_file / "nested.sqlite"

            app = create_app(db_path=unwritable_db, config_dir=REPO_ROOT / "configs")
            try:
                status, health = app.dispatch("GET", "/healthz")
                self.assertEqual(status, 200)
                self.assertTrue(health["db_fallback_active"])
                self.assertEqual(app.pipeline.db_status["active_target"], ":memory:")

                r_status, r_body = app.dispatch(
                    "POST",
                    "/api/v1/geopark/expeditions/rank",
                    payload={
                        "query": {
                            "leader_id": "FALLBACK-LEAD",
                            "group_size": 22,
                            "age_tier": "elementary",
                            "target_horizon": "cambrian_trilobite_shale",
                            "inspection_utc": "2026-06-15T10:00:00Z",
                            "top_k": 4,
                        }
                    },
                )
                self.assertEqual(r_status, 200)
                self.assertEqual(len(r_body["selected_stops"]), 4)
            finally:
                app.close()

    def test_sample_dirty_closures_and_benchmark_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            pipeline = GeoparkRankingPipeline(
                db_path=Path(tmp_dir) / "eval.sqlite",
                config_dir=REPO_ROOT / "configs",
            )
            try:
                dirty_doc = json.loads(
                    (REPO_ROOT / "sample_data" / "rockfall_dirty_closures.json").read_text(encoding="utf-8")
                )
                bench_doc = json.loads(
                    (REPO_ROOT / "sample_data" / "stratum_eval_bench.json").read_text(encoding="utf-8")
                )
                bench_doc["closures"] = dirty_doc["closures"]

                report = pipeline.evaluate_benchmark(bench_doc)
                self.assertEqual(report["total_queries"], 3)
                self.assertEqual(report["empty_relevance_queries"], 1)
                self.assertEqual(report["total_closure_violations"], 0)
                self.assertAlmostEqual(report["closure_exclusion_rate"], 1.0, places=6)
                self.assertGreater(report["mean_ndcg_at_k"], 0.5)
            finally:
                pipeline.close()

    def test_atomic_journal_export_via_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            app = create_app(
                db_path=Path(tmp_dir) / "exp.sqlite",
                config_dir=REPO_ROOT / "configs",
            )
            try:
                app.dispatch(
                    "POST",
                    "/api/v1/geopark/expeditions/rank",
                    payload={
                        "query": {
                            "leader_id": "EXP-01",
                            "group_size": 15,
                            "age_tier": "elementary",
                            "target_horizon": "cambrian_trilobite_shale",
                            "inspection_utc": "2026-06-15T07:00:00Z",
                            "top_k": 4,
                        }
                    },
                )
                dest = Path(tmp_dir) / "out" / "journal.json"
                st, receipt = app.dispatch(
                    "POST",
                    "/api/v1/geopark/journal/export",
                    payload={"destination_path": str(dest)},
                )
                self.assertEqual(st, 200)
                self.assertTrue(receipt["chain_valid"])
                self.assertTrue(dest.is_file())
            finally:
                app.close()

    def test_cli_demo_and_eval_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = str(Path(tmp_dir) / "cli.sqlite")
            cfg_dir = str(REPO_ROOT / "configs")
            bench_path = str(REPO_ROOT / "sample_data" / "stratum_eval_bench.json")
            rc_demo = cli_main(["--db", db_path, "--config-dir", cfg_dir, "demo"])
            rc_eval = cli_main(["--db", db_path, "--config-dir", cfg_dir, "eval", "--bench", bench_path])
            rc_verify = cli_main(["--db", db_path, "--config-dir", cfg_dir, "journal-verify"])
            self.assertEqual(rc_demo, 0)
            self.assertEqual(rc_eval, 0)
            self.assertEqual(rc_verify, 0)


if __name__ == "__main__":
    unittest.main()
