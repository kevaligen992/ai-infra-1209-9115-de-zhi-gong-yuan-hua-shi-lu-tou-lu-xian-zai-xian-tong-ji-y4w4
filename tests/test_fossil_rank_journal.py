"""Unit tests for fossil_rank_journal SHA-256 hash chain and atomic JSON export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from geopark_fossil_rank.fossil_rank_journal import (
    GENESIS_DIGEST,
    FossilRankJournal,
    JournalTamperError,
)
from geopark_fossil_rank.geopark_wal_db import GeoparkWalDatabase


class TestFossilRankJournal(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = GeoparkWalDatabase(Path(self._tmp.name) / "journal.sqlite")
        self.journal = FossilRankJournal(self.db, initial_config_hash="cfg-init")

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def test_append_links_sha256_chain_from_genesis(self) -> None:
        e1 = self.journal.append_entry(
            config_hash="cfg-init",
            policy_version=1,
            query_fingerprint="qfp-1",
            selected_stop_ids=["OUTCROP-C01", "OUTCROP-J02"],
            excluded_stop_ids=["OUTCROP-D07"],
        )
        e2 = self.journal.append_entry(
            config_hash="cfg-init",
            policy_version=1,
            query_fingerprint="qfp-2",
            selected_stop_ids=["OUTCROP-J02", "OUTCROP-D03"],
            excluded_stop_ids=[],
        )
        self.assertEqual(e1.prev_digest, GENESIS_DIGEST)
        self.assertEqual(e2.prev_digest, e1.entry_digest)

        report = self.journal.verify_chain()
        self.assertTrue(report.valid)
        self.assertEqual(report.total_entries, 2)
        self.assertEqual(report.head_digest, e2.entry_digest)

    def test_tamper_detection_catches_modified_row(self) -> None:
        self.journal.append_entry("cfg-1", 1, "q1", ["S1", "S2"], [])
        self.journal.append_entry("cfg-1", 1, "q2", ["S3"], [])

        with self.db.begin_immediate() as conn:
            conn.execute(
                "UPDATE expedition_rank_journal SET selected_stop_ids_json = '[\"TAMPERED\"]' WHERE seq_no = 1;"
            )

        report = self.journal.verify_chain()
        self.assertFalse(report.valid)
        self.assertEqual(report.broken_seq, 1)
        self.assertIn("ENTRY_DIGEST_TAMPERED", report.reason)

    def test_tamper_detection_catches_broken_prev_digest(self) -> None:
        self.journal.append_entry("cfg-1", 1, "q1", ["S1"], [])
        self.journal.append_entry("cfg-1", 1, "q2", ["S2"], [])

        with self.db.begin_immediate() as conn:
            conn.execute(
                "UPDATE expedition_rank_journal SET prev_digest = 'deadbeef' WHERE seq_no = 2;"
            )

        report = self.journal.verify_chain()
        self.assertFalse(report.valid)
        self.assertEqual(report.broken_seq, 2)
        self.assertIn("PREV_DIGEST_MISMATCH", report.reason)

    def test_atomic_json_export_writes_valid_bundle_and_leaves_no_tmp(self) -> None:
        self.journal.append_entry("cfg-1", 1, "q1", ["OUTCROP-C01"], ["OUTCROP-D07"])
        export_path = Path(self._tmp.name) / "exports" / "expedition_journal.json"
        receipt = self.journal.export_atomic_json(export_path)

        self.assertTrue(export_path.is_file())
        self.assertTrue(receipt.chain_valid)
        self.assertEqual(receipt.entry_count, 1)
        loaded = json.loads(export_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["entry_count"], 1)
        self.assertEqual(loaded["entries"][0]["selected_stop_ids"], ["OUTCROP-C01"])

        leftover_tmps = list(export_path.parent.glob("*.tmp"))
        self.assertEqual(leftover_tmps, [])

    def test_atomic_export_refuses_tampered_journal(self) -> None:
        self.journal.append_entry("cfg-1", 1, "q1", ["S1"], [])
        with self.db.begin_immediate() as conn:
            conn.execute("UPDATE expedition_rank_journal SET policy_version = 999 WHERE seq_no = 1;")

        export_path = Path(self._tmp.name) / "blocked.json"
        with self.assertRaises(JournalTamperError):
            self.journal.export_atomic_json(export_path)
        self.assertFalse(export_path.exists())

    def test_config_invalidation_clears_cached_verify_and_updates_hash(self) -> None:
        self.journal.append_entry("cfg-init", 1, "q1", ["S1"], [])
        report = self.journal.verify_chain(use_cache=True)
        self.assertTrue(report.valid)
        cleared = self.journal.invalidate_cache("cfg-next")
        self.assertEqual(cleared, 1)
        self.assertEqual(self.journal.active_config_hash, "cfg-next")
        self.assertEqual(self.journal.invalidation_count, 1)


if __name__ == "__main__":
    unittest.main()
