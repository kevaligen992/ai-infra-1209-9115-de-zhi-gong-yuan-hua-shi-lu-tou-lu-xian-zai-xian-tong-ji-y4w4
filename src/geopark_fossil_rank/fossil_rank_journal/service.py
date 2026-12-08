"""SHA-256 hash-chained expedition ranking journal with tamper detection and atomic JSON export."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from ..geopark_wal_db import GeoparkWalDatabase
from .contracts import (
    GENESIS_DIGEST,
    JournalEntryRecord,
    JournalExportReceipt,
    JournalTamperError,
    JournalVerifyReport,
)


class FossilRankJournal:
    """Maintains an append-only SHA-256 linked audit journal of expedition ranking decisions."""

    def __init__(self, db: GeoparkWalDatabase, initial_config_hash: str = "bootstrap") -> None:
        self._db = db
        self._active_config_hash = initial_config_hash
        self._cached_verify: JournalVerifyReport | None = None
        self._invalidation_count = 0

    @property
    def active_config_hash(self) -> str:
        """Return currently bound policy config_hash."""
        return self._active_config_hash

    @property
    def invalidation_count(self) -> int:
        """Return count of config_hash invalidation broadcasts received."""
        return self._invalidation_count

    def invalidate_cache(self, new_config_hash: str) -> int:
        """Clear cached verification state and bind journal view to updated config_hash."""
        was_cached = 1 if self._cached_verify is not None else 0
        self._cached_verify = None
        self._active_config_hash = new_config_hash
        self._invalidation_count += 1
        return was_cached

    @staticmethod
    def _compute_digest(
        entry_id: str,
        config_hash: str,
        policy_version: int,
        query_fingerprint: str,
        selected_stop_ids: Sequence[str],
        excluded_stop_ids: Sequence[str],
        prev_digest: str,
        created_at_utc: str,
    ) -> str:
        payload = {
            "entry_id": entry_id,
            "config_hash": config_hash,
            "policy_version": int(policy_version),
            "query_fingerprint": query_fingerprint,
            "selected_stop_ids": list(selected_stop_ids),
            "excluded_stop_ids": list(excluded_stop_ids),
            "prev_digest": prev_digest,
            "created_at_utc": created_at_utc,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def compute_query_fingerprint(query_payload: dict) -> str:
        """Compute deterministic SHA-256 fingerprint for an expedition request payload."""
        canonical = json.dumps(query_payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def append_entry(
        self,
        config_hash: str,
        policy_version: int,
        query_fingerprint: str,
        selected_stop_ids: Sequence[str],
        excluded_stop_ids: Sequence[str],
        entry_id: str | None = None,
        created_at_utc: str | None = None,
    ) -> JournalEntryRecord:
        """Append a hash-chained ranking record inside a serialized WAL transaction."""
        eid = entry_id or f"JRN-{uuid.uuid4().hex[:16]}"
        ts = created_at_utc or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        selected = tuple(str(s) for s in selected_stop_ids)
        excluded = tuple(str(s) for s in excluded_stop_ids)

        with self._db.begin_immediate() as conn:
            row = conn.execute(
                "SELECT entry_digest FROM expedition_rank_journal ORDER BY seq_no DESC LIMIT 1;"
            ).fetchone()
            prev_digest = str(row["entry_digest"]) if row else GENESIS_DIGEST
            entry_digest = self._compute_digest(
                entry_id=eid,
                config_hash=config_hash,
                policy_version=policy_version,
                query_fingerprint=query_fingerprint,
                selected_stop_ids=selected,
                excluded_stop_ids=excluded,
                prev_digest=prev_digest,
                created_at_utc=ts,
            )
            cur = conn.execute(
                """
                INSERT INTO expedition_rank_journal (
                    entry_id, config_hash, policy_version, query_fingerprint,
                    selected_stop_ids_json, excluded_stop_ids_json,
                    prev_digest, entry_digest, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    eid,
                    config_hash,
                    int(policy_version),
                    query_fingerprint,
                    json.dumps(list(selected), separators=(",", ":")),
                    json.dumps(list(excluded), separators=(",", ":")),
                    prev_digest,
                    entry_digest,
                    ts,
                ),
            )
            seq_no = int(cur.lastrowid)

        self._cached_verify = None
        return JournalEntryRecord(
            seq_no=seq_no,
            entry_id=eid,
            config_hash=config_hash,
            policy_version=int(policy_version),
            query_fingerprint=query_fingerprint,
            selected_stop_ids=selected,
            excluded_stop_ids=excluded,
            prev_digest=prev_digest,
            entry_digest=entry_digest,
            created_at_utc=ts,
        )

    def list_entries(self) -> list[JournalEntryRecord]:
        """Return all journal entries in strict sequence order."""
        with self._db.read_cursor() as conn:
            rows = conn.execute(
                """
                SELECT seq_no, entry_id, config_hash, policy_version, query_fingerprint,
                       selected_stop_ids_json, excluded_stop_ids_json,
                       prev_digest, entry_digest, created_at_utc
                FROM expedition_rank_journal
                ORDER BY seq_no ASC;
                """
            ).fetchall()

        records: list[JournalEntryRecord] = []
        for row in rows:
            records.append(
                JournalEntryRecord(
                    seq_no=int(row["seq_no"]),
                    entry_id=str(row["entry_id"]),
                    config_hash=str(row["config_hash"]),
                    policy_version=int(row["policy_version"]),
                    query_fingerprint=str(row["query_fingerprint"]),
                    selected_stop_ids=tuple(json.loads(row["selected_stop_ids_json"])),
                    excluded_stop_ids=tuple(json.loads(row["excluded_stop_ids_json"])),
                    prev_digest=str(row["prev_digest"]),
                    entry_digest=str(row["entry_digest"]),
                    created_at_utc=str(row["created_at_utc"]),
                )
            )
        return records

    def verify_chain(self, use_cache: bool = False) -> JournalVerifyReport:
        """Verify SHA-256 linkage across every journal entry from GENESIS_DIGEST."""
        if use_cache and self._cached_verify is not None:
            return self._cached_verify

        entries = self.list_entries()
        expected_prev = GENESIS_DIGEST
        for entry in entries:
            if entry.prev_digest != expected_prev:
                report = JournalVerifyReport(
                    valid=False,
                    total_entries=len(entries),
                    head_digest=expected_prev,
                    broken_seq=entry.seq_no,
                    reason=(
                        f"PREV_DIGEST_MISMATCH at seq={entry.seq_no}: "
                        f"expected {expected_prev[:12]}, got {entry.prev_digest[:12]}"
                    ),
                )
                self._cached_verify = report
                return report

            recomputed = self._compute_digest(
                entry_id=entry.entry_id,
                config_hash=entry.config_hash,
                policy_version=entry.policy_version,
                query_fingerprint=entry.query_fingerprint,
                selected_stop_ids=entry.selected_stop_ids,
                excluded_stop_ids=entry.excluded_stop_ids,
                prev_digest=entry.prev_digest,
                created_at_utc=entry.created_at_utc,
            )
            if recomputed != entry.entry_digest:
                report = JournalVerifyReport(
                    valid=False,
                    total_entries=len(entries),
                    head_digest=expected_prev,
                    broken_seq=entry.seq_no,
                    reason=f"ENTRY_DIGEST_TAMPERED at seq={entry.seq_no}",
                )
                self._cached_verify = report
                return report
            expected_prev = entry.entry_digest

        report = JournalVerifyReport(
            valid=True,
            total_entries=len(entries),
            head_digest=expected_prev,
            broken_seq=None,
            reason="CHAIN_INTACT" if entries else "EMPTY_JOURNAL_INTACT",
        )
        self._cached_verify = report
        return report

    def export_atomic_json(self, destination_path: str | os.PathLike[str]) -> JournalExportReceipt:
        """Verify hash chain and write complete journal atomically via temp + fsync + os.replace."""
        verify_report = self.verify_chain(use_cache=False)
        if not verify_report.valid:
            raise JournalTamperError(
                f"Refusing export on tampered journal: {verify_report.reason}"
            )

        entries = self.list_entries()
        dest = Path(destination_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "active_config_hash": self._active_config_hash,
            "chain_valid": verify_report.valid,
            "head_digest": verify_report.head_digest,
            "entry_count": len(entries),
            "exported_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "entries": [
                {
                    "seq_no": e.seq_no,
                    "entry_id": e.entry_id,
                    "config_hash": e.config_hash,
                    "policy_version": e.policy_version,
                    "query_fingerprint": e.query_fingerprint,
                    "selected_stop_ids": list(e.selected_stop_ids),
                    "excluded_stop_ids": list(e.excluded_stop_ids),
                    "prev_digest": e.prev_digest,
                    "entry_digest": e.entry_digest,
                    "created_at_utc": e.created_at_utc,
                }
                for e in entries
            ],
        }
        serialized = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")

        fd, tmp_name = tempfile.mkstemp(prefix=".journal_export_", suffix=".tmp", dir=str(dest.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, dest)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        return JournalExportReceipt(
            export_path=str(dest),
            entry_count=len(entries),
            head_digest=verify_report.head_digest,
            active_config_hash=self._active_config_hash,
            bytes_written=len(serialized),
            chain_valid=verify_report.valid,
        )
