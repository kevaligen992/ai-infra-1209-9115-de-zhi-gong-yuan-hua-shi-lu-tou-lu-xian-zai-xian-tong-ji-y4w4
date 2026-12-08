"""SQLite WAL persistence layer for geopark policy versioning and ranking journals."""

from __future__ import annotations

import os
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS trail_policy_revisions (
    revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    version_num INTEGER NOT NULL UNIQUE,
    config_hash TEXT NOT NULL,
    policy_payload_json TEXT NOT NULL,
    status TEXT NOT NULL,
    author TEXT NOT NULL,
    change_note TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    activated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trail_policy_active_ptr (
    singleton_key TEXT PRIMARY KEY,
    active_version INTEGER NOT NULL,
    active_config_hash TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS expedition_rank_journal (
    seq_no INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id TEXT NOT NULL UNIQUE,
    config_hash TEXT NOT NULL,
    policy_version INTEGER NOT NULL,
    query_fingerprint TEXT NOT NULL,
    selected_stop_ids_json TEXT NOT NULL,
    excluded_stop_ids_json TEXT NOT NULL,
    prev_digest TEXT NOT NULL,
    entry_digest TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS policy_invalidation_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    old_config_hash TEXT NOT NULL,
    new_config_hash TEXT NOT NULL,
    target_subsystem TEXT NOT NULL,
    invalidated_entries INTEGER NOT NULL,
    recorded_at_utc TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class WalConnectionStatus:
    """Connection diagnostics describing active database location and fallback state."""

    requested_path: str
    active_target: str
    wal_enabled: bool
    fallback_active: bool
    fallback_reason: str | None = None


class GeoparkWalDatabase:
    """Thread-safe SQLite WAL store with automatic fallback when disk path is unwritable."""

    def __init__(self, db_path: str | os.PathLike[str] = ":memory:") -> None:
        self._lock = threading.RLock()
        self._requested_path = str(db_path)
        self._fallback_active = False
        self._fallback_reason: str | None = None
        self._wal_enabled = False
        self._active_target = self._requested_path
        self._conn = self._open_with_fallback(self._requested_path)
        self._initialize_schema()

    def _open_with_fallback(self, target: str) -> sqlite3.Connection:
        if target == ":memory:":
            conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON;")
            return conn

        try:
            path_obj = Path(target)
            parent = path_obj.parent
            if parent.exists() and not parent.is_dir():
                raise NotADirectoryError(f"Parent path is a regular file, not a directory: {parent}")
            for ancestor in path_obj.parents:
                if ancestor.exists() and not ancestor.is_dir():
                    raise NotADirectoryError(f"Ancestor path is a regular file: {ancestor}")
            parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path_obj), check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            mode_row = conn.execute("PRAGMA journal_mode=WAL;").fetchone()
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            self._wal_enabled = bool(mode_row and str(mode_row[0]).lower() == "wal")
            self._active_target = str(path_obj)
            return conn
        except (OSError, sqlite3.Error) as exc:
            self._fallback_active = True
            self._fallback_reason = f"{type(exc).__name__}: {exc}"
            self._wal_enabled = False
            self._active_target = ":memory:"
            conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON;")
            return conn

    def _initialize_schema(self) -> None:
        with self._lock:
            self._conn.executescript(SCHEMA_DDL)

    @property
    def status(self) -> WalConnectionStatus:
        """Return immutable connection and fallback diagnostics."""
        return WalConnectionStatus(
            requested_path=self._requested_path,
            active_target=self._active_target,
            wal_enabled=self._wal_enabled,
            fallback_active=self._fallback_active,
            fallback_reason=self._fallback_reason,
        )

    @contextmanager
    def begin_immediate(self) -> Iterator[sqlite3.Connection]:
        """Acquire a serialized SQLite write transaction via BEGIN IMMEDIATE."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                yield self._conn
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
            else:
                self._conn.execute("COMMIT;")

    @contextmanager
    def read_cursor(self) -> Iterator[sqlite3.Connection]:
        """Provide synchronized read access to the underlying SQLite connection."""
        with self._lock:
            yield self._conn

    def close(self) -> None:
        """Close the active SQLite connection safely."""
        with self._lock:
            self._conn.close()
