"""Data contracts for tamper-evident expedition ranking journal and atomic export."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


GENESIS_DIGEST = "0" * 64
JOURNAL_FORMAT_VERSION = "1.0"
JOURNAL_EXPORT_ENCODING = "utf-8"


class JournalTamperError(RuntimeError):
    """Raised when hash-chain verification or atomic journal export detects an integrity violation."""


@dataclass(frozen=True)
class JournalEntryRecord:
    """Single immutable SHA-256 hash-chained expedition ranking journal entry."""

    seq_no: int
    entry_id: str
    config_hash: str
    policy_version: int
    query_fingerprint: str
    selected_stop_ids: tuple[str, ...]
    excluded_stop_ids: tuple[str, ...]
    prev_digest: str
    entry_digest: str
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize journal entry record into a plain JSON-compatible dictionary."""
        return {
            "seq_no": self.seq_no,
            "entry_id": self.entry_id,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "query_fingerprint": self.query_fingerprint,
            "selected_stop_ids": list(self.selected_stop_ids),
            "excluded_stop_ids": list(self.excluded_stop_ids),
            "prev_digest": self.prev_digest,
            "entry_digest": self.entry_digest,
            "created_at_utc": self.created_at_utc,
        }


@dataclass(frozen=True)
class JournalVerifyReport:
    """Hash-chain audit report confirming end-to-end integrity or pinpointing corruption."""

    valid: bool
    total_entries: int
    head_digest: str
    broken_seq: int | None = None
    reason: str = "CHAIN_INTACT"
    verified_config_hashes: tuple[str, ...] = field(default_factory=tuple)

    def summary_line(self) -> str:
        """Render a concise single-line verification summary."""
        state = "VALID" if self.valid else f"TAMPERED(seq={self.broken_seq})"
        return f"{state} entries={self.total_entries} head={self.head_digest[:12]} reason={self.reason}"


@dataclass(frozen=True)
class JournalExportReceipt:
    """Receipt returned after atomically flushing and replacing an exported journal JSON file."""

    export_path: str
    entry_count: int
    head_digest: str
    active_config_hash: str
    bytes_written: int
    chain_valid: bool
    format_version: str = JOURNAL_FORMAT_VERSION
