"""SQLite WAL optimistic-lock policy vault with config_hash invalidation broadcast."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from ..fossil_rank_journal.service import FossilRankJournal
from ..geopark_wal_db import GeoparkWalDatabase
from ..outcrop_match_ranker.service import OutcropMatchRanker
from ..rockfall_win_rerank.service import RockfallWinReranker
from .contracts import (
    InvalidationReceipt,
    PolicyConflictError,
    PolicyNotFoundError,
    PolicyPublishRequest,
    PolicyRollbackRequest,
    PolicySnapshot,
    PolicyTransitionOutcome,
    PolicyValidationError,
)


_REQUIRED_POLICY_FIELDS = (
    "policy_name",
    "temperature",
    "ood_energy_threshold",
    "sliding_window_size",
    "max_lithology_per_window",
    "lithology_target_ratios",
    "post_rain_buffer_minutes",
)


class GeoparkPolicyVault:
    """Manages versioned geopark ranking policies with BEGIN IMMEDIATE optimistic locking."""

    def __init__(
        self,
        db: GeoparkWalDatabase,
        ranker: OutcropMatchRanker | None = None,
        rockfall_reranker: RockfallWinReranker | None = None,
        journal: FossilRankJournal | None = None,
    ) -> None:
        self._db = db
        self._subscribers: dict[str, Callable[[str], int]] = {}
        if ranker is not None:
            self._subscribers["outcrop_match_ranker"] = ranker.invalidate_cache
        if rockfall_reranker is not None:
            self._subscribers["rockfall_win_rerank"] = rockfall_reranker.invalidate_cache
        if journal is not None:
            self._subscribers["fossil_rank_journal"] = journal.invalidate_cache

    def bind_subsystems(
        self,
        ranker: OutcropMatchRanker | None = None,
        rockfall_reranker: RockfallWinReranker | None = None,
        journal: FossilRankJournal | None = None,
    ) -> None:
        """Attach or replace downstream cache invalidation subscribers."""
        if ranker is not None:
            self._subscribers["outcrop_match_ranker"] = ranker.invalidate_cache
        if rockfall_reranker is not None:
            self._subscribers["rockfall_win_rerank"] = rockfall_reranker.invalidate_cache
        if journal is not None:
            self._subscribers["fossil_rank_journal"] = journal.invalidate_cache

    @staticmethod
    def compute_config_hash(payload: Mapping[str, Any]) -> str:
        """Compute deterministic SHA-256 digest of a canonicalized policy payload."""
        normalized = dict(payload)
        normalized.pop("version", None)
        canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def validate_policy_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate policy parameters and return an isolated normalized dict copy."""
        if not isinstance(payload, Mapping):
            raise PolicyValidationError("Policy payload must be a JSON mapping.")
        for key in _REQUIRED_POLICY_FIELDS:
            if key not in payload:
                raise PolicyValidationError(f"Missing required policy field: {key!r}")

        policy_name = str(payload["policy_name"]).strip()
        if not policy_name:
            raise PolicyValidationError("policy_name must not be empty.")
        temperature = float(payload["temperature"])
        if temperature <= 0.0 or not math.isfinite(temperature):
            raise PolicyValidationError("temperature must be positive and finite.")
        ood_threshold = float(payload["ood_energy_threshold"])
        if not math.isfinite(ood_threshold):
            raise PolicyValidationError("ood_energy_threshold must be finite.")
        window_size = int(payload["sliding_window_size"])
        max_per_win = int(payload["max_lithology_per_window"])
        if window_size < 1 or max_per_win < 1:
            raise PolicyValidationError("sliding_window_size and max_lithology_per_window must be >= 1.")
        buffer_minutes = int(payload["post_rain_buffer_minutes"])
        if buffer_minutes < 0:
            raise PolicyValidationError("post_rain_buffer_minutes must be >= 0.")

        ratios = payload["lithology_target_ratios"]
        if not isinstance(ratios, Mapping) or not ratios:
            raise PolicyValidationError("lithology_target_ratios must be a non-empty mapping.")
        ratio_sum = sum(float(v) for v in ratios.values())
        if ratio_sum <= 0.0 or not math.isfinite(ratio_sum):
            raise PolicyValidationError("Sum of lithology_target_ratios must be positive.")
        for lith, weight in ratios.items():
            if float(weight) < 0.0 or not math.isfinite(float(weight)):
                raise PolicyValidationError(f"Invalid ratio for lithology {lith!r}: {weight!r}")

        return json.loads(json.dumps(dict(payload)))

    def ensure_bootstrap_policy(
        self,
        payload: Mapping[str, Any],
        author: str = "system_bootstrap",
    ) -> PolicySnapshot:
        """Seed version 1 policy if the vault is currently empty; otherwise return active policy."""
        cleaned = self.validate_policy_payload(payload)
        config_hash = self.compute_config_hash(cleaned)
        now_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        with self._db.begin_immediate() as conn:
            ptr = conn.execute(
                "SELECT active_version FROM trail_policy_active_ptr WHERE singleton_key = 'active';"
            ).fetchone()
            if ptr is None:
                cleaned_with_ver = dict(cleaned)
                cleaned_with_ver["version"] = 1
                conn.execute(
                    """
                    INSERT INTO trail_policy_revisions (
                        version_num, config_hash, policy_payload_json,
                        status, author, change_note, created_at_utc, activated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        1,
                        config_hash,
                        json.dumps(cleaned_with_ver, sort_keys=True, separators=(",", ":")),
                        "ACTIVE",
                        author,
                        "initial_bootstrap_policy",
                        now_utc,
                        now_utc,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO trail_policy_active_ptr (
                        singleton_key, active_version, active_config_hash, updated_at_utc
                    ) VALUES ('active', ?, ?, ?);
                    """,
                    (1, config_hash, now_utc),
                )
        active = self.get_active_policy()
        self._broadcast_invalidation("bootstrap", active.config_hash, record_db=False)
        return active

    def get_active_policy(self) -> PolicySnapshot:
        """Fetch currently active trail policy snapshot."""
        with self._db.read_cursor() as conn:
            ptr = conn.execute(
                "SELECT active_version FROM trail_policy_active_ptr WHERE singleton_key = 'active';"
            ).fetchone()
            if ptr is None:
                raise PolicyNotFoundError("No active policy has been initialized in the vault.")
            row = conn.execute(
                "SELECT * FROM trail_policy_revisions WHERE version_num = ?;",
                (int(ptr["active_version"]),),
            ).fetchone()
            if row is None:
                raise PolicyNotFoundError(
                    f"Active policy version {ptr['active_version']} missing from revisions table."
                )
        return self._row_to_snapshot(row)

    def get_policy_version(self, version_num: int) -> PolicySnapshot:
        """Fetch a specific policy revision by monotonic version number."""
        with self._db.read_cursor() as conn:
            row = conn.execute(
                "SELECT * FROM trail_policy_revisions WHERE version_num = ?;",
                (int(version_num),),
            ).fetchone()
        if row is None:
            raise PolicyNotFoundError(f"Policy version {version_num} not found.")
        return self._row_to_snapshot(row)

    def list_revisions(self) -> list[PolicySnapshot]:
        """Return all stored policy revisions ordered by version_num ascending."""
        with self._db.read_cursor() as conn:
            rows = conn.execute(
                "SELECT * FROM trail_policy_revisions ORDER BY version_num ASC;"
            ).fetchall()
        return [self._row_to_snapshot(r) for r in rows]

    def list_invalidation_events(self) -> list[InvalidationReceipt]:
        """Return recorded cache invalidation broadcast events."""
        with self._db.read_cursor() as conn:
            rows = conn.execute(
                """
                SELECT old_config_hash, new_config_hash, target_subsystem,
                       invalidated_entries, recorded_at_utc
                FROM policy_invalidation_events
                ORDER BY event_id ASC;
                """
            ).fetchall()
        return [
            InvalidationReceipt(
                old_config_hash=str(r["old_config_hash"]),
                new_config_hash=str(r["new_config_hash"]),
                target_subsystem=str(r["target_subsystem"]),
                invalidated_entries=int(r["invalidated_entries"]),
                recorded_at_utc=str(r["recorded_at_utc"]),
            )
            for r in rows
        ]

    @staticmethod
    def _row_to_snapshot(row: Any) -> PolicySnapshot:
        payload = json.loads(row["policy_payload_json"])
        return PolicySnapshot(
            version_num=int(row["version_num"]),
            config_hash=str(row["config_hash"]),
            policy_name=str(payload.get("policy_name", "geopark_policy")),
            payload=payload,
            status=str(row["status"]),
            author=str(row["author"]),
            change_note=str(row["change_note"]),
            created_at_utc=str(row["created_at_utc"]),
            activated_at_utc=str(row["activated_at_utc"]),
        )

    def _broadcast_invalidation(
        self,
        old_hash: str,
        new_hash: str,
        record_db: bool = True,
    ) -> tuple[InvalidationReceipt, ...]:
        now_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        receipts: list[InvalidationReceipt] = []
        for subsystem_name, callback in self._subscribers.items():
            cleared = int(callback(new_hash))
            receipt = InvalidationReceipt(
                old_config_hash=old_hash,
                new_config_hash=new_hash,
                target_subsystem=subsystem_name,
                invalidated_entries=cleared,
                recorded_at_utc=now_utc,
            )
            receipts.append(receipt)

        if record_db and receipts:
            with self._db.begin_immediate() as conn:
                for receipt in receipts:
                    conn.execute(
                        """
                        INSERT INTO policy_invalidation_events (
                            old_config_hash, new_config_hash, target_subsystem,
                            invalidated_entries, recorded_at_utc
                        ) VALUES (?, ?, ?, ?, ?);
                        """,
                        (
                            receipt.old_config_hash,
                            receipt.new_config_hash,
                            receipt.target_subsystem,
                            receipt.invalidated_entries,
                            receipt.recorded_at_utc,
                        ),
                    )
        return tuple(receipts)

    def publish_policy(self, request: PolicyPublishRequest) -> PolicyTransitionOutcome:
        """Atomically publish a new policy revision if expected_version matches active version."""
        cleaned = self.validate_policy_payload(request.payload)
        new_hash = self.compute_config_hash(cleaned)
        now_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        with self._db.begin_immediate() as conn:
            ptr = conn.execute(
                """
                SELECT active_version, active_config_hash
                FROM trail_policy_active_ptr
                WHERE singleton_key = 'active';
                """
            ).fetchone()
            if ptr is None:
                raise PolicyNotFoundError("Vault has no active policy to update.")
            current_version = int(ptr["active_version"])
            old_hash = str(ptr["active_config_hash"])
            if int(request.expected_version) != current_version:
                raise PolicyConflictError(
                    f"Optimistic lock conflict: expected_version={request.expected_version}, "
                    f"active_version={current_version}."
                )

            max_row = conn.execute(
                "SELECT COALESCE(MAX(version_num), 0) AS max_ver FROM trail_policy_revisions;"
            ).fetchone()
            next_version = int(max_row["max_ver"]) + 1
            payload_with_ver = dict(cleaned)
            payload_with_ver["version"] = next_version

            conn.execute(
                "UPDATE trail_policy_revisions SET status = 'SUPERSEDED' WHERE version_num = ?;",
                (current_version,),
            )
            conn.execute(
                """
                INSERT INTO trail_policy_revisions (
                    version_num, config_hash, policy_payload_json,
                    status, author, change_note, created_at_utc, activated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    next_version,
                    new_hash,
                    json.dumps(payload_with_ver, sort_keys=True, separators=(",", ":")),
                    "ACTIVE",
                    request.author,
                    request.change_note,
                    now_utc,
                    now_utc,
                ),
            )
            conn.execute(
                """
                UPDATE trail_policy_active_ptr
                SET active_version = ?, active_config_hash = ?, updated_at_utc = ?
                WHERE singleton_key = 'active';
                """,
                (next_version, new_hash, now_utc),
            )

        receipts = self._broadcast_invalidation(old_hash, new_hash, record_db=True)
        snapshot = self.get_policy_version(next_version)
        return PolicyTransitionOutcome(
            snapshot=snapshot,
            previous_version=current_version,
            previous_config_hash=old_hash,
            invalidations=receipts,
        )

    def rollback_policy(self, request: PolicyRollbackRequest) -> PolicyTransitionOutcome:
        """Roll back active policy to target_version using BEGIN IMMEDIATE optimistic lock."""
        now_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        with self._db.begin_immediate() as conn:
            ptr = conn.execute(
                """
                SELECT active_version, active_config_hash
                FROM trail_policy_active_ptr
                WHERE singleton_key = 'active';
                """
            ).fetchone()
            if ptr is None:
                raise PolicyNotFoundError("Vault has no active policy to roll back.")
            current_version = int(ptr["active_version"])
            old_hash = str(ptr["active_config_hash"])
            if int(request.expected_version) != current_version:
                raise PolicyConflictError(
                    f"Optimistic lock conflict during rollback: "
                    f"expected_version={request.expected_version}, active_version={current_version}."
                )

            target_row = conn.execute(
                "SELECT * FROM trail_policy_revisions WHERE version_num = ?;",
                (int(request.target_version),),
            ).fetchone()
            if target_row is None:
                raise PolicyNotFoundError(
                    f"Rollback target policy version {request.target_version} does not exist."
                )

            max_row = conn.execute(
                "SELECT COALESCE(MAX(version_num), 0) AS max_ver FROM trail_policy_revisions;"
            ).fetchone()
            next_version = int(max_row["max_ver"]) + 1
            restored_payload = json.loads(target_row["policy_payload_json"])
            restored_payload["version"] = next_version
            restored_hash = str(target_row["config_hash"])

            conn.execute(
                "UPDATE trail_policy_revisions SET status = 'ROLLED_BACK' WHERE version_num = ?;",
                (current_version,),
            )
            conn.execute(
                """
                INSERT INTO trail_policy_revisions (
                    version_num, config_hash, policy_payload_json,
                    status, author, change_note, created_at_utc, activated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    next_version,
                    restored_hash,
                    json.dumps(restored_payload, sort_keys=True, separators=(",", ":")),
                    "ACTIVE",
                    request.author,
                    f"rollback_to_v{request.target_version}: {request.reason}",
                    now_utc,
                    now_utc,
                ),
            )
            conn.execute(
                """
                UPDATE trail_policy_active_ptr
                SET active_version = ?, active_config_hash = ?, updated_at_utc = ?
                WHERE singleton_key = 'active';
                """,
                (next_version, restored_hash, now_utc),
            )

        receipts = self._broadcast_invalidation(old_hash, restored_hash, record_db=True)
        snapshot = self.get_policy_version(next_version)
        return PolicyTransitionOutcome(
            snapshot=snapshot,
            previous_version=current_version,
            previous_config_hash=old_hash,
            invalidations=receipts,
        )
