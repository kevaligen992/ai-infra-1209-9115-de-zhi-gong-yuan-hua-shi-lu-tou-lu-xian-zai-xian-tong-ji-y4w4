"""Data contracts for policy versioning, optimistic locking, and invalidation broadcasts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class PolicyConflictError(RuntimeError):
    """Raised when a policy publish or rollback fails expected_version optimistic locking."""


class PolicyValidationError(ValueError):
    """Raised when policy configuration fields violate safety or numeric invariants."""


class PolicyNotFoundError(LookupError):
    """Raised when a requested policy version does not exist in the vault."""


@dataclass(frozen=True)
class PolicySnapshot:
    """Immutable stored policy revision with canonical SHA-256 config_hash."""

    version_num: int
    config_hash: str
    policy_name: str
    payload: dict[str, Any]
    status: str
    author: str
    change_note: str
    created_at_utc: str
    activated_at_utc: str


@dataclass(frozen=True)
class PolicyPublishRequest:
    """Request to publish a new trail policy revision guarded by expected_version."""

    expected_version: int
    payload: dict[str, Any]
    author: str = "geopark_admin"
    change_note: str = "policy_update"


@dataclass(frozen=True)
class PolicyRollbackRequest:
    """Request to roll back active trail policy to a prior revision under expected_version."""

    expected_version: int
    target_version: int
    author: str = "geopark_admin"
    reason: str = "manual_rollback"


@dataclass(frozen=True)
class InvalidationReceipt:
    """Record of config_hash cache invalidation delivered to downstream subsystems."""

    old_config_hash: str
    new_config_hash: str
    target_subsystem: str
    invalidated_entries: int
    recorded_at_utc: str


@dataclass(frozen=True)
class PolicyTransitionOutcome:
    """Result of an atomic policy publish or rollback including invalidation receipts."""

    snapshot: PolicySnapshot
    previous_version: int
    previous_config_hash: str
    invalidations: tuple[InvalidationReceipt, ...] = field(default_factory=tuple)
