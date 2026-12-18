"""Explicit tiered memory reconciliation with TTL and regression-safe mutations.

Scopes:
- working: short-term context with a short default TTL
- semantic: consolidated facts
- episodic: session-bound events with a configurable TTL
- procedural: rules and prompts

Operations are explicit: ADD, UPDATE, INVALIDATE, NOOP. Updates invalidate the old record
and link the replacement with ``supersedes_id`` so history stays auditable.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

VALID_SCOPES = ("working", "semantic", "episodic", "procedural")
VALID_OPERATIONS = ("ADD", "UPDATE", "INVALIDATE", "NOOP")
_DEFAULT_TTL: dict[str, float | None] = {
    "working": 300.0,
    "semantic": None,
    "episodic": 3600.0,
    "procedural": None,
}


@dataclass
class MemoryRecord:
    memory_id: str
    scope: str
    tenant_id: str
    key: str
    content: str
    created_at: float
    expires_at: float | None = None
    invalidated_at: float | None = None
    supersedes_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_active(self, now: float | None = None) -> bool:
        ts = time.time() if now is None else float(now)
        if self.invalidated_at is not None and ts >= self.invalidated_at:
            return False
        return not (self.expires_at is not None and ts >= self.expires_at)


@dataclass
class ReconciliationResult:
    operation: str
    record: MemoryRecord | None
    previous_id: str | None = None
    reason: str = ""
    changed: bool = True


class MemoryReconciler:
    """In-memory tiered memory store with explicit reconciliation operations."""

    def __init__(self, default_ttl: dict[str, float | None] | None = None) -> None:
        self._records: list[MemoryRecord] = []
        self._lock = threading.RLock()
        self.default_ttl = dict(_DEFAULT_TTL)
        if default_ttl:
            self.default_ttl.update(default_ttl)

    @staticmethod
    def _validate(scope: str, operation: str) -> tuple[str, str]:
        if scope not in VALID_SCOPES:
            raise ValueError(f"Unknown memory scope {scope!r}; expected one of {VALID_SCOPES}")
        op = operation.upper()
        if op not in VALID_OPERATIONS:
            raise ValueError(
                f"Unknown reconciliation operation {operation!r}; expected one of {VALID_OPERATIONS}"
            )
        return scope, op

    def _active_for_key(
        self, scope: str, tenant_id: str, key: str, now: float
    ) -> list[MemoryRecord]:
        return [
            record
            for record in self._records
            if record.scope == scope
            and record.tenant_id == tenant_id
            and record.key == key
            and record.is_active(now)
        ]

    def _new_record(
        self,
        scope: str,
        tenant_id: str,
        key: str,
        content: str,
        now: float,
        ttl_sec: float | None,
        metadata: dict[str, Any] | None,
        supersedes_id: str | None,
    ) -> MemoryRecord:
        ttl = self.default_ttl.get(scope) if ttl_sec is None else float(ttl_sec)
        expires_at = None if ttl is None else now + max(0.0, ttl)
        return MemoryRecord(
            memory_id=uuid.uuid4().hex[:16],
            scope=scope,
            tenant_id=tenant_id,
            key=key,
            content=content,
            created_at=now,
            expires_at=expires_at,
            invalidated_at=None,
            supersedes_id=supersedes_id,
            metadata=dict(metadata or {}),
        )

    def apply(
        self,
        operation: str,
        scope: str,
        tenant_id: str,
        key: str,
        content: str = "",
        ttl_sec: float | None = None,
        now: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ReconciliationResult:
        scope, op = self._validate(scope, operation)
        ts = time.time() if now is None else float(now)
        with self._lock:
            active = self._active_for_key(scope, tenant_id, key, ts)
            latest = active[-1] if active else None

            if op == "NOOP":
                return ReconciliationResult(
                    operation="NOOP",
                    record=latest,
                    reason="no change requested",
                    changed=False,
                )

            if op == "INVALIDATE":
                if not active:
                    return ReconciliationResult(
                        operation="INVALIDATE",
                        record=None,
                        reason="key not active",
                        changed=False,
                    )
                for record in active:
                    record.invalidated_at = ts
                return ReconciliationResult(
                    operation="INVALIDATE",
                    record=latest,
                    previous_id=latest.memory_id if latest else None,
                    reason="invalidated active records",
                )

            if op == "ADD":
                if latest is not None and latest.content == content:
                    return ReconciliationResult(
                        operation="NOOP",
                        record=latest,
                        previous_id=latest.memory_id,
                        reason="duplicate memory suppressed",
                        changed=False,
                    )
                supersedes = latest.memory_id if latest is not None else None
                if latest is not None:
                    latest.invalidated_at = ts
                record = self._new_record(
                    scope,
                    tenant_id,
                    key,
                    content,
                    ts,
                    ttl_sec,
                    metadata,
                    supersedes,
                )
                self._records.append(record)
                return ReconciliationResult(
                    operation="ADD",
                    record=record,
                    previous_id=supersedes,
                    reason="added new memory" if supersedes is None else "superseded old memory",
                )

            # UPDATE
            if latest is not None and latest.content == content:
                return ReconciliationResult(
                    operation="NOOP",
                    record=latest,
                    previous_id=latest.memory_id,
                    reason="update matched existing content",
                    changed=False,
                )
            supersedes = latest.memory_id if latest is not None else None
            if latest is not None:
                latest.invalidated_at = ts
            record = self._new_record(
                scope,
                tenant_id,
                key,
                content,
                ts,
                ttl_sec,
                metadata,
                supersedes,
            )
            self._records.append(record)
            return ReconciliationResult(
                operation="UPDATE",
                record=record,
                previous_id=supersedes,
                reason="updated memory" if supersedes else "created replacement",
            )

    def get_active(
        self,
        tenant_id: str | None = None,
        scope: str | None = None,
        key: str | None = None,
        now: float | None = None,
    ) -> list[MemoryRecord]:
        ts = time.time() if now is None else float(now)
        with self._lock:
            return [
                record
                for record in self._records
                if (tenant_id is None or record.tenant_id == tenant_id)
                and (scope is None or record.scope == scope)
                and (key is None or record.key == key)
                and record.is_active(ts)
            ]

    def history(
        self,
        tenant_id: str | None = None,
        scope: str | None = None,
        key: str | None = None,
    ) -> list[MemoryRecord]:
        with self._lock:
            return [
                record
                for record in self._records
                if (tenant_id is None or record.tenant_id == tenant_id)
                and (scope is None or record.scope == scope)
                and (key is None or record.key == key)
            ]

    def expire(self, now: float | None = None) -> list[MemoryRecord]:
        ts = time.time() if now is None else float(now)
        expired: list[MemoryRecord] = []
        with self._lock:
            for record in self._records:
                if (
                    record.invalidated_at is None
                    and record.expires_at is not None
                    and ts >= record.expires_at
                ):
                    record.invalidated_at = ts
                    expired.append(record)
        return expired

    def reconcile_batch(
        self,
        operations: Sequence[dict[str, Any]],
        now: float | None = None,
    ) -> list[ReconciliationResult]:
        return [self.apply(now=now, **dict(operation)) for operation in operations]

    def reconcile_with_regression_check(
        self,
        operations: Sequence[dict[str, Any]],
        regression_check: Callable[[list[MemoryRecord]], bool],
        now: float | None = None,
    ) -> list[ReconciliationResult]:
        """Applies a batch atomically and rolls back if the regression callback fails."""
        with self._lock:
            snapshot = [dict(record.__dict__) for record in self._records]
            try:
                results = self.reconcile_batch(operations, now=now)
                active = self.get_active(now=now)
                if not regression_check(active):
                    raise ValueError("memory regression check failed; reconciliation rolled back")
                return results
            except Exception:
                self._records = [
                    MemoryRecord(
                        **{
                            **saved,
                            "metadata": dict(saved.get("metadata", {})),
                        }
                    )
                    for saved in snapshot
                ]
                raise


__all__ = [
    "VALID_OPERATIONS",
    "VALID_SCOPES",
    "MemoryRecord",
    "MemoryReconciler",
    "ReconciliationResult",
]
