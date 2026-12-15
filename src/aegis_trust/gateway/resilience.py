"""Distributed resilience primitives: token-bucket limiter, circuit breaker, idempotency outbox."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import threading
import time
from typing import Any, Callable, Dict, Optional


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerOpenError(RuntimeError):
    """Raised when a worker's circuit breaker is open."""


class RateLimitExceededError(RuntimeError):
    """Raised when a tenant exceeds its token bucket capacity."""


class TokenBucketLimiter:
    """Thread-safe per-tenant token bucket rate limiter."""

    def __init__(self, rate_per_sec: float = 20.0, burst_capacity: int = 40) -> None:
        self.rate_per_sec = max(0.1, rate_per_sec)
        self.burst_capacity = max(1, burst_capacity)
        self._buckets: Dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, tenant_id: str, tokens: float = 1.0) -> bool:
        now = time.monotonic()
        with self._lock:
            avail, last_ts = self._buckets.get(
                tenant_id, (float(self.burst_capacity), now)
            )
            elapsed = max(0.0, now - last_ts)
            avail = min(float(self.burst_capacity), avail + elapsed * self.rate_per_sec)
            if avail < tokens:
                self._buckets[tenant_id] = (avail, now)
                return False
            self._buckets[tenant_id] = (avail - tokens, now)
            return True


@dataclass
class CircuitBreaker:
    """Closed / Open / Half-Open circuit breaker per backend worker."""

    failure_threshold: int = 3
    recovery_timeout_sec: float = 15.0
    state: CircuitState = CircuitState.CLOSED
    consecutive_failures: int = 0
    opened_at: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def before_call(self) -> None:
        with self._lock:
            if self.state == CircuitState.OPEN:
                if time.monotonic() - self.opened_at >= self.recovery_timeout_sec:
                    self.state = CircuitState.HALF_OPEN
                else:
                    raise CircuitBreakerOpenError("Worker circuit breaker is OPEN")

    def record_success(self) -> None:
        with self._lock:
            self.consecutive_failures = 0
            self.state = CircuitState.CLOSED

    def record_failure(self) -> None:
        with self._lock:
            self.consecutive_failures += 1
            if (
                self.state == CircuitState.HALF_OPEN
                or self.consecutive_failures >= self.failure_threshold
            ):
                self.state = CircuitState.OPEN
                self.opened_at = time.monotonic()


@dataclass
class OutboxRecord:
    idempotency_key: str
    status: str  # "pending", "completed", "failed"
    response: Optional[Dict[str, Any]] = None
    created_at: float = field(default_factory=time.time)


class IdempotencyOutbox:
    """In-memory idempotency & outbox ledger preventing duplicate side effects."""

    def __init__(self, ttl_sec: float = 3600.0) -> None:
        self.ttl_sec = ttl_sec
        self._records: Dict[str, OutboxRecord] = {}
        self._lock = threading.Lock()

    def _evict_expired(self) -> None:
        now = time.time()
        expired = [k for k, v in self._records.items() if now - v.created_at > self.ttl_sec]
        for k in expired:
            del self._records[k]

    def execute_once(
        self, key: Optional[str], fn: Callable[[], Dict[str, Any]]
    ) -> tuple[Dict[str, Any], bool]:
        if not key:
            return fn(), False

        with self._lock:
            self._evict_expired()
            existing = self._records.get(key)
            if existing and existing.status == "completed" and existing.response is not None:
                return existing.response, True
            self._records[key] = OutboxRecord(idempotency_key=key, status="pending")

        try:
            result = fn()
        except Exception:
            with self._lock:
                self._records[key] = OutboxRecord(idempotency_key=key, status="failed")
            raise

        with self._lock:
            self._records[key] = OutboxRecord(
                idempotency_key=key, status="completed", response=result
            )
        return result, False
