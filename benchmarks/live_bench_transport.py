"""Per-provider pacing and retry logic for live free-tier benchmarks."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aegis_trust.gateway import ProviderStreamError  # noqa: E402

T = TypeVar("T")


class RateGate:
    """Spaces requests to reduce 429s on free tiers with low RPM quotas."""

    def __init__(self, min_interval_sec: float) -> None:
        self.min_interval_sec = max(0.0, min_interval_sec)
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            if self.min_interval_sec > 0:
                elapsed = time.monotonic() - self._last
                if elapsed < self.min_interval_sec:
                    time.sleep(self.min_interval_sec - elapsed)
            self._last = time.monotonic()


class CallTracker:
    """Applies per-provider pacing, retries transient errors, and counts HTTP attempts."""

    _RETRYABLE_STATUS = (429, 500, 502, 503, 504)

    def __init__(self, max_retries: int = 3) -> None:
        self.max_retries = max(0, max_retries)
        self.gates: dict[str, RateGate] = {}
        self.http_attempts = 0
        self.final_errors = 0
        self._lock = threading.Lock()

    def _gate(self, key: str, min_interval: float) -> RateGate:
        with self._lock:
            gate = self.gates.get(key)
            if gate is None:
                gate = RateGate(min_interval)
                self.gates[key] = gate
            elif min_interval > gate.min_interval_sec:
                gate.min_interval_sec = max(0.0, min_interval)
            return gate

    def _record_final_error(self) -> None:
        with self._lock:
            self.final_errors += 1

    @staticmethod
    def _retry_delay(response: httpx.Response, attempt: int) -> float:
        header = response.headers.get("retry-after", "").strip()
        try:
            return min(30.0, max(0.0, float(header)))
        except ValueError:
            return min(30.0, 2.0 * (2**attempt))

    def call(self, key: str, min_interval: float, fn: Callable[[], T]) -> T:
        gate = self._gate(key, min_interval)
        for attempt in range(self.max_retries + 1):
            gate.wait()
            with self._lock:
                self.http_attempts += 1
            try:
                return fn()
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status not in self._RETRYABLE_STATUS or attempt == self.max_retries:
                    self._record_final_error()
                    raise
                time.sleep(self._retry_delay(exc.response, attempt))
            except ProviderStreamError as exc:
                if exc.status_code not in self._RETRYABLE_STATUS or attempt == self.max_retries:
                    self._record_final_error()
                    raise
                delay = exc.retry_after
                if delay is None:
                    delay = 2.0 * (2**attempt)
                time.sleep(min(30.0, max(0.0, delay)))
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt == self.max_retries:
                    self._record_final_error()
                    raise
                time.sleep(min(20.0, 2.0 * (2**attempt)))
        raise RuntimeError("Retry loop exited without a result")


__all__ = ["CallTracker", "RateGate"]
