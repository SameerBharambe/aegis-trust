"""W3C traceparent helpers and lightweight latency span records."""

from __future__ import annotations

import re
import secrets
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

_TRACEPARENT_RE = re.compile(r"^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")
_METRIC_KEYS = (
    "ttft_ms",
    "output_tokens_per_sec",
    "gateway_overhead_ms",
    "provider_latency_ms",
    "total_ms",
)


def new_w3c_trace_id() -> str:
    """Returns a non-zero 32-hex-character W3C trace id."""
    while True:
        trace_id = secrets.token_hex(16)
        if trace_id != "0" * 32:
            return trace_id


def _normalize_trace_id(trace_id: str) -> str:
    cleaned = str(trace_id).strip().lower().replace("-", "")
    if len(cleaned) == 16 and re.fullmatch(r"[0-9a-f]{16}", cleaned):
        cleaned = cleaned.rjust(32, "0")
    if not re.fullmatch(r"[0-9a-f]{32}", cleaned) or cleaned == "0" * 32:
        raise ValueError("trace_id must be 32 lowercase hex characters and non-zero")
    return cleaned


def parse_traceparent(header: str | None) -> str | None:
    """Extracts a valid trace id from a W3C traceparent header, else None."""
    if not header:
        return None
    match = _TRACEPARENT_RE.match(header.strip().lower())
    if match is None:
        return None
    version, trace_id, span_id, _flags = match.groups()
    if version == "ff":
        return None
    if trace_id == "0" * 32 or span_id == "0" * 16:
        return None
    return trace_id


def format_traceparent(trace_id: str, span_id: str | None = None) -> str:
    """Formats a version-00 traceparent header."""
    normalized_trace = _normalize_trace_id(trace_id)
    if span_id is None:
        span = secrets.token_hex(8)
    else:
        span = str(span_id).strip().lower()
        if not re.fullmatch(r"[0-9a-f]{16}", span) or span == "0" * 16:
            raise ValueError("span_id must be 16 lowercase hex characters and non-zero")
    return f"00-{normalized_trace}-{span}-01"


def _percentile(sorted_values: list[float], pct: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * pct
    low = int(rank)
    high = min(len(sorted_values) - 1, low + 1)
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


class SpanRecorder:
    """Thread-safe in-memory span record store with tail-latency summaries."""

    def __init__(self, max_spans: int = 2000) -> None:
        self.max_spans = max(1, int(max_spans))
        self._spans: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def record_span(
        self,
        name: str,
        trace_id: str,
        attributes: dict[str, Any] | None = None,
        duration_ms: float = 0.0,
        span_id: str | None = None,
    ) -> dict[str, Any]:
        record = {
            "name": name,
            "trace_id": str(trace_id),
            "span_id": span_id or secrets.token_hex(8),
            "attributes": dict(attributes or {}),
            "duration_ms": round(max(0.0, float(duration_ms)), 3),
            "timestamp": time.time(),
        }
        with self._lock:
            self._spans.append(record)
            if len(self._spans) > self.max_spans:
                self._spans = self._spans[-self.max_spans :]
        return dict(record)

    @contextmanager
    def start_span(
        self,
        name: str,
        trace_id: str,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        attrs = dict(attributes or {})
        span_id = secrets.token_hex(8)
        started = time.perf_counter()
        try:
            yield attrs
        finally:
            duration_ms = (time.perf_counter() - started) * 1000.0
            self.record_span(
                name,
                trace_id,
                attributes=attrs,
                duration_ms=duration_ms,
                span_id=span_id,
            )

    @property
    def spans(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(span) for span in self._spans]

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        safe_limit = max(1, min(500, int(limit)))
        with self._lock:
            return [dict(span) for span in self._spans[-safe_limit:]]


def latency_breakdown(
    records: Iterable[dict[str, Any]],
) -> dict[str, dict[str, float | int | None]]:
    """Computes p50/p95/p99 values for TTFT, throughput, overhead, provider, and total ms."""
    values: dict[str, list[float]] = {key: [] for key in _METRIC_KEYS}
    for record in records:
        attrs = record.get("attributes") if isinstance(record.get("attributes"), dict) else {}
        for key in _METRIC_KEYS:
            raw = record.get(key, attrs.get(key))
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                values[key].append(float(raw))
    result: dict[str, dict[str, float | int | None]] = {}
    for key in _METRIC_KEYS:
        ordered = sorted(values[key])
        if not ordered:
            result[key] = {"p50": None, "p95": None, "p99": None, "count": 0}
            continue
        result[key] = {
            "p50": round(_percentile(ordered, 0.50), 3),
            "p95": round(_percentile(ordered, 0.95), 3),
            "p99": round(_percentile(ordered, 0.99), 3),
            "count": len(ordered),
        }
    return result


__all__ = [
    "SpanRecorder",
    "format_traceparent",
    "latency_breakdown",
    "new_w3c_trace_id",
    "parse_traceparent",
]
