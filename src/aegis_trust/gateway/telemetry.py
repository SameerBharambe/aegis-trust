"""OpenTelemetry GenAI span telemetry, TTFT/TPOT tracking & latency aggregation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import threading
import time
from typing import Any, Dict, List
import uuid

import numpy as np
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult


@dataclass
class TraceEvent:
    trace_id: str
    tenant_id: str
    tier: str
    worker_id: str
    model: str
    cache_hit: bool
    escalated: bool
    schema_valid: bool
    ttft_ms: float
    tpot_ms: float
    total_ms: float
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    policy_allowed: bool
    provenance_hash: str
    timestamp: float = field(default_factory=time.time)


class _InMemoryOTelExporter(SpanExporter):
    """Lightweight OTel SpanExporter keeping recent GenAI spans inspectable via API."""

    def __init__(self, max_spans: int = 2000) -> None:
        self.max_spans = max_spans
        self.spans: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def export(self, spans) -> SpanExportResult:  # type: ignore[override]
        with self._lock:
            for s in spans:
                self.spans.append(
                    {
                        "name": s.name,
                        "trace_id": format(s.context.trace_id, "032x"),
                        "span_id": format(s.context.span_id, "016x"),
                        "attributes": dict(s.attributes or {}),
                        "duration_ms": round(
                            ((s.end_time or 0) - (s.start_time or 0)) / 1_000_000.0, 3
                        ),
                    }
                )
            if len(self.spans) > self.max_spans:
                self.spans = self.spans[-self.max_spans :]
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


class TelemetryCollector:
    """Captures OpenTelemetry OTLP-compliant GenAI spans and percentile summaries."""

    def __init__(self, service_name: str = "aegis-trust") -> None:
        resource = Resource.create({"service.name": service_name})
        self._provider = TracerProvider(resource=resource)
        self._exporter = _InMemoryOTelExporter()
        self._provider.add_span_processor(SimpleSpanProcessor(self._exporter))
        self._tracer = self._provider.get_tracer(service_name)
        self._events: List[TraceEvent] = []
        self._lock = threading.Lock()

    def record(self, event: TraceEvent) -> None:
        with self._tracer.start_as_current_span("gen_ai.inference") as span:
            span.set_attribute("gen_ai.system", "aegis_trust")
            span.set_attribute("gen_ai.request.model", event.model)
            span.set_attribute("gen_ai.usage.input_tokens", event.prompt_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", event.completion_tokens)
            span.set_attribute("aegis.trace_id", event.trace_id)
            span.set_attribute("aegis.tier", event.tier)
            span.set_attribute("aegis.worker_id", event.worker_id)
            span.set_attribute("aegis.cache_hit", event.cache_hit)
            span.set_attribute("aegis.escalated", event.escalated)
            span.set_attribute("aegis.ttft_ms", event.ttft_ms)
            span.set_attribute("aegis.tpot_ms", event.tpot_ms)
            span.set_attribute("aegis.cost_usd", event.estimated_cost_usd)
            span.set_attribute("aegis.provenance_hash", event.provenance_hash)

        with self._lock:
            self._events.append(event)

    @staticmethod
    def new_trace_id() -> str:
        return uuid.uuid4().hex[:16]

    def recent_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            return [asdict(e) for e in self._events[-limit:]]

    def recent_otel_spans(self, limit: int = 50) -> List[Dict[str, Any]]:
        return self._exporter.spans[-limit:]

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            if not self._events:
                return {"count": 0}
            ttfts = [e.ttft_ms for e in self._events]
            totals = [e.total_ms for e in self._events]
            tpots = [e.tpot_ms for e in self._events]
            n = len(self._events)
            return {
                "count": n,
                "cache_hit_rate": round(sum(e.cache_hit for e in self._events) / n, 4),
                "escalation_rate": round(sum(e.escalated for e in self._events) / n, 4),
                "schema_valid_rate": round(
                    sum(e.schema_valid for e in self._events) / n, 4
                ),
                "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
                "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
                "tpot_p50_ms": round(float(np.percentile(tpots, 50)), 2),
                "total_p95_ms": round(float(np.percentile(totals, 95)), 2),
                "total_p99_ms": round(float(np.percentile(totals, 99)), 2),
                "total_cost_usd": round(
                    sum(e.estimated_cost_usd for e in self._events), 6
                ),
            }
