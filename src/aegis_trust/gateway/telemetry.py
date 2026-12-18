"""OpenTelemetry GenAI spans, Prometheus inference metrics, TTFT/TPOT tracking & percentiles."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest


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
        self.spans: list[dict[str, Any]] = []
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
    """Captures OpenTelemetry OTLP GenAI spans and isolated Prometheus scrape metrics."""

    def __init__(self, service_name: str = "aegis-trust") -> None:
        resource = Resource.create({"service.name": service_name})
        self._provider = TracerProvider(resource=resource)
        self._exporter = _InMemoryOTelExporter()
        self._provider.add_span_processor(SimpleSpanProcessor(self._exporter))
        self._tracer = self._provider.get_tracer(service_name)
        self._events: list[TraceEvent] = []
        self._lock = threading.Lock()

        # Isolated CollectorRegistry prevents duplicate-metric registration errors across test apps.
        self.registry = CollectorRegistry()
        self.prom_ttft = Histogram(
            "aegis_ttft_seconds",
            "Time to first token in seconds",
            labelnames=("tier", "cache_hit"),
            buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
            registry=self.registry,
        )
        self.prom_tpot = Histogram(
            "aegis_tpot_seconds",
            "Time per output token in seconds",
            labelnames=("tier",),
            buckets=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05),
            registry=self.registry,
        )
        self.prom_e2e = Histogram(
            "aegis_e2e_latency_seconds",
            "End-to-end request latency in seconds",
            labelnames=("tier", "escalated"),
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 5.0),
            registry=self.registry,
        )
        self.prom_requests = Counter(
            "aegis_requests_total",
            "Total routed inference requests",
            labelnames=("tier", "escalated", "cache_hit", "schema_valid"),
            registry=self.registry,
        )
        self.prom_tokens = Counter(
            "aegis_tokens_total",
            "Total tokens processed by direction and tier",
            labelnames=("direction", "tier"),
            registry=self.registry,
        )
        self.prom_cost = Counter(
            "aegis_cost_usd_total",
            "Cumulative estimated inference cost in USD",
            labelnames=("tier",),
            registry=self.registry,
        )
        self.prom_queue_depth = Gauge(
            "aegis_worker_queue_depth",
            "Active in-flight requests on inference worker",
            labelnames=("worker_id", "tier"),
            registry=self.registry,
        )

    def record(self, event: TraceEvent) -> None:
        with self._tracer.start_as_current_span("gen_ai.inference") as span:
            span.set_attribute("gen_ai.system", "aegis_trust")
            span.set_attribute("tenant_id", event.tenant_id)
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

        cache_lbl = str(event.cache_hit).lower()
        esc_lbl = str(event.escalated).lower()
        schema_lbl = str(event.schema_valid).lower()
        self.prom_ttft.labels(tier=event.tier, cache_hit=cache_lbl).observe(event.ttft_ms / 1000.0)
        self.prom_tpot.labels(tier=event.tier).observe(event.tpot_ms / 1000.0)
        self.prom_e2e.labels(tier=event.tier, escalated=esc_lbl).observe(event.total_ms / 1000.0)
        self.prom_requests.labels(
            tier=event.tier,
            escalated=esc_lbl,
            cache_hit=cache_lbl,
            schema_valid=schema_lbl,
        ).inc()
        self.prom_tokens.labels(direction="prompt", tier=event.tier).inc(event.prompt_tokens)
        self.prom_tokens.labels(direction="completion", tier=event.tier).inc(
            event.completion_tokens
        )
        self.prom_cost.labels(tier=event.tier).inc(event.estimated_cost_usd)

        with self._lock:
            self._events.append(event)

    def update_worker_gauges(self, worker_stats: dict[str, dict[str, Any]]) -> None:
        for wid, st in worker_stats.items():
            self.prom_queue_depth.labels(worker_id=wid, tier=str(st.get("tier", "student"))).set(
                float(st.get("active_requests", 0))
            )

    def export_prometheus(self) -> bytes:
        return generate_latest(self.registry)

    @staticmethod
    def new_trace_id() -> str:
        return uuid.uuid4().hex[:16]

    def recent_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(e) for e in self._events[-limit:]]

    def recent_otel_spans(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._exporter.spans[-limit:]

    def summary(self, tenant_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            events = [e for e in self._events if tenant_id is None or e.tenant_id == tenant_id]
            if not events:
                return {"count": 0}
            ttfts = [e.ttft_ms for e in events]
            totals = [e.total_ms for e in events]
            tpots = [e.tpot_ms for e in events]
            n = len(events)
            return {
                "count": n,
                "cache_hit_rate": round(sum(e.cache_hit for e in events) / n, 4),
                "escalation_rate": round(sum(e.escalated for e in events) / n, 4),
                "schema_valid_rate": round(sum(e.schema_valid for e in events) / n, 4),
                "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
                "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
                "tpot_p50_ms": round(float(np.percentile(tpots, 50)), 2),
                "total_p95_ms": round(float(np.percentile(totals, 95)), 2),
                "total_p99_ms": round(float(np.percentile(totals, 99)), 2),
                "total_cost_usd": round(sum(e.estimated_cost_usd for e in events), 6),
            }
