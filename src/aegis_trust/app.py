"""FastAPI Control Plane exposing Gateway, Trust Guard, Memory MCP, Sandbox Evals & Telemetry."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent_runtime import extract_ast_symbols
from .eval_judge import RubricHeuristicJudge, position_swapped_judge, run_in_sandbox
from .gateway import (
    HybridFallbackBackend,
    IdempotencyOutbox,
    RadixPrefixRouter,
    SpeculativeCascadeExecutor,
    SQLiteTraceLedger,
    TelemetryCollector,
    TokenBucketLimiter,
    TraceEvent,
    WorkerState,
)
from .memory_engine import HybridRAGPipeline, TemporalRelationalMemory
from .trust_guard import ProvenanceSigner, TrustPolicyGuard


class StructuredCodeOutput(BaseModel):
    patch: str
    confidence: float
    reasoning: str


class InferenceRequest(BaseModel):
    tenant_id: str = "default"
    role: str = "developer"
    prompt: str
    requested_tools: list[str] = Field(default_factory=lambda: ["read_docs"])
    enforce_schema: bool = False
    force_teacher: bool = False
    idempotency_key: str | None = None


class MemoryPutRequest(BaseModel):
    namespace: str = "default"
    subject: str
    relation: str
    object: str
    modality: str = "code"
    ts: float | None = None


class MemoryQueryRequest(BaseModel):
    namespace: str = "default"
    query: str
    at_time: float | None = None
    top_k: int = 5


class EvalSandboxRequest(BaseModel):
    solution_code: str
    test_code: str
    edited_files: list[str] = Field(default_factory=list)


class RAGIngestRequest(BaseModel):
    namespace: str = "default"
    doc_id: str
    text: str
    ts: float | None = None


class RAGQueryRequest(BaseModel):
    namespace: str = "default"
    query: str
    top_k: int = 5
    at_time: float | None = None


class JudgePairRequest(BaseModel):
    prompt: str
    candidate_a: str
    candidate_b: str
    context: str = ""


class ControlPlaneRunRequest(BaseModel):
    scenario: str = "fast_lookup"
    tenant_id: str = Field(default="demo", max_length=64)
    role: str = Field(default="developer", max_length=32)
    prompt: str = Field(..., max_length=4000)
    rag_query: str = Field(default="", max_length=500)
    rag_namespace: str = Field(default="ops", max_length=64)
    at_time: float | None = 250.0
    force_teacher: bool = False
    enforce_schema: bool = False
    run_sandbox: bool = False
    solution_code: str = Field(default="", max_length=8000)
    test_code: str = Field(default="", max_length=8000)
    edited_files: list[str] = Field(default_factory=list, max_length=20)


def _seed_control_plane_corpus(rag: HybridRAGPipeline) -> None:
    rag.ingest_document(
        "ops",
        "auth_port",
        "Auth gateway legacy staging endpoint listened on HTTP port 8080 without mTLS.",
        ts=100.0,
    )
    rag.ingest_document(
        "ops",
        "auth_port",
        "Auth gateway production endpoint uses mTLS on TCP port 9443 with strict token rotation.",
        ts=200.0,
    )
    rag.ingest_document(
        "ops",
        "queue_policy",
        "RadixPrefixRouter enforces Q_max=4 per worker and sheds excess load onto the least-loaded tier worker.",
        ts=200.0,
    )
    rag.ingest_document(
        "ops",
        "cascade_policy",
        "SpeculativeCascadeExecutor routes high-confidence queries to student-3b (-67.5% cost) and escalates multi-step policy conflicts to teacher-32b.",
        ts=200.0,
    )


def create_app(ledger_path: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="AegisTrust Control Plane", version="0.1.0")
    cors_env = os.environ.get("AEGIS_CORS_ORIGINS", "*").strip()
    cors_origins = [o.strip() for o in cors_env.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    default_ledger = (
        str(Path(tempfile.gettempdir()) / "aegis_ledger.db")
        if os.environ.get("VERCEL")
        else ":memory:"
    )
    resolved_ledger = (
        ledger_path
        if ledger_path is not None
        else os.environ.get("AEGIS_LEDGER_PATH", default_ledger)
    )
    router = RadixPrefixRouter(block_size=8)
    router.register_worker(WorkerState("student-1", "http://student-1.local", tier="student"))
    router.register_worker(WorkerState("student-2", "http://student-2.local", tier="student"))
    router.register_worker(WorkerState("teacher-1", "http://teacher-1.local", tier="teacher"))

    backend = HybridFallbackBackend()
    cascade = SpeculativeCascadeExecutor(router=router, backend=backend)
    limiter = TokenBucketLimiter(rate_per_sec=50.0, burst_capacity=100)
    ip_limiter = TokenBucketLimiter(rate_per_sec=10.0 / 60.0, burst_capacity=15)
    outbox = IdempotencyOutbox()
    telemetry = TelemetryCollector()
    ledger = SQLiteTraceLedger(db_path=resolved_ledger)
    app.state.ledger = ledger
    trust = TrustPolicyGuard()
    signer = ProvenanceSigner()
    memory = TemporalRelationalMemory()
    rag = HybridRAGPipeline()
    _seed_control_plane_corpus(rag)
    judge = RubricHeuristicJudge()

    @app.get("/health")
    @app.get("/healthz")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "backend_mode": backend.last_mode,
            "configured_mode": backend.configured_mode,
            "fallback_reason": backend.last_fallback_reason,
            "ledger_wal": ledger.db_path != ":memory:",
            "persisted_traces": ledger.count(),
            "workers": router.stats(),
        }

    @app.post("/v1/inference")
    def infer(req: InferenceRequest) -> dict[str, Any]:
        if not limiter.allow(req.tenant_id):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")

        policy = trust.evaluate_request(req.role, req.requested_tools, req.prompt)
        if not policy.allowed:
            raise HTTPException(status_code=403, detail=policy.reason)

        def _run_once() -> dict[str, Any]:
            schema = StructuredCodeOutput if req.enforce_schema else None
            res = cascade.run(
                policy.redacted_prompt, schema_cls=schema, force_teacher=req.force_teacher
            )
            trace_id = telemetry.new_trace_id()
            manifest = signer.sign(
                content=res.response.content,
                model=res.response.model,
                trace_id=trace_id,
                metadata={
                    "pii_redactions": policy.pii_redactions,
                    "tier": res.decision.worker.tier,
                },
            )
            ev = TraceEvent(
                trace_id=trace_id,
                tenant_id=req.tenant_id,
                tier=res.decision.worker.tier,
                worker_id=res.decision.worker.worker_id,
                model=res.response.model,
                cache_hit=res.decision.cache_hit,
                escalated=res.escalated,
                schema_valid=res.schema_valid,
                ttft_ms=res.response.ttft_ms,
                tpot_ms=res.response.tpot_ms,
                total_ms=res.response.total_ms,
                prompt_tokens=res.response.prompt_tokens,
                completion_tokens=res.response.completion_tokens,
                estimated_cost_usd=res.estimated_cost_usd,
                policy_allowed=True,
                provenance_hash=manifest.artifact_sha256,
            )
            telemetry.record(ev)
            ledger.write(ev)
            telemetry.update_worker_gauges(router.stats())
            return {
                "trace_id": trace_id,
                "model": res.response.model,
                "worker_id": res.decision.worker.worker_id,
                "cache_hit": res.decision.cache_hit,
                "escalated": res.escalated,
                "schema_valid": res.schema_valid,
                "pii_redactions": policy.pii_redactions,
                "ttft_ms": res.response.ttft_ms,
                "total_ms": res.response.total_ms,
                "estimated_cost_usd": res.estimated_cost_usd,
                "content": res.response.content,
                "provenance": manifest.to_dict(),
            }

        payload, replayed = outbox.execute_once(req.idempotency_key, _run_once)
        payload["idempotency_replay"] = replayed
        return payload

    @app.post("/v1/inference/stream")
    def infer_stream(req: InferenceRequest) -> StreamingResponse:
        if not limiter.allow(req.tenant_id):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        policy = trust.evaluate_request(req.role, req.requested_tools, req.prompt)
        if not policy.allowed:
            raise HTTPException(status_code=403, detail=policy.reason)

        schema = StructuredCodeOutput if req.enforce_schema else None
        res = cascade.run(
            policy.redacted_prompt, schema_cls=schema, force_teacher=req.force_teacher
        )
        trace_id = telemetry.new_trace_id()
        manifest = signer.sign(
            content=res.response.content, model=res.response.model, trace_id=trace_id
        )
        stream_ev = TraceEvent(
            trace_id=trace_id,
            tenant_id=req.tenant_id,
            tier=res.decision.worker.tier,
            worker_id=res.decision.worker.worker_id,
            model=res.response.model,
            cache_hit=res.decision.cache_hit,
            escalated=res.escalated,
            schema_valid=res.schema_valid,
            ttft_ms=res.response.ttft_ms,
            tpot_ms=res.response.tpot_ms,
            total_ms=res.response.total_ms,
            prompt_tokens=res.response.prompt_tokens,
            completion_tokens=res.response.completion_tokens,
            estimated_cost_usd=res.estimated_cost_usd,
            policy_allowed=True,
            provenance_hash=manifest.artifact_sha256,
        )
        telemetry.record(stream_ev)
        ledger.write(stream_ev)
        telemetry.update_worker_gauges(router.stats())

        def _event_gen() -> Iterator[str]:
            yield f"data: {json.dumps({'event': 'first_token', 'trace_id': trace_id, 'ttft_ms': res.response.ttft_ms})}\n\n"
            for tok in res.response.content.split(" "):
                yield f"data: {json.dumps({'event': 'delta', 'token': tok + ' '})}\n\n"
            yield f"data: {json.dumps({'event': 'done', 'provenance_sha256': manifest.artifact_sha256, 'tpot_ms': res.response.tpot_ms})}\n\n"

        return StreamingResponse(_event_gen(), media_type="text/event-stream")

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(
            content=telemetry.export_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.post("/v1/memory/put")
    def memory_put(req: MemoryPutRequest) -> dict[str, Any]:
        return memory.mcp_tool_call("memory.put", req.model_dump())

    @app.post("/v1/memory/search")
    def memory_search(req: MemoryQueryRequest) -> dict[str, Any]:
        return memory.mcp_tool_call("memory.search", req.model_dump())

    @app.post("/v1/rag/ingest")
    def rag_ingest(req: RAGIngestRequest) -> dict[str, Any]:
        chunks = rag.ingest_document(
            namespace=req.namespace,
            doc_id=req.doc_id,
            text=req.text,
            ts=req.ts,
        )
        return {"doc_id": req.doc_id, "chunks_indexed": len(chunks)}

    @app.post("/v1/rag/query")
    def rag_query(req: RAGQueryRequest) -> dict[str, Any]:
        hits = rag.retrieve(
            namespace=req.namespace,
            query=req.query,
            top_k=req.top_k,
            at_time=req.at_time,
        )
        return {
            "grounded_context": rag.build_grounded_context(hits),
            "hits": [
                {
                    "chunk_id": h.chunk_id,
                    "doc_id": h.doc_id,
                    "rrf_score": h.rrf_score,
                    "bm25_score": h.bm25_score,
                    "dense_score": h.dense_score,
                    "text": h.text,
                }
                for h in hits
            ],
        }

    @app.post("/v1/eval/judge")
    def eval_judge_pair(req: JudgePairRequest) -> dict[str, Any]:
        res = position_swapped_judge(
            req.prompt,
            req.candidate_a,
            req.candidate_b,
            lambda p, a, b: judge.score_pair(p, a, b, context=req.context),
        )
        return {
            "winner": res.winner,
            "score_a": res.score_a,
            "score_b": res.score_b,
            "position_consistent": res.position_consistent,
            "length_penalty_applied": res.length_penalty_applied,
        }

    @app.post("/v1/eval/sandbox")
    def eval_sandbox(req: EvalSandboxRequest) -> dict[str, Any]:
        res = run_in_sandbox(
            solution_code=req.solution_code,
            test_code=req.test_code,
            edited_files=req.edited_files,
        )
        return {
            "passed": res.passed,
            "exit_code": res.exit_code,
            "security_issues": res.security_issues,
            "reward_hacking_flags": res.reward_hacking_flags,
            "backend_used": res.backend_used,
            "stdout": res.stdout,
            "stderr": res.stderr,
        }

    @app.get("/v1/telemetry/summary")
    def telemetry_summary() -> dict[str, Any]:
        return {
            "summary": telemetry.summary(),
            "recent_spans": telemetry.recent_otel_spans(limit=20),
            "persisted_traces": ledger.count(),
        }

    @app.get("/v1/ledger/traces")
    def ledger_traces(limit: int = 20, tenant_id: str | None = None) -> dict[str, Any]:
        return {"count": ledger.count(), "traces": ledger.recent(limit=limit, tenant_id=tenant_id)}

    @app.post("/v1/ast/symbols")
    def ast_symbols(payload: dict[str, str]) -> dict[str, Any]:
        syms = extract_ast_symbols(payload.get("source", ""))
        return {
            "symbols": [
                {
                    "name": s.name,
                    "kind": s.kind,
                    "start_line": s.start_line,
                    "end_line": s.end_line,
                    "signature": s.signature,
                }
                for s in syms
            ]
        }

    @app.post("/v1/control-plane/run")
    def control_plane_run(req: ControlPlaneRunRequest, request: Request) -> dict[str, Any]:
        xff = request.headers.get("x-forwarded-for", "")
        client_ip = (
            xff.split(",")[0].strip()
            if xff
            else (request.client.host if request.client else "unknown")
        )
        if not ip_limiter.allow(f"ip:{client_ip}"):
            raise HTTPException(status_code=429, detail="Per-IP rate limit exceeded (10 req/min)")
        if not limiter.allow(req.tenant_id):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")

        t_start = time.perf_counter()
        t_guard0 = time.perf_counter()
        requested_tools = ["propose_patch"] if req.run_sandbox else ["read_docs"]
        policy = trust.evaluate_request(req.role, requested_tools, req.prompt)
        guard_ms = round((time.perf_counter() - t_guard0) * 1000.0, 3)
        if not policy.allowed:
            raise HTTPException(status_code=403, detail=policy.reason)

        t_rag0 = time.perf_counter()
        query_text = req.rag_query.strip() or policy.redacted_prompt
        hits = rag.retrieve(
            namespace=req.rag_namespace, query=query_text, top_k=2, at_time=req.at_time
        )
        grounded = rag.build_grounded_context(hits)
        retrieval_ms = round((time.perf_counter() - t_rag0) * 1000.0, 3)

        t_inf0 = time.perf_counter()
        schema = StructuredCodeOutput if req.enforce_schema else None
        prompt_with_ctx = (
            f"{policy.redacted_prompt}\n\n[Grounded Context]\n{grounded}"
            if grounded
            else policy.redacted_prompt
        )
        bypass_triggered = cascade.enable_pre_cascade and cascade.should_bypass_student(
            policy.redacted_prompt
        )
        res = cascade.run(prompt_with_ctx, schema_cls=schema, force_teacher=req.force_teacher)
        inference_wall_ms = round((time.perf_counter() - t_inf0) * 1000.0, 3)

        if req.force_teacher:
            escalation_reason = "Forced teacher tier by caller"
        elif bypass_triggered:
            escalation_reason = "Pre-cascade bypass trigger (high-risk keyword detected)"
        elif res.escalated:
            escalation_reason = (
                f"Low confidence or schema fallback (< {cascade.confidence_threshold:.2f})"
            )
        else:
            escalation_reason = (
                f"Confidence {res.response.mean_logprob_confidence:.2f} >= "
                f"{cascade.confidence_threshold:.2f} threshold"
            )

        trace_id = telemetry.new_trace_id()
        manifest = signer.sign(
            content=res.response.content,
            model=res.response.model,
            trace_id=trace_id,
            metadata={"scenario": req.scenario, "backend_mode": backend.last_mode},
        )
        ev = TraceEvent(
            trace_id=trace_id,
            tenant_id=req.tenant_id,
            tier=res.decision.worker.tier,
            worker_id=res.decision.worker.worker_id,
            model=res.response.model,
            cache_hit=res.decision.cache_hit,
            escalated=res.escalated,
            schema_valid=res.schema_valid,
            ttft_ms=res.response.ttft_ms,
            tpot_ms=res.response.tpot_ms,
            total_ms=res.response.total_ms,
            prompt_tokens=res.response.prompt_tokens,
            completion_tokens=res.response.completion_tokens,
            estimated_cost_usd=res.estimated_cost_usd,
            policy_allowed=True,
            provenance_hash=manifest.artifact_sha256,
        )
        telemetry.record(ev)
        ledger.write(ev)
        telemetry.update_worker_gauges(router.stats())

        sandbox_payload: dict[str, Any] | None = None
        sandbox_ms = 0.0
        if req.run_sandbox:
            t_sbx0 = time.perf_counter()
            sbx = run_in_sandbox(
                solution_code=req.solution_code,
                test_code=req.test_code,
                edited_files=req.edited_files,
            )
            sandbox_ms = round((time.perf_counter() - t_sbx0) * 1000.0, 3)
            sandbox_payload = {
                "passed": sbx.passed,
                "exit_code": sbx.exit_code,
                "security_issues": sbx.security_issues,
                "reward_hacking_flags": sbx.reward_hacking_flags,
                "backend_used": sbx.backend_used,
                "stdout": sbx.stdout,
                "stderr": sbx.stderr,
            }

        always_teacher_usd = round(
            ((res.response.prompt_tokens + res.response.completion_tokens) / 1_000_000.0) * 1.20,
            8,
        )
        savings_pct = (
            round((1.0 - (res.estimated_cost_usd / always_teacher_usd)) * 100.0, 1)
            if always_teacher_usd > 0
            else 0.0
        )
        total_pipeline_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

        return {
            "trace_id": trace_id,
            "scenario": req.scenario,
            "backend_mode": backend.last_mode,
            "fallback_reason": backend.last_fallback_reason,
            "routing": {
                "tier": res.decision.worker.tier,
                "worker_id": res.decision.worker.worker_id,
                "model": res.response.model,
                "cache_hit": res.decision.cache_hit,
                "escalated": res.escalated,
                "schema_valid": res.schema_valid,
                "pii_redactions": policy.pii_redactions,
                "confidence": round(res.response.mean_logprob_confidence, 3),
                "confidence_threshold": cascade.confidence_threshold,
                "escalation_reason": escalation_reason,
            },
            "stage_timings": {
                "trust_guard_ms": guard_ms,
                "retrieval_ms": retrieval_ms,
                "inference_ms": inference_wall_ms,
                "model_ttft_ms": res.response.ttft_ms,
                "model_total_ms": res.response.total_ms,
                "sandbox_verify_ms": sandbox_ms,
                "total_pipeline_ms": total_pipeline_ms,
            },
            "cost_comparison": {
                "prompt_tokens": res.response.prompt_tokens,
                "completion_tokens": res.response.completion_tokens,
                "actual_usd": res.estimated_cost_usd,
                "always_teacher_usd": always_teacher_usd,
                "savings_pct": savings_pct,
            },
            "rag_hits": [
                {
                    "chunk_id": h.chunk_id,
                    "doc_id": h.doc_id,
                    "rrf_score": round(h.rrf_score, 5),
                    "bm25_score": round(h.bm25_score, 4),
                    "dense_score": round(h.dense_score, 4),
                    "valid_from": h.valid_from,
                    "text": h.text,
                }
                for h in hits
            ],
            "content": res.response.content,
            "provenance_sha256": manifest.artifact_sha256,
            "sandbox": sandbox_payload,
            "persisted_traces": ledger.count(),
            "workers": router.stats(),
        }

    frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"

    @app.get("/v1/benchmarks")
    def benchmarks_snapshot(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = (
            "public, max-age=300, s-maxage=86400, stale-while-revalidate=604800"
        )
        return {
            "retrieval": {
                "scifact_public": {
                    "dataset": "mteb/scifact (688 docs, 100 claims)",
                    "metric": "MRR@10 / Recall@5",
                    "bars": [
                        {"label": "Okapi BM25", "score": 0.8387, "secondary": "Recall@5: 0.92"},
                        {
                            "label": "Hybrid RRF (1:1)",
                            "score": 0.7424,
                            "secondary": "Recall@5: 0.81",
                        },
                        {"label": "64-D Dense SVD", "score": 0.5933, "secondary": "Recall@5: 0.71"},
                    ],
                    "takeaway": (
                        "Sparse BM25 leads on exact biomedical claim terms; unweighted 1:1 fusion "
                        "with a compact 64-D SVD blurs rare keyword signal."
                    ),
                },
                "ops_temporal_docs": {
                    "dataset": "Temporal Ops Ablation (10 queries, t=250)",
                    "metric": "MRR@5 / Recall@1",
                    "bars": [
                        {
                            "label": "Hybrid RRF (k=60)",
                            "score": 0.8833,
                            "secondary": "Recall@1: 0.80",
                        },
                        {"label": "512-D Dense", "score": 0.8750, "secondary": "Recall@1: 0.80"},
                        {"label": "Okapi BM25", "score": 0.7200, "secondary": "Recall@1: 0.60"},
                    ],
                    "takeaway": (
                        "Positive-only RRF outperforms single retrievers on mixed config flags "
                        "(--max-queue=16) and paraphrased queries with 0 stale leaks."
                    ),
                },
            },
            "cascade": {
                "baseline": {
                    "label": "Always-Teacher Baseline",
                    "ttft_ms": 8.80,
                    "cost_usd": 0.00168,
                },
                "proposed": {
                    "label": "Radix-Cascade Gateway",
                    "ttft_ms": 4.63,
                    "cost_usd": 0.000546,
                    "ttft_delta_pct": -47.4,
                    "cost_delta_pct": -67.5,
                    "cache_hit_rate": 0.95,
                    "escalation_rate": 0.25,
                },
                "live_asgi_wal": {"ci_req_per_sec": 100.1, "local_req_per_sec": 126.3, "rows": 40},
            },
            "burst_and_safety": {
                "uncapped_queue_depth": 12,
                "radix_qmax_depth": 4,
                "judge_cohens_kappa": 0.75,
                "context_rot_retention": 0.8804,
                "continual_bootstrap_promote": True,
                "target_lcb90": 0.242,
                "anchor_lcb90": 0.002,
            },
        }

    assets_dir = frontend_dist / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    def _serve_ui_html() -> str:
        built_index = frontend_dist / "index.html"
        if built_index.exists():
            return built_index.read_text(encoding="utf-8")
        html_path = Path(__file__).resolve().parent / "ui" / "dashboard.html"
        return html_path.read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse)
    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard() -> str:
        return _serve_ui_html()

    return app


app = create_app()
