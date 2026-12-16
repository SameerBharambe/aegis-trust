"""FastAPI Control Plane exposing Gateway, Trust Guard, Memory MCP, Sandbox Evals & Telemetry."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .agent_runtime import extract_ast_symbols
from .eval_judge import RubricHeuristicJudge, position_swapped_judge, run_in_sandbox
from .gateway import (
    IdempotencyOutbox,
    RadixPrefixRouter,
    SimulatedLocalBackend,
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


def create_app(ledger_path: str | Path = ":memory:") -> FastAPI:
    app = FastAPI(title="AegisTrust Control Plane", version="0.1.0")

    router = RadixPrefixRouter(block_size=8)
    router.register_worker(WorkerState("student-1", "http://student-1.local", tier="student"))
    router.register_worker(WorkerState("student-2", "http://student-2.local", tier="student"))
    router.register_worker(WorkerState("teacher-1", "http://teacher-1.local", tier="teacher"))

    cascade = SpeculativeCascadeExecutor(router=router, backend=SimulatedLocalBackend())
    limiter = TokenBucketLimiter(rate_per_sec=50.0, burst_capacity=100)
    outbox = IdempotencyOutbox()
    telemetry = TelemetryCollector()
    ledger = SQLiteTraceLedger(db_path=ledger_path)
    app.state.ledger = ledger
    trust = TrustPolicyGuard()
    signer = ProvenanceSigner()
    memory = TemporalRelationalMemory()
    rag = HybridRAGPipeline()
    judge = RubricHeuristicJudge()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "workers": router.stats()}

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

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard() -> str:
        html_path = Path(__file__).resolve().parent / "ui" / "dashboard.html"
        return html_path.read_text(encoding="utf-8")

    return app


app = create_app()
