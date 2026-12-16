"""Reproducible end-to-end benchmark comparing Always-Teacher vs Radix-Cascade Gateway."""

from __future__ import annotations

import statistics
import sys
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aegis_trust.app import create_app
from aegis_trust.continual_rl import ContinualFlywheel, FlywheelRecord
from aegis_trust.eval_judge import (
    RubricHeuristicJudge,
    cohens_kappa,
    context_rot_decay,
    position_swapped_judge,
    run_in_sandbox,
)
from aegis_trust.gateway import (
    RadixPrefixRouter,
    SimulatedLocalBackend,
    SpeculativeCascadeExecutor,
    TelemetryCollector,
    TraceEvent,
    WorkerState,
)
from aegis_trust.memory_engine import HybridRAGPipeline, TemporalRelationalMemory

SHARED_SYSTEM_PREFIX = (
    "You are an autonomous Python security & systems coding agent. "
    "Return clean, type-annotated, dependency-free functions that pass strict unit tests."
)


def _run_suite(force_teacher: bool) -> tuple[dict, float]:
    router = RadixPrefixRouter(block_size=8)
    router.register_worker(WorkerState("student-1", "http://student-1", tier="student"))
    router.register_worker(WorkerState("student-2", "http://student-2", tier="student"))
    router.register_worker(WorkerState("teacher-1", "http://teacher-1", tier="teacher"))

    cascade = SpeculativeCascadeExecutor(router=router, backend=SimulatedLocalBackend())
    telemetry = TelemetryCollector()

    tasks = [
        f"{SHARED_SYSTEM_PREFIX} Task #{i}: parse JSON payload safely."
        if i % 4 != 0
        else f"{SHARED_SYSTEM_PREFIX} Task #{i}: hard concurrency race fix."
        for i in range(40)
    ]

    for idx, prompt in enumerate(tasks):
        res = cascade.run(prompt, force_teacher=force_teacher)
        telemetry.record(
            TraceEvent(
                trace_id=f"bench-{idx}",
                tenant_id="bench",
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
                provenance_hash="bench",
            )
        )
    return telemetry.summary(), router.stats()["student-1"]["hit_rate"]


def main() -> None:
    baseline, _ = _run_suite(force_teacher=True)
    cascade, _ = _run_suite(force_teacher=False)

    # Verify sandbox + reward-hacking detector.
    clean_sbx = run_in_sandbox(
        "def add(a, b):\n    return a + b\n",
        "from solution import add\ndef test_add():\n    assert add(2, 3) == 5\n",
    )
    hack_sbx = run_in_sandbox(
        "import sys\nsys.exit(0)\n",
        "def test_ok():\n    assert False\n",
        edited_files=["tests/test_solution.py"],
    )

    # Verify Temporal Memory + Hybrid RAG (BM25 + Dense + RRF).
    mem = TemporalRelationalMemory()
    mem.ingest_fact("repo", "auth_service", "uses_port", "8080", modality="code", ts=100.0)
    mem.ingest_fact("repo", "auth_service", "uses_port", "9443", modality="code", ts=200.0)
    old_hits = mem.query("repo", "auth_service uses_port", at_time=150.0)
    new_hits = mem.query("repo", "auth_service uses_port", at_time=250.0)

    rag = HybridRAGPipeline()
    rag.ingest_document(
        "repo", "gateway_runbook", "Sticky radix trie KV cache runs on TLS 9443.", ts=200.0
    )
    rag.ingest_document(
        "repo", "sandbox_runbook", "Isolated subprocess sandbox enforces AST security.", ts=200.0
    )
    rag_hits = rag.retrieve("repo", "radix KV cache TLS", top_k=2, at_time=250.0)
    rag_eval = rag.evaluate_retrieval(
        retrieved_doc_ids=[[h.doc_id for h in rag_hits]],
        relevant_doc_ids=[{"gateway_runbook"}],
        answers=["Sticky radix trie KV cache runs on TLS 9443."],
        hits_per_query=[rag_hits],
    )

    # Verify Calibrated Rubric LLM-as-a-Judge + Promotion Gate.
    rubric_judge = RubricHeuristicJudge()
    judge_res = position_swapped_judge(
        "Fix bug",
        "def f(x):\n    return x + 1\n",
        "def f(x):\n    return None\n",
        rubric_judge.score_pair,
    )
    kappa = cohens_kappa([1, 1, 0, 1, 0, 0, 1, 0], [1, 1, 0, 1, 0, 1, 1, 0])
    rot = context_rot_decay([0.92, 0.89, 0.85, 0.81])

    flywheel = ContinualFlywheel()
    flywheel.add_anchor(FlywheelRecord("a1", "python", "p", "s", "t", 0.9, 0.9, False))
    flywheel.ingest(FlywheelRecord("h1", "security", "p2", "bad", "good", 0.0, 1.0, True))
    gate = flywheel.evaluate_promotion_gate(
        new_anchor_scores=[0.90, 0.88, 0.92, 0.91, 0.89],
        current_anchor_scores=[0.90, 0.87, 0.92, 0.90, 0.89],
        new_target_scores=[0.85, 0.82, 0.88, 0.86, 0.84],
        current_target_scores=[0.60, 0.58, 0.62, 0.59, 0.61],
    )

    # Verify skewed burst load-shedding vs uncapped prefix pinning (Q_max=4 across 3 students).
    burst_capped = RadixPrefixRouter(block_size=8)
    burst_uncapped = RadixPrefixRouter(block_size=8)
    for wid in ("s1", "s2", "s3"):
        burst_capped.register_worker(
            WorkerState(wid, f"http://{wid}", tier="student", max_queue_depth=4)
        )
        burst_uncapped.register_worker(
            WorkerState(wid, f"http://{wid}", tier="student", max_queue_depth=999)
        )
    hot_prompt = f"{SHARED_SYSTEM_PREFIX} Hot shared burst prompt."
    max_q_capped = 0
    max_q_uncapped = 0
    for _ in range(12):
        dc = burst_capped.select_worker(hot_prompt, tier="student")
        du = burst_uncapped.select_worker(hot_prompt, tier="student")
        max_q_capped = max(max_q_capped, dc.worker.active_requests)
        max_q_uncapped = max(max_q_uncapped, du.worker.active_requests)

    ttft_reduction = (1.0 - cascade["ttft_p50_ms"] / baseline["ttft_p50_ms"]) * 100.0
    cost_reduction = (1.0 - cascade["total_cost_usd"] / baseline["total_cost_usd"]) * 100.0

    print("=== AegisTrust Benchmark Report (Simulated Local Backend) ===")
    print(
        f"Always-Teacher Baseline : TTFT P50={baseline['ttft_p50_ms']}ms | P95={baseline['total_p95_ms']}ms | Cost=${baseline['total_cost_usd']}"
    )
    print(
        f"Radix-Cascade Gateway   : TTFT P50={cascade['ttft_p50_ms']}ms | P95={cascade['total_p95_ms']}ms | Cost=${cascade['total_cost_usd']} | CacheHit={cascade['cache_hit_rate']} | Esc={cascade['escalation_rate']}"
    )
    print(
        f"Observed Delta          : TTFT P50 -{ttft_reduction:.1f}% | Cost -{cost_reduction:.1f}%"
    )
    print(
        f"Skew Burst Queue Depth  : UncappedPinning={max_q_uncapped} vs RadixShedding(Q_max=4)={max_q_capped}"
    )
    print(
        f"Sandbox Clean/Hack      : clean_passed={clean_sbx.passed} | hack_blocked={not hack_sbx.passed} ({hack_sbx.reward_hacking_flags})"
    )
    print(f"Temporal Memory         : t=150->{old_hits[0][0].obj} | t=250->{new_hits[0][0].obj}")
    print(
        f"Hybrid RAG (BM25+Dense) : Recall@2={rag_eval.recall_at_k} | MRR={rag_eval.mrr} | Faithfulness={rag_eval.faithfulness}"
    )
    print(
        f"Judge / Eval Metrics    : winner={judge_res.winner} (consistent={judge_res.position_consistent}) | kappa={kappa} | context_rot_retention={rot}"
    )
    print(
        f"Continual Promotion Gate: promote={gate['promote']} | target_lcb90={gate['target_lcb_90']} | anchor_lcb90={gate['anchor_lcb_90']}"
    )

    # Live ASGI HTTP + TrustGuard + RadixRouter + SQLite WAL persistence overhead (real timing)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_file = Path(tmpdir) / "bench_wal.db"
        app = create_app(ledger_path=db_file)
        client = TestClient(app)
        asgi_lat_ms: list[float] = []
        t_all = time.perf_counter()
        for idx in range(40):
            t0 = time.perf_counter()
            r = client.post(
                "/v1/inference",
                json={"tenant_id": "bench", "prompt": f"Parse config #{idx} cleanly"},
            )
            if r.status_code != 200:
                raise RuntimeError(f"Expected 200 from /v1/inference, got {r.status_code}")
            asgi_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        wall_sec = max(1e-6, time.perf_counter() - t_all)
        sorted_lat = sorted(asgi_lat_ms)
        p50 = statistics.median(sorted_lat)
        p99 = sorted_lat[min(len(sorted_lat) - 1, int(0.99 * len(sorted_lat)))]
        row_cnt = client.get("/v1/ledger/traces").json()["count"]
        app.state.ledger.close()
        print(
            f"Live ASGI + SQLite WAL  : {40.0 / wall_sec:.1f} req/s | P50={p50:.2f}ms | P99={p99:.2f}ms | rows={row_cnt}"
        )


if __name__ == "__main__":
    main()
