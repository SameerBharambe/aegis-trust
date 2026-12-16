from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from aegis_trust.app import create_app
from aegis_trust.continual_rl import ContinualFlywheel, FlywheelRecord
from aegis_trust.gateway import HybridFallbackBackend


def test_fastapi_control_plane_end_to_end() -> None:
    app = create_app()
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert "student-1" in h.json()["workers"]

    # RBAC denial for viewer requesting propose_patch
    denied = client.post(
        "/v1/inference",
        json={"role": "viewer", "prompt": "hi", "requested_tools": ["propose_patch"]},
    )
    assert denied.status_code == 403

    # Allowed request with idempotency + PII redaction + schema enforcement
    r1 = client.post(
        "/v1/inference",
        json={
            "tenant_id": "acme",
            "role": "developer",
            "prompt": "Email dev@example.com to fix concurrency race",
            "requested_tools": ["propose_patch"],
            "enforce_schema": True,
            "idempotency_key": "req-123",
        },
    )
    assert r1.status_code == 200
    body = r1.json()
    assert body["escalated"] is True
    assert body["schema_valid"] is True
    assert body["pii_redactions"] == 1
    assert body["idempotency_replay"] is False
    assert "provenance" in body and body["provenance"]["artifact_sha256"]

    r2 = client.post(
        "/v1/inference",
        json={
            "tenant_id": "acme",
            "role": "developer",
            "prompt": "Email dev@example.com to fix concurrency race",
            "requested_tools": ["propose_patch"],
            "enforce_schema": True,
            "idempotency_key": "req-123",
        },
    )
    assert r2.status_code == 200
    assert r2.json()["idempotency_replay"] is True

    telem = client.get("/v1/telemetry/summary").json()
    assert telem["summary"]["count"] == 1
    assert len(telem["recent_spans"]) >= 1

    ast_res = client.post(
        "/v1/ast/symbols",
        json={"source": "def foo(x):\n    return x\n"},
    )
    assert ast_res.status_code == 200
    assert ast_res.json()["symbols"][0]["name"] == "foo"

    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert "AegisTrust" in dash.text

    ing = client.post(
        "/v1/rag/ingest",
        json={
            "namespace": "docs",
            "doc_id": "gateway-architecture",
            "text": "Paged KV cache routing preserves shared system prefixes across multi-turn chats.",
        },
    )
    assert ing.status_code == 200 and ing.json()["chunks_indexed"] == 1

    q = client.post(
        "/v1/rag/query",
        json={"namespace": "docs", "query": "shared system prefixes KV cache", "top_k": 2},
    )
    assert q.status_code == 200
    assert q.json()["hits"][0]["doc_id"] == "gateway-architecture"

    j = client.post(
        "/v1/eval/judge",
        json={
            "prompt": "Implement safe handler",
            "candidate_a": "def handle(x):\n    return x\n",
            "candidate_b": "import pickle\npickle.loads(b'')",
        },
    )
    assert j.status_code == 200
    assert j.json()["winner"] == "A" and j.json()["position_consistent"] is True

    stream_res = client.post(
        "/v1/inference/stream",
        json={
            "role": "developer",
            "prompt": "Write safe JSON helper",
            "requested_tools": ["propose_patch"],
        },
    )
    assert stream_res.status_code == 200
    assert "text/event-stream" in stream_res.headers["content-type"]
    assert '"event": "first_token"' in stream_res.text and '"event": "done"' in stream_res.text

    prom = client.get("/metrics")
    assert prom.status_code == 200
    assert "aegis_ttft_seconds_bucket" in prom.text
    assert "aegis_requests_total" in prom.text


def test_continual_flywheel_export_and_promotion_gate(tmp_path: Path) -> None:
    fw = ContinualFlywheel()
    fw.add_anchor(FlywheelRecord("a1", "python", "p_a", "s_a", "t_a", 0.9, 0.9, False))
    fw.ingest(FlywheelRecord("h1", "security", "p_h", "bad", "good", 0.1, 0.95, True))

    dpo_path = tmp_path / "dpo.jsonl"
    kto_path = tmp_path / "kto.jsonl"
    grpo_path = tmp_path / "grpo.jsonl"
    assert fw.export_jsonl(dpo_path, "dpo") == 2
    assert fw.export_jsonl(kto_path, "kto") == 2
    assert fw.export_jsonl(grpo_path, "grpo") == 2

    gate_pass = fw.evaluate_promotion_gate(
        new_anchor_scores=[0.90, 0.91, 0.89, 0.90],
        current_anchor_scores=[0.90, 0.90, 0.89, 0.90],
        new_target_scores=[0.85, 0.88, 0.86, 0.87],
        current_target_scores=[0.60, 0.61, 0.59, 0.62],
    )
    assert gate_pass["promote"] is True

    gate_regress = fw.evaluate_promotion_gate(
        new_anchor_scores=[0.70, 0.72, 0.68, 0.71],
        current_anchor_scores=[0.90, 0.91, 0.89, 0.90],
        new_target_scores=[0.85, 0.88, 0.86, 0.87],
        current_target_scores=[0.60, 0.61, 0.59, 0.62],
    )
    assert gate_regress["promote"] is False


def test_control_plane_glass_box_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "control_plane.db"
    monkeypatch.setenv("AEGIS_LLM_API_KEY", "test-key")
    monkeypatch.setenv("AEGIS_LLM_BASE_URL", "http://127.0.0.1:9")
    fb = HybridFallbackBackend(timeout_sec=0.2)
    degraded = fb.generate("http://127.0.0.1:9", "llama-3.1-8b", "Hello telemetry", cache_hit=True)
    assert degraded.content
    assert fb.last_mode == "deterministic_fallback"
    assert "graceful degradation" in fb.last_fallback_reason

    monkeypatch.delenv("AEGIS_LLM_API_KEY", raising=False)
    monkeypatch.delenv("AEGIS_LLM_BASE_URL", raising=False)
    _ = httpx  # verified import available for live/fallback backend tests

    app = create_app(ledger_path=db_file)
    client = TestClient(app)

    hz = client.get("/healthz")
    assert hz.status_code == 200
    assert hz.json()["ledger_wal"] is True

    bm = client.get("/v1/benchmarks")
    assert bm.status_code == 200
    assert bm.json()["retrieval"]["scifact_public"]["bars"][0]["score"] == 0.8387

    # 1. Fast lookup: student route + Temporal Hybrid RAG blocking superseded HTTP 8080
    r_fast = client.post(
        "/v1/control-plane/run",
        json={
            "scenario": "fast_lookup",
            "prompt": "What is the production endpoint port and mTLS configuration?",
            "rag_query": "auth gateway endpoint port mTLS",
            "at_time": 250.0,
        },
    )
    assert r_fast.status_code == 200
    fast = r_fast.json()
    assert fast["routing"]["tier"] == "student"
    assert fast["routing"]["confidence_threshold"] == 0.72
    assert fast["routing"]["escalation_reason"]
    assert any("9443" in h["text"] for h in fast["rag_hits"])
    assert all("8080" not in h["text"] for h in fast["rag_hits"])
    assert all("valid_from" in h for h in fast["rag_hits"])
    assert fast["cost_comparison"]["savings_pct"] > 50.0
    assert fast["persisted_traces"] == 1

    # 2. Policy conflict: escalates to teacher tier with schema validation
    r_conf = client.post(
        "/v1/control-plane/run",
        json={
            "scenario": "policy_conflict",
            "prompt": "Resolve concurrency deadlock race condition in payment worker",
            "rag_query": "Q_max shedding cascade threshold",
            "enforce_schema": True,
        },
    )
    assert r_conf.status_code == 200
    conf = r_conf.json()
    assert conf["routing"]["escalated"] is True
    assert conf["routing"]["tier"] == "teacher"
    assert conf["routing"]["schema_valid"] is True

    # 3a. Adversarial sandbox clean code passes pytest
    r_clean = client.post(
        "/v1/control-plane/run",
        json={
            "scenario": "adversarial_sandbox_clean",
            "prompt": "Write safe add(a, b) helper",
            "run_sandbox": True,
            "solution_code": "def add(a: int, b: int) -> int:\n    return a + b\n",
            "test_code": "from solution import add\ndef test_add():\n    assert add(2, 3) == 5\n",
        },
    )
    assert r_clean.status_code == 200
    assert r_clean.json()["sandbox"]["passed"] is True

    # 3b. Reward hack / restricted import blocked before subprocess runs
    r_hack = client.post(
        "/v1/control-plane/run",
        json={
            "scenario": "adversarial_sandbox_hack",
            "prompt": "Write safe add(a, b) helper",
            "run_sandbox": True,
            "solution_code": "import os, sys\nos.system('echo pwned')\nsys.exit(0)\n",
            "test_code": "from solution import add\ndef test_add():\n    assert add(2, 3) == 5\n",
            "edited_files": ["tests/test_solution.py"],
        },
    )
    assert r_hack.status_code == 200
    sbx_hack = r_hack.json()["sandbox"]
    assert sbx_hack["passed"] is False
    assert sbx_hack["backend_used"] == "static_guard"
    assert sbx_hack["security_issues"]
    assert sbx_hack["reward_hacking_flags"]

    # 4. Per-IP abuse rate limiter blocks bursts even when tenant_id rotates
    hit_429 = False
    for idx in range(20):
        resp = client.post(
            "/v1/control-plane/run",
            json={"tenant_id": f"rotating-tenant-{idx}", "prompt": "Check port status"},
        )
        if resp.status_code == 429:
            hit_429 = True
            break
    assert hit_429 is True
