from pathlib import Path

from fastapi.testclient import TestClient

from aegis_trust.app import create_app
from aegis_trust.continual_rl import ContinualFlywheel, FlywheelRecord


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
