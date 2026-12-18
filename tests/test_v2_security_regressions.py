"""Regression tests for tenant isolation, kill-switch scope, residency, and exports."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from aegis_trust.app import create_app
from aegis_trust.audit_ledger import AuditLedger
from aegis_trust.gateway import ModelResponse

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, relative: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EchoBackend:
    def generate(
        self,
        endpoint: str,
        model: str,
        prompt: str,
        cache_hit: bool,
        schema_json: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> ModelResponse:
        content = f"Echo: {prompt}"
        return ModelResponse(
            content=content,
            model=model,
            mean_logprob_confidence=0.95,
            prompt_tokens=max(1, len(prompt.split())),
            completion_tokens=max(1, len(content.split())),
            ttft_ms=2.0,
            tpot_ms=1.0,
            total_ms=6.0,
        )


def _headers(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def _configure_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = {
        "key-a": {
            "tenant_id": "tenant-a",
            "scopes": ["chat", "ingest", "query", "audit", "replay", "read_docs"],
        },
        "key-b": {
            "tenant_id": "tenant-b",
            "scopes": ["chat", "ingest", "query", "audit", "replay", "read_docs"],
        },
        "viewer-a": {"tenant_id": "tenant-a", "scopes": ["query"]},
        "admin-a": {"tenant_id": "tenant-a", "scopes": ["admin"]},
        "global-admin": {"tenant_id": "platform", "scopes": ["global_admin"]},
    }
    monkeypatch.setenv("AEGIS_API_KEYS", json.dumps(keys))
    monkeypatch.delenv("AEGIS_ORG_PROFILES", raising=False)


def test_cross_tenant_idempotency_kill_switch_telemetry_and_trace_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_keys(monkeypatch)
    app = create_app()
    client = TestClient(app)

    body = {
        "role": "developer",
        "prompt": "Write a safe JSON parser",
        "requested_tools": ["propose_patch"],
        "idempotency_key": "shared-key",
    }
    first_a = client.post(
        "/v1/inference",
        headers=_headers("key-a"),
        json={**body, "tenant_id": "tenant-a"},
    )
    first_b = client.post(
        "/v1/inference",
        headers=_headers("key-b"),
        json={**body, "tenant_id": "tenant-b"},
    )
    assert first_a.status_code == 200 and first_b.status_code == 200
    assert first_a.json()["tenant_id"] == "tenant-a"
    assert first_b.json()["tenant_id"] == "tenant-b"
    assert first_b.json()["idempotency_replay"] is False
    assert first_a.json()["trace_id"] != first_b.json()["trace_id"]
    replay_a = client.post(
        "/v1/inference",
        headers=_headers("key-a"),
        json={**body, "tenant_id": "tenant-a"},
    )
    assert replay_a.json()["idempotency_replay"] is True
    assert replay_a.json()["tenant_id"] == "tenant-a"

    denied = client.post(
        "/v1/actions/kill-switch", headers=_headers("admin-a"), json={"disabled": True}
    )
    assert denied.status_code == 403
    assert denied.json()["detail"] == "global_admin_required"
    tenant_toggle = client.post(
        "/v1/actions/kill-switch",
        headers=_headers("admin-a"),
        json={"tenant_id": "tenant-a", "disabled": True},
    )
    assert tenant_toggle.status_code == 200
    assert tenant_toggle.json()["scope"] == "tenant-a"
    client.post(
        "/v1/actions/kill-switch",
        headers=_headers("admin-a"),
        json={"tenant_id": "tenant-a", "disabled": False},
    )
    global_toggle = client.post(
        "/v1/actions/kill-switch", headers=_headers("global-admin"), json={"disabled": True}
    )
    assert global_toggle.status_code == 200
    assert global_toggle.json()["scope"] == "global"
    client.post(
        "/v1/actions/kill-switch", headers=_headers("global-admin"), json={"disabled": False}
    )

    chat_a = client.post(
        "/v1/chat/completions",
        headers=_headers("key-a"),
        json={"messages": [{"role": "user", "content": "hello from tenant a"}]},
    )
    chat_b = client.post(
        "/v1/chat/completions",
        headers=_headers("key-b"),
        json={"messages": [{"role": "user", "content": "hello from tenant b"}]},
    )
    assert chat_a.status_code == 200 and chat_b.status_code == 200

    summary_a = client.get("/v1/telemetry/summary", headers=_headers("key-a")).json()
    assert summary_a["tenant_filter"] == "tenant-a"
    assert summary_a["summary"]["count"] >= 2
    assert summary_a["w3c_spans"]
    assert all(s["attributes"].get("tenant_id") == "tenant-a" for s in summary_a["w3c_spans"])
    assert all(s["attributes"].get("tenant_id") == "tenant-a" for s in summary_a["recent_spans"])
    summary_b = client.get("/v1/telemetry/summary", headers=_headers("key-b")).json()
    assert summary_b["tenant_filter"] == "tenant-b"
    assert all(s["attributes"].get("tenant_id") == "tenant-b" for s in summary_b["w3c_spans"])
    assert all(s["attributes"].get("tenant_id") == "tenant-b" for s in summary_b["recent_spans"])
    global_summary = client.get("/v1/telemetry/summary", headers=_headers("global-admin")).json()
    assert global_summary["tenant_filter"] is None
    viewer = client.get("/v1/telemetry/summary", headers=_headers("viewer-a"))
    assert viewer.status_code == 403

    trace_hex = "a" * 32
    trace_header = f"00-{trace_hex}-{'b' * 16}-01"
    rag = client.post(
        "/v1/rag/query",
        headers={**_headers("key-a"), "traceparent": trace_header},
        json={"namespace": "policies", "query": "refund policy"},
    )
    assert rag.status_code == 200
    assert rag.headers["x-aegis-trace-id"] == trace_hex
    assert rag.headers["traceparent"].startswith(f"00-{trace_hex}-")
    assert rag.json()["trace_id"] == trace_hex


def test_per_tenant_residency_wiring_and_distill_export_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AEGIS_AUDIT_ED25519_PRIVATE_KEY", "11" * 32)
    for key in (
        "AEGIS_LLM_API_KEY",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AEGIS_LLM_BASE_URL", "http://127.0.0.1:9")
    profile_file = tmp_path / "profiles.yaml"
    profile_file.write_text(
        "profiles:\n"
        "  regulated:\n"
        "    tenant_id: regulated\n"
        "    allowed_providers: [groq]\n"
        "    allowed_provider_regions: [us]\n"
        "  regional:\n"
        "    tenant_id: regional\n"
        "    allowed_provider_regions: [eu]\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AEGIS_ORG_PROFILES", str(profile_file))
    db_file = tmp_path / "audit.db"
    app = create_app(ledger_path=db_file)
    client = TestClient(app)

    registry = app.state.profile_registry
    default_cascade = app.state.cascade_for_profile(registry.get("open-tenant"))
    assert default_cascade is app.state.cascade
    assert "custom" in app.state.backend.candidate_providers
    regulated_cascade = app.state.cascade_for_profile(registry.get("regulated"))
    assert regulated_cascade is not app.state.cascade
    assert "custom" not in regulated_cascade.backend.candidate_providers
    regional_cascade = app.state.cascade_for_profile(registry.get("regional"))
    assert "custom" not in regional_cascade.backend.candidate_providers

    regulated_cascade.backend = EchoBackend()
    regulated_chat = client.post(
        "/v1/chat/completions",
        json={
            "tenant_id": "regulated",
            "messages": [{"role": "user", "content": "hello regulated"}],
        },
    )
    assert regulated_chat.status_code == 200
    assert regulated_chat.json()["choices"][0]["message"]["content"].startswith("Echo:")

    export_run = client.post(
        "/v1/control-plane/run",
        json={
            "tenant_id": "export-tenant",
            "prompt": "Write a safe JSON parser",
            "force_teacher": True,
        },
    )
    assert export_run.status_code == 200
    assert export_run.json()["content"].strip()
    app.state.audit_ledger.close()
    app.state.ledger.close()

    module = _load_script("export_distill_completion", "scripts/export_distill_dataset.py")
    out_file = tmp_path / "distill.jsonl"
    exported = module.export_distill_dataset(db_file, out_file)
    assert exported >= 1
    samples = [
        json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line
    ]
    assert samples
    assert all(sample["completion"].strip() for sample in samples)
    assert any("JSON" in sample["prompt"] for sample in samples)


def test_train_router_script_and_app_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "router_audit.db"
    ledger = AuditLedger(db_path=db_file)
    try:
        for index in range(12):
            easy = index % 2 == 0
            ledger.append(
                tenant_id="ml-tenant",
                trace_id=f"train-{index}",
                step_index=0,
                raw_prompt=(
                    f"simple lookup question {index}"
                    if easy
                    else f"policy conflict concurrency question {index}"
                ),
                model_id="student-3b" if easy else "teacher-32b",
                model_tier="student" if easy else "teacher",
                router_version="router-v1",
                policy_version="policy-v1",
                routing_score=0.95 if easy else 0.2,
                action_verdict="allow",
                timestamp=float(index),
            )
    finally:
        ledger.close()

    module = _load_script("train_router_script", "scripts/train_router.py")
    model_file = tmp_path / "router_models.json"
    payload, row_count = module.train_router(db_file, model_file, tenant_id="ml-tenant")
    assert row_count == 12
    assert payload["ml-tenant"]["n_samples"] == 12
    monkeypatch.setenv("AEGIS_ROUTER_MODEL_PATH", str(model_file))
    app = create_app()
    loaded = app.state.cascade.ml_routers.get("ml-tenant")
    assert loaded is not None
    assert loaded.fingerprint() == payload["ml-tenant"]["fingerprint"]


def test_governed_react_parses_thought_prefixed_action() -> None:
    harness = _load_script("governed_react_thought", "examples/governed_react_agent.py")
    app = create_app()
    action_json = json.dumps(
        {
            "tool_name": "read_docs",
            "args": {"query": "policy", "top_k": 2},
            "required_scope": "read_docs",
            "estimated_risk": 0.1,
        }
    )
    responses = [
        f"Thought: I should read the policy docs.\n{action_json}",
        "Final answer: policy is current.",
    ]

    class ScriptedBackend:
        def __init__(self) -> None:
            self.calls = 0

        def generate(
            self,
            endpoint: str,
            model: str,
            prompt: str,
            cache_hit: bool,
            schema_json: dict[str, Any] | None = None,
            session_id: str | None = None,
        ) -> ModelResponse:
            content = responses[min(self.calls, len(responses) - 1)]
            self.calls += 1
            return ModelResponse(
                content=content,
                model=model,
                mean_logprob_confidence=0.95,
                prompt_tokens=10,
                completion_tokens=10,
                ttft_ms=2.0,
                tpot_ms=1.0,
                total_ms=6.0,
            )

    app.state.cascade.backend = ScriptedBackend()
    observations: list[str] = []
    result = harness.run_governed_react(
        TestClient(app),
        base_url="http://testserver",
        task="Look up policy",
        max_steps=3,
        tool_registry=lambda tool, args: (
            observations.append(str(args.get("query"))) or "policy observation"
        ),
    )
    assert result["reason"] == "final_answer"
    assert len(result["steps"]) == 2
    assert result["steps"][0]["action"]["tool_name"] == "read_docs"
    assert result["steps"][0]["observation"] == "policy observation"
    assert observations == ["policy"]
    assert result["steps"][1]["action"] is None
    assert result["final_answer"] == "Final answer: policy is current."
