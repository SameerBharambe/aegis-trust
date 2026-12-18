from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
import yaml

from aegis_trust.gateway import (
    BudgetEnvelope,
    BudgetGuard,
    CostAccountant,
    HybridFallbackBackend,
    LoopDetector,
    RadixPrefixRouter,
    SimulatedLocalBackend,
    SklearnLogRegRouter,
    SpeculativeCascadeExecutor,
    WorkerState,
    cost_per_verified_task,
)
from aegis_trust.org_profiles import (
    OrgProfile,
    ProfileRegistry,
    load_profile,
    load_profiles,
)


def _router_with_workers() -> RadixPrefixRouter:
    router = RadixPrefixRouter(block_size=4)
    router.register_worker(WorkerState("s1", "http://student-1", tier="student"))
    router.register_worker(WorkerState("t1", "http://teacher-1", tier="teacher"))
    return router


def test_sklearn_router_training_inference_and_fingerprint() -> None:
    records: list[dict[str, object]] = []
    for idx in range(12):
        records.append(
            {
                "prompt": f"alpha simple lookup task number {idx}",
                "accepted": True,
                "retrieval_margin": 0.9,
                "lexical_overlap": 0.9,
                "task_type": "qa",
            }
        )
        records.append(
            {
                "prompt": f"beta policy conflict analysis number {idx}",
                "accepted": False,
                "retrieval_margin": 0.1,
                "lexical_overlap": 0.1,
                "task_type": "policy",
            }
        )
    router = SklearnLogRegRouter().fit_records(records)
    assert router.backend.startswith("sklearn")
    easy_prob = router.predict_easy_probability(
        "alpha simple lookup", retrieval_margin=0.9, task_type="qa", lexical_overlap=0.9
    )
    hard_prob = router.predict_easy_probability(
        "beta policy conflict analysis",
        retrieval_margin=0.1,
        task_type="policy",
        lexical_overlap=0.1,
    )
    assert easy_prob > 0.6
    assert hard_prob < 0.4
    fingerprint = router.fingerprint()
    assert len(fingerprint) == 64
    restored = SklearnLogRegRouter.from_dict(router.to_dict())
    assert restored.fingerprint() == fingerprint
    assert (
        restored.predict_easy_probability(
            "alpha simple lookup", retrieval_margin=0.9, task_type="qa", lexical_overlap=0.9
        )
        > 0.5
    )


def test_org_profile_loading_and_cutoff_routing(tmp_path: Path) -> None:
    profile_path = tmp_path / "profiles.yaml"
    profile_path.write_text(
        yaml.safe_dump(
            {
                "strict": {
                    "router_type": "heuristic",
                    "confidence_cutoff": 0.95,
                    "budget_envelope": {"max_tokens": 1000, "max_usd": 0.01},
                    "allowed_providers": ["groq"],
                    "allowed_provider_regions": ["us"],
                },
                "ml": {
                    "router_type": "sklearn_logreg",
                    "confidence_cutoff": 0.72,
                    "abstention_floor": 0.3,
                },
            }
        ),
        encoding="utf-8",
    )
    profiles = load_profiles(profile_path)
    assert set(profiles) == {"ml", "strict"}
    registry = ProfileRegistry(profiles)
    strict = registry.get("strict")
    assert strict.confidence_cutoff == 0.95
    assert strict.allowed_providers == ("groq",)
    assert strict.allowed_provider_regions == ("us",)
    assert registry.get("unknown").tenant_id == "unknown"

    single = load_profile(
        {"tenant_id": "one", "router_type": "heuristic", "confidence_cutoff": 0.8}
    )
    assert single.tenant_id == "one"

    cascade = SpeculativeCascadeExecutor(
        router=_router_with_workers(), backend=SimulatedLocalBackend(), profiles=registry
    )
    default_result = cascade.run("Write a safe JSON parser", tenant_id="default")
    assert default_result.status == "answer"
    assert default_result.escalated is False
    assert default_result.tier_level == 2
    strict_result = cascade.run("Write a safe JSON parser", tenant_id="strict")
    assert strict_result.status == "answer"
    assert strict_result.escalated is True
    assert strict_result.tier_level == 3

    records: list[dict[str, object]] = []
    for idx in range(10):
        records.append(
            {
                "prompt": f"alpha simple lookup {idx}",
                "accepted": True,
                "retrieval_margin": 0.9,
                "lexical_overlap": 0.9,
                "task_type": "qa",
            }
        )
        records.append(
            {
                "prompt": f"beta policy conflict {idx}",
                "accepted": False,
                "retrieval_margin": 0.1,
                "lexical_overlap": 0.1,
                "task_type": "policy",
            }
        )
    ml_router = SklearnLogRegRouter().fit_records(records)
    cascade_ml = SpeculativeCascadeExecutor(
        router=_router_with_workers(),
        backend=SimulatedLocalBackend(),
        profiles=registry,
        ml_routers={"ml": ml_router},
    )
    alpha = cascade_ml.run("alpha simple lookup", tenant_id="ml")
    assert alpha.escalated is False and alpha.tier_level == 2
    beta = cascade_ml.run("beta policy conflict", tenant_id="ml")
    assert beta.escalated is True and beta.tier_level == 3


def test_budget_envelope_and_graceful_stop() -> None:
    envelope = BudgetEnvelope.from_dict({"max_tokens": 20, "max_usd": 0.001, "max_retries": 0})
    guard = BudgetGuard(envelope)
    assert guard.can_start_call() is True
    guard.consume(tokens=15, usd=0.0005, calls=1)
    assert guard.exceeded() is False
    assert guard.remaining()["tokens"] == 5
    guard.consume(tokens=10, usd=0.0001, calls=1)
    assert guard.exceeded() is True
    assert guard.remaining()["tokens"] == 0

    profile = OrgProfile(
        tenant_id="tight", budget_envelope={"max_tokens": 100, "max_usd": 0.0, "max_retries": 2}
    )
    cascade = SpeculativeCascadeExecutor(
        router=_router_with_workers(), backend=SimulatedLocalBackend()
    )
    result = cascade.run("Write a safe JSON parser", profile=profile)
    assert result.status == "budget_exceeded"
    assert result.model_calls == 0
    assert result.response.content == ""

    zero_retry = OrgProfile(
        tenant_id="zero-retry",
        budget_envelope={"max_tokens": 1000, "max_usd": 0.05, "max_retries": 0},
        confidence_cutoff=0.99,
    )
    # Student succeeds under the cutoff? It does not; escalation is blocked by max_retries=0.
    result_zero = cascade.run("Write a safe JSON parser", profile=zero_retry)
    assert result_zero.status == "budget_exceeded"


def test_cost_per_verified_task_and_loop_detector() -> None:
    accountant = CostAccountant()
    accountant.record("retry-cheap", 0.001, True, retries=3, model="cheap")
    accountant.record("single-pass", 0.002, True, retries=0, model="expensive")
    accountant.record("failed", 0.004, False, retries=1, model="cheap")
    summary = accountant.summary()
    assert summary["total_tasks"] == 3
    assert summary["verified_tasks"] == 2
    assert summary["total_cost_usd"] == pytest.approx(0.007)
    assert summary["cost_per_verified_task"] == pytest.approx(0.0035)
    assert summary["cost_per_accepted_task"] == pytest.approx(0.0035)
    assert summary["retry_heavy_tasks"] == ["retry-cheap"]
    assert cost_per_verified_task(0.01, 0) is None
    assert cost_per_verified_task(0.01, 2) == pytest.approx(0.005)

    detector = LoopDetector(max_repeats=1, similarity_threshold=0.9)
    assert detector.record({"tool": "search", "args": {"q": "port"}}) is False
    assert detector.record({"tool": "search", "args": {"q": "port"}}) is True
    detector.reset()
    assert detector.record("search port 9443") is False
    assert detector.record("search port 9444") is True


def test_hybrid_fallback_residency_and_429_failover(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_key in (
        "GROQ_API_KEY",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "SAMBANOVA_API_KEY",
        "CEREBRAS_API_KEY",
        "ZAI_API_KEY",
        "CLOUDFLARE_API_TOKEN",
        "CLOUDFLARE_ACCOUNT_ID",
        "AEGIS_API_KEY",
        "AEGIS_LLM_API_KEY",
        "AEGIS_LLM_BASE_URL",
        "AEGIS_STUDENT_MODEL",
        "AEGIS_TEACHER_MODEL",
        "AEGIS_JUDGE_MODEL",
    ):
        monkeypatch.delenv(env_key, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key")
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if "api.groq.com" in str(request.url):
            return httpx.Response(
                429,
                json={"error": {"message": "rate limited"}},
                request=request,
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "should not be called"}}]},
            request=request,
        )

    backend = HybridFallbackBackend(
        timeout_sec=1.0,
        allowed_providers={"groq"},
        openai_transport=httpx.MockTransport(handler),
    )
    assert backend.candidate_providers == ("groq",)
    assert backend.configured_mode == "live_api"
    response = backend.generate(
        endpoint="http://student-1",
        model="openai/gpt-oss-20b",
        prompt="hello",
        cache_hit=False,
    )
    assert response.content
    assert backend.last_mode == "deterministic_fallback"
    assert "graceful degradation" in backend.last_fallback_reason
    assert requested_urls
    assert all("api.groq.com" in url for url in requested_urls)
    assert all("openrouter.ai" not in url for url in requested_urls)

    restricted = HybridFallbackBackend(
        timeout_sec=1.0,
        allowed_provider_regions={"us"},
        openai_transport=httpx.MockTransport(handler),
    )
    assert restricted.candidate_providers == ("groq",)

    # Only a global provider is keyed, but the tenant allows US regions only: no live call.
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key")
    region_blocked = HybridFallbackBackend(
        timeout_sec=1.0,
        allowed_provider_regions={"us"},
        openai_transport=httpx.MockTransport(handler),
    )
    assert region_blocked.candidate_providers == ()
    assert region_blocked.configured_mode == "deterministic_fallback"


def test_tier0_abstention_reasons_and_session_hint() -> None:
    cascade = SpeculativeCascadeExecutor(
        router=_router_with_workers(), backend=SimulatedLocalBackend()
    )
    arithmetic = cascade.run("What is 2 + 2?")
    assert arithmetic.status == "answer"
    assert arithmetic.tier_level == 0
    assert arithmetic.response.content == "4"
    assert arithmetic.estimated_cost_usd == 0.0

    low_coverage = cascade.run("Explain deployment", retrieval_coverage=0.05)
    assert low_coverage.status == "abstain"
    assert low_coverage.abstain_reason == "insufficient_evidence"
    conflict = cascade.run("Explain deployment", temporal_conflict=True)
    assert conflict.status == "abstain"
    assert conflict.abstain_reason == "temporal_conflict"
    untrusted = cascade.run("Explain deployment", source_trust="untrusted_upload")
    assert untrusted.status == "abstain"
    assert untrusted.abstain_reason == "low_trust_source"

    high_floor = OrgProfile(tenant_id="floor", abstention_floor=0.95)
    below = cascade.run("Write a safe JSON parser", profile=high_floor)
    assert below.status == "abstain"
    assert below.abstain_reason == "below_confidence_floor"

    seen_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content))
        body = json.dumps(
            {
                "answer": "ok",
                "confidence": 0.9,
                "reasoning": "mock",
            }
        )
        return httpx.Response(
            200,
            json={
                "model": "mock",
                "choices": [{"message": {"content": body}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
            },
            request=request,
        )

    from aegis_trust.gateway import OpenAICompatibleBackend

    session_backend = OpenAICompatibleBackend(api_key="k", transport=httpx.MockTransport(handler))
    session_backend.generate(
        "http://localhost:11434",
        "mock",
        "hello",
        False,
        session_id="sess-123",
    )
    assert seen_payloads[0]["user"] == "sess-123"


def test_export_distill_dataset_only_verified_teacher_traces(tmp_path: Path) -> None:
    db_path = tmp_path / "audit.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE audit_entries (
            seq INTEGER PRIMARY KEY,
            entry_hash TEXT,
            tenant_id TEXT,
            trace_id TEXT,
            model_id TEXT,
            model_tier TEXT,
            router_version TEXT,
            policy_version TEXT,
            action_verdict TEXT,
            payload_id TEXT
        );
        CREATE TABLE audit_payloads (
            payload_id TEXT PRIMARY KEY,
            raw_prompt TEXT,
            tool_payload TEXT
        );
        """
    )
    conn.executemany(
        "INSERT INTO audit_payloads VALUES (?, ?, ?)",
        [
            ("p1", "Explain the policy", json.dumps({"completion": "Verified answer"})),
            ("p2", "Blocked prompt", json.dumps({"completion": "Blocked answer"})),
            ("p3", "Student prompt", json.dumps({"completion": "Student answer"})),
        ],
    )
    conn.executemany(
        "INSERT INTO audit_entries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (1, "h1", "acme", "tr1", "teacher-32b", "teacher", "r1", "pol1", "allow", "p1"),
            (2, "h2", "acme", "tr2", "teacher-32b", "teacher", "r1", "pol1", "blocked", "p2"),
            (3, "h3", "acme", "tr3", "student-3b", "student", "r1", "pol1", "allow", "p3"),
            (4, "h4", "acme", "tr4", "teacher-32b", "teacher", "r1", "pol1", "allow", "missing"),
        ],
    )
    conn.commit()
    conn.close()

    out_path = tmp_path / "distill.jsonl"
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/export_distill_dataset.py",
            "--ledger",
            str(db_path),
            "--out",
            str(out_path),
            "--tenant",
            "acme",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "Exported 1 verified teacher samples" in proc.stdout
    lines = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert lines[0]["prompt"] == "Explain the policy"
    assert lines[0]["completion"] == "Verified answer"
    assert lines[0]["model_id"] == "teacher-32b"
