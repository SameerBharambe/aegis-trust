import json
import time
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from aegis_trust.app import create_app
from aegis_trust.eval_judge import OpenAICompatibleJudge, create_live_judge_from_env
from aegis_trust.gateway import PROVIDER_PRESETS, OpenAICompatibleBackend, ProviderStreamError


class DemoOutput(BaseModel):
    answer: str
    confidence: float


class _DelayedSSE(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes], delay_sec: float = 0.05) -> None:
        self.chunks = chunks
        self.delay_sec = delay_sec

    def __iter__(self):
        for chunk in self.chunks:
            time.sleep(self.delay_sec)
            yield chunk

    def close(self) -> None:
        return None


def _sse_chunks(chunks: list[str], usage: dict[str, int]) -> list[bytes]:
    payloads = [
        "data: "
        + json.dumps(
            {
                "model": "mock-small",
                "choices": [{"index": 0, "delta": {"content": piece}}],
            }
        )
        + "\n\n"
        for piece in chunks
    ]
    payloads.append(
        "data: " + json.dumps({"model": "mock-small", "choices": [], "usage": usage}) + "\n\n"
    )
    payloads.append("data: [DONE]\n\n")
    return [p.encode("utf-8") for p in payloads]


def test_streaming_backend_measures_real_ttft_and_falls_back_without_logprobs() -> None:
    requests: list[dict[str, Any]] = []
    content = json.dumps({"answer": "ok", "confidence": 0.91})
    split = [content[: len(content) // 2], content[len(content) // 2 :]]

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        if payload.get("logprobs"):
            return httpx.Response(
                400,
                json={"error": {"message": "logprobs unsupported"}},
                request=request,
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_DelayedSSE(_sse_chunks(split, {"prompt_tokens": 12, "completion_tokens": 9})),
            request=request,
        )

    backend = OpenAICompatibleBackend(
        api_key="test-key",
        timeout_sec=5.0,
        transport=httpx.MockTransport(handler),
    )
    res = backend.generate(
        endpoint="https://api.groq.com/openai/v1",
        model="mock-small",
        prompt="Write JSON",
        cache_hit=False,
        schema_json=DemoOutput.model_json_schema(),
    )

    assert res.content == content
    assert res.streaming is True
    assert res.prompt_tokens == 12 and res.completion_tokens == 9
    assert res.ttft_ms > 0
    assert res.ttft_ms < res.total_ms - 20  # delayed stream proves TTFT is not total latency
    assert res.confidence_source == "self_reported"
    assert res.mean_logprob_confidence == pytest.approx(0.91)
    assert len(requests) == 2
    assert requests[0].get("logprobs") is True
    assert "logprobs" not in requests[1]


def test_streaming_backend_prefers_logprob_confidence_when_available() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        lines = [
            "data: "
            + json.dumps(
                {
                    "model": "mock-logprob",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": '{"answer":"ok"}'},
                            "logprobs": {"content": [{"logprob": -0.1}, {"logprob": -0.2}]},
                        }
                    ],
                }
            )
            + "\n\n",
            "data: [DONE]\n\n",
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_DelayedSSE([line.encode() for line in lines], delay_sec=0.01),
            request=request,
        )

    backend = OpenAICompatibleBackend(transport=httpx.MockTransport(handler))
    res = backend.generate(
        endpoint="https://example.test/v1",
        model="mock-logprob",
        prompt="hi",
        cache_hit=False,
    )
    assert res.streaming is True
    assert res.confidence_source == "logprob"
    assert res.mean_logprob_confidence == pytest.approx(0.85)


def test_streaming_backend_surfaces_midstream_error_code_and_retry_after() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        line = "data: " + json.dumps({"error": {"code": 429, "message": "rate limited"}}) + "\n\n"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", "retry-after": "3"},
            stream=_DelayedSSE([line.encode()], delay_sec=0.01),
            request=request,
        )

    backend = OpenAICompatibleBackend(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ProviderStreamError) as exc_info:
        backend.generate(
            endpoint="https://api.groq.com/openai/v1",
            model="mock-small",
            prompt="hi",
            cache_hit=False,
        )
    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after == 3.0


def test_call_tracker_retries_midstream_rate_limit() -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from live_bench_transport import CallTracker

    tracker = CallTracker(max_retries=1)
    attempts = {"n": 0}

    def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise ProviderStreamError("rate limited", status_code=429, retry_after=0.0)
        return "ok"

    assert tracker.call("test-key", 0.0, flaky) == "ok"
    assert tracker.http_attempts == 2
    assert tracker.final_errors == 0


def test_live_judge_falls_back_without_response_format_and_parses_fenced_json() -> None:
    requests: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append((str(request.url), payload))
        if "response_format" in payload:
            return httpx.Response(400, json={"error": "unsupported"}, request=request)
        judge_text = '```json\n{"score_a": 0.9, "score_b": 0.4, "winner": "A"}\n```'
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": judge_text}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            },
            request=request,
        )

    judge = OpenAICompatibleJudge(
        endpoint="https://api.z.ai/api/paas/v4",
        model="GLM-4.7-Flash",
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    score_a, score_b = judge.score_pair(
        "Which port?", "Port 9443 with mTLS", "Port 8080 only", context="Valid at t=250"
    )
    assert (score_a, score_b) == (0.9, 0.4)
    assert len(requests) == 2
    assert requests[0][0].endswith("/api/paas/v4/chat/completions")
    assert "response_format" in requests[0][1]
    assert "response_format" not in requests[1][1]
    judge_prompt = requests[1][1]["messages"][-1]["content"]
    assert "Valid at t=250" in judge_prompt
    assert "Candidate A" in judge_prompt and "Candidate B" in judge_prompt


def test_live_judge_rejects_out_of_range_scores() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        text = '{"score_a": 1.7, "score_b": 0.2}'
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": text}}]},
            request=request,
        )

    judge = OpenAICompatibleJudge(
        endpoint="https://example.test/v1",
        model="judge",
        transport=httpx.MockTransport(handler),
        max_json_retries=0,
    )
    with pytest.raises(ValueError, match="score_a"):
        judge.score_pair("task", "a", "b")


def test_create_live_judge_from_env_and_heuristic_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    for preset in PROVIDER_PRESETS.values():
        monkeypatch.delenv(preset.api_key_env, raising=False)
    for extra_env in ("AEGIS_JUDGE_API_KEY", "AEGIS_JUDGE_BASE_URL", "AEGIS_JUDGE_MODEL"):
        monkeypatch.delenv(extra_env, raising=False)

    assert create_live_judge_from_env() is None

    app = create_app()
    client = TestClient(app)
    response = client.post(
        "/v1/eval/judge",
        json={
            "prompt": "Write safe parser",
            "candidate_a": "def parse(x):\n    return x\n",
            "candidate_b": "import os\nos.system('rm -rf /')",
        },
    )
    assert response.status_code == 200
    assert response.json()["judge_mode"] == "rubric_heuristic"
    assert "judge_mode" in client.get("/health").json()

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    judge = create_live_judge_from_env()
    assert judge is not None
    assert judge.model == PROVIDER_PRESETS["groq"].judge_model
    assert judge.url.endswith("/openai/v1/chat/completions")


def test_health_reports_live_mode_before_first_call(monkeypatch: pytest.MonkeyPatch) -> None:
    for preset in PROVIDER_PRESETS.values():
        monkeypatch.delenv(preset.api_key_env, raising=False)
    for env_key in (
        "AEGIS_LLM_API_KEY",
        "AEGIS_LLM_BASE_URL",
        "AEGIS_JUDGE_API_KEY",
        "AEGIS_JUDGE_BASE_URL",
        "AEGIS_JUDGE_MODEL",
        "CLOUDFLARE_ACCOUNT_ID",
    ):
        monkeypatch.delenv(env_key, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    app = create_app()
    body = TestClient(app).get("/health").json()
    assert body["configured_mode"] == "live_api"
    assert body["backend_mode"] == "live_api"
    assert body["fallback_reason"] == ""
    assert body["provider"] == "groq"
    assert body["student_model"] == PROVIDER_PRESETS["groq"].student_model


def test_app_uses_live_judge_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    for preset in PROVIDER_PRESETS.values():
        monkeypatch.delenv(preset.api_key_env, raising=False)
    monkeypatch.setenv("AEGIS_JUDGE_API_KEY", "test-key")
    monkeypatch.setenv("AEGIS_JUDGE_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("AEGIS_JUDGE_MODEL", "mock-judge")

    def fake_score_pair(
        self: OpenAICompatibleJudge,
        prompt: str,
        candidate_a: str,
        candidate_b: str,
        context: str = "",
    ) -> tuple[float, float]:
        def score(text: str) -> float:
            return 0.95 if "return x" in text else 0.2

        return score(candidate_a), score(candidate_b)

    monkeypatch.setattr(OpenAICompatibleJudge, "score_pair", fake_score_pair)
    app = create_app()
    client = TestClient(app)
    response = client.post(
        "/v1/eval/judge",
        json={
            "prompt": "Write safe parser",
            "candidate_a": "def parse(x): return x",
            "candidate_b": "Unsafe answer",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["judge_mode"] == "live_llm:mock-judge"
    assert body["winner"] == "A"
    assert body["position_consistent"] is True
