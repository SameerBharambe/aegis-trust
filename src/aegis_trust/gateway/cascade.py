"""Confidence-gated Student->Teacher speculative cascade & constrained JSON/schema guard."""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, ValidationError

from ..org_profiles import OrgProfile, ProfileRegistry
from .budget import BudgetEnvelope, BudgetGuard, LoopDetector
from .providers import (
    LIVE_PROVIDER_ORDER,
    PROVIDER_PRESETS,
    ProviderPreset,
    chat_completions_url,
    resolve_provider_api_key,
    resolve_provider_base_url,
)
from .radix_router import RadixPrefixRouter, RouteDecision, WorkerState
from .resilience import CircuitBreaker
from .routing_ml import SklearnLogRegRouter


@dataclass
class ModelResponse:
    content: str
    model: str
    mean_logprob_confidence: float
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    tpot_ms: float
    total_ms: float
    streaming: bool = True
    confidence_source: str = "logprob"


class InferenceBackend(Protocol):
    def generate(
        self,
        endpoint: str,
        model: str,
        prompt: str,
        cache_hit: bool,
        schema_json: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> ModelResponse: ...


_chat_completions_url = chat_completions_url


class ProviderStreamError(RuntimeError):
    """Error chunk received inside a streaming response, with optional HTTP-like status."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def _choice_logprobs(choice: dict[str, Any]) -> list[float]:
    logprob_obj = choice.get("logprobs")
    if not isinstance(logprob_obj, dict):
        return []
    content = logprob_obj.get("content")
    if not isinstance(content, list):
        return []
    values: list[float] = []
    for token in content:
        if isinstance(token, dict):
            val = token.get("logprob")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                values.append(float(val))
    return values


def _extract_self_reported_confidence(content: str) -> float | None:
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            data = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return None
    if not isinstance(data, dict):
        return None
    val = data.get("confidence")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return min(1.0, max(0.0, float(val)))
    return None


@dataclass
class _RawCompletion:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    total_ms: float
    logprobs: list[float]
    streaming: bool


class OpenAICompatibleBackend:
    """Calls any OpenAI-compatible /chat/completions endpoint with real streaming metrics."""

    def __init__(
        self,
        api_key: str = "",
        timeout_sec: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        extra_headers: dict[str, str] | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self._transport = transport
        self._extra_headers = dict(extra_headers or {})
        self.max_tokens = max_tokens

    @staticmethod
    def _payload_variants(
        base_payload: dict[str, Any], schema_json: dict[str, Any] | None
    ) -> list[dict[str, Any]]:
        def make(
            stream: bool, logprobs: bool, stream_options: bool, schema_mode: str | None
        ) -> dict[str, Any]:
            payload = dict(base_payload)
            payload["stream"] = stream
            if stream_options:
                payload["stream_options"] = {"include_usage": True}
            if logprobs:
                payload["logprobs"] = True
            if schema_json is not None:
                if schema_mode == "json_schema":
                    payload["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {"name": "aegis_output", "schema": schema_json},
                    }
                elif schema_mode == "json_object":
                    payload["response_format"] = {"type": "json_object"}
            return payload

        variants: list[dict[str, Any]] = []

        def add(payload: dict[str, Any]) -> None:
            if payload not in variants:
                variants.append(payload)

        if schema_json is not None:
            add(make(True, True, True, "json_schema"))
            add(make(True, False, True, "json_schema"))
            add(make(True, False, False, "json_schema"))
            add(make(True, False, False, "json_object"))
            add(make(True, False, False, None))
            add(make(False, False, False, "json_object"))
            add(make(False, False, False, None))
        else:
            add(make(True, True, True, None))
            add(make(True, False, True, None))
            add(make(True, False, False, None))
            add(make(False, False, False, None))
        return variants

    @staticmethod
    def _parse_blocking(
        data: dict[str, Any], prompt: str, requested_model: str, t0: float
    ) -> _RawCompletion:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Provider response has no choices")
        choice = choices[0] if isinstance(choices[0], dict) else {}
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        content = _content_text(message.get("content"))
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        p_tok = int(usage.get("prompt_tokens") or max(1, len(prompt.split())))
        c_tok = int(usage.get("completion_tokens") or max(1, len(content.split())))
        total_ms = (time.perf_counter() - t0) * 1000.0
        return _RawCompletion(
            content=content,
            model=str(data.get("model") or requested_model),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            ttft_ms=total_ms,
            total_ms=total_ms,
            logprobs=_choice_logprobs(choice),
            streaming=False,
        )

    @staticmethod
    def _stream_chat(
        client: httpx.Client,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        prompt: str,
    ) -> _RawCompletion:
        t0 = time.perf_counter()
        content_parts: list[str] = []
        logprobs: list[float] = []
        usage: dict[str, Any] = {}
        first_token_ms: float | None = None
        returned_model = str(payload["model"])
        saw_chunk = False

        with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                resp.read()
                resp.raise_for_status()
            retry_after_raw = resp.headers.get("retry-after", "").strip()
            try:
                retry_after = min(30.0, max(0.0, float(retry_after_raw)))
            except ValueError:
                retry_after = None
            content_type = resp.headers.get("content-type", "").lower()
            if "application/json" in content_type and "text/event-stream" not in content_type:
                data = json.loads(resp.read())
                return OpenAICompatibleBackend._parse_blocking(
                    data, prompt, str(payload["model"]), t0
                )
            for raw_line in resp.iter_lines():
                line = raw_line.strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    data_str = line[5:].strip()
                elif line.startswith("{"):
                    data_str = line
                else:
                    continue
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if isinstance(chunk.get("error"), dict):
                    err = chunk["error"]
                    raw_code = err.get("code", err.get("status"))
                    status_code = raw_code if isinstance(raw_code, int) else None
                    if status_code is None and isinstance(raw_code, str) and raw_code.isdigit():
                        status_code = int(raw_code)
                    raise ProviderStreamError(
                        f"Provider stream error: {err.get('message', err)}",
                        status_code=status_code,
                        retry_after=retry_after,
                    )
                saw_chunk = True
                if chunk.get("model"):
                    returned_model = str(chunk["model"])
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                choices = chunk.get("choices")
                if not isinstance(choices, list):
                    continue
                for choice in choices:
                    if not isinstance(choice, dict):
                        continue
                    logprobs.extend(_choice_logprobs(choice))
                    delta = choice.get("delta")
                    text = _content_text(delta.get("content")) if isinstance(delta, dict) else ""
                    if not text and isinstance(choice.get("message"), dict):
                        text = _content_text(choice["message"].get("content"))
                    if text:
                        if first_token_ms is None:
                            first_token_ms = (time.perf_counter() - t0) * 1000.0
                        content_parts.append(text)

        if not saw_chunk:
            raise RuntimeError("Provider returned an empty stream")
        total_ms = (time.perf_counter() - t0) * 1000.0
        ttft_ms = first_token_ms if first_token_ms is not None else total_ms
        content = "".join(content_parts)
        p_tok = int(usage.get("prompt_tokens") or max(1, len(prompt.split())))
        c_tok = int(usage.get("completion_tokens") or max(1, len(content.split())))
        return _RawCompletion(
            content=content,
            model=returned_model,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            logprobs=logprobs,
            streaming=first_token_ms is not None,
        )

    @staticmethod
    def _blocking_chat(
        client: httpx.Client,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        prompt: str,
    ) -> _RawCompletion:
        t0 = time.perf_counter()
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        return OpenAICompatibleBackend._parse_blocking(
            resp.json(), prompt, str(payload["model"]), t0
        )

    @staticmethod
    def _to_model_response(raw: _RawCompletion, requested_model: str) -> ModelResponse:
        if raw.logprobs:
            conf = 1.0 + sum(raw.logprobs) / max(1, len(raw.logprobs))
            conf = min(1.0, max(0.0, conf))
            source = "logprob"
        else:
            self_reported = _extract_self_reported_confidence(raw.content)
            if self_reported is not None:
                conf, source = self_reported, "self_reported"
            else:
                conf, source = 0.85, "default"
        if raw.streaming and raw.completion_tokens > 1:
            tpot_ms = (raw.total_ms - raw.ttft_ms) / (raw.completion_tokens - 1)
        else:
            tpot_ms = (raw.total_ms - raw.ttft_ms) / max(1, raw.completion_tokens)
        return ModelResponse(
            content=raw.content,
            model=raw.model or requested_model,
            mean_logprob_confidence=round(conf, 4),
            prompt_tokens=raw.prompt_tokens,
            completion_tokens=raw.completion_tokens,
            ttft_ms=round(raw.ttft_ms, 3),
            tpot_ms=round(max(0.0, tpot_ms), 3),
            total_ms=round(raw.total_ms, 3),
            streaming=raw.streaming,
            confidence_source=source,
        )

    def generate(
        self,
        endpoint: str,
        model: str,
        prompt: str,
        cache_hit: bool,
        schema_json: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> ModelResponse:
        url = _chat_completions_url(endpoint)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if session_id:
            headers["X-Aegis-Session"] = session_id
        headers.update(self._extra_headers)

        base_payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }
        if session_id:
            # Standard OpenAI-compatible affinity hint; upstreams can use it for KV cache reuse.
            base_payload["user"] = session_id
        if self.max_tokens is not None:
            base_payload["max_tokens"] = self.max_tokens

        last_error: Exception | None = None
        with httpx.Client(timeout=self.timeout_sec, transport=self._transport) as client:
            for payload in self._payload_variants(base_payload, schema_json):
                try:
                    if payload.get("stream"):
                        raw = self._stream_chat(client, url, headers, payload, prompt)
                    else:
                        raw = self._blocking_chat(client, url, headers, payload, prompt)
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code in (400, 422):
                        last_error = exc
                        continue
                    raise
                return self._to_model_response(raw, model)
        if last_error is not None:
            raise last_error
        raise RuntimeError("No compatible request variant succeeded")


class SimulatedLocalBackend:
    """Deterministic benchmark backend modeling real KV-cache prefill savings & confidence skew."""

    def generate(
        self,
        endpoint: str,
        model: str,
        prompt: str,
        cache_hit: bool,
        schema_json: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> ModelResponse:
        is_teacher = "teacher" in endpoint or "32b" in model.lower() or "70b" in model.lower()
        p_tok = max(8, len(prompt.split()))
        # Warm KV-cache avoids re-prefilling shared prefixes -> lower TTFT.
        prefill_ms = (4.5 if cache_hit else 24.0) + (
            0.04 * p_tok if not cache_hit else 0.005 * p_tok
        )
        if is_teacher:
            prefill_ms *= 1.9

        lower = prompt.lower()
        hard_task = any(
            k in lower
            for k in (
                "concurrency",
                "deadlock",
                "sql injection",
                "exploit",
                "race",
                "crypto",
                "hard",
            )
        )
        # Simulated confidence drops for student on hard tasks.
        conf = 0.93 if is_teacher else (0.54 if hard_task else 0.89)

        if schema_json is not None:
            # Constrained decoding guarantees syntactically valid JSON matching required keys.
            answer_obj = {
                "patch": "def solve(x):\n    return x\n",
                "confidence": round(conf, 3),
                "reasoning": f"Verified safe solution generated by {model}.",
            }
            content = json.dumps(answer_obj)
        elif hard_task and not is_teacher:
            content = "def solve(x):\n    # incomplete fast heuristic\n    return None\n"
        else:
            content = (
                "def safe_parse(payload: str) -> dict:\n"
                "    import json\n"
                "    return json.loads(payload)\n"
            )

        c_tok = max(8, len(content.split()))
        tpot_ms = 2.4 if is_teacher else 0.9
        decode_ms = c_tok * tpot_ms
        total_ms = prefill_ms + decode_ms
        return ModelResponse(
            content=content,
            model=model,
            mean_logprob_confidence=conf,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            ttft_ms=round(prefill_ms, 3),
            tpot_ms=round(tpot_ms, 3),
            total_ms=round(total_ms, 3),
        )


@dataclass
class _LiveCandidate:
    name: str
    endpoint: str
    region: str
    student_model: str
    teacher_model: str
    judge_model: str
    backend: OpenAICompatibleBackend


class HybridFallbackBackend:
    """Routes to official OpenAI-compatible APIs, with deterministic local fallback on 429/errors.

    Per-org ``allowed_providers`` and ``allowed_provider_regions`` bound failover so a
    regulated tenant can never be silently routed to a disallowed provider or region.
    """

    def __init__(
        self,
        timeout_sec: float = 12.0,
        allowed_providers: set[str] | tuple[str, ...] | list[str] | None = None,
        allowed_provider_regions: set[str] | tuple[str, ...] | list[str] | None = None,
        openai_transport: httpx.BaseTransport | None = None,
        profile: OrgProfile | None = None,
        provider_order: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        self._fallback = SimulatedLocalBackend()
        self.last_mode = "deterministic_fallback"
        self.last_fallback_reason = "No external API key configured"
        self._live: OpenAICompatibleBackend | None = None
        self._live_endpoint = ""
        self.provider_name = "deterministic_fallback"
        self._candidates: list[_LiveCandidate] = []
        if allowed_providers is None and profile is not None:
            allowed_providers = profile.allowed_providers
        if allowed_provider_regions is None and profile is not None:
            allowed_provider_regions = profile.allowed_provider_regions
        allowed = {str(item) for item in (allowed_providers or ()) if str(item).strip()}
        allowed_regions = {
            str(item) for item in (allowed_provider_regions or ()) if str(item).strip()
        }
        env_student = os.environ.get("AEGIS_STUDENT_MODEL", "").strip()
        env_teacher = os.environ.get("AEGIS_TEACHER_MODEL", "").strip()
        env_judge = os.environ.get("AEGIS_JUDGE_MODEL", "").strip()
        custom_preset = PROVIDER_PRESETS["custom"]
        self.student_model = env_student or custom_preset.student_model
        self.teacher_model = env_teacher or custom_preset.teacher_model
        self.judge_model = env_judge or custom_preset.judge_model

        def is_allowed(name: str, preset: ProviderPreset) -> bool:
            if allowed and name not in allowed:
                return False
            return not (allowed_regions and preset.region not in allowed_regions)

        explicit_key = os.environ.get("AEGIS_LLM_API_KEY", "").strip()
        explicit_url = os.environ.get("AEGIS_LLM_BASE_URL", "").strip()
        local_url = explicit_url.startswith(("http://127.0.0.1", "http://localhost"))
        if explicit_url and (explicit_key or local_url) and is_allowed("custom", custom_preset):
            self._candidates.append(
                _LiveCandidate(
                    name="custom",
                    endpoint=explicit_url,
                    region=custom_preset.region,
                    student_model=env_student or custom_preset.student_model,
                    teacher_model=env_teacher or custom_preset.teacher_model,
                    judge_model=env_judge or custom_preset.judge_model,
                    backend=OpenAICompatibleBackend(
                        api_key=explicit_key,
                        timeout_sec=timeout_sec,
                        transport=openai_transport,
                    ),
                )
            )
        else:
            order = tuple(provider_order or LIVE_PROVIDER_ORDER)
            for name in order:
                if name not in PROVIDER_PRESETS:
                    continue
                preset = PROVIDER_PRESETS[name]
                if not is_allowed(name, preset):
                    continue
                key = resolve_provider_api_key(preset)
                base_url = resolve_provider_base_url(preset)
                if not base_url or (preset.api_key_required and not key):
                    continue
                self._candidates.append(
                    _LiveCandidate(
                        name=name,
                        endpoint=base_url,
                        region=preset.region,
                        student_model=env_student or preset.student_model,
                        teacher_model=env_teacher or preset.teacher_model,
                        judge_model=env_judge or preset.judge_model,
                        backend=OpenAICompatibleBackend(
                            api_key=key,
                            timeout_sec=timeout_sec,
                            transport=openai_transport,
                        ),
                    )
                )

        if self._candidates:
            self._activate_candidate(0)
            self.last_mode = "live_api"
            self.last_fallback_reason = ""

    def _activate_candidate(self, index: int) -> None:
        candidate = self._candidates[index]
        self._live = candidate.backend
        self._live_endpoint = candidate.endpoint
        self.provider_name = candidate.name
        self.student_model = candidate.student_model
        self.teacher_model = candidate.teacher_model
        self.judge_model = candidate.judge_model

    @property
    def configured_mode(self) -> str:
        return "live_api" if self._candidates else "deterministic_fallback"

    @property
    def candidate_providers(self) -> tuple[str, ...]:
        return tuple(candidate.name for candidate in self._candidates)

    def generate(
        self,
        endpoint: str,
        model: str,
        prompt: str,
        cache_hit: bool,
        schema_json: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> ModelResponse:
        if self._candidates:
            requested_student = self.student_model
            requested_teacher = self.teacher_model
            last_error: Exception | None = None
            for index, candidate in enumerate(self._candidates):
                use_model = model
                if model == requested_student:
                    use_model = candidate.student_model
                elif model == requested_teacher:
                    use_model = candidate.teacher_model
                try:
                    resp = candidate.backend.generate(
                        endpoint=candidate.endpoint,
                        model=use_model,
                        prompt=prompt,
                        cache_hit=cache_hit,
                        schema_json=schema_json,
                        session_id=session_id,
                    )
                    self._activate_candidate(index)
                    self.last_mode = "live_api"
                    self.last_fallback_reason = ""
                    return resp
                except Exception as exc:
                    last_error = exc
                    self.last_fallback_reason = f"{type(exc).__name__}: graceful degradation"
                    continue
            self.last_mode = "deterministic_fallback"
            if last_error is not None:
                self.last_fallback_reason = f"{type(last_error).__name__}: graceful degradation"
            return self._fallback.generate(
                endpoint=endpoint,
                model=model,
                prompt=prompt,
                cache_hit=cache_hit,
                schema_json=schema_json,
                session_id=session_id,
            )

        self.last_mode = "deterministic_fallback"
        self.last_fallback_reason = "No external API key configured"
        return self._fallback.generate(
            endpoint=endpoint,
            model=model,
            prompt=prompt,
            cache_hit=cache_hit,
            schema_json=schema_json,
            session_id=session_id,
        )


def validate_constrained_output(
    raw_text: str, model_cls: type[BaseModel]
) -> tuple[bool, BaseModel | None, str | None]:
    """Validates JSON/Pydantic schema compliance (extracting fenced JSON if needed)."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        parsed = model_cls.model_validate_json(cleaned)
        return True, parsed, None
    except ValidationError as exc:
        return False, None, str(exc)


@dataclass
class CascadeResult:
    response: ModelResponse
    decision: RouteDecision
    escalated: bool
    schema_valid: bool
    estimated_cost_usd: float
    student_decision: RouteDecision | None = None
    teacher_decision: RouteDecision | None = None
    status: str = "answer"
    reason: str = ""
    tier_level: int = 2
    abstain_reason: str | None = None
    model_calls: int = 0
    budget_used: dict[str, Any] = field(default_factory=dict)
    cost_usd_per_verified_task: float | None = None

    @property
    def cache_hit(self) -> bool:
        """True if either tier reused a warm prefix (including the student before escalation)."""
        return bool(
            (self.student_decision is not None and self.student_decision.cache_hit)
            or (self.teacher_decision is not None and self.teacher_decision.cache_hit)
            or self.decision.cache_hit
        )


class SpeculativeCascadeExecutor:
    """Executes a 4-tier escalation ladder: rules -> ML router -> SLM -> teacher."""

    _HARD_SIGNALS = (
        "concurrency",
        "deadlock",
        "sql injection",
        "exploit",
        "race",
        "crypto",
        "hard",
    )
    _ARITH_RE = re.compile(
        r"^\s*(?:(?:what\s+is|calculate|compute)\s+)?"
        r"(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)\s*\??\s*$",
        re.IGNORECASE,
    )

    def __init__(
        self,
        router: RadixPrefixRouter,
        backend: InferenceBackend,
        student_model: str = "qwen2.5-coder-3b",
        teacher_model: str = "qwen2.5-coder-32b",
        confidence_threshold: float = 0.72,
        enable_pre_cascade: bool = True,
        profile: OrgProfile | None = None,
        profiles: ProfileRegistry | None = None,
        ml_routers: dict[str, SklearnLogRegRouter] | None = None,
        router_registry: dict[str, Any] | None = None,
        loop_detector: LoopDetector | None = None,
        cost_accountant: Any | None = None,
    ) -> None:
        self.router = router
        self.backend = backend
        self.student_model = student_model
        self.teacher_model = teacher_model
        self.confidence_threshold = confidence_threshold
        self.enable_pre_cascade = enable_pre_cascade
        self.profile = profile
        self.profiles = profiles
        self.ml_routers: dict[str, Any] = dict(ml_routers or {})
        if router_registry:
            self.ml_routers.update(router_registry)
        self.loop_detector = loop_detector
        self.cost_accountant = cost_accountant
        self._breakers: dict[str, CircuitBreaker] = {}

    @classmethod
    def should_bypass_student(cls, prompt: str) -> bool:
        lower = prompt.lower()
        return any(sig in lower for sig in cls._HARD_SIGNALS)

    def _breaker(self, worker_id: str) -> CircuitBreaker:
        if worker_id not in self._breakers:
            self._breakers[worker_id] = CircuitBreaker()
        return self._breakers[worker_id]

    @staticmethod
    def _estimate_cost(tier: str, p_tok: int, c_tok: int) -> float:
        # Representative $/1M token rates (student 3B vs teacher 32B/frontier).
        rate = 0.0 if tier == "tier0" else (0.12 if tier == "student" else 1.20)
        return round(((p_tok + c_tok) / 1_000_000.0) * rate, 8)

    @staticmethod
    def _synthetic_decision(tier: str) -> RouteDecision:
        return RouteDecision(
            worker=WorkerState(worker_id=f"{tier}-local", endpoint="local", tier=tier),
            matched_prefix_tokens=0,
            cache_hit=False,
            load_shed_fallback=False,
            prefix_hash=f"synthetic-{tier}",
        )

    @staticmethod
    def _empty_response(reason: str) -> ModelResponse:
        return ModelResponse(
            content="",
            model="abstained",
            mean_logprob_confidence=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            ttft_ms=0.0,
            tpot_ms=0.0,
            total_ms=0.0,
            streaming=False,
            confidence_source="abstain" if reason != "budget_exceeded" else "budget",
        )

    def _abstain(
        self,
        reason: str,
        guard: BudgetGuard,
        message: str,
        *,
        response: ModelResponse | None = None,
        decision: RouteDecision | None = None,
        escalated: bool = False,
        schema_valid: bool = False,
        cost: float = 0.0,
        tier_level: int = 1,
        model_calls: int = 0,
        student_decision: RouteDecision | None = None,
        teacher_decision: RouteDecision | None = None,
    ) -> CascadeResult:
        return CascadeResult(
            response or self._empty_response("abstain"),
            decision or self._synthetic_decision("abstain"),
            escalated=escalated,
            schema_valid=schema_valid,
            estimated_cost_usd=cost,
            student_decision=student_decision,
            teacher_decision=teacher_decision,
            status="abstain",
            reason=message,
            tier_level=tier_level,
            abstain_reason=reason,
            model_calls=model_calls,
            budget_used=dict(guard.used),
            cost_usd_per_verified_task=None,
        )

    def _budget_exceeded(
        self,
        guard: BudgetGuard,
        *,
        response: ModelResponse | None = None,
        decision: RouteDecision | None = None,
        escalated: bool = False,
        schema_valid: bool = False,
        cost: float = 0.0,
        tier_level: int = 2,
        model_calls: int = 0,
        student_decision: RouteDecision | None = None,
        teacher_decision: RouteDecision | None = None,
    ) -> CascadeResult:
        return CascadeResult(
            response or self._empty_response("budget_exceeded"),
            decision or self._synthetic_decision("budget"),
            escalated=escalated,
            schema_valid=schema_valid,
            estimated_cost_usd=cost,
            student_decision=student_decision,
            teacher_decision=teacher_decision,
            status="budget_exceeded",
            reason="Task budget envelope exceeded",
            tier_level=tier_level,
            model_calls=model_calls,
            budget_used=dict(guard.used),
            cost_usd_per_verified_task=None,
        )

    def _solve_tier0(
        self, prompt: str, schema_cls: type[BaseModel] | None
    ) -> tuple[str, str] | None:
        if schema_cls is not None:
            cleaned = prompt.strip()
            if cleaned.startswith("{"):
                valid, _, _ = validate_constrained_output(cleaned, schema_cls)
                if valid:
                    return cleaned, "tier0_schema_json"
        match = self._ARITH_RE.match(prompt)
        if not match:
            return None
        left, operator, right = float(match.group(1)), match.group(2), float(match.group(3))
        if operator == "+":
            result = left + right
        elif operator == "-":
            result = left - right
        elif operator == "*":
            result = left * right
        else:
            if right == 0:
                return None
            result = left / right
        answer = str(int(result)) if float(result).is_integer() else str(result)
        return answer, "tier0_arithmetic"

    def _call_tier(
        self,
        tier: str,
        model: str,
        prompt: str,
        schema_cls: type[BaseModel] | None,
        session_id: str | None = None,
    ) -> tuple[ModelResponse, RouteDecision]:
        decision = self.router.select_worker(prompt, tier=tier)
        wid = decision.worker.worker_id
        breaker = self._breaker(wid)
        try:
            breaker.before_call()
            schema_json = schema_cls.model_json_schema() if schema_cls else None
            try:
                resp = self.backend.generate(
                    endpoint=decision.worker.endpoint,
                    model=model,
                    prompt=prompt,
                    cache_hit=decision.cache_hit,
                    schema_json=schema_json,
                    session_id=session_id,
                )
            except TypeError as exc:
                if session_id is not None and "session_id" in str(exc):
                    resp = self.backend.generate(
                        endpoint=decision.worker.endpoint,
                        model=model,
                        prompt=prompt,
                        cache_hit=decision.cache_hit,
                        schema_json=schema_json,
                    )
                else:
                    raise
            breaker.record_success()
            return resp, decision
        except Exception:
            breaker.record_failure()
            raise
        finally:
            self.router.release_worker(wid)

    def _resolve_profile(
        self, profile: OrgProfile | None, tenant_id: str
    ) -> tuple[OrgProfile, bool]:
        if profile is not None:
            return profile, True
        if self.profiles is not None:
            known = self.profiles.all()
            if tenant_id in known:
                return self.profiles.get(tenant_id), True
            return self.profiles.get(tenant_id), False
        if self.profile is not None:
            return self.profile, True
        return OrgProfile(tenant_id=tenant_id), False

    @staticmethod
    def _resolve_models(
        explicit_profile: bool,
        active_profile: OrgProfile,
        fallback_student: str,
        fallback_teacher: str,
    ) -> tuple[str, str]:
        default_profile = OrgProfile()
        student = fallback_student
        teacher = fallback_teacher
        if explicit_profile:
            if (
                active_profile.student_model != default_profile.student_model
                or fallback_student == default_profile.student_model
            ):
                student = active_profile.student_model
            if (
                active_profile.teacher_model != default_profile.teacher_model
                or fallback_teacher == default_profile.teacher_model
            ):
                teacher = active_profile.teacher_model
        return student, teacher

    def run(
        self,
        prompt: str,
        schema_cls: type[BaseModel] | None = None,
        force_teacher: bool = False,
        profile: OrgProfile | None = None,
        tenant_id: str = "default",
        retrieval_coverage: float | None = None,
        temporal_conflict: bool = False,
        source_trust: str = "verified_internal",
        session_id: str | None = None,
    ) -> CascadeResult:
        active_profile, explicit_profile = self._resolve_profile(profile, tenant_id)
        student_model, teacher_model = self._resolve_models(
            explicit_profile, active_profile, self.student_model, self.teacher_model
        )
        guard = BudgetGuard(BudgetEnvelope.from_dict(active_profile.budget_envelope))

        if (
            self.loop_detector is not None
            and session_id
            and self.loop_detector.record(f"{tenant_id}:{session_id}:{prompt}")
        ):
            return CascadeResult(
                self._empty_response("loop_detected"),
                self._synthetic_decision("loop"),
                escalated=False,
                schema_valid=False,
                estimated_cost_usd=0.0,
                status="loop_detected",
                reason="Repeated or oscillating request loop detected",
                tier_level=0,
                model_calls=0,
                budget_used=dict(guard.used),
            )

        if temporal_conflict:
            return self._abstain(
                "temporal_conflict",
                guard,
                "Conflicting temporal evidence prevents a grounded answer",
            )
        if str(source_trust).strip().lower() == "untrusted_upload":
            return self._abstain(
                "low_trust_source",
                guard,
                "Only low-trust source material is available",
            )
        if (
            retrieval_coverage is not None
            and float(retrieval_coverage) < active_profile.min_retrieval_coverage
        ):
            return self._abstain(
                "insufficient_evidence",
                guard,
                f"Retrieval coverage {float(retrieval_coverage):.2f} is below "
                f"{active_profile.min_retrieval_coverage:.2f}",
            )

        tier0 = self._solve_tier0(prompt, schema_cls)
        if tier0 is not None:
            answer, rule = tier0
            response = ModelResponse(
                content=answer,
                model="deterministic-rules",
                mean_logprob_confidence=1.0,
                prompt_tokens=max(1, len(prompt.split())),
                completion_tokens=max(1, len(answer.split())),
                ttft_ms=0.05,
                tpot_ms=0.0,
                total_ms=0.05,
                streaming=False,
                confidence_source=rule,
            )
            return CascadeResult(
                response,
                self._synthetic_decision("tier0"),
                escalated=False,
                schema_valid=True,
                estimated_cost_usd=0.0,
                status="answer",
                reason=rule,
                tier_level=0,
                model_calls=0,
                budget_used=dict(guard.used),
                cost_usd_per_verified_task=0.0,
            )

        cutoff = float(active_profile.confidence_cutoff)
        tier1_escalate = False
        if active_profile.router_type == "sklearn_logreg":
            ml_router = self.ml_routers.get(tenant_id) or self.ml_routers.get("default")
            if ml_router is not None:
                retrieval_feature = (
                    float(retrieval_coverage) if retrieval_coverage is not None else 1.0
                )
                probability = ml_router.predict_easy_probability(
                    prompt,
                    retrieval_margin=retrieval_feature,
                    lexical_overlap=retrieval_feature,
                )
                if probability < cutoff:
                    tier1_escalate = True

        bypass = (
            force_teacher
            or tier1_escalate
            or (self.enable_pre_cascade and self.should_bypass_student(prompt))
        )
        if bypass:
            if not guard.can_start_call():
                return self._budget_exceeded(
                    guard, decision=self._synthetic_decision("teacher"), tier_level=3
                )
            t_resp, t_dec = self._call_tier(
                "teacher", teacher_model, prompt, schema_cls, session_id=session_id
            )
            t_cost = self._estimate_cost("teacher", t_resp.prompt_tokens, t_resp.completion_tokens)
            guard.consume(
                tokens=t_resp.prompt_tokens + t_resp.completion_tokens,
                usd=t_cost,
                calls=1,
            )
            valid = True
            if schema_cls is not None:
                valid, _, _ = validate_constrained_output(t_resp.content, schema_cls)
            if guard.exceeded():
                return self._budget_exceeded(
                    guard,
                    response=t_resp,
                    decision=t_dec,
                    escalated=not force_teacher,
                    schema_valid=valid,
                    cost=t_cost,
                    tier_level=3,
                    model_calls=1,
                    teacher_decision=t_dec,
                )
            if t_resp.mean_logprob_confidence < active_profile.abstention_floor:
                return self._abstain(
                    "below_confidence_floor",
                    guard,
                    f"Teacher confidence {t_resp.mean_logprob_confidence:.2f} is below "
                    f"abstention floor {active_profile.abstention_floor:.2f}",
                    response=t_resp,
                    decision=t_dec,
                    escalated=not force_teacher,
                    schema_valid=valid,
                    cost=t_cost,
                    tier_level=3,
                    model_calls=1,
                    teacher_decision=t_dec,
                )
            return CascadeResult(
                t_resp,
                t_dec,
                escalated=not force_teacher,
                schema_valid=valid,
                estimated_cost_usd=t_cost,
                teacher_decision=t_dec,
                status="answer",
                reason="teacher_tier",
                tier_level=3,
                model_calls=1,
                budget_used=dict(guard.used),
                cost_usd_per_verified_task=t_cost,
            )

        if not guard.can_start_call():
            return self._budget_exceeded(guard, tier_level=2)
        s_resp, s_dec = self._call_tier(
            "student", student_model, prompt, schema_cls, session_id=session_id
        )
        s_cost = self._estimate_cost("student", s_resp.prompt_tokens, s_resp.completion_tokens)
        guard.consume(
            tokens=s_resp.prompt_tokens + s_resp.completion_tokens,
            usd=s_cost,
            calls=1,
        )
        schema_ok = True
        if schema_cls is not None:
            schema_ok, _, _ = validate_constrained_output(s_resp.content, schema_cls)
        if guard.exceeded():
            return self._budget_exceeded(
                guard,
                response=s_resp,
                decision=s_dec,
                schema_valid=schema_ok,
                cost=s_cost,
                tier_level=2,
                model_calls=1,
                student_decision=s_dec,
            )

        if (
            s_resp.mean_logprob_confidence >= cutoff
            and s_resp.mean_logprob_confidence >= active_profile.abstention_floor
            and schema_ok
        ):
            return CascadeResult(
                s_resp,
                s_dec,
                escalated=False,
                schema_valid=schema_ok,
                estimated_cost_usd=s_cost,
                student_decision=s_dec,
                status="answer",
                reason="student_tier",
                tier_level=2,
                model_calls=1,
                budget_used=dict(guard.used),
                cost_usd_per_verified_task=s_cost,
            )

        # Escalate to teacher when confidence is low, below abstention floor, or schema broke.
        if not guard.can_start_call(extra_retries=1):
            return self._budget_exceeded(
                guard,
                response=s_resp,
                decision=s_dec,
                escalated=False,
                schema_valid=schema_ok,
                cost=s_cost,
                tier_level=2,
                model_calls=1,
                student_decision=s_dec,
            )
        t_resp, t_dec = self._call_tier(
            "teacher", teacher_model, prompt, schema_cls, session_id=session_id
        )
        t_valid = True
        if schema_cls is not None:
            t_valid, _, _ = validate_constrained_output(t_resp.content, schema_cls)
        t_cost = self._estimate_cost("teacher", t_resp.prompt_tokens, t_resp.completion_tokens)
        guard.consume(
            tokens=t_resp.prompt_tokens + t_resp.completion_tokens,
            usd=t_cost,
            retries=1,
            calls=1,
        )
        combined = ModelResponse(
            content=t_resp.content,
            model=t_resp.model,
            mean_logprob_confidence=t_resp.mean_logprob_confidence,
            prompt_tokens=s_resp.prompt_tokens + t_resp.prompt_tokens,
            completion_tokens=s_resp.completion_tokens + t_resp.completion_tokens,
            ttft_ms=round(s_resp.total_ms + t_resp.ttft_ms, 3),
            tpot_ms=t_resp.tpot_ms,
            total_ms=round(s_resp.total_ms + t_resp.total_ms, 3),
        )
        total_cost = round(s_cost + t_cost, 8)
        if guard.exceeded():
            return self._budget_exceeded(
                guard,
                response=combined,
                decision=t_dec,
                escalated=True,
                schema_valid=t_valid,
                cost=total_cost,
                tier_level=3,
                model_calls=2,
                student_decision=s_dec,
                teacher_decision=t_dec,
            )
        if t_resp.mean_logprob_confidence < active_profile.abstention_floor:
            return self._abstain(
                "below_confidence_floor",
                guard,
                f"Escalated confidence {t_resp.mean_logprob_confidence:.2f} is below "
                f"abstention floor {active_profile.abstention_floor:.2f}",
                response=combined,
                decision=t_dec,
                escalated=True,
                schema_valid=t_valid,
                cost=total_cost,
                tier_level=3,
                model_calls=2,
                student_decision=s_dec,
                teacher_decision=t_dec,
            )
        return CascadeResult(
            combined,
            t_dec,
            escalated=True,
            schema_valid=t_valid,
            estimated_cost_usd=total_cost,
            student_decision=s_dec,
            teacher_decision=t_dec,
            status="answer",
            reason="escalated_teacher",
            tier_level=3,
            model_calls=2,
            budget_used=dict(guard.used),
            cost_usd_per_verified_task=total_cost,
        )


def calibrate_escalation_threshold(
    confidences: list[float],
    correct_flags: list[bool],
    max_risk: float = 0.05,
) -> float:
    """Finds the lowest student confidence threshold achieving empirical selective risk <= max_risk."""
    if len(confidences) != len(correct_flags) or not confidences:
        raise ValueError("confidences and correct_flags must be non-empty and equal length")
    candidates = sorted(set(confidences))
    for tau in candidates:
        kept = [ok for conf, ok in zip(confidences, correct_flags, strict=True) if conf >= tau]
        if not kept:
            continue
        risk = 1.0 - (sum(kept) / len(kept))
        if risk <= max_risk:
            return round(float(tau), 4)
    return 1.0
