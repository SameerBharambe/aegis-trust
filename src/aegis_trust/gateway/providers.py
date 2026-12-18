"""OpenAI-compatible provider presets verified against official docs on 2026-12-17.

Free tiers change often. Treat these presets as starting points, not guarantees:
check your account console for exact limits and data-use terms before use.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderPreset:
    name: str
    base_url: str
    api_key_env: str
    student_model: str
    teacher_model: str
    judge_model: str
    min_interval_sec: float = 1.0
    free_tier: bool = True
    api_key_required: bool = True
    region: str = "global"
    notes: str = ""
    extra_env: tuple[str, ...] = ()


PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "openrouter": ProviderPreset(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        student_model="google/gemma-4-26b-a4b-it:free",
        teacher_model="z-ai/glm-5.3:free",
        judge_model="nvidia/nemotron-3-ultra-550b-a55b:free",
        min_interval_sec=3.0,
        region="global",
        notes=(
            "Free model IDs end with ':free'. Limit: 20 RPM; 50 RPD with <10 credits ever "
            "purchased, 1,000 RPD with >=10 credits ever purchased. Free model availability "
            "rotates; upstream data policies vary."
        ),
    ),
    "groq": ProviderPreset(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        student_model="openai/gpt-oss-20b",
        teacher_model="openai/gpt-oss-120b",
        judge_model="qwen/qwen3.8-27b",
        min_interval_sec=2.0,
        region="us",
        notes=(
            "Free plan per-model limits: 30 RPM, 1,000 RPD, 8K TPM, 200K tokens/day. "
            "Groq rejects logprobs on its OpenAI-compatible endpoint, so the backend falls "
            "back to self-reported confidence."
        ),
    ),
    "gemini": ProviderPreset(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_env="GEMINI_API_KEY",
        student_model="gemini-3.5-flash-lite",
        teacher_model="gemini-3.8-flash",
        judge_model="gemini-3.8-flash",
        min_interval_sec=1.0,
        region="global",
        notes=(
            "Free tier includes Flash/Flash-Lite models; exact limits are shown in AI Studio. "
            "Free-tier prompts may be used to improve Google products and are not for EEA/UK/CH "
            "apps. For an independent judge, pass --judge-provider with another provider key."
        ),
    ),
    "sambanova": ProviderPreset(
        name="sambanova",
        base_url="https://api.sambanova.ai/v1",
        api_key_env="SAMBANOVA_API_KEY",
        student_model="gemma-4-31B-it",
        teacher_model="gpt-oss-120b",
        judge_model="gpt-oss-120b",
        min_interval_sec=3.0,
        region="us",
        notes=(
            "Free tier per model: 20 RPM, 20 RPD, 200K tokens/day, when no payment method "
            "is linked. Preview models are for evaluation only."
        ),
    ),
    "cerebras": ProviderPreset(
        name="cerebras",
        base_url="https://api.cerebras.ai/v1",
        api_key_env="CEREBRAS_API_KEY",
        student_model="inkling-2-small",
        teacher_model="qwen-3.8-27b",
        judge_model="gpt-oss-120b",
        min_interval_sec=2.0,
        free_tier=False,
        region="us",
        notes=(
            "Not a standing free tier: $5 trial credit, payment method required, expires after "
            "30 days. Set max_tokens close to the expected output to avoid quota pre-reservation."
        ),
    ),
    "zai": ProviderPreset(
        name="zai",
        base_url="https://api.z.ai/api/paas/v4",
        api_key_env="ZAI_API_KEY",
        student_model="GLM-4.5-Flash",
        teacher_model="GLM-4.7-Flash",
        judge_model="GLM-4.7-Flash",
        min_interval_sec=1.0,
        region="global",
        notes=(
            "GLM-4.7-Flash and GLM-4.5-Flash are listed as free. Rate limits are not published "
            "on the pricing page; check the Z.AI console."
        ),
    ),
    "cloudflare": ProviderPreset(
        name="cloudflare",
        base_url="https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
        api_key_env="CLOUDFLARE_API_TOKEN",
        student_model="@cf/openai/gpt-oss-20b",
        teacher_model="@cf/openai/gpt-oss-120b",
        judge_model="@cf/qwen/qwen3.8-27b",
        min_interval_sec=0.25,
        region="global",
        notes=(
            "Free allocation: 10,000 Neurons/day, reset at 00:00 UTC. Text generation limit is "
            "300 requests/minute unless a model requires the Workers Paid plan. Requires "
            "CLOUDFLARE_ACCOUNT_ID in addition to CLOUDFLARE_API_TOKEN."
        ),
        extra_env=("CLOUDFLARE_ACCOUNT_ID",),
    ),
    "custom": ProviderPreset(
        name="custom",
        base_url="",
        api_key_env="AEGIS_API_KEY",
        student_model="qwen2.5-coder-3b",
        teacher_model="qwen2.5-coder-32b",
        judge_model="qwen2.5-coder-32b",
        min_interval_sec=0.0,
        free_tier=False,
        api_key_required=False,
        region="local",
        notes="Any OpenAI-compatible endpoint such as local vLLM, SGLang, or Ollama.",
    ),
}

# Credential discovery order used when no explicit judge provider is configured.
LIVE_PROVIDER_ORDER: tuple[str, ...] = (
    "groq",
    "openrouter",
    "gemini",
    "sambanova",
    "cerebras",
    "zai",
    "cloudflare",
)


def chat_completions_url(endpoint: str) -> str:
    """Normalizes base URLs for OpenAI-compatible providers, including versioned /v4 bases."""
    cleaned = endpoint.rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    if (
        cleaned.endswith("/v1")
        or cleaned.endswith("/openai")
        or re.search(r"/v\d+(?:beta)?$", cleaned)
    ):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


def resolve_provider_base_url(preset: ProviderPreset) -> str:
    """Returns the preset base URL, or an empty string when a required account ID is missing."""
    base_url = preset.base_url
    if "{account_id}" in base_url:
        account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
        if not account_id:
            return ""
        base_url = base_url.format(account_id=account_id)
    return base_url


def resolve_provider_api_key(preset: ProviderPreset, *, allow_aegis_key: bool = False) -> str:
    """Reads the provider API key; AEGIS_API_KEY is an optional fallback for custom URLs."""
    key = os.environ.get(preset.api_key_env, "").strip()
    if not key and allow_aegis_key:
        key = os.environ.get("AEGIS_API_KEY", "").strip()
    return key


__all__ = [
    "LIVE_PROVIDER_ORDER",
    "PROVIDER_PRESETS",
    "ProviderPreset",
    "chat_completions_url",
    "resolve_provider_api_key",
    "resolve_provider_base_url",
]
