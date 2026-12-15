"""Run AegisTrust against any live OpenAI-compatible API (Groq, OpenRouter, Gemini, vLLM).

Usage (PowerShell):
    $env:GROQ_API_KEY = "gsk_..."
    uv run python benchmarks/run_live_openai_compat.py --provider groq

    $env:OPENROUTER_API_KEY = "sk-or-..."
    uv run python benchmarks/run_live_openai_compat.py --provider openrouter
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aegis_trust.gateway import (
    OpenAICompatibleBackend,
    RadixPrefixRouter,
    SpeculativeCascadeExecutor,
    WorkerState,
)

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "student_model": "llama-3.1-8b-instant",
        "teacher_model": "llama-3.3-70b-versatile",
        "env_key": "GROQ_API_KEY",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "student_model": "meta-llama/llama-3.1-8b-instruct:free",
        "teacher_model": "meta-llama/llama-3.3-70b-instruct:free",
        "env_key": "OPENROUTER_API_KEY",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "student_model": "gemini-2.5-flash",
        "teacher_model": "gemini-2.5-pro",
        "env_key": "GEMINI_API_KEY",
    },
    "custom": {
        "base_url": "",
        "student_model": "llama-3.1-8b-instant",
        "teacher_model": "llama-3.3-70b-versatile",
        "env_key": "AEGIS_API_KEY",
    },
}


class CodePatch(BaseModel):
    patch: str
    confidence: float
    reasoning: str


def resolve_provider_config(args: argparse.Namespace) -> tuple[str, str, str, str]:
    """Resolves endpoint URL, API key, and student/teacher model identifiers."""
    preset = PROVIDER_PRESETS[args.provider]
    base_url = args.base_url or os.environ.get("AEGIS_BASE_URL", "").strip() or preset["base_url"]
    api_key = (
        os.environ.get("AEGIS_API_KEY", "").strip() or os.environ.get(preset["env_key"], "").strip()
    )
    student_model = (
        args.student_model
        or os.environ.get("AEGIS_STUDENT_MODEL", "").strip()
        or preset["student_model"]
    )
    teacher_model = (
        args.teacher_model
        or os.environ.get("AEGIS_TEACHER_MODEL", "").strip()
        or preset["teacher_model"]
    )
    return base_url, api_key, student_model, teacher_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run AegisTrust against a live OpenAI-compatible endpoint."
    )
    parser.add_argument("--provider", choices=list(PROVIDER_PRESETS), default="groq")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--student-model", default="")
    parser.add_argument("--teacher-model", default="")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    base_url, api_key, student_model, teacher_model = resolve_provider_config(args)
    if not base_url or not api_key:
        env_name = PROVIDER_PRESETS[args.provider]["env_key"]
        print(
            f"Missing credentials: set {env_name} (or AEGIS_API_KEY + AEGIS_BASE_URL) to run live {args.provider} benchmark."
        )
        sys.exit(2)

    router = RadixPrefixRouter(block_size=8)
    router.register_worker(WorkerState("student-api", base_url, tier="student"))
    router.register_worker(WorkerState("teacher-api", base_url, tier="teacher"))

    backend = OpenAICompatibleBackend(api_key=api_key, timeout_sec=30.0)
    cascade = SpeculativeCascadeExecutor(
        router=router,
        backend=backend,
        student_model=student_model,
        teacher_model=teacher_model,
    )

    prompts = [
        "Return valid JSON only with keys patch, confidence (0..1 float), reasoning for: def add(a, b): return a + b",
        "Return valid JSON only with keys patch, confidence (0..1 float), reasoning for a thread-safe Python LRU cache.",
    ]
    results = []
    for idx, prompt in enumerate(prompts, start=1):
        res = cascade.run(prompt, schema_cls=CodePatch)
        row = {
            "index": idx,
            "provider": args.provider,
            "model": res.response.model,
            "escalated": res.escalated,
            "schema_valid": res.schema_valid,
            "ttft_ms": res.response.ttft_ms,
            "total_ms": res.response.total_ms,
        }
        results.append(row)
        print(
            f"[{idx}] model={row['model']} | escalated={row['escalated']} | "
            f"schema_valid={row['schema_valid']} | ttft={row['ttft_ms']}ms | total={row['total_ms']}ms"
        )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
