"""Run AegisTrust against any live OpenAI-compatible free/cloud endpoint (Groq, Gemini, OpenRouter, vLLM).

Usage (PowerShell):
    $env:AEGIS_BASE_URL = "https://api.groq.com/openai/v1"
    $env:AEGIS_API_KEY = "gsk_..."
    $env:AEGIS_STUDENT_MODEL = "llama-3.1-8b-instant"
    $env:AEGIS_TEACHER_MODEL = "llama-3.3-70b-versatile"
    uv run python benchmarks/run_live_openai_compat.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aegis_trust.gateway import (
    OpenAICompatibleBackend,
    RadixPrefixRouter,
    SpeculativeCascadeExecutor,
    WorkerState,
)


class CodePatch(BaseModel):
    patch: str
    confidence: float
    reasoning: str


def main() -> None:
    base_url = os.environ.get("AEGIS_BASE_URL", "").strip()
    api_key = os.environ.get("AEGIS_API_KEY", "").strip()
    student_model = os.environ.get("AEGIS_STUDENT_MODEL", "llama-3.1-8b-instant")
    teacher_model = os.environ.get("AEGIS_TEACHER_MODEL", "llama-3.3-70b-versatile")

    if not base_url or not api_key:
        print("Set AEGIS_BASE_URL and AEGIS_API_KEY first (e.g. free Groq / Google AI Studio / OpenRouter).")
        sys.exit(0)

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
        "Return JSON with keys patch, confidence, reasoning for: def add(a, b): return a + b",
        "Return JSON with keys patch, confidence, reasoning for a thread-safe Python LRU cache.",
    ]
    for idx, prompt in enumerate(prompts, start=1):
        res = cascade.run(prompt, schema_cls=CodePatch)
        print(
            f"[{idx}] model={res.response.model} | escalated={res.escalated} | "
            f"schema_valid={res.schema_valid} | ttft={res.response.ttft_ms}ms | total={res.response.total_ms}ms"
        )


if __name__ == "__main__":
    main()
