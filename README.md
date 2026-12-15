# AegisTrust

**AI Trust Control Plane, Prefix-Aware Inference Gateway, Multimodal Temporal Memory, Execution-Grounded Evals & Continual Post-Training Engine**

`AegisTrust` is an open-source (MIT) production control plane and evaluation harness built to bridge **distributed software engineering**, **low-latency LLM serving**, **agentic safety/provenance**, and **verifiable continual alignment**.

## Architecture

```text
Incoming Request ─► [PII Redactor + RBAC Policy Gate + Idempotency Ledger]
                          │
                          ▼
                    [Radix-Trie KV-Prefix Router + Confidence Cascade]
                     ├── Fast Student Worker (vLLM / SGLang / Ollama / API)
                     └── Teacher Escalation (low logprob confidence / failed sandbox)
                          │
                          ▼
                    [OpenTelemetry OTLP Span Exporter + C2PA Ed25519 Provenance]
                          │
                          ▼
                    [Isolated Sandbox (pytest + AST SAST + Reward-Hacking Detector)]
                     ├── Calibrated Position-Swapped Judge + Paired-Bootstrap CI
                     └── Temporal Multimodal Graph Memory (valid_from/valid_to + MCP)
                          │
                          ▼
                    [Continual Flywheel: FAISS Replay + TRL (SFT/DPO/KTO/GRPO/Distill)]
                          └── Shadow Promotion Gate (Non-Regression Bootstrap Check)
```

## Key Capabilities

1. **Distributed L7 Gateway (`src/aegis_trust/gateway/`):**
   - **Radix-Trie Prefix Router** with $Q_{\max}$ queue-depth load-shedding for sticky KV-cache locality.
   - **Confidence-Gated Speculative Cascade** routing easy prompts to fast quantized models and escalating low-confidence or failing outputs.
   - **Resilience Primitives:** Token-bucket rate limiting, Closed/Open/Half-Open circuit breakers, idempotency outbox ledger, and **OpenTelemetry (`OTLP`)** latency tracking (`TTFT`, `TPOT`, `P50/P95/P99`).
2. **AI Trust & C2PA Provenance (`src/aegis_trust/trust_guard/`):**
   - Pre-execution RBAC tool boundary verification, PII anonymization, and tamper-evident SHA-256 / Ed25519-compatible provenance manifests.
3. **Graphon & Temporal Agent Memory (`src/aegis_trust/memory_engine/`):**
   - Schema-free multimodal relational graph with `valid_from`/`valid_to` temporal superseding, community edge-density scoring, and MCP tool handlers.
4. **Execution-Grounded Evals & Judge (`src/aegis_trust/eval_judge/`):**
   - Isolated code execution (`Docker --network none` when available, restricted subprocess fallback), static AST security scanning, **Reward-Hacking Detector**, **Context-Rot** tracker, and **Position-Swapped Calibrated Judge**.
5. **Multi-Method Post-Training & Continual Gate (`src/aegis_trust/continual_rl/`):**
   - Exports verified flywheel shards (`SFT`, `DPO`, `KTO`, `GRPO`/`RLOO`) with stratified replay buffers and a **Paired-Bootstrap Shadow Promotion Gate** (`TRL` + `PEFT` ready).

## Quickstart

```bash
uv venv
uv pip install -e ".[dev]"
pytest
python benchmarks/run_bench.py
uvicorn aegis_trust.app:app --reload
```

## Verified Local Benchmark & Test Results (CPU / Simulated Backend)

- **Test Suite:** `10/10` passing (`uv run pytest -v`), including 64-request concurrent `RadixPrefixRouter` + `IdempotencyOutbox` + `TemporalRelationalMemory` stress test.
- **Shift-Left SAST:** `0` Medium/High issues (`uv run bandit -r src/ -ll`).
- **Gateway Benchmark (`benchmarks/run_bench.py`):**
  - Always-Teacher Baseline: TTFT P50 = `8.8 ms`, Total P95 = `30.4 ms`, Cost = `$0.00168`
  - Radix-Cascade + Pre-Cascade Router: TTFT P50 = `4.63 ms` (`-47.4%`), Total P95 = `30.53 ms`, Cost = `$0.000546` (`-67.5%`), KV Cache Hit = `0.95`, Escalation = `0.25`
- **Live OpenAI-Compatible Test (`benchmarks/run_live_openai_compat.py`):** Set `AEGIS_BASE_URL` and `AEGIS_API_KEY` (e.g., Groq, Google AI Studio, OpenRouter, or vLLM) to benchmark live models.
