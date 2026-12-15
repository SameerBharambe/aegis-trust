# AegisTrust

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-10%20passed-brightgreen.svg)](tests/)
[![Security: Bandit](https://img.shields.io/badge/security-bandit%200%20issues-brightgreen.svg)](.github/workflows/ci.yml)

**AI Trust Control Plane, Prefix-Aware Disaggregated LLM Gateway, Temporal Graph Memory, Execution-Grounded Evals & Continual Post-Training Engine**

## Showcase Video & Architecture Deck

- **1080p Showcase Video:** [`docs/media/showcase.mp4`](docs/media/showcase.mp4) · [Watch / Download on invideo](https://invideo.io/@sameer-752815/2027-ai-systems-portfolio-aegistrust-geocausalengine-omninan/notebook/seq-4.1)
- **Architecture Deck (PDF / Canva):** [`docs/media/architecture-deck.pdf`](docs/media/architecture-deck.pdf) · [View in Canva](https://canva.link/dyqky238dha8h0s)
- **Engineering Writeup:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

## Architecture

```mermaid
flowchart LR
    Req["Incoming Prompt / Patch"] --> Trust["TrustPolicyGuard (RBAC + PII Redact + Outbox)"]
    Trust --> Router["RadixPrefixRouter (KV Affinity + Q_max)"]
    Router --> Cascade["Pre-Cascade & Confidence Router"]
    Cascade -->|"High Confidence"| Student["Fast Student Worker"]
    Cascade -->|"Hard / Low Conf"| Teacher["Teacher Escalation"]
    Student --> OTel["OTel OTLP Spans + C2PA Provenance"]
    Teacher --> OTel
    OTel --> Sandbox["Isolated Sandbox (pytest + AST SAST + Hack Guard)"]
    OTel --> Memory["Temporal Relational Memory (Graphon + MCP)"]
    Sandbox --> Flywheel["Continual Flywheel (FAISS Replay + TRL SFT/DPO/KTO/GRPO)"]
    Flywheel -->|"Bootstrap Gate Pass"| Student
```

## Key Capabilities

1. **Distributed L7 Gateway (`src/aegis_trust/gateway/`):**
   - **Radix-Trie Prefix Router** with `Q_max` queue-depth load-shedding for sticky KV-cache locality.
   - **Pre-Cascade + Confidence-Gated Speculative Cascade** routing routine requests to fast student models and escalating low-confidence or complex requests cleanly without hurting P95.
   - **Resilience & Observability:** Token-bucket rate limiting, Closed/Open/Half-Open circuit breakers, idempotency outbox ledger, **OpenTelemetry (`OTLP`)** spans (`TTFT`, `TPOT`, `P50/P95/P99`), and live `/dashboard` UI.
2. **AI Trust & C2PA Provenance (`src/aegis_trust/trust_guard/`):**
   - Pre-execution RBAC tool boundary verification, PII anonymization, and tamper-evident SHA-256/HMAC provenance manifests.
3. **Graphon & Temporal Agent Memory (`src/aegis_trust/memory_engine/`):**
   - Schema-free multimodal relational graph with `valid_from`/`valid_to` temporal superseding, community edge-density scoring, and MCP tool handlers (`memory.put`, `memory.search`).
4. **Execution-Grounded Evals & Judge (`src/aegis_trust/eval_judge/`):**
   - Isolated execution (`Docker --network none` when available, restricted subprocess fallback), static AST security scanning, **Reward-Hacking Detector**, **Context-Rot** tracker, and **Position-Swapped Calibrated Judge**.
5. **Multi-Method Post-Training & Continual Gate (`src/aegis_trust/continual_rl/`):**
   - Exports verified flywheel shards (`SFT`, `DPO`, `KTO`, `GRPO`/`RLOO`, `Distillation`) with stratified replay buffers and a **Paired-Bootstrap Shadow Promotion Gate** (`TRL` + `PEFT` ready).

## Quickstart & CI Checks

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run ruff check src tests benchmarks
uv run ruff format --check src tests benchmarks
uv run bandit -r src/ -ll
uv run pytest -v --cov=aegis_trust
uv run python benchmarks/run_bench.py
uv run uvicorn aegis_trust.app:app --reload
```

### Live OpenAI-Compatible Evaluation (Groq / OpenRouter / Gemini / vLLM)

```powershell
$env:GROQ_API_KEY = "gsk_..."
uv run python benchmarks/run_live_openai_compat.py --provider groq --json-out live_results.json
```

## Verified Local Benchmark & Test Results (CPU / Simulated Backend)

- **Test Suite:** `10/10` passing (`uv run pytest -v`), including 64-request concurrent `RadixPrefixRouter` + `IdempotencyOutbox` + `TemporalRelationalMemory` stress test.
- **Shift-Left SAST:** `0` Medium/High issues (`uv run bandit -r src/ -ll`).
- **Gateway Benchmark (`benchmarks/run_bench.py`):**
  - Always-Teacher Baseline: TTFT P50 = `8.8 ms`, Total P95 = `30.4 ms`, Cost = `$0.00168`
  - Radix-Cascade + Pre-Cascade Router: TTFT P50 = `4.63 ms` (`-47.4%`), Total P95 = `30.53 ms`, Cost = `$0.000546` (`-67.5%`), KV Cache Hit = `0.95`, Escalation = `0.25`
