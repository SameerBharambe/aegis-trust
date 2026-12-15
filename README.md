# AegisTrust

[![CI](https://github.com/SameerBharambe/aegis-trust/actions/workflows/ci.yml/badge.svg)](https://github.com/SameerBharambe/aegis-trust/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-11%20passed-brightgreen.svg)](tests/)
[![Security: Bandit](https://img.shields.io/badge/security-bandit%200%20issues-brightgreen.svg)](.github/workflows/ci.yml)

**AI Trust Control Plane, Prefix-Aware Disaggregated Inference Gateway, Prometheus/OTel Observability, Temporal Hybrid RAG, Calibrated LLM-as-a-Judge & Continual Alignment Engine**

## Showcase Video & Architecture Deck

- **1080p Showcase Video:** [`docs/media/showcase.mp4`](docs/media/showcase.mp4) · [Watch / Download](https://invideo.io/@sameer-752815/2027-ai-systems-portfolio-aegistrust-geocausalengine-omninan/notebook/seq-4.1)
- **Architecture Deck (PDF / Canva):** [`docs/media/architecture-deck.pdf`](docs/media/architecture-deck.pdf) · [View in Canva](https://canva.link/dyqky238dha8h0s)
- **Architecture Decision Records (ADRs):** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

## Architecture

```mermaid
flowchart LR
    Req["Incoming Prompt / Patch"] --> Trust["TrustPolicyGuard (RBAC + PII Redact + Outbox)"]
    Trust --> Router["RadixPrefixRouter (O(1) Prefix Block + Q_max Shed)"]
    Router --> Cascade["Pre-Cascade & Risk-Calibrated Selective Gate"]
    Cascade -->|"High Confidence"| Student["Fast Student Worker"]
    Cascade -->|"Hard / Escalated"| Teacher["Teacher Escalation"]
    Student --> Obs["Prometheus /metrics + SSE Stream + OTel OTLP + C2PA"]
    Teacher --> Obs
    Obs --> Sandbox["Isolated Sandbox (pytest + AST SAST + Hack Guard)"]
    Obs --> Memory["Temporal Hybrid RAG (BM25 + Dense + RRF + Graph MCP)"]
    Sandbox --> Flywheel["Continual Flywheel (TRL SFT/DPO/KTO/GRPO + Bootstrap Gate)"]
    Flywheel -->|"90% LCB Pass"| Student
```

## Core Subsystems & Design Rationale

1. **Prefix-Aware L7 Gateway (`src/aegis_trust/gateway/`):**
   - **Radix-Trie KV Affinity (`radix_router.py`):** Block-chunked longest-prefix routing with O(1) child lookup and `Q_max` queue-depth load shedding so hot prefix workers do not saturate tail latency.
   - **Speculative Cascade & Selective Risk Control (`cascade.py`):** Pre-cascade complexity filter, Pydantic constrained JSON decoding, OpenAI-compatible client (Groq, OpenRouter, Gemini, vLLM, Baseten Truss), and `calibrate_escalation_threshold` to bound selective miscoverage risk.
2. **Dedicated Inference Observability (`telemetry.py`, `app.py`, `infra/grafana/`):**
   - **Prometheus `/metrics`:** Exports `aegis_ttft_seconds`, `aegis_tpot_seconds`, `aegis_e2e_latency_seconds`, `aegis_requests_total`, `aegis_tokens_total`, `aegis_cost_usd_total`, and `aegis_worker_queue_depth`, paired with [`infra/grafana/aegis_dashboard.json`](infra/grafana/aegis_dashboard.json).
   - **SSE Streaming (`/v1/inference/stream`):** Emits first-token (`ttft_ms`), incremental token deltas, and final `provenance_sha256` + `tpot_ms` frames over `text/event-stream`, alongside OpenTelemetry OTLP spans.
3. **Temporal Hybrid RAG & Agent Memory (`src/aegis_trust/memory_engine/`):**
   - **`HybridRAGPipeline` (`hybrid_rag.py`):** Fuses **Okapi BM25** (`k1=1.5, b=0.75`) and **512-D subword dense hashing / pluggable embeddings** via **Reciprocal Rank Fusion (`k=60`)**, enforcing half-open `[valid_from, valid_to)` temporal validity so superseded state is never surfaced.
   - **`TemporalRelationalMemory` (`graph_memory.py`):** Schema-free relational graph with neighborhood density boosting and MCP endpoints (`/v1/memory/put`, `/v1/memory/search`, `/v1/rag/ingest`, `/v1/rag/query`).
4. **Execution-Grounded Sandbox & Calibrated LLM-as-a-Judge (`src/aegis_trust/eval_judge/`):**
   - Isolated subprocess / `docker --network none` execution, AST SAST scanning, reward-hacking guard (`tests/` tampering, `sys.exit(0)` spoofing), plus **`RubricHeuristicJudge`**, **`OpenAICompatibleJudge`**, order-swapped **`position_swapped_judge`**, Cohen's $\kappa$, and **`context_rot_decay`**.
5. **Non-Forgetting Continual RL & Hardened Infrastructure (`continual_rl/`, `infra/`):**
   - Stratified JSONL export for `SFT`, `DPO`, `KTO`, `GRPO`, and `Distillation` (`train_align.py` via TRL + PEFT) gated by a 90% paired-bootstrap lower bound, deployed with non-root `UID 10001` [`Dockerfile`](Dockerfile), Kubernetes HPA ([`deployment.yaml`](infra/k8s/deployment.yaml)), and encrypted S3 Terraform ([`main.tf`](infra/terraform/main.tf)).

## Verified Benchmark & Test Results

| Benchmark / Check | Result | Scope / Backend |
| :--- | :--- | :--- |
| **Pytest + Coverage (`uv run pytest -v`)** | **11/11 passed** | Gateway, 64-thread load, RAG, Sandbox, Judge, API, SSE, `/metrics` |
| **Static Security (`uv run bandit -r src/ -ll`)** | **0 Medium / High issues** | Full `src/` scan |
| **Gateway Benchmark (`benchmarks/run_bench.py`)** | TTFT P50 **`-47.4%`** (`8.8 -> 4.63 ms`), Cost **`-67.5%`**, P95 **`30.53 ms`** | Simulated Local Backend (`0.95` KV cache hit) |
| **Hybrid RAG Ablation (`benchmarks/run_rag_ablation.py`)** | Hybrid RRF: **`Recall@1 = 1.0000`, `MRR@5 = 1.0000`** (vs BM25-only `0.7000` / `0.7950`) | 10-doc temporal + morphological corpus |
| **Eval Calibration & Gate** | `winner=A (consistent=True)`, `kappa=0.75`, `promote=True` | Swapped Judge + 90% Bootstrap LCB |

## Quickstart

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
uv run ruff check src tests benchmarks && uv run ruff format --check src tests benchmarks
uv run bandit -r src/ -ll
uv run pytest -v --cov=aegis_trust
uv run python benchmarks/run_bench.py
uv run python benchmarks/run_rag_ablation.py
uv run uvicorn aegis_trust.app:app --reload
```
