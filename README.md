# AegisTrust

[![CI](https://github.com/SameerBharambe/aegis-trust/actions/workflows/ci.yml/badge.svg)](https://github.com/SameerBharambe/aegis-trust/actions/workflows/ci.yml)
[![Interactive Architecture](https://img.shields.io/badge/GitDiagram-Interactive_Map-38BDF8.svg)](https://gitdiagram.com/SameerBharambe/aegis-trust)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/pytest-11%20passed-brightgreen.svg)](tests/)
[![Security: Bandit](https://img.shields.io/badge/security-bandit%200%20issues-brightgreen.svg)](.github/workflows/ci.yml)

**Prefix-Aware LLM Gateway, Prometheus/SSE Inference Observability, Temporal Hybrid RAG, Sandboxed Evals, and Continual Alignment.**

![AegisTrust Interactive Demo Preview](docs/media/demo-preview.gif)

> **Media & Technical Docs:** [1080p Showcase Video (MP4)](docs/media/showcase.mp4) · [Watch on invideo](https://invideo.io/@sameer-752815/2027-ai-systems-portfolio-aegistrust-geocausalengine-omninan/notebook/seq-4.1) · [Architecture Slides (PDF)](docs/media/architecture-deck.pdf) · [Canva Deck](https://canva.link/dyqky238dha8h0s) · [Technical Paper](docs/PAPER.md) · [ADRs](docs/ARCHITECTURE.md)

---

## Subsystem Lifecycle Status

| Subsystem | Module Path | Status | Verification Scope |
| :--- | :--- | :--- | :--- |
| **Ingress Trust & Provenance** | `src/aegis_trust/trust_guard/` | Active | RBAC, PII redaction, SHA-256 HMAC manifests (`11/11 pytest`) |
| **Radix Prefix Router & Cascade** | `src/aegis_trust/gateway/` | Active | $O(1)$ block lookup, $Q_{\max}$ load shedding, risk threshold $\tau$ |
| **Prometheus + OTel + SSE Stream** | `gateway/telemetry.py`, `app.py` | Active | `/metrics` histograms, `/v1/inference/stream`, Grafana JSON |
| **Temporal Hybrid RAG + Graph MCP** | `src/aegis_trust/memory_engine/` | Active | BM25 + 512-D Dense RRF (`k=60`), `[valid_from, valid_to)` pruning |
| **Sandbox, SAST & Swapped Judge** | `src/aegis_trust/eval_judge/` | Active | AST security scan, reward-hack checks, $\kappa$ & dual-order rubric |
| **Continual RL Flywheel** | `src/aegis_trust/continual_rl/` | Bridge Ready | SFT/DPO/KTO/GRPO JSONL export + 90% bootstrap gate (`TRL` GPU target) |

---

## Architecture & Measured Delta

![System Architecture Diagram](docs/diagrams/architecture.svg)

![Verified Benchmark Comparison](docs/diagrams/benchmarks.svg)

<details>
<summary>Mermaid Architecture Source (Diagram-as-Code)</summary>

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

</details>

---

## Verified Benchmarks & Ablations

| Check / Script | Observed Output | Condition |
| :--- | :--- | :--- |
| **`uv run pytest -v`** | `11/11` passed, `0` Medium/High Bandit issues | Local + GitHub Actions Linux CI |
| **`benchmarks/run_bench.py`** | TTFT P50 `-47.4%` (`8.8 -> 4.63 ms`), Cost `-67.5%`, P95 `30.53 ms` | Simulated Local Backend (`0.95` cache hit) |
| **`benchmarks/run_rag_ablation.py`** | Hybrid RRF: `Recall@1 = 1.0000`, `MRR@5 = 1.0000` (vs BM25-only `0.7000` / `0.7950`) | 10-doc temporal + morphological corpus |
| **Eval & Gate Verification** | `winner=A (consistent=True)`, `kappa=0.75`, `promote=True` (`lcb90=0.242`) | Dual-order Rubric Judge + 90% bootstrap |

---

## Quickstart & Dispatches

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
uv run ruff check src tests benchmarks && uv run ruff format --check src tests benchmarks
uv run bandit -r src/ -ll
uv run pytest -v --cov=aegis_trust
uv run python benchmarks/run_bench.py
uv run python benchmarks/run_rag_ablation.py
uv run uvicorn aegis_trust.app:app --reload
```

- **Technical Paper:** [`docs/PAPER.md`](docs/PAPER.md)
- **Engineering ADRs:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Lab Dispatches:** [`001 Control Plane`](docs/lab-updates/001-v0.1-control-plane.md) · [`002 Observability & Hybrid RAG`](docs/lab-updates/002-v0.2-observability-and-rag.md)
