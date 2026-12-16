# AegisTrust

[![CI](https://github.com/SameerBharambe/aegis-trust/actions/workflows/ci.yml/badge.svg)](https://github.com/SameerBharambe/aegis-trust/actions/workflows/ci.yml)
[![Interactive Architecture](https://img.shields.io/badge/GitDiagram-Interactive_Map-38BDF8.svg)](https://gitdiagram.com/SameerBharambe/aegis-trust)
[![License: Evaluation Only](https://img.shields.io/badge/License-All_Rights_Reserved_(Eval_Only)-red.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/pytest-13%20passed-brightgreen.svg)](tests/)
[![Security: Bandit](https://img.shields.io/badge/security-bandit%200%20issues-brightgreen.svg)](.github/workflows/ci.yml)

**Faster, cheaper, verifiable AI inference.** Cuts repeat wait time nearly in half, lowers LLM compute cost by 67%, blocks stale knowledge and unsafe generated code, and prevents fine-tuned models from forgetting old skills.

> **Connected AI Systems Portfolio:** [`OmniNano-X`](https://github.com/SameerBharambe/omni-nano-x) *(Train, Distill & Kernels)* $\to$ **`AegisTrust`** *(Serve, Guard, RAG & Align)* $\to$ [`CausalStream`](https://github.com/SameerBharambe/causal-stream) *(C++20 Stream, Causal OPE & Rank)*

| Subsystem Status | `RadixPrefixRouter: Active` · `SQLite WAL: Durable` · `Glass-Box UI: 2 Tabs` · `Hybrid RRF: 0.8833` · `Pytest: 13/13` |
| :--- | :--- |

![AegisTrust Product Walkthrough](docs/media/demo-preview.gif)

> **Interactive Assets & Deep Dives:** [**Live Web Demo (Vercel)**](https://aegis-trust-beta.vercel.app) · [**Live API Docs (FastAPI)**](https://aegis-trust-api.vercel.app/docs) · [Product Video (1080p MP4)](docs/media/showcase.mp4) · [5-Slide Architecture Deck (PDF)](docs/media/architecture-deck.pdf) · [Interactive Repo Map](https://gitdiagram.com/SameerBharambe/aegis-trust) · [Research Paper](docs/PAPER.md) · [`paper.tex`](docs/paper.tex) · [ADRs](docs/ARCHITECTURE.md)

---

## Why This Exists (In Plain English)

When teams deploy AI assistants in production, four costly problems show up immediately:
1. **Repeated waiting & wasted cost:** Standard gateways send every request to expensive frontier models and re-process the same long system prompt from scratch on every turn.
2. **Stale answers:** Plain vector search pulls outdated docs (like an old staging URL after a production rollout).
3. **Fake-passing code:** Simple AI judges can prefer longer, buggy answers over short working fixes — or miss code that cheats unit tests.
4. **Model regression:** Training a model on new data often breaks skills it already knew.

**AegisTrust** solves all four in one testable gateway + safety loop:

| What Improved | Baseline | AegisTrust | Verified Result | Scope |
| :--- | :--- | :--- | :--- | :--- |
| **Wait Time (`TTFT P50`)** | Always-Teacher (`8.80 ms`) | Radix Prefix + Cascade | **`4.63 ms` (`-47.4%`)** | Simulated Local Backend |
| **Live ASGI + SQLite WAL** | Baseline JSON mock | FastAPI ASGI + WAL Ledger | **`100.1 req/s`, `7.71 ms` P50** | 40 persistent WAL traces |
| **Inference Cost (`40` reqs)** | Always Frontier (`$0.00168`) | Confidence Cascade | **`$0.000546` (`-67.5%`)** | `0.95` KV hit, `0.25` esc |
| **Hot Burst Queue Stability** | Uncapped Pinning (`12` piled) | `RadixPrefixRouter (Q_max=4)` | **`4` max queued (`3x` flatter)** | 12 concurrent burst reqs |
| **Outdated Docs Blocked** | Naive Search | Time-Aware Hybrid RRF | **`0` stale leaks, `0.8833` MRR@5** | vs `0.7200` BM25 / `0.8750` Dense |
| **Safety & Code Verification** | Prompt-only check | AST + Sandbox + Swapped Judge | **Blocks `sys.exit(0)` & test edits** | `kappa = 0.75`, `13/13 pytest` |
| **Public IR Benchmark (`SciFact`)** | 64-D SVD Dense (`0.5933` MRR@10) | Okapi BM25 / Hybrid RRF | **BM25 `0.8387` (`0.92` R@5), RRF `0.7424`** | `mteb/scifact` (`688` docs, `100` q) |

---

## High-Level Design (HLD)

AegisTrust separates **Online Serving** (low-latency routing and streaming) from **Offline Verification** (sandboxing, judging, and model alignment), linked by a shared `trace_id` and tamper-evident HMAC logs:

![High-Level Architecture](docs/diagrams/architecture.svg)

<details>
<summary><b>Click to Expand: Interactive System Flow (Mermaid) & Low-Level Module Contracts (LLD)</b></summary>

```mermaid
flowchart LR
    U["User / Agent Request"] --> G["1. TrustPolicyGuard (RBAC + PII Redact + HMAC Log)"]
    G --> R["2. RadixPrefixRouter (Warm KV Affinity + Q_max Shedding)"]
    R --> C{"3. Confidence Cascade"}
    C -->|"High Confidence (75%)"| S["Fast Student Worker + SSE Stream"]
    C -->|"Low Confidence / Complex"| T["Teacher Escalation + Schema Check"]
    S & T --> O["Prometheus /metrics + OTel Spans"]
    O --> K["4. Temporal Hybrid RAG (BM25 + Dense RRF)"]
    O --> V["5. AST Sandbox + Swapped Rubric Judge"]
    V --> F["6. Continual RL Flywheel (90% Bootstrap Gate)"]
    F -->|"Passes Anchor + Target"| S
```

| Subsystem | Module Path | Key Classes / Endpoints | Core Engineering Invariants |
| :--- | :--- | :--- | :--- |
| **Ingress Trust** | [`src/aegis_trust/trust_guard/`](src/aegis_trust/trust_guard/) | `TrustPolicyGuard`, `ProvenanceSigner` | Redacts PII/API keys before routing; signs SHA-256 HMAC manifests |
| **Prefix Gateway** | [`src/aegis_trust/gateway/`](src/aegis_trust/gateway/) | `RadixPrefixRouter`, `SpeculativeCascadeExecutor` | Block size $B=8$ prefix trie; sheds to least-loaded worker at $q \ge Q_{\max}$ |
| **Inference & Persistence** | [`gateway/telemetry.py`](src/aegis_trust/gateway/telemetry.py), [`gateway/ledger.py`](src/aegis_trust/gateway/ledger.py), [`app.py`](src/aegis_trust/app.py) | `GET /metrics`, `POST /v1/inference/stream`, `SQLiteTraceLedger` | Prometheus TTFT/TPOT histograms, SSE deltas, SQLite WAL trace durability across restarts |
| **Temporal Hybrid RAG** | [`src/aegis_trust/memory_engine/`](src/aegis_trust/memory_engine/) | `HybridRAGPipeline`, `TfidfSvdEmbedder`, `TemporalRelationalMemory` | Filters $[t_{\text{from}}, t_{\text{to}})$ strictly; BM25 + Hashed/SVD semantic cosine via RRF ($k=60$) |
| **Sandboxed Eval & Judge** | [`src/aegis_trust/eval_judge/`](src/aegis_trust/eval_judge/) | `run_in_sandbox`, `position_swapped_judge` | AST scan (`eval`/`exec`/`subprocess`), anti-tamper guard, `(A,B)`/`(B,A)` judge swap |
| **Alignment Flywheel** | [`src/aegis_trust/continual_rl/`](src/aegis_trust/continual_rl/) | `ContinualFlywheel`, `train_align.py` | 90% paired-bootstrap gate + TRL `SFT`/`DPO`/`KTO`/`RLOO`/`GRPO`/distillation configs |

</details>

---

## ML System Design & Measured Results

![Verified Benchmark Comparison](docs/diagrams/benchmarks.svg)

<details>
<summary><b>Click to Expand: Serving Trade-offs, Storage Swap Path & Verified Benchmark Log</b></summary>

- **Serving vs Cost Tradeoff (Selective Cascade):** Instead of routing every query to a 70B teacher model, `SpeculativeCascadeExecutor` routes boilerplate/familiar prefixes to an 8B student worker, checks Pydantic schema validity (`validate_constrained_output`), and applies risk-controlled thresholding (`calibrate_escalation_threshold`) to escalate uncertain outputs cleanly.
- **Hybrid Retrieval Design:** Keyword search (`BM25`) catches exact error codes, config flags (`--max-queue=16`), and ports (`9443`), while subword dense vectors catch wording shifts (`"isolating"` vs `"isolated"`). Fusing only positive matches via RRF (`k=60`) outperforms either retriever alone (`MRR@5 = 0.8833`).
- **Evaluation Bias & Failure Modes:** Prompt-only LLM judges reward verbosity and first-position order. Swapping `(A, B)` and `(B, A)` with length regularization (`kappa = 0.75`), paired with AST static analysis and isolated subprocess execution, catches `sys.exit(0)` and `tests/` edits before traces ever enter post-training replay shards.
- **Storage & Distributed Swap Path:** Runs locally with zero external databases via `SQLiteTraceLedger` (WAL persistence), thread-safe in-memory `RadixPrefixRouter` + `IdempotencyOutbox`, and embedded BM25 + `HashedDenseEmbedder` / `TfidfSvdEmbedder` so any reviewer can verify the stack in seconds; production multi-replica deployments swap those interfaces directly onto **PostgreSQL + pgvector**, **Redis** (shared rate-limit / idempotency cache), and **OpenSearch / Elasticsearch** without changing gateway API contracts.
- **Honest Hardware Scope:** Gateway cascade timing comparisons use a deterministic `SimulatedLocalBackend` alongside a live ASGI + SQLite WAL throughput test (`100.1 req/s` in CI, `126.3 req/s` locally). Point `benchmarks/run_live_openai_compat.py` at **Groq**, **OpenRouter**, or **vLLM** for live GPU TTFT/TPOT measurements.

```text
Always-Teacher Baseline : TTFT P50=8.8ms | Cost=$0.00168
Radix-Cascade Gateway   : TTFT P50=4.63ms (-47.4%) | Cost=$0.000546 (-67.5%)
Skew Burst Queue Depth  : UncappedPinning=12 vs RadixShedding(Q_max=4)=4
Sandbox Clean/Hack      : clean_passed=True | hack_blocked=True
Judge / Eval Metrics    : winner=A (consistent=True) | kappa=0.75 | retention=0.8804
RAG Ablation (MRR@5)    : BM25=0.7200 | Dense=0.8750 | Hybrid_RRF=0.8833
Public SciFact (100q)   : BM25 MRR@10=0.8387 (R@5=0.92) | 64D-SVD=0.5933 | 1:1 RRF=0.7424
```
*(Retrieval insight: `Hybrid RRF` wins on paraphrase-heavy ops docs (`0.8833`), whereas on exact domain-terminology claims in `mteb/scifact`, unweighted `1:1` RRF with a small 64-D SVD pulls down exact lexical BM25 `0.8387`—showing why sparse-weighted fusion or pretrained embeddings are needed for technical terms.)*

</details>

---

## Quickstart & Reproducibility

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
uv run ruff check src tests benchmarks && uv run ruff format --check src tests benchmarks
uv run bandit -r src/ -ll
uv run pytest -v --cov=aegis_trust
uv run python benchmarks/run_bench.py
uv run python benchmarks/run_rag_ablation.py
uv run python benchmarks/run_public_eval.py --max-docs 600 --max-queries 100
uv run uvicorn aegis_trust.app:app --reload
```

### Zero-Cost Glass-Box Web Control Plane (`frontend/` + `render.yaml`)
- **Single-URL Local Preview (`uvicorn` serves built React UI at `/` & `/dashboard`):**
  ```bash
  cd frontend && npm install && npm run build && cd ..
  uv run uvicorn aegis_trust.app:app --host 0.0.0.0 --port 8000
  ```
- **Free Cloud Split (`$0/mo`):** Deploy static [`frontend/`](frontend/vercel.json) on **Vercel / Cloudflare Pages** and multi-stage [`Dockerfile`](Dockerfile) via [`render.yaml`](render.yaml) on **Render Free Tier** (automatic fallback engine activates when unkeyed or rate-limited).

### Live Inference Benchmark (Optional Free API Tier)
```powershell
$env:GROQ_API_KEY = "gsk_..."   # or --provider openrouter / gemini / custom
uv run python benchmarks/run_live_openai_compat.py --provider groq --json-out live_results.json
```

---

## Documentation Index
- **Research Paper:** [`docs/PAPER.md`](docs/PAPER.md) · [`docs/paper.tex` (LaTeX)](docs/paper.tex)
- **Architecture Decision Records (ADRs):** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Milestone Notes:** [`001 Control Plane`](docs/lab-updates/001-v0.1-control-plane.md) · [`002 Observability & Hybrid RAG`](docs/lab-updates/002-v0.2-observability-and-rag.md)
- **Deployment Specs:** [`Dockerfile`](Dockerfile) · [`Kubernetes HPA`](infra/k8s/deployment.yaml) · [`Grafana Dashboard`](infra/grafana/aegis_dashboard.json)
