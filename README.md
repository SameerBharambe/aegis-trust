# AegisTrust

[![CI](https://github.com/SameerBharambe/aegis-trust/actions/workflows/ci.yml/badge.svg)](https://github.com/SameerBharambe/aegis-trust/actions/workflows/ci.yml)
[![Interactive Architecture](https://img.shields.io/badge/GitDiagram-Interactive_Map-38BDF8.svg)](https://gitdiagram.com/SameerBharambe/aegis-trust)
[![License: Evaluation Only](https://img.shields.io/badge/License-All_Rights_Reserved_(Eval_Only)-red.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/pytest-117%20passed%2C%201%20skipped-brightgreen.svg)](tests/)
[![Security: Bandit](https://img.shields.io/badge/security-bandit%200%20issues-brightgreen.svg)](.github/workflows/ci.yml)

**Faster, cheaper, verifiable AI inference.** A local-first, CPU-only control plane for routing, temporal RAG, deterministic tool-action firewalls, and tamper-evident audit replay, plus an optional decoupled distillation/promotion/evolution plane. The FastAPI runtime stays slim and CPU-only; GPU training lives only under the optional `[train]` extra and is **scaffolded / not executed in CPU CI** unless a real run produces JSON artifacts.

> **Connected AI Systems Portfolio:** [`OmniNano-X`](https://github.com/SameerBharambe/omni-nano-x) *(Train, Distill & Kernels)* $\to$ **`AegisTrust`** *(Serve, Guard, RAG & Align)* $\to$ [`CausalStream`](https://github.com/SameerBharambe/causal-stream) *(C++20 Stream, Causal OPE & Rank)*

| Subsystem Status | `RadixPrefixRouter: Active` · `SHA-256 + Ed25519 Audit Ledger: Active` · `Action Firewall: Shadow/Enforce/Kill-Switch` · `Temporal RAG as_of: Enforced` · `Promotion Gate: 5 Checks + Pareto Lock` · `Pytest: 117 passed, 1 skipped` |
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
| **Live ASGI + SQLite WAL** | Baseline JSON mock | FastAPI ASGI + WAL Ledger | **Measured per run** (e.g. `220.5 req/s`, `4.02 ms` P50 locally) | 40 persistent WAL traces; varies by machine |
| **Inference Cost (`40` reqs)** | Always Frontier (`$0.00168`) | Confidence Cascade | **`$0.000546` (`-67.5%`)** | Simulated pricing; `0.95` KV hit, `0.25` esc |
| **Firewall ASR** | No firewall (`1.000`) | Deterministic Action Firewall | **`0.000` ASR (`4/4` blocked)** | Offline adversarial cases in `run_bench.py` |
| **Calibrated Abstention** | Answer everything | 4-tier ladder + abstain verdicts | **`0.600` abstention / `1.000` selective accuracy** | Offline grounded-evidence proxy, answered cases only |
| **Replay Determinism** | Non-verifiable trace | Hash chain + Ed25519 receipts + fork replay | **`1.000` across forked traces** | Offline forked replay check |
| **Hot Burst Queue Stability** | Uncapped Pinning (`12` piled) | `RadixPrefixRouter (Q_max=4)` | **`4` max queued (`3x` flatter)** | 12 concurrent burst reqs |
| **Outdated Docs Blocked** | Naive Search | Time-Aware Hybrid RRF | **`0` stale leaks, `0.8833` MRR@5** | vs `0.7200` BM25 / `0.8750` Dense |
| **Safety & Code Verification** | Prompt-only check | AST + Sandbox + Swapped Judge + Live Judge API | **Blocks `sys.exit(0)` & test edits** | `117 passed, 1 skipped pytest`; `kappa=0.75` is a synthetic label check |
| **Agent Reliability & Graders** | One-shot final score | `pass@k` / `pass^k`, trajectory process score, mutation audit, checkpoint erosion | **Methods added and tested** | Offline [lab demo](docs/AGENT_EVAL_LAB.md), not a frontend model score |
| **Public IR Benchmark (`SciFact`)** | 64-D SVD Dense (`0.5933` MRR@10) | Okapi BM25 / Hybrid RRF | **BM25 `0.8387` (`0.92` R@5), RRF `0.7424`** | `mteb/scifact` (`688` docs, `100` q) |

### Benchmark provenance (read before citing numbers)

| Category | Status | What the numbers mean |
| :--- | :--- | :--- |
| **Live provider runs** | **Pending — no live numbers yet** | Run `benchmarks/run_live_openai_compat.py` with any OpenAI-compatible endpoint (Groq, Gemini, OpenRouter, or local Ollama). The script logs a pending message when no key or endpoint is configured. |
| **Offline / deterministic control-plane** | Measured by `scripts/run_bench.py` | Retrieval (`BM25` + local dense + RRF), Ops paraphrase + conflict cases, firewall ASR before/after, replay determinism, abstention rate + selective accuracy, queue shedding, AST/RLIMIT pytest sandbox, synthetic judge-label check (`kappa=0.75`), and live ASGI + SQLite WAL throughput. These are not LLM provider benchmarks. BeIR SciFact is not rerun in the default benchmark run; run `benchmarks/run_public_eval.py` separately. |
| **Simulated pricing profiles** | Simulated by `SimulatedLocalBackend` | TTFT and token-cost deltas (`-47.4%` TTFT, `-67.5%` cost) model a warm-prefix student/teacher cascade with representative prices. They are not live provider measurements. |
| **Public IR benchmark (`SciFact`)** | Offline corpus run (`benchmarks/run_public_eval.py`) | Last recorded reference (not rerun here): `688` docs, `100` queries; BM25 MRR@10 `0.8387`, RRF `0.7424`, 64-D SVD `0.5933`. Reported separately from live model runs. |
| **OCR** | Mock-tested locally; optional real tesseract smoke test skips when the binary is absent | `GET /v1/rag/formats` reports `ocr_verification` and never claims real OCR is verified unless the real smoke test passed. |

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
| **Temporal Hybrid RAG** | [`src/aegis_trust/memory_engine/`](src/aegis_trust/memory_engine/) | `HybridRAGPipeline`, `extract_document`, `extract_document_isolated`, `TfidfSvdEmbedder`, `TemporalRelationalMemory` | Filters $[t_{\text{from}}, t_{\text{to}})$ strictly; BM25 + Hashed/SVD semantic cosine via RRF ($k=60$); text/MD/HTML/CSV/TSV/DOCX/XLSX/PPTX ingestion; optional PDF/OCR via `[documents]` in a killable subprocess (415 when parsers are missing); page-bounded chunks with `doc_id`, `page_number`, `valid_from`, and `valid_to` metadata |
| **Sandboxed Eval & Judge** | [`src/aegis_trust/eval_judge/`](src/aegis_trust/eval_judge/) | `run_in_sandbox`, `position_swapped_judge`, `evaluate_reliability`, `evaluate_trajectory`, `audit_mutation_strength` | AST scan (`eval`/`exec`/`subprocess`), anti-tamper guard, `(A,B)`/`(B,A)` judge swap, `pass@k`/`pass^k`, outcome-blind process score, mutation audit, checkpoint erosion |
| **Audit & Replay** | [`src/aegis_trust/audit_ledger.py`](src/aegis_trust/audit_ledger.py) | `AuditLedger`, `verify_receipt`, `/v1/audit/verify`, `/v1/audit/traces/{trace_id}`, `/v1/audit/replay` | SHA-256 hash chain inside `BEGIN IMMEDIATE`; crypto-shreddable payload table; Ed25519 signed head + trace receipts; pins model/router/policy fingerprints and `as_of_timestamp` |
| **Action Firewall** | [`src/aegis_trust/action_firewall.py`](src/aegis_trust/action_firewall.py) | `ActionFirewall`, `ProposedAction`, `/v1/actions/evaluate`, `/v1/actions/kill-switch` | Strict 4-key JSON schema, least-privilege scopes, taint/provenance block, HITL `approval_required`, shadow mode, kill switch, idempotency keys, AST+RLIMIT sandbox for `run_tests` |
| **Escalation & Profiles** | [`src/aegis_trust/org_profiles.py`](src/aegis_trust/org_profiles.py), [`gateway/routing_ml.py`](src/aegis_trust/gateway/routing_ml.py), [`gateway/budget.py`](src/aegis_trust/gateway/budget.py), [`gateway/cascade.py`](src/aegis_trust/gateway/cascade.py) | `OrgProfile`, `ProfileRegistry`, `SklearnLogRegRouter`, `BudgetGuard`, `LoopDetector`, `CostAccountant` | 4 tiers (rules -> calibrated sklearn -> SLM -> teacher); per-org YAML/JSON profiles; budget envelopes; abstention verdicts; residency-filtered failover; offline JSONL export only |
| **Temporal Memory V2** | [`memory_engine/hybrid_rag.py`](src/aegis_trust/memory_engine/hybrid_rag.py), [`memory_engine/reconciliation.py`](src/aegis_trust/memory_engine/reconciliation.py) | `PromptAssembler`, `MemoryReconciler`, `/v1/rag/ingest`, `/v1/rag/query` | Strict `as_of` (`created_at <= as_of`, `valid_at <= as_of < invalid_at`), conflict flags, trust tiers, explicit `ADD`/`UPDATE`/`INVALIDATE`/`NOOP`, prefix-stable prompts + deterministic pruning |
| **Auth, Masking, Observability, Lanes** | [`auth.py`](src/aegis_trust/auth.py), [`masking.py`](src/aegis_trust/masking.py), [`observability.py`](src/aegis_trust/observability.py), [`lanes.py`](src/aegis_trust/lanes.py), [`chat_proxy.py`](src/aegis_trust/chat_proxy.py) | `ScopedKeyStore`, `ReversibleMasker`, `SpanRecorder`, `LaneController`, `POST /v1/chat/completions` | Tenant-bound scoped keys; reversible placeholders never persisted raw; W3C `traceparent`; p50/p95/p99 span breakdown; separate online/offline semaphores; OpenAI-compatible JSON + SSE proxy |
| **Distillation, Promotion & Evolution (Optional)** | [`evolution.py`](src/aegis_trust/evolution.py), [`modalities.py`](src/aegis_trust/modalities.py), [`configs/evo_policy.yaml`](configs/evo_policy.yaml), [`scripts/`](scripts/) | `export_distill_dataset.py`, `train_student_lora.py`, `export_student_artifact.py`, `ingest_byom_model.py`, `bench_distillation.py`, `promote_student.py`, `promotion_gate.py`, `evo_worker.py`, `redteam_fuzz.py` | CPU-only exporter, 5-check promotion gate + Pareto lock, inspectable Promotion YAML defaulting to `shadow`, outcome tags (`outcome_signal`, `failure_cluster_key`), red-team regressions, and read-only canary rails. GPU training is opt-in under `[train]` and scaffolded, not executed in CPU CI. |

</details>

---

## ML System Design & Measured Results

![Verified Benchmark Comparison](docs/diagrams/benchmarks.svg)

<details>
<summary><b>Click to Expand: Serving Trade-offs, Storage Swap Path & Verified Benchmark Log</b></summary>

- **Serving vs Cost Tradeoff (Selective Cascade):** Instead of routing every query to a 70B teacher model, `SpeculativeCascadeExecutor` routes boilerplate/familiar prefixes to an 8B student worker, checks Pydantic schema validity (`validate_constrained_output`), and applies risk-controlled thresholding (`calibrate_escalation_threshold`) to escalate uncertain outputs cleanly.
- **Hybrid Retrieval Design:** Keyword search (`BM25`) catches exact error codes, config flags (`--max-queue=16`), and ports (`9443`), while subword dense vectors catch wording shifts (`"isolating"` vs `"isolated"`). Fusing only positive matches via RRF (`k=60`) outperforms either retriever alone (`MRR@5 = 0.8833`).
- **Agent Evaluation Lab:** Final-answer judging misses flaky runs, wasteful trajectories, weak tests, and long-horizon code erosion. `eval_judge` now includes unbiased `pass@k`/`pass^k`, an outcome-blind trajectory process score, a mutation-based test-suite audit, structural checkpoint metrics, and blind step prompts. `POST /v1/eval/reliability` and `POST /v1/eval/trajectory` expose them; `benchmarks/run_agent_eval_lab.py` runs an offline method demo. See [docs/AGENT_EVAL_LAB.md](docs/AGENT_EVAL_LAB.md) for the research basis, corrections, and remaining gaps.
- **Document Formats:** `POST /v1/rag/ingest-file` accepts base64 text/Markdown/HTML/CSV/TSV/DOCX/XLSX/PPTX using stdlib parsers and stores source-format metadata. Optional PDF text extraction (`pypdf`) and OCR (`pytesseract` + `Pillow`; scanned PDFs also need `pypdfium2` and the system `tesseract` binary) activate when installed with `pip install -e ".[documents]"`. Missing optional parsers return HTTP 415 with install guidance. PDF/OCR parsing runs in a killable subprocess with POSIX CPU/memory limits and a 30 s wall timeout; a semaphore limits concurrent uploads. Defaults are serverless-safe (3 MB PDF, 3 MB image, 12M OCR pixels, 3 MB decoded upload), so base64 JSON stays under the 4.5 MB edge request ceiling. An admission middleware bounds request-body RAM and concurrent uploads before JSON parsing. Set `AEGIS_MAX_PDF_BYTES`, `AEGIS_MAX_IMAGE_BYTES`, `AEGIS_MAX_OCR_PIXELS`, `AEGIS_MAX_UPLOAD_BYTES`, `AEGIS_DOC_WORKER_TIMEOUT_SEC`, `AEGIS_DOC_WORKER_MEMORY_MB`, and `AEGIS_MAX_CONCURRENT_UPLOADS` for local/worker mode. PDFs produce page-bounded chunks with `doc_id`, `page_number`, `valid_from`, and `valid_to` metadata. `GET /v1/rag/formats` reports parser status, limits, and `ocr_verification` (`mock_tested_unverified_in_ci` when the tesseract binary is absent). CI is configured to install `tesseract-ocr` and run the real OCR smoke test, but that CI run is unverified here; treat real OCR as unverified until it passes. Layout-aware parsing, hierarchical chunking, neural embeddings, and bounding-box provenance are still future work.
- **Evaluation Bias & Failure Modes:** Prompt-only LLM judges reward verbosity and first-position order. Swapping `(A, B)` and `(B, A)` with length regularization, paired with AST static analysis and isolated subprocess execution, catches `sys.exit(0)` and `tests/` edits before traces ever enter post-training replay shards. The live judge is wired into `/v1/eval/judge` when a provider key is set; `kappa = 0.75` in `run_bench.py` is a synthetic label-vector check, not a measured live judge score. Run `benchmarks/run_live_openai_compat.py` to measure real judge agreement.
- **Storage & Distributed Swap Path:** Runs locally with zero external databases via `SQLiteTraceLedger` (WAL persistence), thread-safe in-memory `RadixPrefixRouter` + `IdempotencyOutbox`, and embedded BM25 + `HashedDenseEmbedder` / `TfidfSvdEmbedder` so any reviewer can verify the stack in seconds; production multi-replica deployments swap those interfaces directly onto **PostgreSQL + pgvector**, **Redis** (shared rate-limit / idempotency cache), and **OpenSearch / Elasticsearch** without changing gateway API contracts.
- **Honest Hardware Scope:** Gateway cascade timing comparisons use a deterministic `SimulatedLocalBackend` alongside a live ASGI + SQLite WAL throughput test. There is no full microVM isolation and no model training inside the core runtime; the Python sandbox uses AST checks plus a subprocess with POSIX `RLIMIT_CPU`/`RLIMIT_AS` limits. Optional GPU/distillation training lives only under `[project.optional-dependencies].train` and is **scaffolded / optional GPU worker (not executed in CPU CI)**. No distilled model, faster-student claim, or cost reduction is claimed unless a real training run and frozen `distill_bench.json` artifact exist. Point `benchmarks/run_live_openai_compat.py` at **Groq**, **Gemini**, **OpenRouter**, or local **Ollama/vLLM** for real provider TTFT/TPOT measurements. Live provider numbers are pending until such a run is recorded.
- **V2 Control Plane (Implemented & Tested):** Tamper-evident SHA-256 + Ed25519 audit ledger with crypto-shredding and PII-free outcome metadata (`outcome_signal`, `failure_cluster_key`); deterministic Action Firewall (shadow/enforce/kill-switch/HITL/idempotency); 4-tier ladder with calibrated sklearn router + per-org YAML/JSON profiles + budgets + loop breaker; strict point-in-time RAG (`as_of`), conflict flags, trust tiers, memory reconciliation, prefix-stable prompt assembly; scoped tenant keys, reversible PII masking, W3C `traceparent`/span latencies, online/offline lanes; OpenAI-compatible `POST /v1/chat/completions` with SSE; `scripts/replay_policy_diff.py`; `examples/governed_react_agent.py`; modality envelopes. See [docs/ROADMAP_V2.md](docs/ROADMAP_V2.md) and the distillation/promotion section below.

```text
Always-Teacher Baseline : TTFT P50=8.8ms | Cost=$0.00168
Radix-Cascade Gateway   : TTFT P50=4.63ms (-47.4%) | Cost=$0.000546 (-67.5%)
Skew Burst Queue Depth  : UncappedPinning=12 vs RadixShedding(Q_max=4)=4
Sandbox Clean/Hack      : clean_passed=True | hack_blocked=True
Judge / Eval Metrics    : winner=A (consistent=True) | kappa=0.75 (synthetic labels) | retention=0.8804
RAG Ablation (MRR@5)    : BM25=0.7200 | Dense=0.8750 | Hybrid_RRF=0.8833
Public SciFact (100q)   : BM25 MRR@10=0.8387 (R@5=0.92) | 64D-SVD=0.5933 | 1:1 RRF=0.7424
```
*(Retrieval insight: `Hybrid RRF` wins on paraphrase-heavy ops docs (`0.8833`), whereas on exact domain-terminology claims in `mteb/scifact`, unweighted `1:1` RRF with a small 64-D SVD pulls down exact lexical BM25 `0.8387`—showing why sparse-weighted fusion or pretrained embeddings are needed for technical terms.)*

</details>

---

## Quickstart & Reproducibility

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
uv run ruff check .
uv run ruff format --check .
uv run bandit -r src/ scripts/
uv run uv lock --check
uv run pytest -q
uv run python scripts/run_bench.py
uv run python benchmarks/run_agent_eval_lab.py
uv run python benchmarks/run_rag_ablation.py
uv run python benchmarks/run_public_eval.py --max-docs 600 --max-queries 100
uv run uvicorn aegis_trust.app:app --reload
```

### V2 Runtime Config (Optional)
- `AEGIS_API_KEYS`: JSON map of scoped keys, e.g. `{"key-a": {"tenant_id": "acme", "scopes": ["chat", "ingest", "query", "audit", "replay", "read_docs"]}}`. With no keys configured, explicit dev mode binds to the requested tenant (or `default`). `POST /v1/chat/completions` then forwards optional `aegis` metadata. `GET /v1/telemetry/summary` requires the `audit` scope and filters spans/summary to the key tenant; global kill-switch changes require a `global_admin` (or `*`) scope, while tenant admins can only toggle their own tenant.
- `AEGIS_ORG_PROFILES`: YAML/JSON per-tenant profile file (router type, models, cutoff, abstention floor, policy mode, budget envelope, allowed providers/regions). Minimal profile example:
  ```yaml
  profiles:
    acme:
      tenant_id: acme
      router_type: heuristic
      policy_mode: enforce
      abstention_floor: 0.35
      min_retrieval_coverage: 0.25
      allowed_providers: [custom, openrouter]
      allowed_provider_regions: [local, global]
  ```
- `AEGIS_AUDIT_ED25519_PRIVATE_KEY`: 32-byte hex/base64 Ed25519 seed or PEM for persistent signed receipts. If unset, dev/test mode uses an ephemeral key.
- `AEGIS_ROUTER_MODEL_PATH`: optional JSON trained Tier 1 router file for `router_type: sklearn_logreg` profiles. Train from audit traces with `python scripts/train_router.py --ledger aegis_audit.db --tenant acme --out router_models.json`.
- Replay-as-CI: `python scripts/replay_policy_diff.py --ledger aegis_audit.db --policy candidate.yaml` reports `safe_traces_unchanged`, `newly_blocked_count`, `newly_allowed_count`.
- Bounded ReAct client example: `python examples/governed_react_agent.py --base-url http://127.0.0.1:8000 --task "..." --max-steps 4`.
- Advanced trace export (CPU-only, PII-abort, replay mix, `as_of`-safe splits, pinned canary): `python scripts/export_distill_dataset.py --ledger aegis_audit.db --out distill.jsonl --cache-dir teacher_cache`.
- Optional training worker (scaffolded; requires GPU or `--dry-run` on CPU): `python scripts/train_student_lora.py --dataset distill.jsonl --method qlora_sft --backend auto --dry-run`; install `pip install -e ".[train]"` only on user-owned GPU compute. Kaggle template: add `--write-kaggle-notebook`. Colab OAuth adapter targets `https://colaboratory.googleapis.com/mcp` with `COLAB_OAUTH_TOKEN`; tokens are never logged or written to the audit ledger.
- Student artifact calibration/export: `python scripts/export_student_artifact.py --adapter-dir student/ --out-dir exported/ --validation-jsonl val_predictions.jsonl --merge-and-export adapter`.
- BYOM full fine-tune contract: `python scripts/ingest_byom_model.py --out-dir byom/ --model-id my-byom --base-model-id base --dataset-sha256 sha256:... --checkpoint path/to/checkpoint`.
- Frozen 3-arm distillation eval: `python scripts/bench_distillation.py --test-jsonl test.jsonl --baseline-predictions base.jsonl --candidate-predictions cand.jsonl --reference-predictions ref.jsonl --json-out distill_bench.json`. Without prediction files it logs pending and exits 0.
- Promotion gate (defaults to `shadow`; emits Promotion YAML): `python scripts/promotion_gate.py --candidate candidate.json --baseline baseline.json --replay-diff diff.json --tenant acme --out promotion.yaml`; `python scripts/promote_student.py --bench-json distill_bench.json --manifest exported/adapter_manifest.json --replay-diff diff.json --out promotion.yaml`.
- Offline self-evolution and red-team: `python scripts/evo_worker.py --ledger aegis_audit.db --out evo_plan.json`; `python scripts/redteam_fuzz.py --out redteam_report.json`. Policy thresholds live in `configs/evo_policy.yaml`.

### Zero-Cost Glass-Box Web Control Plane (`frontend/` + `render.yaml`)
- **Public site + console:** `/` is the marketing site (`/architecture`, `/security`, `/benchmarks`, `/docs`), and `/app/*` hosts the 7-view Control Plane. Frontend checks: `cd frontend && npm run typecheck && npm run lint && npm run build`.
- **Single-URL Local Preview (`uvicorn` serves the built React marketing site and 7-view console):**
  ```bash
  cd frontend && npm install && npm run build && cd ..
  uv run uvicorn aegis_trust.app:app --host 0.0.0.0 --port 8000
  # Marketing: / · /architecture · /security · /benchmarks · /docs
  # Console:   /app · /app/traces · /app/firewall · /app/rag · /app/promotions · /app/evolution · /app/providers
  # OpenAPI docs moved to /api/docs (schema remains /openapi.json)
  ```
- **Free Cloud Split (`$0/mo`):** Deploy static [`frontend/`](frontend/vercel.json) on **Vercel / Cloudflare Pages** and multi-stage [`Dockerfile`](Dockerfile) via [`render.yaml`](render.yaml) on **Render Free Tier** (automatic fallback engine activates when unkeyed or rate-limited).

### OpenAI-Compatible Live Benchmark + LLM Judge (Optional, Non-Blocking)
The live benchmark works with any OpenAI-compatible `/chat/completions` endpoint: Groq, Gemini, OpenRouter, or local Ollama/vLLM. It measures raw student, raw teacher, and the Radix-Cascade gateway on the same tasks with real SSE TTFT/TPOT, sandboxed code tests, a temporal fact check, and a position-swapped LLM judge. No provider key is required in advance. If no key or endpoint is configured, it logs that live numbers remain pending and exits without blocking.

```bash
# Gemini or OpenRouter via the key environment variable you choose:
uv run python benchmarks/run_live_openai_compat.py --provider gemini --api-key-env GEMINI_API_KEY --json-out live_gemini.json
uv run python benchmarks/run_live_openai_compat.py --provider openrouter --api-key-env OPENROUTER_API_KEY --json-out live_openrouter.json

# Local Ollama (no API key needed):
uv run python benchmarks/run_live_openai_compat.py --provider custom \
  --base-url http://127.0.0.1:11434 \
  --student-model qwen2.5:3b --teacher-model qwen2.5:14b \
  --json-out live_ollama.json

# Preview models, limits, and call count without spending quota:
uv run python benchmarks/run_live_openai_compat.py --list-providers
uv run python benchmarks/run_live_openai_compat.py --provider openrouter --dry-run
```

`/v1/eval/judge` also uses a live LLM judge automatically when `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY` (or explicit `AEGIS_JUDGE_API_KEY` + `AEGIS_JUDGE_BASE_URL` + `AEGIS_JUDGE_MODEL`) is set. Without a key, or on API failure, it falls back to the offline heuristic judge. See [`docs/FREE_API_BENCHMARKING.md`](docs/FREE_API_BENCHMARKING.md) for verified free tiers, Baseten-aligned methodology, and the distillation decision rule.

---

## Distillation, Promotion & Self-Evolution Plane (V2)

AegisTrust separates execution results from scaffolding by provenance:

| Status class | What is verified / present | What is NOT claimed |
| :--- | :--- | :--- |
| **(a) Executed CPU / offline results** | `export_distill_dataset.py` filters tainted, `untrusted_upload`, blocked, abstained, unmasked, and near-duplicate rows; writes deterministic `dataset_manifest.json` SHA-256 hashes, `as_of`-safe train/val/test splits, replay mix, separated abstain/negatives slices, read-only safety/`as_of`/abstention canary, and optional teacher cache/logprobs. `promotion_gate.py` enforces 5 checks + Pareto lock (fails closed on missing raw-secret/`as_of`/Replay-as-CI/rollback evidence), emits Promotion YAML defaulting to `decision: shadow`; advancing requires explicit approval and cannot skip `canary`, and rollback sets `kill_switch_enabled: true`. Production ledger rows now carry first-class `trust_tier`, `tainted`, `doc_id`, `topic_key` provenance, and `POST /v1/audit/outcome` plus runtime abstention/block paths call `record_outcome()`. `evo_worker.py` ignores untrusted/tainted traces, refuses to mutate protected canaries, plans cheapest-first rules -> ACE playbook deltas -> GEPA/CAPO slot -> Tier 1 retrain -> gated distillation, and rejects if `redteam_fuzz.py` finds a bypass. `bench_distillation.py` scores frozen 3-arm prediction files deterministically. `adapters`/BYOM manifests change `model_fingerprint` when dataset or weights change. | Nothing here implies a model was trained, distilled, faster, or cheaper. `117 passed, 1 skipped` is CPU/offline pytest; benchmark numbers above remain offline/simulated control-plane metrics. |
| **(b) Executed GPU / live runs** | **None recorded in this repository snapshot.** Live provider metrics and real GPU distillation require artifacts from user-owned runs (`live_*.json`, `distill_bench.json`). | No live provider TTFT/cost, no real OCR claim, no GPU-trained adapter, and no SciFact rerun are claimed here. |
| **(c) Scaffolded optional GPU / self-evolution** | `train_student_lora.py` is CPU-safe on import and supports `classic_ml`, `qlora_sft` (default), conditional `dpo`/`grpo`, completion-only loss, packing, `group_by_length`, gradient checkpointing, `paged_adamw_8bit` when available, cosine warmup, `bf16`/`fp16` T4 auto-select, `unsloth`/Liger optional fast paths, `--kd-mode hard|topk_kl` (top-k mode validates cached logprobs and exposes a `topk_kl_loss` helper; full GPU trainer loss wiring remains scaffolded), `--neftune-alpha`, resume/early stopping, Colab OAuth adapter metadata, and Kaggle 2x T4 notebook generation. `export_student_artifact.py` fits validation `calibration_temp` and supports `adapter|merged|gguf` hooks (real merge/GGUF needs optional `[train]` libs/tools). `ingest_byom_model.py` registers external `axolotl`/`DeepSpeed` full fine-tunes under the same fingerprint contract. GEPA + CAPO (`finitearth/capo`, AutoML 2025) and ACE incremental playbooks are represented as offline plan actions; CAPO racing / live GEPA execution and external BYOM training are not run in CPU CI. | No GPU package is imported by the FastAPI runtime; all training dependencies live only in `[project.optional-dependencies].train`. Vision/DeiT distillation, multi-GPU full fine-tuning inside the gateway, and autonomous agents inside the firewall are out of scope. |

Hard safety rails enforced by code and tests: `evo_worker.py` and the exporter ignore `trust_tier="untrusted_upload"` and tainted rows; the safety/`as_of`/abstention canary slice is pinned read-only in `dataset_manifest.json` and protected paths cannot be written; passing candidates auto-promote at most to `shadow` (`shadow -> canary -> enforce` requires explicit approval); detected red-team bypasses are appended to regression fixtures and force `decision: reject`.

---

## Documentation Index
- **V2 Runtime Control Plane + Distillation/Promotion/Evolution Planes (Steps 1–7, Addendum, Benchmarks, Out-of-Scope):** [`docs/ROADMAP_V2.md`](docs/ROADMAP_V2.md)
- **Agent Evaluation Lab (Reliability, Trajectories, Mutation, Formats):** [`docs/AGENT_EVAL_LAB.md`](docs/AGENT_EVAL_LAB.md)
- **Free-API Benchmarking & Distillation Decision:** [`docs/FREE_API_BENCHMARKING.md`](docs/FREE_API_BENCHMARKING.md)
- **Research Paper:** [`docs/PAPER.md`](docs/PAPER.md) · [`docs/paper.tex` (LaTeX)](docs/paper.tex)
- **Architecture Decision Records (ADRs):** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Milestone Notes:** [`001 Control Plane`](docs/lab-updates/001-v0.1-control-plane.md) · [`002 Observability & Hybrid RAG`](docs/lab-updates/002-v0.2-observability-and-rag.md)
- **Deployment Specs:** [`Dockerfile`](Dockerfile) · [`Kubernetes HPA`](infra/k8s/deployment.yaml) · [`Grafana Dashboard`](infra/grafana/aegis_dashboard.json)
