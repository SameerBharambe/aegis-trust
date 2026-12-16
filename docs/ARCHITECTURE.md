# AegisTrust — Architecture & Engineering Decisions (HLD / LLD / ADRs)

> Structured High-Level Design, Low-Level Component Contracts, and Architecture Decision Records explaining why each mechanism was chosen and what alternatives were rejected.

---

## 1. High-Level Design (HLD)

AegisTrust splits LLM operations into an **Online Serving Plane** and an **Offline Verification & Alignment Plane**:
- **Online Plane:** `TrustPolicyGuard` $\to$ `RadixPrefixRouter` $\to$ `SpeculativeCascadeExecutor` $\to$ `TelemetryCollector` (`/metrics` + SSE `/v1/inference/stream`).
- **Offline Plane:** `HybridRAGPipeline` + `TemporalRelationalMemory` $\to$ `run_in_sandbox` + `position_swapped_judge` $\to$ `ContinualFlywheel` (90% paired-bootstrap promotion gate).

---

## 2. Low-Level Design (LLD)

- **State, Persistence & Concurrency:** `RadixPrefixRouter` and `HybridRAGPipeline` guard mutable state with `threading.RLock()`. Durable trace auditability runs on `SQLiteTraceLedger` (`gateway/ledger.py`) using `PRAGMA journal_mode=WAL` and parameterized queries (`:memory:` in quick local runs or a disk path in production containers), preserving trace manifests across restarts without pulling in heavy external services. Multi-replica cluster deployments swap these clean interfaces directly onto **PostgreSQL + pgvector** (metadata + vector persistence), **Redis** (cross-pod token bucket & idempotency state), and **OpenSearch / Elasticsearch** (distributed hybrid search).
- **Input & Output Guardrails:** `TrustPolicyGuard` scans inputs for PII (`[REDACTED_EMAIL]`, `[REDACTED_API_KEY]`, SSN, phone), RBAC tool allowlists, and unsafe shell instructions (`rm -rf /`, `DROP TABLE`) before routing. Model responses pass through `validate_constrained_output` (strict Pydantic JSON schema verification), `scan_security_ast` (blocks `eval`, `exec`, `pickle.loads`, `subprocess`), and `detect_reward_hacking` (blocks `tests/` modifications and `sys.exit(0)` short-circuits).
- **Observability Contract:** Isolated Prometheus `CollectorRegistry` exports `aegis_ttft_seconds`, `aegis_tpot_seconds`, `aegis_e2e_latency_seconds`, token/cost counters, and worker queue depth gauges alongside Grafana dashboard JSON (`infra/grafana/aegis_dashboard.json`).

---

## 3. Architecture Decision Records (ADRs)

### ADR-001: Longest-Prefix Radix Trie + `Q_max` Load Shedding (`gateway/radix_router.py`)
- **Decision:** Chunk prompts into block-aligned slices (`block_size=8`) and route to warm prefix workers while capping queue saturation (`active_requests < max_queue_depth`), shedding overflow to the least-loaded healthy worker.
- **Why not Consistent Hashing:** Consistent hashing blindly pins identical prefixes onto one worker, spiking queue depth (`12` vs `4` under burst skew in `run_bench.py`).
- **Why not Pure Least-Loaded:** Least-loaded routing ignores prefix locality and wastes GPU prefill work on every turn.

### ADR-002: Risk-Calibrated Speculative Cascade (`gateway/cascade.py`)
- **Decision:** Combine complexity heuristics, Pydantic output validation, and finite-sample `calibrate_escalation_threshold` over `student` (fast) vs `teacher` (frontier) workers.
- **Measured Result (`run_bench.py`, Simulated):** Cuts TTFT P50 by **`47.4%`** (`8.80 -> 4.63 ms`) and cost by **`67.5%`** (`$0.001680 -> $0.000546`) at `0.95` cache hit and `0.25` escalation rate.

### ADR-003: Dedicated Inference Observability (`gateway/telemetry.py`, `app.py`)
- **Decision:** Export distinct TTFT, TPOT, E2E latency histograms and live SSE `first_token` / `delta` / `done` events.
- **Why not Standard HTTP Latency Alone:** Aggregate HTTP latency conflates compute-bound prefill stalls (`TTFT`) with memory-bandwidth decode slowdowns (`TPOT`).

### ADR-004: Temporal Hybrid RAG with RRF `k=60` (`memory_engine/hybrid_rag.py`)
- **Decision:** Prune chunks outside $[t_{\text{from}}, t_{\text{to}})$ before ranking, then fuse Okapi BM25 with either zero-fit `HashedDenseEmbedder` (512-D) or corpus-fit `TfidfSvdEmbedder` via positive-only RRF (`k=60`).
- **Measured Result (`run_rag_ablation.py`):** Hybrid RRF reaches **`MRR@5 = 0.8833`** (`Recall@1 = 0.8000`) with `0` stale leaks, outperforming BM25-only (`0.7200`) and Dense-only (`0.8750`).

### ADR-005: Execution Sandbox, Anti-Tamper & Swapped Judge (`eval_judge/`)
- **Decision:** AST-scan candidate patches (`scan_security_ast`), block `tests/` edits and `sys.exit(0)` short-circuits (`detect_reward_hacking`), and swap pair ordering `(A,B)` / `(B,A)` (`position_swapped_judge`, `cohens_kappa = 0.75`).

### ADR-006: Multi-Method Alignment Runner & Bootstrap Anchor Gate (`continual_rl/`)
- **Decision:** Support `sft`, `dpo`, `kto`, `rloo`, `grpo`, and `distillation` configs in `train_align.py` paired with `ContinualFlywheel` replay export, requiring candidate updates to pass a 90% one-sided paired-bootstrap lower bound on both target gains (`target_lcb90 = 0.242`) and anchor retention (`anchor_lcb90 = 0.002`).
