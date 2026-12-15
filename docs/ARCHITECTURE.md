# AegisTrust — Architecture & Engineering Writeup

> Detailed Architecture Decision Records (ADRs), mathematical invariants, rejected alternatives, and failure-mode analyses for the AegisTrust Control Plane.

---

## System Overview

Production LLM platforms frequently collapse under coupled infrastructure and safety failures:
1. Naive round-robin load balancing evicts shared multi-turn KV prefixes, inflating Time-To-First-Token (**TTFT**).
2. Static prompt-only guardrails leak credentials or fail open under unauthorized tool execution.
3. Single-order LLM judges suffer position bias and miss trivial test-tampering reward hacks.
4. Vector-only RAG retrieves stale, superseded system state alongside valid facts.
5. Unchecked fine-tuning or RL updates induce capability regression on core coding/reasoning tasks.

AegisTrust separates **Ingress Trust**, **Prefix-Aware Disaggregated Routing**, **Inference Observability**, **Temporal Hybrid RAG**, **Execution-Grounded Evals**, and **Continual Alignment** behind clean typed boundaries.

---

## Architecture Decision Records (ADRs)

### ADR-001: Longest-Prefix Radix Trie + `Q_max` Load Shedding (`gateway/radix_router.py`)
- **Decision:** Tokenize incoming prompts into block-aligned chunks matching paged KV blocks (`block_size=8` / `16`), index worker affinity in a thread-safe `O(chunks)` Radix Trie (`node.children.get(chunk)`), and shed traffic to the least-loaded healthy worker whenever `active_requests >= max_queue_depth`.
- **Why this over Consistent Hashing:** Consistent hashing maps `(hash % N)` uniformly across identical prefixes *without* respecting queue depth saturation or multi-turn prefix extensions, causing head-of-line queuing during long prefill bursts.
- **Why this over Global Least-Loaded:** Pure least-loaded routing ignores prefix locality and forces cold KV recomputation on every turn.
- **Invariants:** Every routed request returns `cache_hit`, `matched_prefix_tokens`, and `load_shed_fallback` for deterministic observability.

### ADR-002: Confidence-Gated Speculative Cascade + Selective Risk Calibration (`gateway/cascade.py`)
- **Decision:** Combine a heuristic complexity pre-cascade (`should_bypass_student`) with confidence-gated escalation (`SpeculativeCascadeExecutor`) and a finite-sample risk-controlled threshold calibrator (`calibrate_escalation_threshold`), paired with Pydantic constrained JSON validation (`validate_constrained_output`).
- **Why this over Always-Teacher Routing:** Unconditional teacher execution burns frontier compute on deterministic boilerplate and schema formatting, inflating median latency and per-token cost.
- **Why this over Naive Student-Only Fallback:** Without bounded `validate_constrained_output` + risk-calibrated escalation $\tau$, student hallucinations silently violate downstream tool schemas.
- **Observed Delta (Simulated Local Backend):** TTFT P50 drops **`-47.4%`** (`8.8 ms -> 4.63 ms`), cost drops **`-67.5%`** (`$0.00168 -> $0.000546`) at `0.95` KV cache hit rate, while holding Total P95 flat (`30.53 ms` vs `30.4 ms`).

### ADR-003: Dedicated Inference Observability — Prometheus + SSE Streaming + OTel OTLP (`gateway/telemetry.py`, `app.py`)
- **Decision:** Instrument every request and SSE chunk stream (`/v1/inference/stream`) with OpenTelemetry `gen_ai.*` spans and an isolated Prometheus `CollectorRegistry` exposing `/metrics` histograms (`aegis_ttft_seconds`, `aegis_tpot_seconds`, `aegis_e2e_latency_seconds`), counters (`aegis_requests_total`, `aegis_tokens_total`, `aegis_cost_usd_total`), and worker saturation gauges (`aegis_worker_queue_depth`), accompanied by a ready-to-import Grafana dashboard (`infra/grafana/aegis_dashboard.json`).
- **Why this over Application Latency Alone:** HTTP request duration hides memory-bandwidth bottlenecks during decode (`TPOT`) vs compute-bound prefill bottlenecks (`TTFT`) and obscures worker KV starvation.

### ADR-004: Temporal Hybrid RAG with Reciprocal Rank Fusion (`memory_engine/hybrid_rag.py`, `graph_memory.py`)
- **Decision:** Fuse sparse **Okapi BM25** (`k1=1.5, b=0.75`) and dense L2-normalized vector similarity (`HashedDenseEmbedder` or external `EmbeddingProvider` protocol) via **Reciprocal Rank Fusion (`k=60`)**, constrained by half-open `[valid_from, valid_to)` temporal intervals (`is_valid_at(as_of_ts)`). Store relational triples in `TemporalRelationalMemory` with graph density scoring and MCP tool handlers (`memory.put`, `memory.search`).
- **Why this over Dense-Only Vector Search:** Pure cosine search misses exact identifiers (`TCP 9443`, flags, error codes) and surfaces stale/contradictory chunks (`HTTP 8080` after superseding at `t=200.0`).
- **Empirical Result (`benchmarks/run_rag_ablation.py`):** Temporal filtering guarantees `0%` stale leaks, while Hybrid RRF elevates retrieval to `Recall@3 = 1.0000` / `MRR = 0.9375` vs Dense-only `Recall@3 = 0.8750` / `MRR = 0.8125`.

### ADR-005: Execution-Grounded Evals, Reward-Hack Detection & Swapped Judge Calibration (`eval_judge/`)
- **Decision:** Execute generated code in isolated sandboxes (`docker --network none` when available, scrubbed-env subprocess fallback), scan candidate ASTs for unsafe APIs (`scan_security_ast`), block test-tampering and zero-exit cheats (`detect_reward_hacking`), and pair structured rubric scoring (`RubricHeuristicJudge` / `OpenAICompatibleJudge`) with `A|B` + `B|A` order swapping (`position_swapped_judge`), length regularization, Cohen's $\kappa$ agreement calibration, and multi-turn `context_rot_decay` tracking.
- **Why this over Prompt-Only LLM Judges:** Prompt-only judges are vulnerable to length bias, first-position bias, and silent `sys.exit(0)` / `tests/` edits that pass naive CI checks.

### ADR-006: Non-Forgetting Continual RL Flywheel & Paired-Bootstrap Gate (`continual_rl/`)
- **Decision:** Route only verified, hack-free execution traces into stratified replay shards (`SFT`, `DPO`, `KTO`, `GRPO`, `Distillation`) and require candidate checkpoints to clear a **90% one-sided paired-bootstrap lower confidence bound (`lcb > 0`)** against both target improvements and anchor retention benchmarks before promotion.
- **Infrastructure Alignment:** Non-root UID `10001` Docker build with `HEALTHCHECK` (`Dockerfile`) matches Kubernetes `runAsNonRoot: true`, `seccompProfile: RuntimeDefault`, and `HorizontalPodAutoscaler` (`infra/k8s/deployment.yaml`), paired with encrypted S3 flywheel storage (`infra/terraform/main.tf`).
