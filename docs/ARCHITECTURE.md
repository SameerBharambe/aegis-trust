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
- **Decision:** Combine complexity heuristics, Pydantic output validation, and finite-sample `calibrate_escalation_threshold` over `student` (fast) vs `teacher` (frontier) workers. This is a route-then-escalate model cascade, not token-level speculative decoding (a draft model proposing tokens for a target model to verify).
- **Measured Result (`run_bench.py`, Simulated):** Cuts TTFT P50 by **`47.4%`** (`8.80 -> 4.63 ms`) and cost by **`67.5%`** (`$0.001680 -> $0.000546`) at `0.95` cache hit and `0.25` escalation rate.

### ADR-003: Dedicated Inference Observability (`gateway/telemetry.py`, `app.py`)
- **Decision:** Export distinct TTFT, TPOT, E2E latency histograms and live SSE `first_token` / `delta` / `done` events.
- **Why not Standard HTTP Latency Alone:** Aggregate HTTP latency conflates compute-bound prefill stalls (`TTFT`) with memory-bandwidth decode slowdowns (`TPOT`).

### ADR-004: Temporal Hybrid RAG with RRF `k=60` (`memory_engine/hybrid_rag.py`)
- **Decision:** Prune chunks outside $[t_{\text{from}}, t_{\text{to}})$ before ranking, then fuse Okapi BM25 with either zero-fit `HashedDenseEmbedder` (512-D) or corpus-fit `TfidfSvdEmbedder` via positive-only RRF (`k=60`).
- **Measured Result (`run_rag_ablation.py`):** Hybrid RRF reaches **`MRR@5 = 0.8833`** (`Recall@1 = 0.8000`) with `0` stale leaks, outperforming BM25-only (`0.7200`) and Dense-only (`0.8750`).

### ADR-005: Execution Sandbox, Anti-Tamper & Swapped Judge (`eval_judge/`)
- **Decision:** AST-scan candidate patches (`scan_security_ast`), block `tests/` edits and `sys.exit(0)` short-circuits (`detect_reward_hacking`), and swap pair ordering `(A,B)` / `(B,A)` (`position_swapped_judge`). The `cohens_kappa = 0.75` value in `run_bench.py` comes from a fixed synthetic label vector; it is not a measured live-judge agreement score. `/v1/eval/judge` uses `OpenAICompatibleJudge` when a provider key is configured and falls back to `RubricHeuristicJudge` otherwise. Live agreement is measured by `benchmarks/run_live_openai_compat.py` against deterministic tests.

### ADR-006: Multi-Method Alignment Runner & Bootstrap Anchor Gate (`continual_rl/`)
- **Decision:** Support `sft`, `dpo`, `kto`, `rloo`, `grpo`, and `distillation` configs in `train_align.py` paired with `ContinualFlywheel` replay export, requiring candidate updates to pass a 90% one-sided paired-bootstrap lower bound on both target gains (`target_lcb90 = 0.242`) and anchor retention (`anchor_lcb90 = 0.002`). The `distillation` option is response-level SFT on teacher text completions, not logit-level distillation.

### ADR-007: Process-Level Agent Evaluation Lab (`eval_judge/reliability.py`, `trajectory.py`, `mutation.py`, `code_quality.py`)
- **Decision:** Add repeated-run reliability (`pass@k`, `pass^k`), an outcome-blind trajectory process score, a Python mutation-based test-suite audit, structural checkpoint erosion metrics, and blind step prompts. Expose cheap metrics at `POST /v1/eval/reliability` and `POST /v1/eval/trajectory`; keep mutation audits offline because they run sandbox subprocesses.
- **Why:** Final-output judging hides flaky runs, wasteful trajectories, weak tests, and long-horizon code erosion. The synthetic attempt counts in `benchmarks/run_agent_eval_lab.py` are a method demo, not model results. Not yet implemented: automatic live-agent trajectory capture, privilege-separated grading, dynamic contamination control, and production trace clustering.

### ADR-008: Stdlib + Optional PDF/OCR Document Ingestion (`memory_engine/documents.py`)
- **Decision:** Add `extract_document` and `POST /v1/rag/ingest-file` for text, Markdown, HTML, CSV/TSV, DOCX, XLSX, and PPTX using the standard library. Add optional safe PDF/OCR support via the `documents` extra: `pypdf` for PDF text, `pytesseract` + `Pillow` for image OCR, and `pypdfium2` + `pytesseract` + `Pillow` for scanned PDFs (system `tesseract` binary required). Store source format, parser, page/sheet/slide counts, OCR usage, and character count in chunk metadata and return it on RAG hits.
- **Isolation and limits:** Missing optional parsers return HTTP 415 with install guidance. API PDF/OCR parsing runs in a killable subprocess with POSIX `RLIMIT_CPU` and `RLIMIT_AS` limits and a 30 s wall timeout; admission middleware holds a semaphore and reads a capped request body before JSON parsing (HTTP 429 on excess concurrency, HTTP 413 on excess body size). Serverless-safe defaults are 3 MB PDF, 3 MB image, 12M OCR pixels, and 3 MB decoded upload, keeping base64 JSON under the 4.5 MB edge ceiling; environment variables allow higher local/worker limits. The worker receives only document-limit environment variables, not provider or judge keys. Other caps: 200 PDF pages, 20 OCR pages, 30 s OCR timeout, text caps. Image pixels and PDF page dimensions are checked before load/render; Pillow decompression bombs return HTTP 413; OCR images convert to grayscale; encrypted PDFs are rejected. PDFs produce page-bounded chunks with `doc_id`, `page_number`, `valid_from`, and `valid_to` metadata. Chunking remains word-window and embeddings remain hashed/TF-IDF-SVD; no layout-aware table/figure extraction, neural reranker, page bounding boxes, or contamination checks yet. OCR is mock-tested when the tesseract binary is absent; `/v1/rag/formats` reports `ocr_verification`.

### ADR-009: V2 Local-First Runtime Control Plane (`audit_ledger.py`, `action_firewall.py`, `org_profiles.py`, `chat_proxy.py`)
- **Decision:** Keep deterministic policy outside the model loop: a SHA-256 hash-chained SQLite WAL ledger with Ed25519-signed heads/trace receipts and crypto-shreddable payloads; a strict-schema Action Firewall with taint/provenance, least-privilege scopes, HITL pauses, shadow mode, kill switch, and idempotency keys; a 4-tier ladder (Tier 0 rules -> calibrated sklearn router -> SLM -> teacher) with org profiles, budget envelopes, loop detection, and abstention verdicts; strict `as_of` temporal RAG with trust tiers and prefix-stable prompt assembly; scoped tenant keys, reversible in-memory masking, W3C `traceparent` spans, and separate online/offline lanes; and an OpenAI-compatible `/v1/chat/completions` proxy plus Replay-as-CI and a bounded ReAct client example.
- **Why:** Deterministic enforcement, classic ML routing, and explicit abstention are cheaper and more auditable than asking another LLM to police tool calls. Cross-tenant reads, replays, and docs are bound to scoped API-key tenants; raw secrets are never persisted in ledger payloads; residency allow-lists prevent disallowed provider failover.
- **Honest Scope:** No live provider benchmark has been recorded yet; `SimulatedLocalBackend` numbers are pricing simulations. No serving-engine internals, distributed multi-agent locking, dedicated GPU hosting, unofficial free-API proxy lists, terabyte graph DBs, full microVM isolation, or online weight training/distillation are built. `scripts/export_distill_dataset.py` only exports verified teacher traces to JSONL for external use. See `docs/ROADMAP_V2.md` for full invariants, benchmarks, and future multi-agent hooks.
