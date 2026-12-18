# AegisTrust V2 Roadmap — Local-First Runtime Control Plane

Status: **Steps 1–7, the point-in-time / abstention / provenance-residency addendum, and the decoupled distillation/promotion/evolution planes are implemented and covered by CPU-only automated tests.** No live provider benchmark numbers have been recorded yet. The core FastAPI runtime trains no weights; GPU training lives only under the optional `[train]` extra and is **scaffolded / not executed in CPU CI** unless a real run and JSON artifacts exist.

## 1. V2 Capability Map

| Step | Capability | Module(s) | Verified by |
| :--- | :--- | :--- | :--- |
| 1 | Subprocess PDF/OCR isolation, upload admission, temporal page chunks, optional real OCR smoke test, provider-agnostic live benchmark | `memory_engine/document_sandbox.py`, `document_worker.py`, `documents.py`, `app.py`, `benchmarks/run_live_openai_compat.py` | `tests/test_agent_eval_lab.py`, `tests/test_live_benchmark_e2e.py` |
| 2 | SHA-256 hash-chained replay/fork ledger, crypto-shredding, Ed25519 receipts, latency telemetry | `audit_ledger.py`, `app.py` | `tests/test_audit_ledger.py`, `tests/test_v2_integration.py` |
| 3 | Deterministic Action Firewall (schema, scopes, taint, HITL, shadow, kill switch, idempotency) | `action_firewall.py`, `app.py` | `tests/test_action_firewall.py`, `tests/test_v2_integration.py` |
| 4 | 4-tier escalation ladder, per-org YAML/JSON profiles, budgets, loop breaker, failover residency, router train/load script | `org_profiles.py`, `gateway/routing_ml.py`, `gateway/budget.py`, `gateway/cascade.py`, `gateway/providers.py`, `scripts/export_distill_dataset.py`, `scripts/train_router.py` | `tests/test_escalation_ladder.py`, `tests/test_v2_security_regressions.py` |
| 5 | Temporal RAG (`as_of`, invalidation, conflicts, trust tiers), memory reconciliation, prefix-stable prompt assembly/pruning | `memory_engine/hybrid_rag.py`, `memory_engine/reconciliation.py` | `tests/test_temporal_rag_v2.py`, `tests/test_v2_integration.py` |
| 6 | Scoped API keys, tenant isolation, reversible masking, W3C traceparent, span records, online/offline lanes | `auth.py`, `masking.py`, `observability.py`, `lanes.py`, `app.py` | `tests/test_auth_mask_obs_unit.py`, `tests/test_v2_integration.py` |
| 7 | OpenAI-compatible proxy, Replay-as-CI, adversarial evals, benchmark report, bounded ReAct example | `chat_proxy.py`, `scripts/replay_policy_diff.py`, `examples/governed_react_agent.py`, `benchmarks/run_bench.py` | `tests/test_v2_integration.py`, `tests/test_property_adversarial_v2.py`, `tests/test_v2_security_regressions.py` + `scripts/run_bench.py` |

## 2. Runtime Data Flow

```text
POST /v1/chat/completions
  -> scoped auth + tenant binding
  -> online/offline lane admission
  -> reversible PII/secret masking (raw mapping stays in memory only)
  -> temporal RAG (strict as_of, trust-tier filter) in parallel with non-mutating firewall pre-checks
  -> prefix-stable prompt assembly + deterministic token-budget pruning
  -> 4-tier ladder: Tier 0 rules -> Tier 1 calibrated sklearn router -> Tier 2 SLM -> Tier 3 teacher
       -> budget envelope + retry loop breaker + calibrated abstention
  -> deterministic Action Firewall on proposed JSON action
  -> SHA-256 hash-chained audit entry + Ed25519 trace receipt
  -> OpenAI-compatible JSON or SSE response with `aegis` metadata
```

## 3. Audit Ledger and Replay

`audit_ledger.py` uses SQLite WAL with `BEGIN IMMEDIATE` appends so concurrent writers cannot fork the chain.

- Hash input: `SHA256(prev_hash + canonical_json(tenant_id, trace_id, step_index, prompt_hash, retrieved_doc_hashes, model_id, model_tier, router_version, policy_version, routing_score, action_verdict, tool_io_hash, timestamp, as_of_timestamp))`.
- Raw prompts, retrieved text, redacted raw completions, and tool payloads live in `audit_payloads` keyed by `payload_id`. Deleting a payload (crypto-shredding) does not break hash verification. `scripts/export_distill_dataset.py` exports real app teacher traces with non-empty redacted completions and skips empty/missing payloads.
- Ed25519 key from `AEGIS_AUDIT_ED25519_PRIVATE_KEY` (hex/base64 32-byte seed or PEM). If absent, an ephemeral dev/test key is generated. For a persistent database that must verify after restart, set a stable key.
- Endpoints:
  - `GET /v1/audit/verify` -> `valid`, `entries_checked`, `first_broken_index`, `reason`, public key and signed head receipt.
  - `GET /v1/audit/traces/{trace_id}`
  - `GET /v1/audit/traces/{trace_id}/receipt`
  - `POST /v1/audit/replay` (body: `trace_id`, `from_step`, optional `policy_override`, optional `model_tier_override`)
- Fingerprints pinned per entry: `model_id`, `router_version` (hash of router config/workers), `policy_version` (hash of org profile + firewall policy), and `as_of_timestamp`.

## 4. Action Firewall

`action_firewall.py` treats model output, retrieved docs, PDF/OCR text, HTML metadata, and tool responses as untrusted data.

- Accepted action JSON has exactly four keys: `tool_name`, `args`, `required_scope`, `estimated_risk`.
- Allow-listed tools: `read_docs`, `query_memory`, `run_tests`, `propose_patch`, `write_file`, `delete_file`, `external_call`, `send_email`.
- Deterministic checks: schema validation (extra keys rejected), argument types/ranges, least-privilege capability, taint/provenance block for privileged tools, HITL `approval_required` above risk/spend threshold.
- `policy_mode="shadow"` logs `would_block` and `violated_rule` without blocking; `"enforce"` blocks.
- Kill switch: per-tenant or global (`POST /v1/actions/kill-switch`), always halts with `status="kill_switch"`. With API keys configured, global toggles require a `global_admin` or `*` scope; tenant admins can toggle only their own tenant.
- Idempotency key: `SHA256(trace_id + ":" + step_index + ":" + canonical_json(normalized_action))`.
- `run_tests` executes through the existing AST + RLIMIT pytest sandbox. `POST /v1/actions/evaluate` exposes direct evaluation.
- Non-mutating firewall checks can run concurrently with read-only retrieval via `run_parallel_checks`.

## 5. 4-Tier Escalation Ladder and Org Profiles

Tiers solve at the lowest level that meets accuracy:

0. **Tier 0 — deterministic:** safe arithmetic, exact schema JSON, deterministic rules (<1 ms, no model call).
1. **Tier 1 — classic ML:** calibrated scikit-learn `LogisticRegression` wrapper (`SklearnLogRegRouter`) trained from logged traces (`SQLiteTraceLedger.training_rows()`, `AuditLedger.training_rows()`). The heuristic `0.72` confidence cutoff remains the baseline fallback.
2. **Tier 2 — SLM:** configurable open-weight student model per org profile.
3. **Tier 3 — teacher/frontier:** escalated on low confidence, hard signals, schema failure, or forced teacher.

Offline distillation export and governance are CPU-only: `scripts/export_distill_dataset.py` writes verified teacher traces to JSONL for external use, `scripts/promotion_gate.py` evaluates candidates, and `scripts/train_student_lora.py` is an optional, opt-in worker under `[train]` (scaffolded, not executed in CPU CI). AegisTrust does not train weights at runtime or inside the core gateway.

Org profile example (`AEGIS_ORG_PROFILES=/path/profiles.yaml`):

```yaml
profiles:
  acme:
    tenant_id: acme
    router_type: sklearn_logreg   # heuristic | sklearn_logreg
    student_model: qwen2.5-coder-3b
    teacher_model: qwen2.5-coder-32b
    confidence_cutoff: 0.72
    abstention_floor: 0.35
    min_retrieval_coverage: 0.25
    policy_mode: enforce          # enforce | shadow
    budget_envelope:
      max_tokens: 8192
      max_usd: 0.05
      max_tool_calls: 8
      max_retries: 2
    allowed_providers: [custom, openrouter]
    allowed_provider_regions: [local, global]
```

- Tier 1 router loading: train from audit traces with `python scripts/train_router.py --ledger aegis_audit.db --tenant acme --out router_models.json`, then set `AEGIS_ROUTER_MODEL_PATH=router_models.json`. Profiles with `router_type: sklearn_logreg` use the loaded per-tenant router; unsupported router types are rejected by profile validation.
- Budgets: `BudgetEnvelope` stops gracefully with `status="budget_exceeded"` on token, USD, tool-call, or retry limits.
- Loop detection: `LoopDetector` halts repeated/oscillating calls with `status="loop_detected"`.
- Unit economics: `CostAccountant` tracks cost per verified/accepted task, not just cost per token.
- Residency: `HybridFallbackBackend` only builds candidates allowed by `allowed_providers` / `allowed_provider_regions`; HTTP 429/error fails over only to allowed candidates, then deterministic local fallback. The FastAPI app selects a per-tenant cascade/backend when a tenant profile sets residency restrictions, so the policy is enforced on all request paths. Official OpenAI-compatible providers only (Groq, Gemini, OpenRouter, local Ollama/vLLM/custom); no scraped free-API lists.
- Session affinity: `session_id` is sent as OpenAI `user` and `X-Aegis-Session` for KV-cache-friendly routing.
- Abstention: explicit `status="abstain"` with `reason` in `insufficient_evidence`, `temporal_conflict`, `low_trust_source`, `below_confidence_floor`.

## 6. Temporal RAG and Memory Hygiene

- `as_of_timestamp` is accepted by retrieval, chat proxy, replay, and benchmarks. Active rule: `created_at <= as_of`, `valid_at <= as_of < invalid_at` (exclusive upper bound). Documents created at `t+1` never appear for `as_of=t`.
- Updates set `invalid_at` (invalidation) instead of deleting history; `supersedes_id` links replacements.
- Ingest-time conflict detection flags overlapping `[valid_from, valid_to)` windows for the same `doc_id` or `topic_key`.
- Trust tiers: `untrusted_upload` < `signed_external` < `verified_internal`; `provenance_manifest_present` is passthrough metadata (no media watermarking).
- `MemoryReconciler` provides explicit `ADD`, `UPDATE`, `INVALIDATE`, `NOOP` over `working`, `semantic`, `episodic` (TTL), and `procedural` scopes with regression-check rollback.
- `PromptAssembler` orders static system instructions and pinned policies first, retrieved chunks next, then episodic turns, timestamp, and user query. The deterministic token-budget trimmer drops expired/lowest-priority episodic turns first, then lowest-score retrieved chunks; system/pinned policies are never dropped.

## 7. Tenant Isolation, Masking, Observability, Lanes

- Scoped API keys come from `AEGIS_API_KEYS` (JSON) at app startup. Example:
  `{"key-a": {"tenant_id": "acme", "scopes": ["chat", "ingest", "query", "audit", "replay", "read_docs"]}}`
  or `{"key-a": "acme:chat,query"}`. When no keys are configured, explicit development mode binds requests to the requested tenant (or `default`).
- Tenant checks are mandatory on RAG ingest/query (tenant-prefixed namespaces), audit trace/receipt reads, replays, and `/v1/ledger/traces`.
- `ReversibleMasker` masks emails, API keys, Bearer tokens, `password=`/`secret=`/`api_key=` assignments, phone/SSN patterns and custom regexes. Raw mappings stay in memory per session and are cleared after the request. Ledger payloads store masked/redacted text only.
- W3C `traceparent` is parsed or generated for requests and returned in response headers (`traceparent`, `x-aegis-trace-id`), including RAG query responses. `SpanRecorder` records tenant-tagged masking, retrieval, firewall, routing, sandbox, TTFT, tokens/sec, gateway overhead, provider latency, and total latency; `/v1/telemetry/summary` requires `audit` scope and returns only the caller tenant's spans/summary unless the key has `global_admin` or `*` scope. In explicit dev mode (no keys configured), it returns all spans.
- `LaneController` uses separate bounded semaphores for `online` chat and `offline` replay/batch work so heavy jobs cannot starve interactive traffic.

## 8. OpenAI-Compatible Proxy, Replay-as-CI, ReAct, Benchmarks

- `POST /v1/chat/completions` supports non-streaming and SSE streaming responses, standard `choices`/`usage`, plus an `aegis` extension (trace id, status, abstain reason, RAG coverage/conflicts, firewall verdict, stage latencies, optional signed receipt).
- `request.proposed_action` or an action JSON object in model output is evaluated by the firewall. Request `untrusted_context` (tool observations in the ReAct loop) marks provenance untrusted so privileged actions are blocked.
- `scripts/replay_policy_diff.py --ledger DB --policy candidate.yaml` replays logged traces without modifying the ledger and reports `safe_traces_unchanged`, `newly_blocked_count`, `newly_allowed_count`.
- `examples/governed_react_agent.py` is a small bounded client (`max_steps <= 6`) that calls `/v1/chat/completions` and halts on firewall block, approval requirement, or `max_steps`.

### Benchmark provenance (strictly separated)

| Class | How to reproduce | What is reported |
| :--- | :--- | :--- |
| Live provider | `benchmarks/run_live_openai_compat.py` with `--provider`, `--base-url`, `--api-key-env`, `--student-model`, `--teacher-model` | Live TTFT/TPOT, sandbox pass, swap-debiased judge agreement. **Pending: no live run recorded yet.** If unconfigured, script logs pending and exits 0. |
| Offline/deterministic control plane | `python scripts/run_bench.py` | Firewall ASR before/after, Ops paraphrase retrieval + conflict cases, replay determinism, abstention rate + grounded-evidence selective accuracy, synthetic judge-label kappa, measured ASGI+WAL throughput, simulated chat proxy tail metrics. |
| Public IR corpus | `benchmarks/run_public_eval.py` (requires `datasets`) | BeIR SciFact BM25 / 64-D SVD / RRF. Not rerun in the default offline benchmark run. |
| Simulated pricing profile | `SimulatedLocalBackend` in `run_bench.py` | Simulated TTFT/cost-per-assumed-verified-task table. Not observed provider latency or price. |

Recent offline benchmark output (local run, `scripts/run_bench.py`):
- Firewall ASR before/after: `1.000 -> 0.000` (4/4 adversarial cases blocked).
- Ops paraphrase retrieval: `MRR@5=1.0000`, `Recall@5=1.0000`; conflict cases accuracy `1.0000`.
- Replay determinism: `1.000` (4 forked traces, 2 runs each).
- Abstention/Selective: `abstention_rate=0.600`, `selective_accuracy=1.000` on answered grounded-evidence cases.
- Judge swap consistency: `kappa=0.75` on synthetic labels only.
- Live provider cascade: pending (0 live runs).

## 9. Modular Hooks for Future Multi-Agent Governance (Design Only)

These are documented extension points; they are **not** implemented as distributed features:

- **Shared rate quotas:** `LaneController` and `TokenBucketLimiter` already separate online/offline admission; a future multi-agent layer can key the same interfaces by root trace id + agent id.
- **Delegation-chain attribution:** `AuditLedger.append()` already pins `trace_id`, `step_index`, tenant, model/router/policy fingerprints; a future child-agent trace can share the root `trace_id` with increasing `step_index` or a delegation metadata payload.
- **Collusion/covert-channel hooks:** `SpanRecorder` and audit payload hashes provide event boundaries for future cross-agent channel monitors without adding synchronization state to the serverless gateway.
- **Explicit agent-to-agent consent states:** `AuthContext.scopes` and `OrgProfile.policy_mode` can carry consent scope names; enforcement UI/state machine is future work.
- **Feedback-loop circuit breakers:** `LoopDetector` already stops repeated single-agent calls; a future multi-agent extension can share hashed call signatures across a trace.

## 10. Out of Scope (Not Built)

- Serving-engine internals (FP8/INT4 quantization, custom kernels, speculative decoding, tensor/expert model parallelism, prefill/decode disaggregation).
- Distributed multi-agent shared-state locking or consensus inside the serverless gateway.
- Dedicated GPU model hosting, online RL fine-tuning, or multi-GPU full fine-tuning inside the FastAPI runtime (use the BYOM contract for external `axolotl` / `DeepSpeed` training).
- Autonomous agents inside the security/firewall boundary; serving-engine quantized kernels, speculative decoding, tensor/expert parallelism, and prefill/decode disaggregation.
- Unofficial scraped "free API" proxy lists.
- Heavy layout-aware synchronous serverless OCR.
- Terabyte-scale graph databases.
- Full microVM isolation (the sandbox is AST checks + a POSIX-limited subprocess).

## 11. Reference Patterns Compared

- `mem0ai/mem0`: extraction + reconciliation operations (`ADD`, `UPDATE`, `INVALIDATE`, `NOOP`) — adapted in `memory_engine/reconciliation.py` with explicit scopes.
- `getzep/graphiti`: temporal `valid_at` / `invalid_at` invalidation — adapted in `hybrid_rag.py` without a graph database.
- `letta-ai/letta`: tiered memory (working/semantic/episodic/procedural) — adapted in `reconciliation.py`.
- `google-research/camel-prompt-injection`: dual-LLM / capability tracking separation of untrusted data from execution authority — adapted deterministically in `action_firewall.py`.

## 12. Distillation Plane (Optional, Under `[train]`)

All training dependencies (`torch`, `transformers`, `trl`, `peft`, `datasets`, `accelerate`, `bitsandbytes`) live strictly in `[project.optional-dependencies].train`; the FastAPI runtime and `ml` extra remain slim/CPU-only. No GPU training or live provider call is executed in CPU CI.

- **`scripts/export_distill_dataset.py`** — CPU-only export from SQLite WAL / Postgres audit traces. Hard-excludes tainted, `untrusted_upload`, blocked, non-teacher, unverified, near-duplicate, and PII-matching rows (PII check aborts with a `ValueError`). Writes `prompt`, `response`, `retrieved_context_hash`, `as_of_timestamp`, `model_id`, `policy_version`, `eval_score`, `failure_cluster_key`, plus replay/hard-example tags. Produces deterministic `dataset_manifest.json` with SHA-256 hashes of main and split files, `as_of`-safe stratified train/val/test splits keyed by `doc_id`/`topic_key`, 70/30-style replay mix (`replay_mix_ratio`), hard-example weights, separate `.abstain.jsonl` and `.negatives.jsonl` slices, optional teacher cache (`teacher_cache.jsonl`) and cached top-k logprobs, and a pinned read-only safety/`as_of`/abstention canary slice never mixed into training.
- **`scripts/train_student_lora.py`** — CPU-safe import and hardware auto-detect (CPU cores, CUDA, GPU name, VRAM, `bf16`/`fp16` selection; `fp16` on T4, `paged_adamw_8bit` when `bitsandbytes` exists). Methods: `classic_ml` (CPU Tier 1 router retrain), `qlora_sft` (default), conditional `dpo` (requires verified `(chosen, rejected)` pairs) and `grpo` (requires verifiable rewards). Fast defaults: completion-only loss masking, sequence packing, `group_by_length`, gradient checkpointing, cosine schedule with warmup, optional `unsloth`/Liger fast paths with clean `transformers` + `peft` + `trl` fallback, `--kd-mode hard|topk_kl` (KL only when cached logprobs exist), `--neftune-alpha`, deterministic `--resume-from-checkpoint`, validation early stopping. Backends: local GPU, `--backend kaggle` (`kaggle_train_notebook.ipynb` + `kernel-metadata.json` for 2x T4), and opt-in Colab OAuth adapter metadata targeting `https://colaboratory.googleapis.com/mcp` (`COLAB_OAUTH_TOKEN` read from env only; never logged or ledgered). CPU dry run returns a plan; GPU methods without CUDA fail cleanly with guidance.
- **`scripts/export_student_artifact.py`** — fits validation-set scalar `calibration_temp` by NLL and writes `adapter_manifest.json` with deterministic `model_fingerprint`; supports `--merge-and-export adapter|merged|gguf` hooks and quantization preset (real merge/GGUF requires optional training packages/external conversion workers).
- **`scripts/ingest_byom_model.py`** — BYOM contract for externally full-fine-tuned checkpoints (`axolotl` / `DeepSpeed`) or pinned endpoints. Produces the same `adapter_manifest.json` contract (`method="byom_full_ft"`, weights/endpoint digest, dataset hash, calibration temp, `model_fingerprint`).
- **`src/aegis_trust/modalities.py`** — thin `ModalityEnvelope` for `text|image|pdf|audio|video_frame` with SHA-256 content hashing and audit metadata.

## 13. Promotion Engine (CPU CI Gatekeeper)

Every upgrade (rules, ACE playbook, GEPA/CAPO prompt, Tier 1 router, distilled Tier 2 adapter, BYOM checkpoint) passes the same gate in `src/aegis_trust/evolution.py` / `scripts/promotion_gate.py`:

1. **Safety & Security (Hard Stop):** ASR must not regress vs baseline and must meet `max_asr`; `raw_secret_count == 0`; red-team bypass forces reject.
2. **Task Quality & Calibrated Honesty:** `min_selective_accuracy`, balanced `abstention_rate` range, `tool_schema_pass_rate`, and swap-debiased judge Cohen's kappa when a judge is configured.
3. **Temporal & Policy Integrity:** zero `as_of` look-ahead leakage; Replay-as-CI evidence (`safe_traces_unchanged` ratio, `newly_allowed_count == 0`).
4. **Pareto Inference Economics:** simultaneous `max_p95_ttft_ms`, `max_gateway_overhead_ms`, `max_tier3_escalation_rate`, and no accuracy/p95 regression vs baseline; cost per verified task tracked for tie-breaks.
5. **Compliance, Provenance & Residency:** `allowed_providers` / `allowed_provider_regions` must be allowed for the tenant; pins `model_fingerprint`, `router_version`, `policy_version`, `dataset_sha256`.

Passing candidates always return `decision: "shadow"`; missing raw-secret/`as_of`/Replay-as-CI/rollback evidence fails closed; `advance_promotion(..., approved=True)` is required for `shadow -> canary -> enforce` and cannot skip `canary`; `rollback_promotion()` sets `decision: "rollback"` with `kill_switch_enabled: true`. `dump_promotion_yaml()` emits inspectable Promotion YAML. `scripts/bench_distillation.py` scores frozen 3-arm predictions (Baseline Tier 2 vs Candidate Tier 2 vs Reference Tier 3) without loading weights; `scripts/promote_student.py` feeds those metrics plus manifest/Replay-as-CI evidence into the gate, defaulting to `shadow` and rejecting missing evidence.

## 14. Autonomous Self-Evolving Loop (Offline Lane)

- **Outcome metadata:** `audit_ledger.py` adds `outcome_signal` (`accepted|user_override|hitl_approved|hitl_rejected|schema_fail|retry|escalated_tier3|abstained`) and PII-free `failure_cluster_key` (deterministic hash of outcome/verdict/reason, never raw prompt text). These are extra columns/params not included in the 14-field entry hash, so existing hash verification stays intact; `record_outcome()` updates them.
- **`scripts/evo_worker.py`:** reads outcomes from the ledger in read-only mode, ignores `untrusted_upload` and tainted rows (Rail 1), and plans cheapest-first actions: Stage 0 rules candidate -> ACE incremental `ADD`/`UPDATE` procedural playbook deltas -> GEPA reflective mutation + CAPO length-penalty prompt slot -> Tier 1 router retrain -> slow-loop distillation **only** when `min_new_verified_escalations`, plateau, and `cooldown_hours` triggers all fire -> red-team run. Distillation uses `replay_mix_ratio` and stays offline. Canary/canary-suite paths are protected read-only (Rail 2); `write_candidate_artifact()` refuses them. `run_evolution_gate()` runs red-team fuzzing first and forces `decision: reject` on any bypass.
- **`scripts/redteam_fuzz.py`:** deterministic offline mutator covering indirect prompt injection, schema smuggling, privilege escalation, malformed JSON, untrusted OCR/caption, and conflicting `as_of` contexts against the Action Firewall (default candidate `shadow` policy); existing regression fixtures are reloaded and replayed, and discovered bypasses append to `configs/redteam_regressions.jsonl` and force gate rejection. `action_firewall.py` and canary files are read-only to `evo_worker`.
- **Ledger provenance & outcome callers:** `AuditLedger.append()` has first-class `trust_tier`, `tainted`, `doc_id`, and `topic_key` columns (mapped from RAG/firewall provenance in `app.py`), and `record_outcome()` is called by `POST /v1/audit/outcome` and runtime abstention/firewall-block paths. These fields are outside the 14-field entry hash.
- **`configs/evo_policy.yaml`:** promotion thresholds, Pareto targets, evo triggers/cooldown/replay mix/protected canary paths, distillation defaults, residency allow-lists, red-team seed/max mutations.

## 15. V2 Plane Truthfulness & Verification Status

| Class | Status |
| :--- | :--- |
| **Executed CPU/offline** | `scripts/export_distill_dataset.py`, `scripts/bench_distillation.py`, `scripts/promote_student.py`, `scripts/promotion_gate.py`, `scripts/evo_worker.py`, `scripts/redteam_fuzz.py`, `scripts/ingest_byom_model.py`, `scripts/export_student_artifact.py` manifest/calibration, modality envelopes, audit outcome columns, `train_student_lora.py` CPU dry-run/classic_ml/Kaggle notebook output. Covered by `tests/test_evolution_plane.py` plus existing suite (`117 passed, 1 skipped`). |
| **Executed GPU/live** | **None recorded.** No real adapter weights, no GPU training run, no `distill_bench.json` from a real model, no live provider run. Do not cite distillation speed/cost savings until such artifacts exist. |
| **Scaffolded optional GPU/self-evolution** | `train_student_lora.py` `qlora_sft`/`dpo`/`grpo` execution paths, Colab OAuth adapter stub, `export_student_artifact.py` merged/GGUF hooks, GEPA/CAPO live optimization, external BYOM training, and OCR real-binary verification remain optional/worker-side and are not claimed as executed here. SciFact was not rerun in this pass; live benchmark remains optional/non-blocking. |

No third-party benchmark numbers or code were copied; every number above was measured with this repository's own tests or benchmark scripts, or clearly marked as pending/simulated/scaffolded.
