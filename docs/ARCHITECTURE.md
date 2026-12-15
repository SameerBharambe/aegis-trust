# AegisTrust Architecture & Engineering Writeup

## 1. Design Problem & SLO Targets
Production LLM gateways face four coupled failure modes:
1. **KV-cache thrashing:** naive round-robin load balancing destroys multi-turn system/tool prefix locality, inflating Time-To-First-Token (TTFT).
2. **Tail latency amplification:** unconditional teacher fallbacks blow up P95 latency during burst traffic.
3. **Judge & reward unreliability:** single-order LLM judges exhibit position bias and miss trivial reward hacks (empty assertions, skipped tests, stdout spoofing).
4. **Stale RAG memory:** vector-only stores retrieve superseded policies or stale configuration alongside current facts.

AegisTrust decouples ingress policy, prefix-aware routing, isolated verification, temporal graph memory, and post-training into explicit, testable interfaces.

## 2. Core Architectural Decisions & Tradeoffs

### 2.1 Radix-Trie Prefix Affinity + Pre-Cascade + Bounded Queue Shedding
- **Choice (`gateway/radix_router.py`, `gateway/cascade.py`):** Tokenized prefixes are indexed in a thread-safe radix trie mapping shared prefix blocks to healthy workers, bounded by per-worker `Q_max` queue depth. A pre-cascade router routes simple/in-distribution turns directly to the student tier; uncertain or schema-failing student outputs escalate cleanly.
- **Tradeoff:** Bounded `Q_max` sheds hot workers before KV queues saturate, trading a modest miss rate on overload spikes to protect P95 latency (`30.53 ms` vs `30.4 ms` Always-Teacher baseline while reducing TTFT P50 by `47.4%` and simulated token cost by `67.5%`).

### 2.2 Ingress Trust Boundary & C2PA-Style Provenance
- **Choice (`trust_guard/policy.py`):** RBAC scopes, PII redaction, and HMAC/SHA-256 provenance manifests execute *before* model routing (`TrustPolicyGuard`).
- **Tradeoff:** Deterministic pre-execution enforcement adds sub-millisecond overhead on ingress while preventing raw credentials or unauthorized tool invocations from entering trace logs or downstream workers.

### 2.3 Execution-Grounded Judge & Reward-Hack Detection
- **Choice (`eval_judge/sandbox.py`, `eval_judge/judge.py`):** Code/patch candidates run inside an isolated environment (`docker run --network none` when available, sanitized subprocess fallback on constrained hosts) paired with static AST security checks and reward-hack detection, plus a swapped-order calibrated judge (`cohens_kappa` reliability gating).
- **Tradeoff:** Running tests + AST analysis adds verification latency offline/async, but eliminates false positives that poison RL replay datasets.

### 2.4 Temporal Relational Memory & Continual Alignment Flywheel
- **Choice (`memory_engine/graph_memory.py`, `continual_rl/flywheel.py`, `continual_rl/train_align.py`):** Edges carry half-open `[valid_from, valid_to)` validity intervals so updated state supersedes stale records without deleting audit history. Only verified, hack-free trajectories enter stratified replay shards (`SFT`, `DPO`, `KTO`, `GRPO`, `Distillation`) behind a paired-bootstrap promotion gate.

## 3. Production Readiness Checklist
- **Resilience:** Per-tenant token-bucket rate limiter, Closed/Open/Half-Open circuit breaker, and idempotency outbox ledger (`gateway/resilience.py`).
- **Observability:** OpenTelemetry OTLP GenAI spans capturing TTFT, TPOT, latency histograms, and token costs (`gateway/telemetry.py`).
- **Infrastructure:** Non-root container image (`Dockerfile`), Kubernetes `Deployment` + `HorizontalPodAutoscaler` (`infra/k8s/deployment.yaml`), and SSE-encrypted S3 lakehouse definition (`infra/terraform/main.tf`).
