# AegisTrust: Prefix-Aware LLM Routing, Temporal Hybrid RAG, and Calibration-Gated Alignment

**Author:** Sameer Satish Bharambe  
**License:** All Rights Reserved (Source-Available Evaluation Only)  
**Source & Benchmarks:** [`src/aegis_trust/`](../src/aegis_trust/) · [`benchmarks/`](../benchmarks/) · [`LaTeX Source (paper.tex)`](paper.tex)

---

## Abstract

Multi-turn AI applications lose speed and reliability in four places: standard round-robin routers destroy warm prompt caches across turns, outdated documents remain searchable after updates, naive automated evaluators fall for verbosity or test-tampering hacks, and unchecked fine-tuning regresses existing skills. **AegisTrust** resolves all four inside a unified, typed control plane combining an $O(k)$ radix-trie prefix router with bounded queue-depth shedding ($Q_{\max}$), Prometheus and OpenTelemetry GenAI inference observability over SSE, temporal Okapi BM25 + 512-D dense RAG fused via Reciprocal Rank Fusion (RRF), an isolated AST/pytest sandbox, dual-order rubric judging, and a paired-bootstrap alignment gate. In deterministic simulated serving benchmarks, prefix-aware cascading cuts TTFT P50 by `47.4%` (`8.80 ms -> 4.63 ms`) and simulated token cost by `67.5%`, limits skewed burst worker queues by `3x` (`12 -> 4`), and reaches `MRR@5 = 0.8833` in Hybrid RAG with zero stale-fact leakage.

---

## 1. Plain-English Overview & System Design

Instead of letting a single proxy mix online serving with offline training side effects, AegisTrust separates two decoupled loops linked by a shared `trace_id` and tamper-evident HMAC logs:
- **Online Serving Path:** Redacts credentials (`TrustPolicyGuard`), keeps repeat prompts warm on cached GPUs (`RadixPrefixRouter`), streams tokens over SSE (`/v1/inference/stream`), and escalates uncertain outputs to a teacher model (`SpeculativeCascadeExecutor`).
- **Offline Verification & Learning Path:** Executes AI-written code in a sandbox (`run_in_sandbox`), neutralizes judge position bias (`position_swapped_judge`), and blocks fine-tuning updates unless anchor tasks remain intact (`ContinualFlywheel`).

---

## 2. Architecture & Mathematical Formulations

### 2.1 Longest-Prefix KV Affinity & Queue-Depth Shedding
*In plain terms: keep repeat conversations sticky to the same warm GPU worker until its queue reaches $Q_{\max}$, then cleanly spill overflow requests to the least-busy worker instead of creating a traffic jam.*

Partition prompt $P$ into word-block chunks $(b_1, b_2, \dots, b_m)$ of size $B = 8$. Each edge in `RadixPrefixRouter` resolves in $O(1)$ hash time. Let $q_w$ denote active requests on worker $w$:

$$\text{worker}^*(P) = \begin{cases} \text{first } w \in \text{affinity}(v^*) \text{ with } q_w < Q_{\max}, & \text{if warm capacity exists,} \\ \arg\min_{w \in \mathcal{W}_{\text{tier}}} (q_w, \text{total\_routed}_w), & \text{otherwise (load shed).} \end{cases}$$

### 2.2 Selective Cascade & Risk Calibration
*In plain terms: let the fast, cheap student model handle easy requests and automatically learn the minimum confidence cutoff $\tau$ needed to keep mistakes below an error budget $\alpha_{\max}$.*

A request runs on the student tier (`student-1` / `student-2`) unless complexity bypass rules fire, constrained Pydantic validation fails, or confidence drops below threshold $\tau$. Over calibration confidences $c_i$ and correctness labels $y_i \in \{0, 1\}$, `calibrate_escalation_threshold` chooses the smallest $\tau$ satisfying:

$$\widehat{R}(\tau) = 1 - \frac{\sum_{i: c_i \ge \tau} y_i}{|\{i : c_i \ge \tau\}|} \le \alpha_{\max}.$$

### 2.3 Dedicated Inference Observability (Prometheus + SSE)
Standard web server metrics only log total HTTP response time. `TelemetryCollector` explicitly separates **Time-To-First-Token (TTFT)** (prompt prefill bottleneck), **Time-Per-Output-Token (TPOT)** (memory-bandwidth decode bottleneck), worker queue depth, and USD cost via OpenTelemetry `gen_ai.inference` spans and Prometheus histograms at `GET /metrics`.

### 2.4 Temporal Hybrid RAG (`HybridRAGPipeline`)
*In plain terms: expire old document versions as soon as new versions arrive, then blend exact keyword scoring with meaning-based dense vectors.*

Every document chunk carries a validity window $[t_{\text{from}}, t_{\text{to}})$. Ingesting a revision closes `valid_to = ts` on superseded chunks, preventing obsolete facts from appearing in `at_time` queries. Surviving chunks combine **Okapi BM25** ($k_1 = 1.5, b = 0.75$) and **512-D subword dense similarity** via **Reciprocal Rank Fusion** ($k = 60$):

$$\text{RRF}(c) = \frac{\mathbb{I}[\text{bm25}(c) > 0]}{60 + r_{\text{bm25}}(c)} + \frac{\mathbb{I}[\text{dense}(c) > 0]}{60 + r_{\text{dense}}(c)}.$$

### 2.5 Dual-Order Judging, Anti-Tamper Sandbox & Alignment Gate
`run_in_sandbox` parses candidate Python code via AST (`eval`, `exec`, `pickle.loads`, `subprocess`), flags modified test files or `sys.exit(0)` zero-exit cheats (`detect_reward_hacking`), and executes isolated tests. `position_swapped_judge` evaluates both `(A, B)` and `(B, A)` with length regularization $\alpha |\text{len}(A) - \text{len}(B)|$. Only verified trajectories enter `ContinualFlywheel`, where promotion requires a 90% one-sided paired-bootstrap lower bound above zero on **both** target gains and anchor tasks.

---

## 3. Experimental Results & Ablations

### 3.1 Gateway Latency, Cost & Skewed Burst Stability (`benchmarks/run_bench.py`)

| Configuration | TTFT P50 (ms) | Total P95 (ms) | Simulated Cost (USD) | Peak Burst Queue | Cache Hit |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Always-Teacher / Uncapped Baseline | `8.80` | `30.40` | `$0.001680` | `12` queued | — |
| **Radix-Cascade Gateway (`Q_max=4`)** | **`4.63` (`-47.4%`)** | **`30.53`** | **`$0.000546` (`-67.5%`)** | **`4` queued (`3x`)** | `0.95` |

### 3.2 Retrieval Ablation (`benchmarks/run_rag_ablation.py`)
Evaluated across 10 mixed exact-identifier, config-flag (`--max-queue=16`, `TCP port 9443`), rare-zone (`A1`), and morphological queries at `t = 250.0` (with staging `HTTP port 8080` superseded at `t = 200.0`):

| Retrieval Mode | Recall@1 | MRR@5 | Stale Fact Leaks |
| :--- | :---: | :---: | :---: |
| Sparse Okapi BM25 only | `0.6000` | `0.7200` | `0` |
| 512-D Subword Dense only | `0.8000` | `0.8750` | `0` |
| **Hybrid BM25 + Dense (RRF `k=60`)** | **`0.8000`** | **`0.8833`** | **`0`** |

*(An initial implementation added `1/(k + rank)` to zero-score documents via Python's stable Timsort; restricting RRF summation strictly to strictly positive component scores eliminated rank pollution.)*

### 3.3 Public IR Benchmark (`benchmarks/run_public_eval.py`, `mteb/scifact`)
Evaluating `688` real `mteb/scifact` abstracts across `100` claims measures `BM25` at **`MRR@10 = 0.8387` (`Recall@5 = 0.92`)**, 64-D `TfidfSvdEmbedder` at `MRR@10 = 0.5933` (`Recall@5 = 0.71`), and unweighted `1:1` RRF at `MRR@10 = 0.7424` (`Recall@5 = 0.81`). This contrast highlights an actionable boundary: while unweighted RRF helps paraphrase-heavy operational docs (`0.8833` in `run_rag_ablation.py`), small low-rank dense matrices dilute exact scientific-terminology recall unless down-weighted or replaced by domain-pretrained embeddings.

---

## 4. Limitations and Production Scaling Path
1. **Simulated Latency vs Live GPUs:** `SimulatedLocalBackend` lets CI test scheduling, queue bounds, and cost curves without external keys. Real token latency requires pointing `benchmarks/run_live_openai_compat.py` at live Groq, OpenRouter, or vLLM endpoints.
2. **Offline Dense Embedder Scope:** `HashedDenseEmbedder` requires zero external weights; cross-lingual neural embeddings plug directly into the `EmbeddingProvider` protocol.
3. **Subprocess Sandbox Fallback:** When Docker (`--network none`) is unavailable on the host, sandboxing executes in an isolated environment-scrubbed subprocess rather than a kernel microVM (Firecracker/gVisor).
4. **Judge Calibration Scope:** The `kappa = 0.75` printed by `run_bench.py` is computed from a fixed synthetic label vector, not from a live LLM judge. The running API uses the offline heuristic judge unless a provider key is configured; the live judge and its agreement with deterministic tests are measured by `benchmarks/run_live_openai_compat.py`.
5. **No Training in This Benchmark:** The alignment runner exposes training methods, but no model is trained here. Benchmark student-vs-teacher quality first; consider response-level SFT/DPO or probability-level distillation only if the measured gap justifies it.
