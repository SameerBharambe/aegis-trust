# AegisTrust: Prefix-Aware Disaggregated LLM Routing, Temporal Hybrid RAG, and Calibration-Gated Alignment

**Author:** Sameer Satish Bharambe  
**License:** MIT  
**Code & Artifacts:** [`src/aegis_trust/`](../../src/aegis_trust/) · [`benchmarks/`](../../benchmarks/)

---

## Abstract

Multi-turn LLM serving systems degrade along four predictable axes: round-robin load balancing destroys KV prefix locality, prompt-only evaluation misses subtle reward hacking and position bias, vector-only retrieval returns superseded facts, and uncalibrated post-training regresses anchor tasks. AegisTrust addresses these failure modes in one typed Python control plane combining an $O(k)$ longest-prefix radix router with queue-depth shedding, Prometheus and OpenTelemetry GenAI telemetry, chunk-by-chunk SSE streaming, a temporal Okapi BM25 + subword dense RAG pipeline fused with Reciprocal Rank Fusion (RRF), an isolated AST/pytest verification sandbox, dual-order pairwise judging, and a paired-bootstrap model promotion gate. In reproducible benchmarks, prefix-aware cascade routing cuts simulated TTFT P50 by `47.4%` (`8.8 ms` to `4.63 ms`) and simulated token cost by `67.5%` while holding total P95 latency near baseline (`30.53 ms` vs `30.4 ms`). On a 10-document temporal and morphological retrieval suite, Hybrid RRF improves `Recall@1` from `0.7000` (BM25-only) to `1.0000` with `MRR@5 = 1.0000` and zero stale-fact leakage.

---

## 1. Introduction

An LLM gateway sits on two conflicting paths: an **online request path** that demands low tail latency and predictable cost under shared system prompts, and an **offline verification path** that decides which completions are safe to recycle into post-training data. When these concerns collapse into an uninstrumented proxy, teams lose visibility into why P95 latency spikes or why fine-tuned adapters drift on older regression suites.

AegisTrust separates online ingress enforcement from offline verification while sharing common trace IDs (`trace_id`) and tamper-evident HMAC provenance manifests (`ProvenanceSigner`).

---

## 2. System Architecture and Mathematical Formulations

### 2.1 Radix-Trie KV Affinity and Load Shedding
Let a prompt $P$ be partitioned into coarse word blocks $(b_1, b_2, \dots, b_m)$ of size $B = 8$. `RadixPrefixRouter` maintains a prefix trie where each edge stores child references keyed by block string in $O(1)$ average lookup time. Given healthy workers $\mathcal{W}_{\text{tier}}$ bounded by queue capacity $Q_{\max}$:

$$\text{worker}^*(P) = \begin{cases} \text{first } w \in \text{affinity}(v^*) \text{ with } q_w < Q_{\max}, & \text{if available} \\ \arg\min_{w \in \mathcal{W}_{\text{tier}}} (q_w, \text{total\_routed}_w), & \text{otherwise (load shed).} \end{cases}$$

Choosing bounded shedding over deterministic consistent hashing prevents single-prefix traffic bursts from pinning all concurrency onto one GPU worker.

### 2.2 Selective Cascade and Risk Calibration
A request runs on a fast student tier (`student-1`/`student-2`) unless bypass triggers fire (`force_teacher` or complexity markers) or student output fails Pydantic validation (`validate_constrained_output`) or drops below selective threshold $\tau$. Given validation confidences $c_i$ and binary correctness labels $y_i \in \{0, 1\}$, `calibrate_escalation_threshold` selects the minimum $\tau$ such that empirical selective error satisfies:

$$\widehat{R}(\tau) = 1 - \frac{\sum_{i: c_i \ge \tau} y_i}{|\{i : c_i \ge \tau\}|} \le \alpha_{\max}.$$

### 2.3 Dedicated Inference Observability
Rather than relying only on aggregate HTTP timings, `TelemetryCollector` tracks **Time-To-First-Token (TTFT)**, **Time-Per-Output-Token (TPOT)**, **End-to-End latency**, active worker queue depth, token counts, and USD cost via both OpenTelemetry `gen_ai.inference` spans and an isolated Prometheus `CollectorRegistry` scraped at `GET /metrics`. Streaming clients hit `POST /v1/inference/stream` (`text/event-stream`), receiving measured `first_token`, per-token `delta`, and final `done` frames carrying SHA-256 provenance digests.

### 2.4 Temporal Hybrid RAG (`HybridRAGPipeline`)
Documents split into overlapping word chunks tagged with half-open validity intervals $[t_{\text{from}}, t_{\text{to}})$. Ingesting a new revision of `doc_id` sets `valid_to = ts` on active prior chunks, preventing historical contamination while allowing point-in-time queries at `at_time`. Active chunks are scored by:
1. **Okapi BM25** ($k_1 = 1.5, b = 0.75$) for exact identifiers, flags, and port numbers.
2. **512-D Subword Dense Similarity** (weighted whole tokens + bigrams + character 4-grams projected via SHA-256 feature hashing) for morphological variants.
3. **Reciprocal Rank Fusion** ($k = 60$): $\text{RRF}(c) = \mathbb{I}[\text{bm25}(c) > 0]\frac{1}{60 + r_{\text{bm25}}(c)} + \mathbb{I}[\text{dense}(c) > 0]\frac{1}{60 + r_{\text{dense}}(c)}$.

### 2.5 Dual-Order Judging, Reward-Hack Detection, and Bootstrap Gate
`run_in_sandbox` parses candidate Python via `ast` for unsafe primitives (`eval`, `exec`, `pickle.loads`, `subprocess`), flags direct test modifications or `sys.exit(0)` short-circuits (`detect_reward_hacking`), and runs unit tests in isolated storage. `position_swapped_judge` evaluates `(A, B)` and `(B, A)` permutations with length regularization $\alpha |\text{len}(A)-\text{len}(B)|$. Only verified trajectories enter `ContinualFlywheel`, where candidate updates require a positive 90% one-sided paired-bootstrap lower bound on both anchor retention and target gains.

---

## 3. Experimental Results and Ablations

### 3.1 Gateway Latency and Cost (`benchmarks/run_bench.py`)
| Configuration | TTFT P50 (ms) | Total P95 (ms) | Simulated Cost (USD) | Cache Hit Rate | Escalation Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Always-Teacher Baseline | `8.80` | `30.40` | `$0.001680` | — | — |
| **Radix-Cascade Gateway** | **`4.63` (`-47.4%`)** | **`30.53`** | **`$0.000546` (`-67.5%`)** | `0.95` | `0.25` |

### 3.2 Retrieval Ablation (`benchmarks/run_rag_ablation.py`)
Evaluating 10 queries mixing exact technical tokens (`TCP 9443`, `Q_max`) and inflected descriptions over an active corpus slice at `t = 250.0` (with an older `HTTP 8080` revision superseded at `t = 200.0`):

| Retrieval Mode | Recall@1 | MRR@5 | Stale Fact Leaks |
| :--- | :---: | :---: | :---: |
| Sparse BM25 only | `0.7000` | `0.7950` | `0` |
| Subword Dense only | `1.0000` | `1.0000` | `0` |
| **Hybrid BM25 + Dense (RRF `k=60`)** | **`1.0000`** | **`1.0000`** | **`0`** |

*(An initial draft of `HybridRAGPipeline` leaked RRF ranks onto zero-score chunks via Python's stable Timsort; restricting RRF contributions strictly to strictly positive component scores resolved the distortion.)*

---

## 4. Limitations and Production Scaling Path
1. **Simulated Timing vs Live GPU Prefill:** `SimulatedLocalBackend` models KV prefill savings deterministically so tests run without GPU hardware. Real CUDA numbers require pointing `OpenAICompatibleBackend` (`benchmarks/run_live_openai_compat.py`) at a live vLLM, SGLang, Baseten Truss, or Groq endpoint.
2. **Dense Embedding Scope:** `HashedDenseEmbedder` handles morphology offline with zero weights; true cross-lingual synonyms require plugging a sentence-transformer model into the `EmbeddingProvider` protocol.
3. **Subprocess Sandbox Fallback:** When the host lacks a Docker daemon, execution falls back to a scrubbed-environment subprocess rather than a kernel namespace or microVM (Firecracker/gVisor).
