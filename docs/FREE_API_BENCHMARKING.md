# Free-API Benchmarking, LLM-as-Judge, and Distillation Decision

**Checked:** 2026-12-17  
**Scope:** `aegis-trust` repository, free model APIs, live LLM judge, and Baseten's
*Inference Engineering* book.

## 1. Short Answers

1. **Is AegisTrust only an LLM router?** No. The router is one subsystem. AegisTrust is a
   trust and serving control plane with:
   - input policy guard, PII redaction, RBAC, and HMAC provenance;
   - radix prefix router with queue limits and a student-to-teacher cascade;
   - Prometheus/OpenTelemetry metrics, SSE streaming, and a SQLite WAL trace ledger;
   - temporal hybrid RAG (BM25 + dense vectors + RRF) and temporal relational memory;
   - AST/pytest sandbox, reward-hacking checks, and a paired judge;
   - a continual-learning flywheel with a bootstrap promotion gate and TRL training configs.
2. **Did it have a proper LLM-as-judge?** Before this change, only partly. The repository had
   `OpenAICompatibleJudge`, but the running `/v1/eval/judge` endpoint used only the offline
   heuristic judge. The reported `kappa = 0.75` came from a fixed synthetic label vector in
   `run_bench.py`, not from a live judge evaluation. The judge is now hardened, wired into the
   endpoint, and used by the live benchmark. See Sections 4 and 6.
3. **Is distillation from a bigger model to a smaller model required?** Not yet. Benchmark
   first. Distill only if the small model fails the target evaluation while the teacher passes,
   and the cascade still escalates too often. The repository's `distillation` method is
   response-level SFT on teacher outputs, not probability-level distillation. See Section 5.
4. **Is this a true token-level speculative decoder?** No. `SpeculativeCascadeExecutor` is a
   model cascade: it routes to a small model and escalates the whole request to a larger model
   when confidence or schema checks fail. It is different from speculative decoding in the
   Baseten book, where a draft model proposes tokens and a target model verifies them.
5. **What did we change?** We added the live judge wiring, real streaming TTFT/TPOT measurement,
   provider presets for current free tiers, a live benchmark with deterministic checks and a
   swapped judge, and tests against a local mock provider. We did not train or fine-tune a model.

## 2. Free API Research (Verified 2026-12-17)

Free limits change often. Check each provider console before a long run. The presets live in
[`src/aegis_trust/gateway/providers.py`](../src/aegis_trust/gateway/providers.py).

| Provider | Free models (examples) | Free limits and caveats | Base URL / env |
| :--- | :--- | :--- | :--- |
| **OpenRouter** | 13 `:free` entries on 2026-12-17, including `google/gemma-4-26b-a4b-it:free`, `google/gemma-4-31b-it:free`, `z-ai/glm-5.3:free`, `nvidia/nemotron-3-ultra-550b-a55b:free`, `nvidia/nemotron-3.5-lightning:free`, `nvidia/nemotron-3.5-super-vl:free`, `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`, `liquid/lfm-3-1.7b:free`, `recursive/flint-v1.1:free`, `scaledown/toolcall:free`, `scaledown/toolcall-fast:free`, `~recursive/flint-latest:free`, `~z-ai/glm-latest:free` | 20 RPM. 50 requests/day with less than 10 credits bought in total. 1,000 requests/day after buying at least 10 credits. A negative balance blocks free models. Free list rotates. Data policies depend on the upstream provider. A fallback array that includes paid models can bill you. | `https://openrouter.ai/api/v1` · `OPENROUTER_API_KEY` |
| **Google Gemini API** | `gemini-3.8-flash`, `gemini-3.5-flash-lite` (free tier; other free Flash/Flash-Lite and Gemma 4 models may appear in AI Studio) | No published RPM/RPD numbers in the docs; limits are per project and shown in AI Studio. Free-tier prompts and responses are used to improve Google products; human reviewers may read them. Do not send sensitive data. Apps for users in the EEA, Switzerland, or UK must use paid services. | `https://generativelanguage.googleapis.com/v1beta/openai` · `GEMINI_API_KEY` |
| **Groq** | `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b` | Free plan per model: 30 RPM, 1,000 RPD, 8K tokens/minute, 200K tokens/day. Exact account limits are in the Groq console. Groq rejects `logprobs` on its OpenAI-compatible endpoint, so the backend falls back to the model's self-reported `confidence` in structured JSON. | `https://api.groq.com/openai/v1` · `GROQ_API_KEY` |
| **SambaNova Cloud** | `gpt-oss-120b`, `gemma-4-31B-it` | Free tier when no payment method is linked: 20 RPM, 20 requests/day, 200K tokens/day per model. All SambaCloud models are preview/evaluation models and can be removed at short notice. | `https://api.sambanova.ai/v1` · `SAMBANOVA_API_KEY` |
| **Z.AI** | `GLM-4.7-Flash`, `GLM-4.5-Flash`, `GLM-4.6V-Flash` | Listed as free input/output. Rate limits are not published on the pricing page; check the Z.AI console. The API is OpenAI-compatible under `/api/paas/v4`. | `https://api.z.ai/api/paas/v4` · `ZAI_API_KEY` |
| **Cloudflare Workers AI** | Examples from the pricing page: `@cf/openai/gpt-oss-20b`, `@cf/openai/gpt-oss-120b`, `@cf/qwen/qwen3.8-27b`, Llama models | 10,000 Neurons/day free, reset at 00:00 UTC. Text generation is 300 requests/minute unless a model needs Workers Paid. Needs both an account ID and an API token. | `https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1` · `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` |
| **Cerebras** | `inkling-2-small`, `gpt-oss-120b`, `qwen-3.8-27b` | **Not a standing free tier.** New accounts get $5 trial credit, need a verified payment method, and the credit expires after 30 days. Set `max_tokens` near expected output to avoid quota pre-reservation. | `https://api.cerebras.ai/v1` · `CEREBRAS_API_KEY` |
| **Cohere trial** | Command family, North Mini Code | Trial keys are free: 1,000 API calls/month, 20 requests/minute on Chat. Uses Cohere's own API shape, not wired into this benchmark yet. | `COHERE_API_KEY` |
| **Mistral** | None for the API | Current usage docs say Free mode includes Vibe/Studio usage but **no API access**; API use needs pay-as-you-go billing. An older help article still describes a free API tier, so verify your own account. | Not included |
| **Local Ollama / vLLM / SGLang** | Any open model you can run | No quota or per-token fee, but you pay for hardware and operations. Use `--provider custom --base-url ...`. | `AEGIS_BASE_URL` · optional `AEGIS_API_KEY` |

Official sources:

- OpenRouter limits: <https://openrouter.ai/docs/api-reference/limits>
- OpenRouter free variants: <https://openrouter.ai/docs/guides/routing/model-variants/free>
- OpenRouter models API (live list, fetched 2026-12-17): <https://openrouter.ai/api/v1/models>
- Gemini pricing (free tier column): <https://ai.google.dev/gemini-api/docs/pricing>
- Gemini rate limits: <https://ai.google.dev/gemini-api/docs/rate-limits>
- Gemini OpenAI compatibility: <https://ai.google.dev/gemini-api/docs/openai>
- Groq rate limits: <https://console.groq.com/docs/rate-limits>
- Groq OpenAI compatibility (unsupported logprobs): <https://console.groq.com/docs/openai>
- SambaNova rate limits: <https://docs.sambanova.ai/docs/en/models/rate-limits>
- Z.AI pricing: <https://docs.z.ai/guides/overview/pricing>
- Z.AI HTTP API: <https://docs.z.ai/guides/develop/http/introduction>
- Cloudflare Workers AI pricing: <https://developers.cloudflare.com/workers-ai/platform/pricing/>
- Cloudflare Workers AI limits: <https://developers.cloudflare.com/workers-ai/platform/limits/>
- Cloudflare OpenAI compatibility: <https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/>
- Cerebras rate limits and free trial: <https://inference-docs.cerebras.ai/support/rate-limits>
- Cohere trial limits: <https://docs.cohere.com/docs/rate-limits>
- Mistral usage limits: <https://docs.mistral.ai/admin/billing-usage/usage-limits>

### Recommended Free-Tier Pairs

| Setup | Student | Teacher | Judge | Why |
| :--- | :--- | :--- | :--- | :--- |
| **Groq only** | `openai/gpt-oss-20b` | `openai/gpt-oss-120b` | `qwen/qwen3.8-27b` | All three fit the Groq free plan; judge is a different family. |
| **OpenRouter only** | `google/gemma-4-26b-a4b-it:free` | `z-ai/glm-5.3:free` | `nvidia/nemotron-3-ultra-550b-a55b:free` | Zero cost, 50 requests/day default. Judge is a third family. |
| **OpenRouter + independent judge** | `google/gemma-4-26b-a4b-it:free` | `z-ai/glm-5.3:free` | Gemini or Groq judge | Reduces same-provider and self-preference bias. |
| **Gemini only** | `gemini-3.5-flash-lite` | `gemini-3.8-flash` | `gemini-3.8-flash` | Free tier, but judge shares a family with the teacher; use another provider for the judge when possible. |

A four-task run uses about 12 to 16 generation calls and 8 judge calls. That fits inside the
OpenRouter 50 requests/day limit if the judge is on another provider, or if you keep the run
small. For repeats, use separate providers for generation and judging:
`python benchmarks/run_live_openai_compat.py --provider openrouter --judge-provider groq`.

## 3. Baseten *Inference Engineering*: What Matters Here

The "Baseten CoBook" is **Inference Engineering** by Philip Kiely (Baseten Books, 2026):
<https://www.baseten.co/inference-engineering/book/>.

Key lessons used in this upgrade:

1. **Pick the model before optimizing the runtime.** The largest performance win is often the
   smallest model that still passes your evaluation. Public leaderboards are only a shortlist;
   evaluate on your own tasks.
   - Applied: the live benchmark compares raw student, raw teacher, and the cascade on the
     same tasks. It reports deterministic pass rates and judge scores side by side.
2. **Measure latency honestly.** TTFT is the compute-bound prefill wait. Perceived TPS and
   inter-token latency (TPOT/ITL) describe decode speed. Report P50 and P95/P99, not only a
   mean. End-to-end time includes network and queueing; inference time alone does not.
   - Applied: `OpenAICompatibleBackend` now streams real SSE responses and records TTFT at the
     first visible content token and TPOT from the remaining tokens. The old code estimated
     TTFT as a fraction of total time without streaming.
3. **Make the benchmark look like production.** Match input/output lengths, concurrency,
   prompt contents, and sampling settings. Start with a baseline. Change one variable at a time.
   Run more than once before trusting a small difference.
   - Applied: all tasks share a system prefix (for cache reuse), use temperature 0, force a
     structured output, and run through all three policies. `--repeat` repeats tasks. The
     four-task suite is a smoke test, not a production load test.
4. **Prefix caching and cache-aware routing.** Prefix cache reuse stops at the first differing
   token. Put shared instructions first and new user data last. Route repeat conversations to
   the same warm replica while it has queue capacity.
   - Applied: the benchmark prompt puts the shared system prompt first and the task last. The
     radix router already does warm-worker affinity with queue shedding.
   - Limit: on hosted free APIs, the provider controls its own KV cache. The router can only
     track logical prefix affinity; it cannot control the remote GPU cache.
5. **Serving techniques are for self-hosted inference.** Quantization, speculative decoding,
   model parallelism, disaggregation, and KV-cache placement need control of the inference
   engine. They do not apply to a free hosted API benchmark. Do not add them to this project
   unless you self-host a model.
6. **Distillation is a later step.** Fine-tuning adapts a model to a domain. Distillation
   trains a student to copy a teacher's behavior; true distillation uses the teacher's
   probability distribution, not just final answer text. Many model families train small and
   large models separately instead of distilling one from the other.
   - Applied: benchmark first. Do not train now.

## 4. What Was Wrong With the Judge Path (Now Fixed)

- `OpenAICompatibleJudge` existed, but `app.py` built only `RubricHeuristicJudge`, so
  `/v1/eval/judge` never called a real LLM.
- The old live judge had no context argument, no strict validation of scores, no fallback when
  a provider rejects JSON mode, and no retry on malformed JSON.
- `OpenAICompatibleBackend` forced `logprobs: true`, which Groq's OpenAI-compatible endpoint
  rejects, and some providers reject `json_schema` or `stream_options`.
- `HybridFallbackBackend` selected a provider key but left the cascade on hard-coded
  `qwen2.5-coder-3b` / `qwen2.5-coder-32b` model names, which free providers do not host.
  Requests failed and silently fell back to the local simulator.
- The live benchmark had two prompts and fake TTFT (`total_ms * 0.18/0.35`).

Changes now in the repository:

- `src/aegis_trust/eval_judge/judge.py`: structured rubric JSON, context support, score range
  validation, fenced-JSON extraction, JSON-mode fallback, one parse retry, env-based judge
  creation, smaller default length penalty (`0.00005` instead of `0.0005`).
- `src/aegis_trust/app.py`: `/v1/eval/judge` uses the live judge when a key is configured and
  falls back to the heuristic judge on failure. Health reports the judge mode and live models.
- `src/aegis_trust/gateway/providers.py`: central presets for current free providers.
- `src/aegis_trust/gateway/cascade.py`: real SSE streaming, parameter-fallback ladder
  (`logprobs`, `stream_options`, `json_schema` → `json_object` → plain), self-reported
  confidence fallback, and provider-aware default models.
- `benchmarks/run_live_openai_compat.py`: four tasks (three sandboxed coding tasks plus one
  temporal fact task), raw student vs raw teacher vs cascade, real TTFT/TPOT, deterministic
  checks, position-swapped LLM judge, optional independent judge provider, JSON report, and
  dry-run/list-providers modes.
- Tests: streaming/TTFT, logprob confidence, judge fallback and validation, app judge wiring,
  and an end-to-end benchmark run against a local mock HTTP provider.

How the judge controls bias:

- both candidate orders are scored: `(student, teacher)` and `(teacher, student)`;
- scores are averaged; a small length penalty is applied;
- the judge prompt gives explicit correctness/safety/faithfulness criteria and treats candidate
  text as data;
- the report gives position consistency and agreement with deterministic tests on tasks where
  the tests separate the two answers;
- use `--judge-provider` with a different model family/provider when possible.

The judge is only as good as its rubric and model. Small free judges can still be wrong. Always
read `judge.position_consistency_rate`, `judge.agreement_rate`, and the raw rows before trusting
a score. `judge.decisive_tasks` is the sample size for `agreement_rate`; with four tasks it is a
smoke check, not a calibrated judge evaluation.

## 5. Distillation Decision

The project has `src/aegis_trust/continual_rl/train_align.py` with `sft`, `dpo`, `kto`,
`rloo`, `grpo`, and `distillation` options, plus `ContinualFlywheel` for replay export and a
paired-bootstrap promotion gate. Important details:

- The current `distillation` branch in `train_align.py` runs `SFTTrainer` on teacher outputs.
  That is **response-level SFT** (sequence-level distillation), not true logit-level
  distillation. Call it that until a probability-distribution trainer is added.
- No data or adapter is trained in this upgrade. That matches the request to avoid long
  training and to benchmark first.

Decision rule after a live run:

- **No distillation** if the student's deterministic pass rate is close to the teacher's, the
  judge score gap is small, and cascade escalation is low enough that final quality is close to
  always-teacher.
- **Consider DPO/SFT first** if the student fails only on a narrow pattern and you can collect
  a small set of verified teacher-fix pairs. The flywheel already exports those records.
- **Consider true distillation** if you need a much smaller model to copy a larger model's
  reasoning style across many tasks. This needs GPU training, a teacher with probability
  access (usually open weights), and a real evaluation budget. Free hosted APIs do not expose
  teacher logits, so they cannot support true logit distillation directly.
- **Do not promote** an update unless the existing promotion gate passes on both target and
  anchor tasks.

## 6. How to Run the Live Benchmark

### 1. Set one free API key

PowerShell:

```powershell
$env:GROQ_API_KEY = "gsk_..."
python benchmarks/run_live_openai_compat.py --provider groq --json-out live_groq.json
```

Bash:

```bash
export OPENROUTER_API_KEY="sk-or-..."
python benchmarks/run_live_openai_compat.py --provider openrouter \
  --judge-provider groq --json-out live_openrouter.json
```

Gemini:

```bash
export GEMINI_API_KEY="..."
python benchmarks/run_live_openai_compat.py --provider gemini --json-out live_gemini.json
```

Custom local endpoint:

```bash
python benchmarks/run_live_openai_compat.py --provider custom \
  --base-url http://127.0.0.1:8000/v1 \
  --student-model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --teacher-model Qwen/Qwen2.5-Coder-7B-Instruct \
  --judge-model Qwen/Qwen2.5-Coder-7B-Instruct \
  --min-interval 0 --json-out live_local.json
```

### 2. Useful options

```bash
python benchmarks/run_live_openai_compat.py --list-providers
python benchmarks/run_live_openai_compat.py --provider openrouter --dry-run
python benchmarks/run_live_openai_compat.py --provider groq --tasks code_add,ops_temporal
python benchmarks/run_live_openai_compat.py --provider groq --repeat 3 --json-out rep3.json
```

Notes:

- `--judge-provider` defaults to the generation provider. Use a second provider key for an
  independent judge.
- `--min-interval` defaults to a provider-safe delay (3s OpenRouter, 2s Groq, 1s Gemini,
  etc.). `0` disables pacing.
- The script retries 429/5xx responses with backoff and respects `Retry-After`.
- `--json-out` stores the full report, including every row, judge pair, API call estimate, and
  caveats. API keys are not written to the report.

### 3. What the report shows

- `summary.student`, `summary.teacher`, `summary.cascade`: schema-valid rate, deterministic
  pass rate, mean judge score, TTFT P50/P95, total latency P50/P95, TPOT P50, escalation rate,
  cache-hit rate, streaming rate, token counts, returned models, and errors.
- `judge`: position consistency, decisive task count, agreement with tests, calibration rows,
  and judge errors.
- `api_usage`: HTTP attempts, estimated generation calls, and estimated judge calls. Use this
  to stay within free daily limits.
- `caveats`: free-tier and measurement limits.

## 7. Read the Result Correctly

- **Latency includes the network.** This runs from one client machine to a remote API. Use it
  to compare providers under the same conditions, not as GPU kernel latency.
- **A four-task smoke suite is not a model evaluation.** Before choosing a model or a training
  plan, expand to 50-200 tasks that match your real workload.
- **Free tier cost is $0.** The real budgets are requests/day, tokens/minute, latency, and data
  terms. The simulated cost savings in `run_bench.py` are still simulated.
- **Hosted APIs hide the KV cache.** Prefix hits reported by the router are logical affinity
  decisions, not proof of a remote cache hit.
- **No real-provider live run was executed in this session** because no free API keys were set.
  The end-to-end path was verified against a local mock HTTP provider. Run the commands above
  with your keys to get real model numbers.

## 8. Agent Evaluation Lab

Final-answer judging is not enough for reliable agents. See [`AGENT_EVAL_LAB.md`](AGENT_EVAL_LAB.md) for
`pass@k`/`pass^k`, trajectory grading, mutation audits, checkpoint erosion, document-format
support, and the research/startup landscape (including what is still missing).

## 9. Not Added (On Purpose)

- No quantization, speculative decoding, paged-attention tuning, or disaggregation: those need
  control of the serving engine, which free hosted APIs do not give you.
- No model training or fine-tuning: benchmark first.
- No paid-model fallback for OpenRouter free IDs: a paid fallback can silently bill credits.
- No production load-test claim: the current suite is a smoke benchmark; add concurrent load
  testing and real production traces before making throughput claims.
