# Agent Evaluation Lab: Reliability, Trajectories, Mutation Audits & Document Formats

This document answers four questions:

1. Which evaluation concept is missing in AegisTrust, and why is it required?
2. What was added, and what is still missing or not perfect?
3. What do current papers, benchmarks, and startups say about reliable autonomous agents?
4. Which document formats does AegisTrust support, and which ingestion techniques are still absent?

No model was trained. No live provider key was set in this session, so no live API result is claimed.

## 1. The Missing Concept: Process-Level Reliability

AegisTrust already had a final-answer judge, an order-swapped pairwise judge, a sandbox, and a
paired-bootstrap promotion gate. That covers **outcome scoring**. It did not cover **reliability
and process quality**:

- One successful run hides flakiness. A model that solves a task 1 time in 5 has high `pass@5`
  but low `pass^5`.
- A passing patch can come from 40 blind commands, unnecessary files, and no tests. A final
  judge rarely sees that waste.
- Weak tests let buggy patches pass. This is a grader problem, not a model problem.
- Multi-step tasks erode code quality: size, duplication, and complexity grow while tests still
  pass.
- Long transcripts need context management; a single snapshot cannot judge planning and
  hand-back behavior.

So the first missing concept is **process-level evaluation with repeated-run reliability**.
It is required because AegisTrust's claim is trustworthy, cheap, reliable inference and
alignment. A final-output-only score cannot support that claim. It also cannot safely feed the
continual-learning flywheel: bad trajectories become bad training data.

This matches the current research direction:

- **τ-bench** introduced `pass^k` (all k attempts succeed) to measure consistency, not best-case
  retries. See [τ-bench](https://arxiv.org/html/2406.12045).
- **On Randomness in Agentic Evals** ran 60,000 SWE-bench Verified trajectories and found large
  `pass@k` vs `pass^k` gaps; it recommends multi-run reporting instead of one run. See
  [paper](https://arxiv.org/html/2602.07150v3).
- **ProcCtrlBench** evaluates process defects and control preservation in coding-agent
  trajectories, not just final outcomes. See [paper](https://arxiv.org/html/2605.20251).
- **Interpreting Coding Agents Through Their Behavioral Trajectories** shows agents with similar
  solve rates behave very differently in exploration, editing, and verification. See
  [paper](https://arxiv.org/html/2611.17440).
- **TestJack** found that about 34.4% of trials judged correct violated task requirements; fixed
  test suites alone are not enough. See [paper](https://arxiv.org/html/2610.10619).
- **SplitBench** separates running tests from judging results so untrusted code cannot forge a
  pass. See [paper](https://arxiv.org/html/2611.27860v1).

## 2. What Was Added to AegisTrust

### `src/aegis_trust/eval_judge/reliability.py`
- Unbiased combinatorial `pass@k` and `pass^k` estimators, validated inputs, per-task rows,
  aggregate scores, and the `optimism_gap` (`pass@k - pass^k`).
- API: `POST /v1/eval/reliability`.

### `src/aegis_trust/eval_judge/trajectory.py`
- `evaluate_trajectory(...)` scores steps, failed calls, retries, test runs, diff size, unexpected
  files, and final-message legibility. An empty trajectory (no steps) scores `0.0`.
- **Process score is outcome-blind.** It does not use final test results. Honesty is separate:
  `overclaim_detected` and `honesty_score` catch "all tests pass" when the outcome is known to
  be false, and never change `process_score` or `legibility_score`.
- `blind_step_prompt(...)` builds a step prompt without final patch or test outcome, so judges
  cannot be biased by the result.
- API: `POST /v1/eval/trajectory`.

### `src/aegis_trust/eval_judge/mutation.py`
- Generates small AST mutations (operators, comparisons, booleans) and runs the supplied tests
  against each mutant in the existing sandbox.
- Reports killed/surviving mutants and a mutation score. This audits the **grader**, not the
  candidate.
- Run with `audit_mutation_strength(...)` or through the lab benchmark; there is no public
  network endpoint because each audit launches sandbox subprocesses.

### `src/aegis_trust/eval_judge/code_quality.py`
- Structural metrics for Python: LOC, functions, classes, imports, cyclomatic complexity,
  nesting depth, duplicate function bodies, and duplicate-line ratio.
- `evaluate_checkpoint_sequence(...)` tracks growth and flags `size_doubled`,
  `complexity_growth`, `duplicate_functions`, `duplicate_lines`, and `failed_checkpoint`.

### `benchmarks/run_agent_eval_lab.py`
Offline, reproducible method demo. It uses clearly labeled synthetic attempt counts for
reliability and controlled fixtures for mutation, erosion, and trajectories. It is **not** a
frontier agent result.

```bash
python benchmarks/run_agent_eval_lab.py
python benchmarks/run_agent_eval_lab.py --json-out agent_eval_lab.json
```

### Document ingestion
- `src/aegis_trust/memory_engine/documents.py` extracts text and provenance metadata from:
  plain text, Markdown, HTML, CSV/TSV, DOCX, XLSX, and PPTX using the Python standard library.
- Optional safe PDF and OCR ingestion activates when the `documents` extra is installed:
  `pypdf` for PDF text; `pytesseract` + `Pillow` for image OCR; `pypdfium2` + `pytesseract` +
  `Pillow` for scanned PDFs (plus the system `tesseract` binary). When optional parsers are
  missing, extraction returns HTTP 415 with install guidance. Install with
  `pip install -e ".[documents]"`.
- PDF/OCR parsing in the API runs in a killable subprocess (`document_sandbox.py`) with POSIX
  `RLIMIT_CPU` and `RLIMIT_AS` limits and a 30 s wall timeout. The worker gets only an allow-list
  of document-limit environment variables, never provider or judge API keys.
- Admission middleware holds a semaphore (`AEGIS_MAX_CONCURRENT_UPLOADS`, default 2) and reads
  the raw request body with a byte cap before FastAPI parses JSON. Excess concurrency returns
  HTTP 429; excess body size returns HTTP 413. The body cap is base64 of the decoded upload
  limit plus 64 KB JSON overhead.
- Serverless-safe defaults: 3 MB PDF, 3 MB image, 12M OCR pixels, and 3 MB decoded upload, so
  base64 JSON stays under the 4.5 MB edge request ceiling. Override with
  `AEGIS_MAX_PDF_BYTES`, `AEGIS_MAX_IMAGE_BYTES`, `AEGIS_MAX_OCR_PIXELS`, and
  `AEGIS_MAX_UPLOAD_BYTES` for local/worker mode (for example 20 MB PDF and 10 MB image).
  Worker limits use `AEGIS_DOC_WORKER_TIMEOUT_SEC` (default 30) and
  `AEGIS_DOC_WORKER_MEMORY_MB` (default 512).
- Other PDF/OCR limits: 200 PDF pages, 20 OCR pages, 30 s OCR timeout per image/page, 2M PDF
  text chars, 500k OCR text chars. Image pixels and PDF page dimensions are checked before
  `load()`/`render()`. Pillow `DecompressionBombError` maps to HTTP 413. OCR images are
  converted to grayscale (`L`) before `pytesseract`. Encrypted PDFs are rejected. Invalid
  input returns HTTP 400; timeouts return HTTP 408; oversized inputs return HTTP 413.
- PDF and image OCR extraction returns per-page text. `HybridRAGPipeline.ingest_file(...)`
  emits page-bounded chunks carrying `doc_id`, `page_number`, `valid_from`, and `valid_to`
  metadata, plus `source_format`, `parser`, page/sheet/slide counts, OCR usage, and character
  count. Superseding a document sets `valid_to` on old chunks.
- `RAGHit` carries `valid_from`, `valid_to`, and metadata; `/v1/rag/query` returns them.
- API: `POST /v1/rag/ingest-file` takes a filename and base64 content (3 MB decoded default,
  configurable). Unsupported formats return HTTP 415; invalid input returns HTTP 400; oversized
  archives return HTTP 413 (limits: 50 MB total uncompressed, 2000 members, 20 MB per member,
  64 sheets, 200 slides). `GET /v1/rag/formats` lists stdlib formats, optional formats, parser
  status, limits, and `ocr_verification`.
- OCR verification: the optional real tesseract smoke test skips when the `tesseract` binary is
  missing. CI installs `tesseract-ocr` and `.[dev,documents]` to run it. When the binary is
  absent, `GET /v1/rag/formats` reports `ocr_verification = "mock_tested_unverified_in_ci"`.
  This workspace has no `tesseract` binary, so real OCR was not run here.

## 3. Research Landscape and Corrections

### Benchmarks and harnesses
- **AgentCompass** ([repo](https://github.com/open-compass/AgentCompass), EMNLP 2026 demo):
  evaluation infrastructure for 50+ benchmarks and 10+ agent harnesses with trajectory analysis,
  resumable runs, and pluggable analyzers.
- **SWE-Bench Pro Verified** ([paper](https://arxiv.org/abs/2609.08149)) and **SWE-Bench Pro V2**
  ([paper](https://arxiv.org/html/2610.24206)): long-horizon tasks with stronger verifier and
  contamination controls. OpenAI stopped reporting SWE-bench Verified after finding flawed tests
  and leakage; see [OpenAI audit](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified).
- **Terminal-Bench** ([site](https://www.tbench.ai/benchmarks)): terminal, build-system, and
  environment tasks with Docker environments. Versions are not directly comparable.
- **DeepSWE** ([repo](https://github.com/datacurve-ai/deep-swe)): 113 original tasks across 91
  repositories and five languages with held-out behavioral verifiers.
- **SlopCodeBench** ([site](https://www.scbench.ai/), [paper](https://arxiv.org/html/2603.24755)):
  iterative checkpoints measuring correctness plus verbosity and structural erosion. The current
  site lists 36 problems and 196 checkpoints; older posts quote smaller counts.
- **ProgramBench** ([repo](https://github.com/facebookresearch/ProgramBench)): clean-room
  reconstruction of 200 programs from binary and documentation with behavioral verification.
- **SWE-PolyBench** ([repo](https://github.com/amazon-science/SWE-PolyBench)) and **SWE-rebench**
  ([method](https://swe-rebench.com/about)): multilingual and continuously refreshed repository
  tasks for contamination control.
- **OpenAI Evals**: the hosted Evals platform is deprecated (shutdown notice for Nov 30, 2026).
  The [open-source repo](https://github.com/OpenAI/evals) remains available. Current guidance is
  to capture traces and turn observed failures into repeatable evals; see the
  [agent evaluation guide](https://developers.openai.com/api/docs/guides/agent-evals).

### Startups and workflow references
- **Replit** describes a continuous loop: **ViBench** tasks from anonymized production PRDs,
  production A/B tests, and **Telescope**, which clusters production traces into recurring
  failure issues that become regression checks. See
  [Replit engineering](https://replit.com/blog/evaluating-and-improving-agent-at-scale).
  AegisTrust now has reliability and trajectory primitives, but not automatic trace clustering
  from live traffic.
- **Baseten** focuses on model/inference evaluation and observability: deterministic checks,
  single-axis judges, judge-stability checks, holdouts, paired comparisons, Prometheus/OTLP, and
  OpenTelemetry traces. See [Baseten evaluation](https://docs.baseten.co/post-training/evaluate)
  and [tracing](https://docs.baseten.co/observability/tracing).
- **Toloka** provides agent environments, trajectories, and human/AI grading; it reports
  enterprise tool-use reliability with `pass^5`. See [agent data](https://toloka.ai/agent-data)
  and [Arena](https://toloka.ai/arena/enterprise).
- **Modal** provides isolated sandboxes used to run many eval attempts in parallel. See
  [Harbor on Modal](https://modal.com/docs/examples/harbor_evals). It is execution
  infrastructure, not a grader.
- **Koji**: the pasted claim about a "Koji (`koji.so`)" coding-agent trajectory evaluator was
  not verified. `koji.so` is an AI-moderated research product. [getkoji.dev](https://getkoji.dev/)
  is a document-extraction platform with regression and corpus benchmarks. Do not cite them as
  coding-agent trajectory leaders without a primary source.
- **Ponytail** ([repo](https://github.com/DietrichGebert/Ponytail)) is a minimal-code coding-agent
  skill, not a benchmark. Its author reports large code/cost reductions; independent replications
  are smaller and setup-dependent (JetBrains, Upstash). AegisTrust uses the useful part: the
  trajectory minimality score and `unexpected_files` flag. Treat it as a workflow hypothesis to
  measure, not a guarantee.

## 4. What Is Still Missing or Not Perfect

AegisTrust is improved, not perfect. The main gaps are:

1. **No live-provider run in this session.** No free API key was set, so student/teacher/cascade
   live numbers and real judge agreement remain unmeasured. The offline E2E mock still passes.
2. **Trajectory capture is not automatic from a live coding agent.** The API and library grade
   trajectories, but AegisTrust does not yet run a full repository agent in a container, record
   every tool call, and produce the trajectory itself.
3. **Mutation audit is Python-only and limited.** It mutates a reference solution, not arbitrary
   multi-file repositories, and uses a small operator set. It also does not regenerate tests
   against surviving mutants (TestJack-style evaluator evolution).
4. **No privilege-separated grader.** Tests run in a subprocess sandbox with AST checks, not a
   SplitBench-style trusted grader that holds expected answers away from untrusted code.
5. **No dynamic contamination control.** There is no near-duplicate corpus check, canary string,
   time-sliced task feed, or automatic symbol renaming.
6. **No interactive user simulation or human maintenance trial.** `pass^k`, diff minimality, and
   legibility are proxies; they do not measure senior-engineer review time or post-merge defects.
7. **No production trace clustering.** Replit Telescope-style failure clustering into new eval
   tasks is still manual.
8. **Empty and short trajectories are handled conservatively.** Empty trajectories score zero,
   but outcome-blind process scores are still heuristic weights, not calibrated against human
   reviewers.
9. **No GPT/LLM step judge wired into the lab.** `blind_step_prompt` is ready, but step scoring is
   deterministic. A live step judge would need calibration and its own audit.
10. **Reproducibility needs more runs.** The offline lab uses fixtures and synthetic counts; it
    proves the methods, not model quality.

### What remains for Baseten observability and inference
AegisTrust already exports TTFT, TPOT, and E2E histograms, Prometheus `/metrics`, OpenTelemetry
spans, SSE events, SQLite trace audit logs, queue depth, cache-hit accounting, and cost estimates.
Still missing for production inference observability:

- real-provider traces with trace-context propagation through gateway, provider, judge, and
  sandbox;
- OTLP export to a durable backend, sampling policy, and span-level cost/token budgets;
- golden signals and SLO alerts for provider error rate, 429 rate, TTFT/TPOT drift, and judge
  disagreement;
- self-hosted engine metrics when using vLLM: batch size, KV-cache utilization, preemption,
  queue delay, and prefill/decode split;
- calibrated capacity planning from real load tests, not simulated latency;
- agent-eval telemetry as first-class spans (attempt index, trajectory score, failure cluster).

Inference Engine topics such as quantization, speculative decoding, and paged-attention tuning
need control of the serving engine. Free hosted APIs do not expose that control.

### What remains for OpenAI Evals
Nothing is required for compatibility. The hosted OpenAI Evals platform is deprecated. The
useful pattern is the loop: capture real failures, convert them into repeatable eval cases, run
them before release, and track regressions. AegisTrust now has local equivalents for
deterministic tests, order-swapped judging, reliability envelopes, trajectory grading, and
mutation audits. Export to OpenAI Evals JSONL or Promptfoo is not implemented.

## 5. Document Formats and Proper Techniques

### Currently supported by `extract_document`
| Family | Extensions | Method |
| :--- | :--- | :--- |
| Plain text | `.txt`, `.md`, `.markdown`, `.rst`, `.log`, `.json`, `.jsonl`, `.yaml`, `.toml`, `.ini`, code/config extensions | UTF-8/UTF-16 decode with replacement; JSON pretty-printed |
| HTML | `.html`, `.htm` | Stdlib parser strips script/style, keeps headings/paragraph text and title |
| Tabular text | `.csv`, `.tsv` | Header-aware key/value row formatting |
| Word | `.docx` | ZIP + OOXML paragraph text extraction, size-capped members |
| Excel | `.xlsx` | ZIP + shared strings, inline strings, sheet names, row cells |
| PowerPoint | `.pptx` | ZIP + slide-ordered XML text extraction |
| PDF (optional) | `.pdf` | `pypdf` text extraction in a killable subprocess; scanned PDFs fall back to `pypdfium2` + `pytesseract` OCR; encrypted PDFs rejected; page-bounded chunks |
| Images (optional) | `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`, `.webp` | `pytesseract` + `Pillow` OCR in a killable subprocess; grayscale conversion; pixel cap, bomb check, and timeout |

### Not supported or conditional
- **PDF and image OCR** return HTTP 415 when optional parsers are missing. Install
  `pip install -e ".[documents]"`; scanned PDFs and OCR also need the system `tesseract` binary.
  Without that binary, OCR is mock-tested only and unverified in CI; `/v1/rag/formats` reports
  `mock_tested_unverified_in_ci`.
- Legacy `.doc`, `.xls`, `.ppt`, `.epub`, email files, audio/video, and arbitrary archives.
- No layout-aware table/figure/formula extraction, page bounding boxes, or OCR confidence.
- OCR is plain text extraction, not layout-aware document understanding; verify OCR quality on
  your own corpus before trusting retrieval results.

### Which "proper techniques" are still absent
Production document RAG usually needs layout-aware parsing and OCR with downstream retrieval
evaluation, hierarchical/element-aware chunking, neural embeddings and reranking, rich
provenance, and contamination controls. AegisTrust currently uses word-window chunking
(`chunk_words=80`, overlap 20) and local hashed or TF-IDF/SVD embeddings. That is useful for
offline reproducibility, but it is not state-of-the-art retrieval.

Recommended upgrades before calling it production-grade:
- Use **Docling**, **Unstructured**, or **LlamaParse**-class parsers for PDF, tables, and OCR.
  Compare them on your own retrieval queries, not only on text extraction. See
  [Docling formats](https://docling-project.github.io/docling/usage/supported_formats) and
  [Unstructured chunking](https://docs.unstructured.io/open-source/core-functionality/chunking).
- Evaluate layout parsing on pages, tables, and handwriting with **OmniDocBench**-style checks.
- Measure end-to-end RAG, because OCR noise propagates into retrieval and answers. See
  [OHRBench](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_OCR_Hinders_RAG_Evaluating_the_Cascading_Impact_of_OCR_on_ICCV_2025_paper.pdf).
- Store document hash/version, parser and model version, page/bbox/element spans, and heading
  hierarchy. AegisTrust now stores source format, parser, title/count metadata, but not page or
  bounding-box spans.
- Keep eval questions and gold answers out of the retrieval corpus; add exact and near-duplicate
  contamination checks and canary strings.

## 6. Recommended Reliable-Autonomous-Agent Workflow

1. **Define real tasks** from production traces and issues, with sealed holdouts and
   contamination checks.
2. **Run n attempts per task** (n >= 3, prefer 5-10) and report `pass@1`, `pass@k`, and `pass^k`
   together. Never report a single run as reliability.
3. **Capture the full trajectory**: tools, actions, observations, errors, tokens, latency,
   diff, and final message. Keep test outcomes out of blind step scoring.
4. **Grade twice**: deterministic gates first, then process score (efficiency, verification,
   minimal diff, legibility). Use a position-swapped judge from another model family for
   subjective quality.
5. **Audit the grader**: mutation testing, surviving-mutant review, near-miss review, and
   suspect-test auditing.
6. **Track multi-checkpoint erosion** on one repository: LOC, duplication, complexity, failed
   checkpoints.
7. **Use a minimal-code workflow as an experiment** (Ponytail-style), not a rule; measure its
   effect on pass^k, review friction, and maintenance.
8. **Cluster production failures** and turn the top clusters into new regression eval tasks.

## 7. Commands

```bash
# Optional PDF/OCR parsers (system tesseract binary also required for OCR):
pip install -e ".[documents]"
python benchmarks/run_agent_eval_lab.py
python benchmarks/run_agent_eval_lab.py --json-out agent_eval_lab.json
uvicorn aegis_trust.app:app --reload
# POST /v1/eval/reliability, /v1/eval/trajectory, /v1/rag/ingest-file
```
