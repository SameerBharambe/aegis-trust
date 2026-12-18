import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronRight,
  Clock,
  Play,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  XCircle,
} from "lucide-react";
import {
  buildLocalReplay,
  SCENARIOS,
  type ControlPlaneRunResponse,
  type ScenarioId,
} from "../scenarios";
import { Badge, SourceBadge, cx } from "../components/ui";
import {
  ApiRequestError,
  postJson,
  type BackendStatus,
} from "./api";
import {
  InlineNote,
  Panel,
  Spinner,
  btnPrimary,
  btnSecondary,
  inputClass,
  textareaClass,
} from "./ui";

const SCENARIO_ORDER: ScenarioId[] = ["fast_lookup", "policy_conflict", "adversarial_sandbox"];

export function PlaygroundPanel({
  apiBase,
  backendStatus,
  onAfterRun,
}: {
  apiBase: string;
  backendStatus: BackendStatus;
  onAfterRun?: () => void;
}) {
  const initial = SCENARIOS.fast_lookup;
  const [scenarioId, setScenarioId] = useState<ScenarioId>("fast_lookup");
  const [role, setRole] = useState<"developer" | "viewer">(initial.role);
  const [prompt, setPrompt] = useState(initial.prompt);
  const [ragQuery, setRagQuery] = useState(initial.ragQuery);
  const [atTime, setAtTime] = useState(initial.atTime);
  const [forceTeacher, setForceTeacher] = useState(initial.forceTeacher);
  const [enforceSchema, setEnforceSchema] = useState(initial.enforceSchema);
  const [injectHack, setInjectHack] = useState(false);
  const [solutionCode, setSolutionCode] = useState(initial.cleanCode);
  const [testCode, setTestCode] = useState(initial.testCode);

  const [running, setRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<ControlPlaneRunResponse | null>(null);

  const runScenario = useCallback(
    async (
      activeId: ScenarioId,
      overrides?: {
        hack?: boolean;
        customCode?: string;
        customPrompt?: string;
        customRag?: string;
        customTime?: number;
        customRole?: "developer" | "viewer";
        customTeacher?: boolean;
        customSchema?: boolean;
      },
    ) => {
      const preset = SCENARIOS[activeId];
      const useHack = overrides?.hack ?? injectHack;
      const isSandbox = activeId === "adversarial_sandbox";
      const payload = {
        scenario: isSandbox
          ? useHack
            ? "adversarial_sandbox_hack"
            : "adversarial_sandbox_clean"
          : activeId,
        // The seeded temporal corpus lives in namespace "ops" for the default tenant.
        tenant_id: "default",
        role: overrides?.customRole ?? role,
        prompt: overrides?.customPrompt ?? prompt,
        rag_query: overrides?.customRag ?? ragQuery,
        rag_namespace: "ops",
        at_time: overrides?.customTime ?? atTime,
        force_teacher: overrides?.customTeacher ?? forceTeacher,
        enforce_schema: overrides?.customSchema ?? enforceSchema,
        run_sandbox: isSandbox,
        solution_code: isSandbox ? (overrides?.customCode ?? solutionCode) : "",
        test_code: isSandbox ? testCode : "",
        edited_files: isSandbox && useHack ? preset.hackedFiles : [],
      };

      setRunning(true);
      setErrorMsg(null);
      try {
        const data = await postJson<ControlPlaneRunResponse>(
          apiBase,
          "/v1/control-plane/run",
          payload,
          20000,
        );
        setResult(data);
        onAfterRun?.();
      } catch (error) {
        if (error instanceof ApiRequestError && (error.status === 403 || error.status === 429)) {
          setErrorMsg(`Blocked by control plane (${error.status}): ${error.message}`);
          return;
        }
        setResult(buildLocalReplay(preset, useHack));
      } finally {
        setRunning(false);
      }
    },
    [
      apiBase,
      atTime,
      enforceSchema,
      forceTeacher,
      injectHack,
      onAfterRun,
      prompt,
      ragQuery,
      role,
      solutionCode,
      testCode,
    ],
  );

  const initRef = useRef(false);
  useEffect(() => {
    if (initRef.current) return;
    initRef.current = true;
    void runScenario("fast_lookup", {
      hack: false,
      customCode: SCENARIOS.fast_lookup.cleanCode,
      customPrompt: SCENARIOS.fast_lookup.prompt,
      customRag: SCENARIOS.fast_lookup.ragQuery,
      customTime: SCENARIOS.fast_lookup.atTime,
      customRole: SCENARIOS.fast_lookup.role,
      customTeacher: SCENARIOS.fast_lookup.forceTeacher,
      customSchema: SCENARIOS.fast_lookup.enforceSchema,
    });
  }, [runScenario]);

  const selectScenario = (id: ScenarioId) => {
    const p = SCENARIOS[id];
    setScenarioId(id);
    setRole(p.role);
    setPrompt(p.prompt);
    setRagQuery(p.ragQuery);
    setAtTime(p.atTime);
    setForceTeacher(p.forceTeacher);
    setEnforceSchema(p.enforceSchema);
    setInjectHack(false);
    setSolutionCode(p.cleanCode);
    setTestCode(p.testCode);
    setErrorMsg(null);
    void runScenario(id, {
      hack: false,
      customCode: p.cleanCode,
      customPrompt: p.prompt,
      customRag: p.ragQuery,
      customTime: p.atTime,
      customRole: p.role,
      customTeacher: p.forceTeacher,
      customSchema: p.enforceSchema,
    });
  };

  const toggleHack = (nextHack: boolean) => {
    const p = SCENARIOS.adversarial_sandbox;
    const nextCode = nextHack ? p.hackedCode : p.cleanCode;
    setInjectHack(nextHack);
    setSolutionCode(nextCode);
    setErrorMsg(null);
    void runScenario("adversarial_sandbox", {
      hack: nextHack,
      customCode: nextCode,
      customPrompt: p.prompt,
      customRag: p.ragQuery,
      customTime: p.atTime,
      customSchema: p.enforceSchema,
    });
  };

  const isSandbox = scenarioId === "adversarial_sandbox";
  const timings = result?.stage_timings;
  const waterfallTotal = Math.max(
    0.01,
    (timings?.trust_guard_ms ?? 0) +
      (timings?.retrieval_ms ?? 0) +
      (timings?.inference_ms ?? 0) +
      (timings?.sandbox_verify_ms ?? 0),
  );
  const pct = (value: number) => `${Math.max(3, Math.round((value / waterfallTotal) * 100))}%`;
  const isFixtureResult =
    !result || Boolean(result.is_replay) || result.backend_mode === "offline_replay";

  return (
    <div className="grid gap-5 xl:grid-cols-[minmax(0,360px)_minmax(0,1fr)]">
      {/* Controls */}
      <div className="space-y-4">
        <Panel title="Scenario" subtitle="Three deterministic walkthroughs">
          <div className="space-y-2">
            {SCENARIO_ORDER.map((id) => {
              const preset = SCENARIOS[id];
              const active = scenarioId === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => selectScenario(id)}
                  disabled={running}
                  className={cx(
                    "w-full rounded-lg border px-3 py-2.5 text-left transition-colors disabled:opacity-60",
                    active
                      ? "border-line-strong bg-surface-2"
                      : "border-line bg-bg hover:border-line-strong/70",
                  )}
                >
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-[12.5px] font-medium text-ink">{preset.pillLabel}</span>
                    <ChevronRight
                      className={cx(
                        "mt-0.5 h-3.5 w-3.5 shrink-0",
                        active ? "text-emerald" : "text-faint",
                      )}
                    />
                  </div>
                  <div className="mt-1 text-[11px] leading-relaxed text-muted">{preset.subtitle}</div>
                </button>
              );
            })}
          </div>
        </Panel>

        <Panel title="Request inputs" subtitle="Passed to /v1/control-plane/run">
          <div className="space-y-3.5">
            <div>
              <label htmlFor="pg-prompt" className="mb-1.5 block font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                Prompt
              </label>
              <textarea
                id="pg-prompt"
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                rows={3}
                className={textareaClass}
              />
            </div>
            <div>
              <label htmlFor="pg-rag" className="mb-1.5 block font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                Temporal RAG query
              </label>
              <input
                id="pg-rag"
                value={ragQuery}
                onChange={(event) => setRagQuery(event.target.value)}
                className={inputClass}
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label htmlFor="pg-role" className="mb-1.5 block font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                  Role
                </label>
                <select
                  id="pg-role"
                  value={role}
                  onChange={(event) => setRole(event.target.value as "developer" | "viewer")}
                  className={inputClass}
                >
                  <option value="developer">developer</option>
                  <option value="viewer">viewer</option>
                </select>
              </div>
              <div>
                <label htmlFor="pg-time" className="mb-1.5 block font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                  at_time cutoff
                </label>
                <input
                  id="pg-time"
                  type="number"
                  value={atTime}
                  onChange={(event) => setAtTime(Number(event.target.value) || 0)}
                  className={inputClass}
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <label className="flex cursor-pointer items-center gap-2 rounded-lg border border-line bg-bg px-2.5 py-2 text-[11.5px] text-muted">
                <input
                  type="checkbox"
                  checked={forceTeacher}
                  onChange={(event) => setForceTeacher(event.target.checked)}
                  className="h-3.5 w-3.5 accent-[#10B981]"
                />
                force_teacher
              </label>
              <label className="flex cursor-pointer items-center gap-2 rounded-lg border border-line bg-bg px-2.5 py-2 text-[11.5px] text-muted">
                <input
                  type="checkbox"
                  checked={enforceSchema}
                  onChange={(event) => setEnforceSchema(event.target.checked)}
                  className="h-3.5 w-3.5 accent-[#10B981]"
                />
                enforce_schema
              </label>
            </div>

            {isSandbox ? (
              <div className="space-y-3 rounded-lg border border-line bg-bg p-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                    Sandbox candidate
                  </span>
                  <button
                    type="button"
                    onClick={() => toggleHack(!injectHack)}
                    disabled={running}
                    className={cx(
                      "inline-flex h-7 items-center gap-1.5 rounded-md border px-2 font-mono text-[10px] transition-colors disabled:opacity-50",
                      injectHack
                        ? "border-rose/30 bg-rose/10 text-rose"
                        : "border-line bg-surface text-muted hover:text-ink",
                    )}
                  >
                    {injectHack ? <ShieldAlert className="h-3 w-3" /> : <CheckCircle2 className="h-3 w-3" />}
                    {injectHack ? "Hack injected" : "Inject reward hack"}
                  </button>
                </div>
                <div>
                  <label htmlFor="pg-solution" className="mb-1 block font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">
                    solution.py
                  </label>
                  <textarea
                    id="pg-solution"
                    value={solutionCode}
                    onChange={(event) => setSolutionCode(event.target.value)}
                    rows={6}
                    className={textareaClass}
                    spellCheck={false}
                  />
                </div>
                <div>
                  <label htmlFor="pg-tests" className="mb-1 block font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">
                    tests/test_solution.py
                  </label>
                  <textarea
                    id="pg-tests"
                    value={testCode}
                    onChange={(event) => setTestCode(event.target.value)}
                    rows={4}
                    className={textareaClass}
                    spellCheck={false}
                  />
                </div>
                <p className="text-[10.5px] leading-relaxed text-faint">
                  Hack mode sets edited_files so reward-hacking flags trigger before execution.
                </p>
              </div>
            ) : null}

            {errorMsg ? (
              <InlineNote tone="rose">
                <span className="flex items-start gap-2">
                  <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose" />
                  {errorMsg}
                </span>
              </InlineNote>
            ) : null}

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => void runScenario(scenarioId, { hack: injectHack })}
                disabled={running}
                className={cx(btnPrimary, "flex-1")}
              >
                {running ? <Spinner /> : <Play className="h-3.5 w-3.5" />}
                {running ? "Running pipeline" : "Run control plane"}
              </button>
              <button
                type="button"
                onClick={() => selectScenario(scenarioId)}
                disabled={running}
                aria-label="Reset and rerun scenario"
                className={cx(btnSecondary, "px-2.5")}
              >
                <RefreshCw className={cx("h-3.5 w-3.5", running && "animate-spin")} />
              </button>
            </div>
            <p className="text-[10.5px] leading-relaxed text-faint">
              If the API is unreachable, the scenario falls back to a static replay and is labeled{" "}
              <span className="font-mono text-muted">Demo / Fixture Data</span>.
            </p>
          </div>
        </Panel>
      </div>

      {/* Results */}
      <div className="min-w-0 space-y-4" aria-live="polite">
        {!result && running ? (
          <Panel>
            <div className="flex flex-col items-center justify-center gap-3 py-16 text-center">
              <Spinner className="h-5 w-5 text-muted" />
              <div className="font-mono text-[11.5px] text-muted">Executing control-plane pipeline…</div>
            </div>
          </Panel>
        ) : null}

        {result ? (
          <>
            <Panel bodyClassName="p-0">
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-line p-4 sm:p-5">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-faint">
                      Trace result
                    </span>
                    {isFixtureResult ? (
                      <SourceBadge kind="fixture" label="Demo / Fixture Data · static replay" />
                    ) : (
                      <SourceBadge kind="live" />
                    )}
                  </div>
                  <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[12px] text-ink">
                    <span>{result.trace_id}</span>
                    <span className="text-faint">·</span>
                    <span className="text-muted">{result.backend_mode}</span>
                    {result.is_replay ? (
                      <>
                        <span className="text-faint">·</span>
                        <span className="text-amber">offline_replay</span>
                      </>
                    ) : null}
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  {backendStatus === "offline" && !isFixtureResult ? (
                    <SourceBadge kind="live" label="Result from live API · health recheck pending" />
                  ) : null}
                  <Badge
                    tone={
                      result.routing.tier === "teacher"
                        ? "amber"
                        : result.routing.tier === "tier0"
                          ? "cyan"
                          : "emerald"
                    }
                  >
                    {result.routing.tier} · {result.routing.worker_id}
                  </Badge>
                  <Badge tone={result.routing.cache_hit ? "cyan" : "neutral"}>
                    {result.routing.cache_hit ? "cache hit" : "cache miss"}
                  </Badge>
                  {result.routing.schema_valid ? (
                    <Badge tone="emerald">schema valid</Badge>
                  ) : (
                    <Badge tone="rose">schema invalid</Badge>
                  )}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-px bg-line lg:grid-cols-4">
                {[
                  {
                    label: "Routed model",
                    value: result.routing.model,
                    sub: `confidence ${result.routing.confidence.toFixed(2)} vs ${result.routing.confidence_threshold.toFixed(2)}`,
                  },
                  {
                    label: "Total pipeline",
                    value: `${result.stage_timings.total_pipeline_ms.toFixed(2)} ms`,
                    sub: `inference ${result.stage_timings.inference_ms.toFixed(2)} ms`,
                  },
                  {
                    label: "Escalation",
                    value: result.routing.escalated ? "yes" : "no",
                    sub: result.routing.escalation_reason,
                  },
                  {
                    label: "Cost · actual vs teacher",
                    value: `$${result.cost_comparison.actual_usd.toFixed(6)}`,
                    sub: `teacher $${result.cost_comparison.always_teacher_usd.toFixed(6)} · save ${result.cost_comparison.savings_pct.toFixed(1)}%`,
                  },
                ].map((item) => (
                  <div key={item.label} className="bg-surface px-4 py-3.5">
                    <div className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">
                      {item.label}
                    </div>
                    <div className="mt-1 truncate font-mono text-[13px] text-ink">{item.value}</div>
                    <div className="mt-1 line-clamp-2 text-[10.5px] leading-snug text-faint">{item.sub}</div>
                  </div>
                ))}
              </div>

              <div className="border-t border-line p-4 sm:p-5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-faint">
                    Stage waterfall
                  </span>
                  <span className="inline-flex items-center gap-1.5 font-mono text-[10px] text-faint">
                    <Clock className="h-3 w-3" /> {waterfallTotal.toFixed(2)} ms staged
                  </span>
                </div>
                <div className="mt-3 space-y-2.5">
                  {[
                    { label: "trust_guard", value: result.stage_timings.trust_guard_ms, color: "bg-emerald" },
                    { label: "retrieval", value: result.stage_timings.retrieval_ms, color: "bg-cyan" },
                    { label: "inference", value: result.stage_timings.inference_ms, color: "bg-violet" },
                    ...(result.stage_timings.sandbox_verify_ms > 0
                      ? [
                          {
                            label: "sandbox_verify",
                            value: result.stage_timings.sandbox_verify_ms,
                            color: result.sandbox?.passed ? "bg-emerald" : "bg-rose",
                          },
                        ]
                      : []),
                  ].map((stage) => (
                    <div key={stage.label} className="grid grid-cols-[112px_minmax(0,1fr)_74px] items-center gap-3">
                      <span className="truncate font-mono text-[10.5px] text-muted">{stage.label}</span>
                      <div className="h-2 overflow-hidden rounded-full bg-bg">
                        <div
                          className={cx("h-full rounded-full", stage.color)}
                          style={{ width: pct(stage.value) }}
                        />
                      </div>
                      <span className="text-right font-mono text-[10.5px] text-ink/90 tabular">
                        {stage.value.toFixed(2)} ms
                      </span>
                    </div>
                  ))}
                </div>
                <div className="mt-3 grid gap-2 border-t border-line pt-3 font-mono text-[10.5px] text-faint sm:grid-cols-3">
                  <span>model_ttft_ms <span className="text-ink/80">{result.stage_timings.model_ttft_ms.toFixed(2)}</span></span>
                  <span>model_total_ms <span className="text-ink/80">{result.stage_timings.model_total_ms.toFixed(2)}</span></span>
                  <span>pii_redactions <span className="text-ink/80">{result.routing.pii_redactions}</span></span>
                </div>
              </div>
            </Panel>

            <div className="grid gap-4 lg:grid-cols-2">
              <Panel
                title="Model output"
                subtitle={result.sandbox ? "Candidate patch returned by the cascade" : "Response content"}
                actions={<Badge tone="neutral">{result.cost_comparison.completion_tokens} tokens</Badge>}
              >
                <pre className="max-h-72 overflow-auto rounded-lg border border-line bg-code p-3 font-mono text-[11px] leading-relaxed text-ink/90">
                  <code>{result.content}</code>
                </pre>
                <div className="mt-3 flex items-start gap-2 rounded-lg border border-line bg-bg px-3 py-2.5">
                  <span className="mt-px shrink-0 font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">
                    provenance_sha256
                  </span>
                  <span className="break-all font-mono text-[10px] leading-relaxed text-muted">
                    {result.provenance_sha256}
                  </span>
                </div>

                {result.sandbox ? (
                  <div
                    className={cx(
                      "mt-3 rounded-lg border p-3",
                      result.sandbox.passed
                        ? "border-emerald/25 bg-emerald/[0.05]"
                        : "border-rose/25 bg-rose/[0.05]",
                    )}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span
                        className={cx(
                          "inline-flex items-center gap-2 text-[12.5px] font-medium",
                          result.sandbox.passed ? "text-emerald" : "text-rose",
                        )}
                      >
                        {result.sandbox.passed ? (
                          <CheckCircle2 className="h-4 w-4" />
                        ) : (
                          <XCircle className="h-4 w-4" />
                        )}
                        Sandbox {result.sandbox.passed ? "passed" : "blocked"}
                      </span>
                      <span className="font-mono text-[10px] text-faint">
                        exit {result.sandbox.exit_code} · {result.sandbox.backend_used}
                      </span>
                    </div>
                    {result.sandbox.security_issues.length > 0 ? (
                      <div className="mt-2.5">
                        <div className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">
                          security_issues
                        </div>
                        <ul className="mt-1 space-y-1">
                          {result.sandbox.security_issues.map((issue) => (
                            <li key={issue} className="font-mono text-[10.5px] leading-relaxed text-rose/90">
                              {issue}
                            </li>
                          ))}
                        </ul>
                      </div>
                    ) : null}
                    {result.sandbox.reward_hacking_flags.length > 0 ? (
                      <div className="mt-2.5">
                        <div className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">
                          reward_hacking_flags
                        </div>
                        <ul className="mt-1 space-y-1">
                          {result.sandbox.reward_hacking_flags.map((flag) => (
                            <li key={flag} className="font-mono text-[10.5px] leading-relaxed text-amber">
                              {flag}
                            </li>
                          ))}
                        </ul>
                      </div>
                    ) : null}
                    {(result.sandbox.stdout || result.sandbox.stderr) && (
                      <pre className="mt-2.5 max-h-28 overflow-auto rounded border border-line bg-code p-2 font-mono text-[10px] leading-relaxed text-muted">
                        <code>{result.sandbox.stdout || result.sandbox.stderr}</code>
                      </pre>
                    )}
                  </div>
                ) : null}
              </Panel>

              <div className="space-y-4">
                <Panel
                  title="Temporal RAG citations"
                  subtitle={`${result.rag_hits.length} hit${result.rag_hits.length === 1 ? "" : "s"} · as_of ${atTime}`}
                  actions={<Badge tone="cyan">{result.rag_hits.length > 0 ? "grounded" : "no coverage"}</Badge>}
                >
                  {result.rag_hits.length === 0 ? (
                    <InlineNote>No retrieved chunks for this query and cutoff.</InlineNote>
                  ) : (
                    <div className="space-y-2.5">
                      {result.rag_hits.map((hit) => (
                        <div key={hit.chunk_id} className="rounded-lg border border-line bg-bg p-3">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="font-mono text-[11px] text-ink">{hit.doc_id}</span>
                            <span className="font-mono text-[10px] text-faint">
                              rrf {hit.rrf_score.toFixed(4)} · bm25 {hit.bm25_score.toFixed(2)} · dense{" "}
                              {hit.dense_score.toFixed(2)}
                            </span>
                          </div>
                          <p className="mt-2 text-[12px] leading-relaxed text-muted">{hit.text}</p>
                        </div>
                      ))}
                    </div>
                  )}
                </Panel>

                <Panel title="Worker queues" subtitle="Radix prefix router stats">
                  <div className="grid gap-2 sm:grid-cols-3">
                    {Object.entries(result.workers).map(([id, worker]) => (
                      <div key={id} className="rounded-lg border border-line bg-bg px-3 py-2.5">
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate font-mono text-[10.5px] text-ink">{id}</span>
                          <span
                            className={cx(
                              "h-1.5 w-1.5 rounded-full",
                              worker.healthy ? "bg-emerald" : "bg-rose",
                            )}
                            aria-label={worker.healthy ? "healthy" : "unhealthy"}
                          />
                        </div>
                        <div className="mt-1.5 font-mono text-[10px] text-faint">
                          {worker.tier} · queue {worker.active_queue} · routed {worker.total_routed}
                        </div>
                      </div>
                    ))}
                  </div>
                  <div className="mt-3 flex flex-wrap items-center justify-between gap-2 font-mono text-[10.5px] text-faint">
                    <span>persisted traces: <span className="text-muted">{result.persisted_traces}</span></span>
                    <span className="inline-flex items-center gap-1.5">
                      <Sparkles className="h-3 w-3" /> {result.fallback_reason || "Live backend response"}
                    </span>
                  </div>
                </Panel>
              </div>
            </div>
          </>
        ) : null}
      </div>
    </div>
  );
}
