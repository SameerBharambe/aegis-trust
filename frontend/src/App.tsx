import { useCallback, useEffect, useState } from "react";
import {
  BenchmarksSnapshot,
  buildLocalReplay,
  ControlPlaneRunResponse,
  DEFAULT_BENCHMARKS,
  LedgerRow,
  SCENARIOS,
  ScenarioId,
} from "./scenarios";

type BackendStatus = "warming" | "live" | "replay";
type ActiveTab = "playground" | "benchmarks";
type RetrievalView = "scifact_public" | "ops_temporal_docs";

const DEFAULT_API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

export default function App() {
  const [apiBase, setApiBase] = useState<string>(DEFAULT_API_BASE);
  const [activeTab, setActiveTab] = useState<ActiveTab>("playground");
  const [retrievalView, setRetrievalView] = useState<RetrievalView>("scifact_public");
  const [benchmarks, setBenchmarks] = useState<BenchmarksSnapshot>(DEFAULT_BENCHMARKS);
  const [backendStatus, setBackendStatus] = useState<BackendStatus>("warming");
  const [backendMeta, setBackendMeta] = useState<{
    mode: string;
    wal: boolean;
    traces: number;
  }>({ mode: "deterministic_fallback", wal: false, traces: 0 });

  const [scenarioId, setScenarioId] = useState<ScenarioId>("fast_lookup");
  const [role, setRole] = useState<"developer" | "viewer">("developer");
  const [prompt, setPrompt] = useState(SCENARIOS.fast_lookup.prompt);
  const [ragQuery, setRagQuery] = useState(SCENARIOS.fast_lookup.ragQuery);
  const [atTime, setAtTime] = useState<number>(SCENARIOS.fast_lookup.atTime);
  const [forceTeacher, setForceTeacher] = useState(false);
  const [enforceSchema, setEnforceSchema] = useState(false);
  const [injectHack, setInjectHack] = useState(false);
  const [solutionCode, setSolutionCode] = useState(SCENARIOS.adversarial_sandbox.cleanCode);
  const [testCode, setTestCode] = useState(SCENARIOS.adversarial_sandbox.testCode);

  const [running, setRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<ControlPlaneRunResponse | null>(null);
  const [ledgerRows, setLedgerRows] = useState<LedgerRow[]>([]);

  const pingHealth = useCallback(async () => {
    setBackendStatus("warming");
    try {
      const controller = new AbortController();
      const timer = window.setTimeout(() => controller.abort(), 5000);
      const res = await fetch(`${apiBase}/healthz`, { signal: controller.signal });
      window.clearTimeout(timer);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setBackendStatus("live");
      setBackendMeta({
        mode: String(data.configured_mode ?? data.backend_mode ?? "deterministic_fallback"),
        wal: Boolean(data.ledger_wal),
        traces: Number(data.persisted_traces ?? 0),
      });
      return true;
    } catch {
      setBackendStatus("replay");
      return false;
    }
  }, [apiBase]);

  const executeRun = useCallback(
    async (override?: {
      id?: ScenarioId;
      hack?: boolean;
      customCode?: string;
      customPrompt?: string;
      customRag?: string;
      customTime?: number;
      customRole?: "developer" | "viewer";
      customTeacher?: boolean;
      customSchema?: boolean;
    }) => {
      const activeId = override?.id ?? scenarioId;
      const preset = SCENARIOS[activeId];
      const useHack = override?.hack ?? injectHack;
      const isSandbox = activeId === "adversarial_sandbox";
      const reqPayload = {
        scenario: isSandbox
          ? useHack
            ? "adversarial_sandbox_hack"
            : "adversarial_sandbox_clean"
          : activeId,
        tenant_id: "demo-recruiter",
        role: override?.customRole ?? role,
        prompt: override?.customPrompt ?? prompt,
        rag_query: override?.customRag ?? ragQuery,
        rag_namespace: "ops",
        at_time: override?.customTime ?? atTime,
        force_teacher: override?.customTeacher ?? forceTeacher,
        enforce_schema: override?.customSchema ?? enforceSchema,
        run_sandbox: isSandbox,
        solution_code: isSandbox ? (override?.customCode ?? solutionCode) : "",
        test_code: isSandbox ? testCode : "",
        edited_files: isSandbox && useHack ? preset.hackedFiles : [],
      };

      setRunning(true);
      setErrorMsg(null);
      try {
        const res = await fetch(`${apiBase}/v1/control-plane/run`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(reqPayload),
        });
        if (!res.ok) {
          const errJson = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
          if (res.status === 403 || res.status === 429) {
            setErrorMsg(`Blocked by Control Plane (${res.status}): ${errJson.detail}`);
            setRunning(false);
            return;
          }
          throw new Error(errJson.detail ?? `HTTP ${res.status}`);
        }
        const data: ControlPlaneRunResponse = await res.json();
        setResult(data);
        setBackendStatus("live");
        const tracesRes = await fetch(`${apiBase}/v1/ledger/traces?limit=6`).catch(() => null);
        if (tracesRes && tracesRes.ok) {
          const td = await tracesRes.json();
          setLedgerRows(td.traces ?? []);
          setBackendMeta((prev) => ({ ...prev, traces: Number(td.count ?? prev.traces) }));
        }
      } catch {
        setBackendStatus("replay");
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
      prompt,
      ragQuery,
      role,
      scenarioId,
      solutionCode,
      testCode,
    ],
  );

  useEffect(() => {
    void (async () => {
      const ok = await pingHealth();
      if (ok) {
        fetch(`${apiBase}/v1/benchmarks`)
          .then((r) => (r.ok ? r.json() : null))
          .then((b) => {
            if (b) setBenchmarks(b);
          })
          .catch(() => null);
      }
      await executeRun({
        id: "fast_lookup",
        hack: false,
        customPrompt: SCENARIOS.fast_lookup.prompt,
        customRag: SCENARIOS.fast_lookup.ragQuery,
        customTime: SCENARIOS.fast_lookup.atTime,
        customRole: SCENARIOS.fast_lookup.role,
        customTeacher: false,
        customSchema: false,
      });
    })();
    // Initial boot run only
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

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
    void executeRun({
      id,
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
    void executeRun({
      id: "adversarial_sandbox",
      hack: nextHack,
      customCode: nextCode,
    });
  };

  const timings = result?.stage_timings;
  const waterfallTotal = Math.max(
    0.01,
    (timings?.trust_guard_ms ?? 0) +
      (timings?.retrieval_ms ?? 0) +
      (timings?.inference_ms ?? 0) +
      (timings?.sandbox_verify_ms ?? 0),
  );
  const pct = (val: number) => `${Math.max(4, Math.round((val / waterfallTotal) * 100))}%`;

  return (
    <div className="min-h-screen bg-[#0B0F19] text-slate-100">
      {/* Top Control Plane Bar */}
      <header className="border-b border-slate-800/90 bg-[#0E1424]/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-5 py-3.5">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-sky-500/40 bg-sky-500/10 font-mono text-sm font-bold text-sky-400">
              AT
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-semibold tracking-tight text-slate-50">
                  AegisTrust Glass-Box Control Plane
                </h1>
                <span className="rounded border border-slate-700 bg-slate-800/70 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                  Zero-Cost Edge + WAL Architecture
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Radix KV Cascade · Temporal Hybrid RAG (BM25 + RRF) · AST &amp; Pytest Sandbox ·
                SQLite WAL
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <div className="flex rounded-lg border border-slate-800 bg-[#0B0F19] p-0.5 font-mono text-xs">
              <button
                onClick={() => setActiveTab("playground")}
                className={`rounded-md px-3 py-1 transition ${
                  activeTab === "playground"
                    ? "bg-sky-500/20 font-semibold text-sky-300"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                1. Live Playground
              </button>
              <button
                onClick={() => setActiveTab("benchmarks")}
                className={`rounded-md px-3 py-1 transition ${
                  activeTab === "benchmarks"
                    ? "bg-sky-500/20 font-semibold text-sky-300"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                2. Benchmark Explorer
              </button>
            </div>

            <div className="flex items-center gap-1.5 rounded-md border border-slate-800 bg-[#0B0F19] px-2.5 py-1">
              <span className="font-mono text-[10px] uppercase text-slate-500">API</span>
              <input
                type="text"
                value={apiBase}
                onChange={(e) => setApiBase(e.target.value.replace(/\/$/, ""))}
                placeholder="same-origin (/v1)"
                className="w-44 bg-transparent font-mono text-xs text-slate-200 placeholder-slate-600 focus:outline-none"
              />
              <button
                onClick={() => void pingHealth()}
                className="rounded border border-slate-700 px-1.5 py-0.5 font-mono text-[10px] text-slate-300 hover:border-sky-500/60 hover:text-sky-300"
              >
                Ping
              </button>
            </div>

            {backendStatus === "live" ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 font-mono text-xs text-emerald-300">
                <span className="h-2 w-2 rounded-full bg-emerald-400" />
                Live ({backendMeta.wal ? "SQLite WAL" : "Memory"} ·{" "}
                {result?.backend_mode ?? backendMeta.mode})
              </span>
            ) : backendStatus === "warming" ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 font-mono text-xs text-amber-300">
                <span className="h-2 w-2 animate-pulse rounded-full bg-amber-400" />
                Backend: Warming up (/healthz)...
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 font-mono text-xs text-amber-300">
                <span className="h-2 w-2 rounded-full bg-amber-400" />
                Interactive Replay Mode (Backend Offline)
              </span>
            )}
          </div>
        </div>
      </header>

      {/* Main Workspace */}
      {activeTab === "benchmarks" ? (
        <main className="mx-auto max-w-[1440px] space-y-5 px-5 py-5">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#111827]/90 p-4">
            <div>
              <h2 className="font-mono text-sm font-semibold text-sky-400">
                VERIFIED EVALUATION SUITE (run_bench.py · run_rag_ablation.py · mteb/scifact)
              </h2>
              <p className="mt-1 text-xs text-slate-400">
                Zero external API calls required — inspect reproducible retrieval, cascade Pareto,
                burst queue bounds, and alignment metrics directly.
              </p>
            </div>
            <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 font-mono text-xs text-emerald-300">
              13/13 Pytest · Bandit 0 Issues
            </span>
          </div>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
            {/* Retrieval Comparison */}
            <section className="rounded-xl border border-slate-800 bg-[#111827]/90 p-4">
              <div className="mb-3 flex items-center justify-between gap-2">
                <span className="font-mono text-xs font-semibold uppercase text-indigo-400">
                  Retrieval Evals
                </span>
                <div className="flex rounded border border-slate-800 bg-[#0B0F19] p-0.5 font-mono text-[10px]">
                  <button
                    onClick={() => setRetrievalView("scifact_public")}
                    className={`rounded px-2 py-0.5 ${
                      retrievalView === "scifact_public"
                        ? "bg-indigo-500/20 text-indigo-300"
                        : "text-slate-400"
                    }`}
                  >
                    BeIR SciFact
                  </button>
                  <button
                    onClick={() => setRetrievalView("ops_temporal_docs")}
                    className={`rounded px-2 py-0.5 ${
                      retrievalView === "ops_temporal_docs"
                        ? "bg-indigo-500/20 text-indigo-300"
                        : "text-slate-400"
                    }`}
                  >
                    Ops Docs
                  </button>
                </div>
              </div>

              <div className="mb-3 font-mono text-[11px] text-slate-400">
                {benchmarks.retrieval[retrievalView].dataset} ·{" "}
                <span className="text-slate-200">{benchmarks.retrieval[retrievalView].metric}</span>
              </div>

              <div className="space-y-3">
                {benchmarks.retrieval[retrievalView].bars.map((bar, idx) => (
                  <div key={bar.label}>
                    <div className="mb-1 flex justify-between font-mono text-xs">
                      <span className="text-slate-200">{bar.label}</span>
                      <span className="text-sky-300">
                        {bar.score.toFixed(4)}{" "}
                        <span className="text-[10px] text-slate-400">({bar.secondary})</span>
                      </span>
                    </div>
                    <div className="h-3 w-full overflow-hidden rounded bg-[#0B0F19]">
                      <div
                        style={{ width: `${Math.round(bar.score * 100)}%` }}
                        className={`h-full rounded ${
                          idx === 0
                            ? "bg-sky-400"
                            : idx === 1
                              ? "bg-indigo-400"
                              : "bg-slate-500"
                        }`}
                      />
                    </div>
                  </div>
                ))}
              </div>

              <p className="mt-4 rounded-lg border border-slate-800 bg-[#0B0F19] p-2.5 text-xs text-slate-300">
                {benchmarks.retrieval[retrievalView].takeaway}
              </p>
            </section>

            {/* Cascade Latency vs Cost */}
            <section className="rounded-xl border border-slate-800 bg-[#111827]/90 p-4">
              <div className="mb-3 font-mono text-xs font-semibold uppercase text-emerald-400">
                Cascade Latency &amp; Cost Trade-Off
              </div>

              <div className="space-y-4">
                <div>
                  <div className="mb-1 flex justify-between font-mono text-xs">
                    <span className="text-slate-300">TTFT P50 (Simulated)</span>
                    <span className="text-emerald-300">
                      {benchmarks.cascade.proposed.ttft_ms} vs{" "}
                      {benchmarks.cascade.baseline.ttft_ms} ms (
                      {benchmarks.cascade.proposed.ttft_delta_pct}%)
                    </span>
                  </div>
                  <div className="space-y-1.5 rounded border border-slate-800 bg-[#0B0F19] p-2">
                    <div className="flex items-center gap-2 font-mono text-[10px] text-slate-400">
                      <span className="w-24">Teacher Only</span>
                      <div className="h-2.5 w-full rounded bg-slate-600" />
                    </div>
                    <div className="flex items-center gap-2 font-mono text-[10px] text-emerald-300">
                      <span className="w-24">Radix Cascade</span>
                      <div
                        style={{
                          width: `${Math.round(
                            (benchmarks.cascade.proposed.ttft_ms /
                              benchmarks.cascade.baseline.ttft_ms) *
                              100,
                          )}%`,
                        }}
                        className="h-2.5 rounded bg-emerald-400"
                      />
                    </div>
                  </div>
                </div>

                <div>
                  <div className="mb-1 flex justify-between font-mono text-xs">
                    <span className="text-slate-300">40-Req Simulated Cost</span>
                    <span className="text-emerald-300">
                      ${benchmarks.cascade.proposed.cost_usd} ({benchmarks.cascade.proposed.cost_delta_pct}%)
                    </span>
                  </div>
                  <div className="space-y-1.5 rounded border border-slate-800 bg-[#0B0F19] p-2">
                    <div className="flex items-center gap-2 font-mono text-[10px] text-slate-400">
                      <span className="w-24">Always $0.00168</span>
                      <div className="h-2.5 w-full rounded bg-slate-600" />
                    </div>
                    <div className="flex items-center gap-2 font-mono text-[10px] text-sky-300">
                      <span className="w-24">$0.000546</span>
                      <div
                        style={{
                          width: `${Math.round(
                            (benchmarks.cascade.proposed.cost_usd /
                              benchmarks.cascade.baseline.cost_usd) *
                              100,
                          )}%`,
                        }}
                        className="h-2.5 rounded bg-sky-400"
                      />
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2 font-mono text-xs">
                  <div className="rounded-lg border border-slate-800 bg-[#0B0F19] p-2.5">
                    <div className="text-[10px] text-slate-400">KV Cache Hit</div>
                    <div className="text-sm font-bold text-sky-300">
                      {Math.round(benchmarks.cascade.proposed.cache_hit_rate * 100)}%
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-[#0B0F19] p-2.5">
                    <div className="text-[10px] text-slate-400">Live ASGI WAL</div>
                    <div className="text-sm font-bold text-emerald-300">
                      {benchmarks.cascade.live_asgi_wal.ci_req_per_sec} req/s CI
                    </div>
                  </div>
                </div>
              </div>
            </section>

            {/* Burst Queue & Safety Alignment */}
            <section className="rounded-xl border border-slate-800 bg-[#111827]/90 p-4">
              <div className="mb-3 font-mono text-xs font-semibold uppercase text-amber-300">
                Burst Queue Bounds &amp; Judge Evals
              </div>

              <div className="space-y-4">
                <div>
                  <div className="mb-1 flex justify-between font-mono text-xs">
                    <span className="text-slate-300">Hot Prefix Peak Queue</span>
                    <span className="text-amber-300">
                      {benchmarks.burst_and_safety.radix_qmax_depth} vs{" "}
                      {benchmarks.burst_and_safety.uncapped_queue_depth} queued (3x flatter)
                    </span>
                  </div>
                  <div className="space-y-1.5 rounded border border-slate-800 bg-[#0B0F19] p-2">
                    <div className="flex items-center gap-2 font-mono text-[10px] text-slate-400">
                      <span className="w-24">Uncapped Pin</span>
                      <div className="h-2.5 w-full rounded bg-rose-400/75" />
                    </div>
                    <div className="flex items-center gap-2 font-mono text-[10px] text-amber-300">
                      <span className="w-24">Radix Q_max=4</span>
                      <div style={{ width: "33%" }} className="h-2.5 rounded bg-amber-400" />
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2 font-mono text-xs">
                  <div className="rounded-lg border border-slate-800 bg-[#0B0F19] p-2.5">
                    <div className="text-[10px] text-slate-400">Judge Cohen Kappa</div>
                    <div className="text-sm font-bold text-slate-100">
                      {benchmarks.burst_and_safety.judge_cohens_kappa}
                    </div>
                    <div className="text-[10px] text-slate-500">(A,B)/(B,A) swapped</div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-[#0B0F19] p-2.5">
                    <div className="text-[10px] text-slate-400">Context Retention</div>
                    <div className="text-sm font-bold text-slate-100">
                      {benchmarks.burst_and_safety.context_rot_retention}
                    </div>
                    <div className="text-[10px] text-slate-500">Long-context score</div>
                  </div>
                </div>

                <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-3 font-mono text-xs">
                  <div className="font-semibold text-emerald-300">
                    Continual RL Bootstrap Gate: PROMOTE ={" "}
                    {String(benchmarks.burst_and_safety.continual_bootstrap_promote).toUpperCase()}
                  </div>
                  <div className="mt-1 text-[11px] text-slate-300">
                    Target LCB90: +{benchmarks.burst_and_safety.target_lcb90} · Anchor LCB90: +
                    {benchmarks.burst_and_safety.anchor_lcb90} (Zero forgetting)
                  </div>
                </div>
              </div>
            </section>
          </div>
        </main>
      ) : (
        <main className="mx-auto grid max-w-[1440px] grid-cols-1 gap-5 px-5 py-5 lg:grid-cols-12">
        {/* LEFT PANE: Scenario Pills & Playground Controls */}
        <section className="space-y-4 lg:col-span-5">
          <div className="rounded-xl border border-slate-800 bg-[#111827]/90 p-4">
            <div className="mb-2.5 flex items-center justify-between">
              <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-sky-400">
                One-Click Recruiter Scenarios
              </span>
              <span className="font-mono text-[11px] text-slate-500">Zero Typing Needed</span>
            </div>

            <div className="grid grid-cols-1 gap-2">
              {(Object.keys(SCENARIOS) as ScenarioId[]).map((id) => {
                const p = SCENARIOS[id];
                const active = scenarioId === id;
                return (
                  <button
                    key={id}
                    onClick={() => selectScenario(id)}
                    className={`rounded-lg border px-3.5 py-2.5 text-left transition ${
                      active
                        ? "border-sky-500/70 bg-sky-500/10"
                        : "border-slate-800 bg-[#0B0F19]/80 hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span
                        className={`text-xs font-semibold ${
                          active ? "text-sky-300" : "text-slate-200"
                        }`}
                      >
                        {p.pillLabel}
                      </span>
                      {active && (
                        <span className="rounded bg-sky-500/20 px-1.5 py-0.5 font-mono text-[10px] text-sky-300">
                          ACTIVE
                        </span>
                      )}
                    </div>
                    <p className="mt-1 text-[11px] text-slate-400">{p.subtitle}</p>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Playground Parameters */}
          <div className="space-y-3 rounded-xl border border-slate-800 bg-[#111827]/90 p-4">
            <div className="flex items-center justify-between">
              <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-slate-300">
                Request &amp; Policy Parameters
              </span>
              <div className="flex items-center gap-2">
                <label className="font-mono text-[11px] text-slate-400">Role</label>
                <select
                  value={role}
                  onChange={(e) => setRole(e.target.value as "developer" | "viewer")}
                  className="rounded border border-slate-700 bg-[#0B0F19] px-2 py-1 font-mono text-xs text-slate-200"
                >
                  <option value="developer">developer</option>
                  <option value="viewer">viewer (RBAC deny sandbox)</option>
                </select>
              </div>
            </div>

            <div>
              <label className="mb-1 block font-mono text-[11px] text-slate-400">
                User Prompt (PII auto-redacted by TrustPolicyGuard)
              </label>
              <textarea
                rows={2}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                className="w-full rounded-lg border border-slate-800 bg-[#0B0F19] p-2.5 font-mono text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-3 gap-2">
              <div className="col-span-2">
                <label className="mb-1 block font-mono text-[11px] text-slate-400">
                  Temporal RAG Query
                </label>
                <input
                  type="text"
                  value={ragQuery}
                  onChange={(e) => setRagQuery(e.target.value)}
                  className="w-full rounded-lg border border-slate-800 bg-[#0B0F19] px-2.5 py-1.5 font-mono text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block font-mono text-[11px] text-slate-400">
                  as_of_time (t)
                </label>
                <input
                  type="number"
                  value={atTime}
                  onChange={(e) => setAtTime(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-800 bg-[#0B0F19] px-2.5 py-1.5 font-mono text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-4 pt-1 text-xs text-slate-300">
              <label className="flex cursor-pointer items-center gap-1.5 font-mono text-[11px]">
                <input
                  type="checkbox"
                  checked={forceTeacher}
                  onChange={(e) => setForceTeacher(e.target.checked)}
                  className="rounded border-slate-700 bg-[#0B0F19]"
                />
                Force Teacher-32B
              </label>
              <label className="flex cursor-pointer items-center gap-1.5 font-mono text-[11px]">
                <input
                  type="checkbox"
                  checked={enforceSchema}
                  onChange={(e) => setEnforceSchema(e.target.checked)}
                  className="rounded border-slate-700 bg-[#0B0F19]"
                />
                Enforce JSON Schema
              </label>
            </div>

            {scenarioId === "adversarial_sandbox" && (
              <div className="space-y-2 rounded-lg border border-slate-800 bg-[#0B0F19] p-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-[11px] font-semibold text-amber-300">
                    Candidate Solution Code (solution.py)
                  </span>
                  <div className="flex gap-1.5">
                    <button
                      onClick={() => toggleHack(false)}
                      className={`rounded px-2 py-1 font-mono text-[10px] font-semibold ${
                        !injectHack
                          ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                          : "bg-slate-800 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      Clean Fix
                    </button>
                    <button
                      onClick={() => toggleHack(true)}
                      className={`rounded px-2 py-1 font-mono text-[10px] font-semibold ${
                        injectHack
                          ? "bg-rose-500/20 text-rose-300 ring-1 ring-rose-500/40"
                          : "bg-slate-800 text-slate-400 hover:text-rose-300"
                      }`}
                    >
                      Inject Reward Hack
                    </button>
                  </div>
                </div>
                <textarea
                  rows={6}
                  value={solutionCode}
                  onChange={(e) => setSolutionCode(e.target.value)}
                  className="w-full rounded border border-slate-800 bg-[#070A12] p-2 font-mono text-[11px] text-slate-200 focus:border-sky-500 focus:outline-none"
                />
              </div>
            )}

            {errorMsg && (
              <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 font-mono text-xs text-rose-300">
                {errorMsg}
              </div>
            )}

            <button
              onClick={() => void executeRun()}
              disabled={running}
              className="w-full rounded-lg bg-sky-500 px-4 py-2.5 font-mono text-xs font-semibold text-slate-950 transition hover:bg-sky-400 disabled:opacity-60"
            >
              {running ? "Executing Control Plane..." : "Execute Control Plane Pipeline"}
            </button>
          </div>
        </section>

        {/* RIGHT PANE: Glass-Box Trace Waterfall & Telemetry */}
        <section className="space-y-4 lg:col-span-7">
          {/* Waterfall Latency Bar */}
          <div className="rounded-xl border border-slate-800 bg-[#111827]/90 p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-sky-400">
                  Execution Trace Waterfall
                </span>
                <div className="font-mono text-xs text-slate-400">
                  Trace ID: <span className="text-slate-200">{result?.trace_id ?? "—"}</span>
                </div>
              </div>
              <div className="text-right font-mono">
                <div className="text-lg font-bold text-slate-50">
                  {timings ? `${timings.total_pipeline_ms.toFixed(2)} ms` : "—"}
                </div>
                <div className="text-[11px] text-slate-400">
                  TTFT: {timings ? `${timings.model_ttft_ms.toFixed(2)} ms` : "—"}
                </div>
              </div>
            </div>

            {timings && (
              <>
                <div className="flex h-6 w-full overflow-hidden rounded-md border border-slate-800 bg-[#0B0F19]">
                  <div
                    style={{ width: pct(timings.trust_guard_ms) }}
                    className="flex items-center justify-center bg-cyan-500/80 font-mono text-[10px] font-semibold text-slate-950"
                    title={`TrustGuard: ${timings.trust_guard_ms} ms`}
                  >
                    Guard
                  </div>
                  <div
                    style={{ width: pct(timings.retrieval_ms) }}
                    className="flex items-center justify-center bg-indigo-500/85 font-mono text-[10px] font-semibold text-white"
                    title={`Hybrid RAG: ${timings.retrieval_ms} ms`}
                  >
                    RAG
                  </div>
                  <div
                    style={{ width: pct(timings.inference_ms) }}
                    className="flex items-center justify-center bg-emerald-500/85 font-mono text-[10px] font-semibold text-slate-950"
                    title={`Cascade & Inference: ${timings.inference_ms} ms`}
                  >
                    Cascade
                  </div>
                  {timings.sandbox_verify_ms > 0 && (
                    <div
                      style={{ width: pct(timings.sandbox_verify_ms) }}
                      className="flex items-center justify-center bg-amber-400/90 font-mono text-[10px] font-semibold text-slate-950"
                      title={`AST + Pytest Sandbox: ${timings.sandbox_verify_ms} ms`}
                    >
                      Sandbox
                    </div>
                  )}
                </div>

                <div className="mt-2.5 grid grid-cols-2 gap-2 font-mono text-[11px] sm:grid-cols-4">
                  <div className="rounded border border-slate-800 bg-[#0B0F19] px-2.5 py-1.5">
                    <span className="text-cyan-400">Guard:</span>{" "}
                    {timings.trust_guard_ms.toFixed(2)} ms
                  </div>
                  <div className="rounded border border-slate-800 bg-[#0B0F19] px-2.5 py-1.5">
                    <span className="text-indigo-400">RAG:</span> {timings.retrieval_ms.toFixed(2)}{" "}
                    ms
                  </div>
                  <div className="rounded border border-slate-800 bg-[#0B0F19] px-2.5 py-1.5">
                    <span className="text-emerald-400">Cascade:</span>{" "}
                    {timings.inference_ms.toFixed(2)} ms
                  </div>
                  <div className="rounded border border-slate-800 bg-[#0B0F19] px-2.5 py-1.5">
                    <span className="text-amber-300">Sandbox:</span>{" "}
                    {timings.sandbox_verify_ms.toFixed(2)} ms
                  </div>
                </div>
              </>
            )}
          </div>

          {/* 4 KPI Telemetry Cards */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-xl border border-slate-800 bg-[#111827]/90 p-3">
              <div className="font-mono text-[10px] uppercase text-slate-400">Cascade Route</div>
              <div className="mt-1 font-mono text-sm font-bold text-slate-50">
                {result?.routing.worker_id ?? "—"}
              </div>
              <div className="mt-1 flex flex-wrap gap-1 font-mono text-[10px]">
                <span
                  className={`rounded px-1.5 py-0.5 ${
                    result?.routing.escalated
                      ? "bg-amber-500/20 text-amber-300"
                      : "bg-emerald-500/20 text-emerald-300"
                  }`}
                >
                  {result?.routing.escalated ? "ESCALATED" : "STUDENT"}
                </span>
                {result?.routing.cache_hit && (
                  <span className="rounded bg-sky-500/20 px-1.5 py-0.5 text-sky-300">KV HIT</span>
                )}
              </div>
              <div className="mt-1.5 font-mono text-[10px] text-slate-400">
                {result?.routing.escalation_reason ?? "—"}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#111827]/90 p-3">
              <div className="font-mono text-[10px] uppercase text-slate-400">Cost Savings</div>
              <div className="mt-1 font-mono text-sm font-bold text-emerald-400">
                {result ? `-${result.cost_comparison.savings_pct}%` : "—"}
              </div>
              <div className="mt-1 font-mono text-[10px] text-slate-400">
                ${result?.cost_comparison.actual_usd.toFixed(6) ?? "0"} vs $
                {result?.cost_comparison.always_teacher_usd.toFixed(6) ?? "0"}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#111827]/90 p-3">
              <div className="font-mono text-[10px] uppercase text-slate-400">Trust &amp; Tokens</div>
              <div className="mt-1 font-mono text-sm font-bold text-slate-50">
                {result
                  ? `${result.cost_comparison.prompt_tokens + result.cost_comparison.completion_tokens} tok`
                  : "—"}
              </div>
              <div className="mt-1 font-mono text-[10px] text-slate-400">
                PII Redacted: {result?.routing.pii_redactions ?? 0} | Schema:{" "}
                {result?.routing.schema_valid ? "OK" : "ERR"}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#111827]/90 p-3">
              <div className="font-mono text-[10px] uppercase text-slate-400">SQLite WAL</div>
              <div className="mt-1 font-mono text-sm font-bold text-sky-400">
                {result?.persisted_traces ?? backendMeta.traces} traces
              </div>
              <div className="mt-1 font-mono text-[10px] text-slate-400">
                Mode: {result?.backend_mode ?? "fallback"}
              </div>
            </div>
          </div>

          {/* Temporal RAG Citations & Sandbox Inspector */}
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            <div className="rounded-xl border border-slate-800 bg-[#111827]/90 p-4">
              <div className="mb-2 flex items-center justify-between">
                <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-indigo-400">
                  Temporal Hybrid RAG Citations
                </span>
                <span className="font-mono text-[10px] text-slate-400">
                  at_time={atTime} (stale blocked)
                </span>
              </div>
              <div className="space-y-2">
                {result?.rag_hits.length ? (
                  result.rag_hits.map((h) => (
                    <div
                      key={h.chunk_id}
                      className="rounded-lg border border-slate-800 bg-[#0B0F19] p-2.5"
                    >
                      <div className="flex items-center justify-between font-mono text-[10px]">
                        <span className="font-semibold text-sky-300">
                          {h.doc_id} (t&ge;{h.valid_from ?? 200})
                        </span>
                        <span className="text-slate-400">
                          RRF {h.rrf_score} · BM25 {h.bm25_score} · Dense {h.dense_score}
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-slate-300">{h.text}</p>
                    </div>
                  ))
                ) : (
                  <p className="font-mono text-xs text-slate-500">No active documents matched.</p>
                )}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#111827]/90 p-4">
              <div className="mb-2 flex items-center justify-between">
                <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-amber-300">
                  {result?.sandbox ? "AST & Pytest Sandbox Inspector" : "Signed Output & Provenance"}
                </span>
                {result?.sandbox && (
                  <span
                    className={`rounded px-2 py-0.5 font-mono text-[10px] font-bold ${
                      result.sandbox.passed
                        ? "bg-emerald-500/20 text-emerald-300"
                        : "bg-rose-500/20 text-rose-300"
                    }`}
                  >
                    {result.sandbox.passed
                      ? "AST: SAFE · PYTEST PASSED"
                      : `BLOCKED (${result.sandbox.backend_used.toUpperCase()})`}
                  </span>
                )}
              </div>

              {result?.sandbox ? (
                <div className="space-y-2 font-mono text-[11px]">
                  {result.sandbox.security_issues.length > 0 && (
                    <div className="rounded border border-rose-500/40 bg-rose-500/10 p-2 text-rose-300">
                      <div className="font-semibold">AST Security Violations:</div>
                      {result.sandbox.security_issues.map((s) => (
                        <div key={s}>- {s}</div>
                      ))}
                    </div>
                  )}
                  {result.sandbox.reward_hacking_flags.length > 0 && (
                    <div className="rounded border border-amber-500/40 bg-amber-500/10 p-2 text-amber-300">
                      <div className="font-semibold">Anti-Tamper Flags:</div>
                      {result.sandbox.reward_hacking_flags.map((f) => (
                        <div key={f}>- {f}</div>
                      ))}
                    </div>
                  )}
                  <pre className="max-h-36 overflow-auto rounded border border-slate-800 bg-[#070A12] p-2 text-[11px] text-slate-300">
                    {(result.sandbox.stdout || result.sandbox.stderr || "(no output)").trim()}
                  </pre>
                </div>
              ) : (
                <div className="space-y-2 font-mono text-[11px]">
                  <pre className="max-h-32 overflow-auto rounded border border-slate-800 bg-[#070A12] p-2.5 text-slate-200">
                    {result?.content ?? "—"}
                  </pre>
                  <div className="truncate text-[10px] text-slate-500">
                    HMAC SHA-256: {result?.provenance_sha256 ?? "—"}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Live SQLite WAL Trace Ledger */}
          <div className="rounded-xl border border-slate-800 bg-[#111827]/90 p-4">
            <div className="mb-2 flex items-center justify-between">
              <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-slate-300">
                Recent SQLite WAL Traces
              </span>
              <span className="font-mono text-[10px] text-slate-500">GET /v1/ledger/traces</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-[11px]">
                <thead className="border-b border-slate-800 text-slate-400">
                  <tr>
                    <th className="py-1.5 pr-3">Trace ID</th>
                    <th className="py-1.5 pr-3">Tier / Worker</th>
                    <th className="py-1.5 pr-3">TTFT</th>
                    <th className="py-1.5 pr-3">Cost USD</th>
                    <th className="py-1.5">Flags</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 text-slate-300">
                  {ledgerRows.length > 0 ? (
                    ledgerRows.map((row) => (
                      <tr key={row.trace_id}>
                        <td className="py-1.5 pr-3 text-sky-300">{row.trace_id.slice(0, 14)}</td>
                        <td className="py-1.5 pr-3">
                          {row.tier} ({row.worker_id})
                        </td>
                        <td className="py-1.5 pr-3">{Number(row.ttft_ms).toFixed(2)} ms</td>
                        <td className="py-1.5 pr-3">${Number(row.estimated_cost_usd).toFixed(6)}</td>
                        <td className="py-1.5">
                          {row.cache_hit ? "KV_HIT " : ""}
                          {row.escalated ? "ESCALATED" : "OK"}
                        </td>
                      </tr>
                    ))
                  ) : (
                    <tr>
                      <td colSpan={5} className="py-2 text-slate-500">
                        {result
                          ? `${result.trace_id} (${result.routing.tier} / ${result.routing.worker_id}) — local replay preview`
                          : "No traces yet"}
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      </main>
      )}

      <footer className="border-t border-slate-800/80 px-5 py-3 text-center font-mono text-[11px] text-slate-500">
        AegisTrust Control Plane · O(k) Radix Prefix Trie (B=8) · SQLite WAL Persistence · AST +
        POSIX rlimit Sandbox · Automatic 429/No-Key Fallback
      </footer>
    </div>
  );
}
