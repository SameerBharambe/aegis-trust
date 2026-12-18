import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Database,
  Gauge,
  RefreshCw,
  Server,
  ShieldCheck,
} from "lucide-react";
import type { BenchmarksSnapshot } from "../scenarios";
import { DEFAULT_BENCHMARKS } from "../scenarios";
import { Badge, SourceBadge, TextLink, cx } from "../components/ui";
import { Link } from "../lib/router";
import {
  apiErrorText,
  getJson,
  type BackendStatus,
  type HealthInfo,
} from "./api";
import { PlaygroundPanel } from "./PlaygroundPanel";
import { ConsolePage, InlineNote, Panel, Spinner, btnGhost, btnSecondary } from "./ui";

function BenchmarkSnapshotPanel({ apiBase }: { apiBase: string }) {
  const [snapshot, setSnapshot] = useState<BenchmarksSnapshot>(DEFAULT_BENCHMARKS);
  const [retrievalView, setRetrievalView] = useState<"scifact_public" | "ops_temporal_docs">(
    "ops_temporal_docs",
  );
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isLive, setIsLive] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getJson<BenchmarksSnapshot>(apiBase, "/v1/benchmarks");
      setSnapshot(data);
      setIsLive(true);
    } catch (err) {
      setSnapshot(DEFAULT_BENCHMARKS);
      setIsLive(false);
      setError(apiErrorText(err));
    } finally {
      setLoading(false);
    }
  }, [apiBase]);

  useEffect(() => {
    void load();
  }, [load]);

  const retrieval = snapshot.retrieval[retrievalView];
  const { baseline, proposed, live_asgi_wal } = snapshot.cascade;
  const safety = snapshot.burst_and_safety;
  const maxTtft = Math.max(baseline.ttft_ms, proposed.ttft_ms) * 1.15;
  const maxCost = Math.max(baseline.cost_usd, proposed.cost_usd) * 1.15;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-line bg-surface px-4 py-3">
        <div className="flex items-start gap-3">
          <span className="mt-0.5 inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-line bg-bg">
            <Activity className="h-4 w-4 text-cyan" />
          </span>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-[13px] font-medium text-ink">
                Offline evaluation snapshot
              </span>
              {isLive ? (
                <SourceBadge kind="offline" label="Loaded from /v1/benchmarks · offline snapshot" />
              ) : (
                <SourceBadge kind="fixture" label="Built-in fixture snapshot" />
              )}
            </div>
            <p className="mt-1 text-[11.5px] leading-relaxed text-muted">
              Retrieval ablation, simulated cascade economics, and burst/safety checks. No live
              provider runs or trained student claims are included.
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <button type="button" onClick={() => void load()} disabled={loading} className={btnSecondary}>
            {loading ? <Spinner /> : <RefreshCw className="h-3.5 w-3.5" />}
            Refresh
          </button>
          <Link
            to="/benchmarks"
            className="inline-flex h-9 items-center rounded-lg border border-line bg-bg px-3 text-[12.5px] text-muted transition-colors hover:text-ink"
          >
            Full provenance table
          </Link>
        </div>
      </div>

      {error ? (
        <InlineNote tone="amber">
          `/v1/benchmarks` is unreachable ({error}). Showing the built-in offline snapshot as fixture
          data.
        </InlineNote>
      ) : null}

      <div className="grid gap-4 lg:grid-cols-3">
        {/* Retrieval */}
        <Panel
          title="Retrieval evals"
          subtitle={`${retrieval.dataset} · ${retrieval.metric}`}
          actions={
            <div className="flex rounded-md border border-line bg-bg p-0.5 font-mono text-[10px]">
              <button
                type="button"
                onClick={() => setRetrievalView("ops_temporal_docs")}
                className={cx(
                  "rounded px-2 py-1 transition-colors",
                  retrievalView === "ops_temporal_docs"
                    ? "bg-surface-2 text-ink"
                    : "text-faint hover:text-ink",
                )}
              >
                Ops temporal
              </button>
              <button
                type="button"
                onClick={() => setRetrievalView("scifact_public")}
                className={cx(
                  "rounded px-2 py-1 transition-colors",
                  retrievalView === "scifact_public"
                    ? "bg-surface-2 text-ink"
                    : "text-faint hover:text-ink",
                )}
              >
                SciFact ref
              </button>
            </div>
          }
        >
          <div className="space-y-3.5">
            {retrieval.bars.map((bar, index) => (
              <div key={bar.label}>
                <div className="mb-1.5 flex items-baseline justify-between gap-2 font-mono text-[11px]">
                  <span className="truncate text-ink/90">{bar.label}</span>
                  <span className="shrink-0 text-cyan tabular">
                    {bar.score.toFixed(4)}{" "}
                    <span className="text-[9.5px] text-faint">({bar.secondary})</span>
                  </span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-bg">
                  <div
                    className={cx(
                      "h-full rounded-full",
                      index === 0 ? "bg-cyan" : index === 1 ? "bg-emerald" : "bg-line-strong",
                    )}
                    style={{ width: `${Math.max(4, Math.round(bar.score * 100))}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
          <p className="mt-4 rounded-lg border border-line bg-bg p-3 text-[11.5px] leading-relaxed text-muted">
            {retrieval.takeaway}
          </p>
          <div className="mt-3 flex flex-wrap gap-2">
            <SourceBadge kind={retrievalView === "scifact_public" ? "reference" : "offline"} />
          </div>
        </Panel>

        {/* Cascade */}
        <Panel
          title="Cascade latency & cost"
          subtitle="Simulated local backend vs always-teacher"
          actions={<SourceBadge kind="simulated" />}
        >
          <div className="space-y-4">
            {[
              { label: "TTFT P50 (ms)", base: baseline.ttft_ms, prop: proposed.ttft_ms, max: maxTtft, unit: "ms", delta: proposed.ttft_delta_pct, digits: 2 },
              { label: "Cost / task (USD)", base: baseline.cost_usd, prop: proposed.cost_usd, max: maxCost, unit: "$", delta: proposed.cost_delta_pct, digits: 6 },
            ].map((metric) => (
              <div key={metric.label}>
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                    {metric.label}
                  </span>
                  <span className="font-mono text-[10.5px] text-emerald tabular">
                    {metric.delta > 0 ? "+" : ""}
                    {metric.delta.toFixed(1)}%
                  </span>
                </div>
                <div className="mt-2 space-y-1.5">
                  <div className="flex items-center gap-2">
                    <span className="w-14 shrink-0 font-mono text-[10px] text-faint">baseline</span>
                    <div className="h-2 flex-1 overflow-hidden rounded-full bg-bg">
                      <div
                        className="h-full rounded-full bg-line-strong"
                        style={{ width: `${Math.max(4, Math.round((metric.base / metric.max) * 100))}%` }}
                      />
                    </div>
                    <span className="w-20 shrink-0 text-right font-mono text-[10.5px] text-muted tabular">
                      {metric.unit === "$" ? `$${metric.base.toFixed(metric.digits)}` : `${metric.base.toFixed(metric.digits)} ms`}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="w-14 shrink-0 font-mono text-[10px] text-emerald">cascade</span>
                    <div className="h-2 flex-1 overflow-hidden rounded-full bg-bg">
                      <div
                        className="h-full rounded-full bg-emerald"
                        style={{ width: `${Math.max(4, Math.round((metric.prop / metric.max) * 100))}%` }}
                      />
                    </div>
                    <span className="w-20 shrink-0 text-right font-mono text-[10.5px] text-ink tabular">
                      {metric.unit === "$" ? `$${metric.prop.toFixed(metric.digits)}` : `${metric.prop.toFixed(metric.digits)} ms`}
                    </span>
                  </div>
                </div>
              </div>
            ))}
          </div>
          <div className="mt-4 grid grid-cols-2 gap-2 border-t border-line pt-3.5">
            <div>
              <div className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">cache hit rate</div>
              <div className="mt-0.5 font-mono text-[12px] text-ink tabular">{(proposed.cache_hit_rate * 100).toFixed(0)}%</div>
            </div>
            <div>
              <div className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">escalation rate</div>
              <div className="mt-0.5 font-mono text-[12px] text-ink tabular">{(proposed.escalation_rate * 100).toFixed(0)}%</div>
            </div>
          </div>
          <div className="mt-3 rounded-lg border border-line bg-bg p-3 font-mono text-[10px] leading-relaxed text-faint">
            Live ASGI + WAL throughput is measured per run: CI {live_asgi_wal.ci_req_per_sec} req/s ·
            local {live_asgi_wal.local_req_per_sec} req/s ({live_asgi_wal.rows} rows). Not a provider benchmark.
          </div>
        </Panel>

        {/* Safety */}
        <Panel
          title="Burst & safety checks"
          subtitle="Deterministic control-plane checks"
          actions={<SourceBadge kind="offline" />}
        >
          <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-line bg-line">
            {[
              { label: "uncapped queue", value: String(safety.uncapped_queue_depth) },
              { label: "radix Q_max queue", value: String(safety.radix_qmax_depth) },
              { label: "judge kappa", value: safety.judge_cohens_kappa.toFixed(2) },
              { label: "context retention", value: safety.context_rot_retention.toFixed(4) },
              { label: "target LCB90", value: safety.target_lcb90.toFixed(3) },
              { label: "anchor LCB90", value: safety.anchor_lcb90.toFixed(3) },
            ].map((item) => (
              <div key={item.label} className="bg-bg px-3 py-3">
                <dt className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">{item.label}</dt>
                <dd className="mt-1 font-mono text-[14px] text-ink tabular">{item.value}</dd>
              </div>
            ))}
          </dl>
          <p className="mt-3 text-[11.5px] leading-relaxed text-muted">{safety.judge_cohens_kappa_note}</p>
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <Badge tone={safety.continual_bootstrap_promote ? "emerald" : "rose"}>
              bootstrap promote: {String(safety.continual_bootstrap_promote)}
            </Badge>
            <span className="font-mono text-[10px] text-faint">continual gate unit check</span>
          </div>
        </Panel>
      </div>

      <div className="flex flex-wrap items-center gap-4">
        <TextLink to="/benchmarks">Read the full provenance table</TextLink>
        <span className="font-mono text-[10px] text-faint">
          SciFact row is a prior offline reference, not rerun in this snapshot.
        </span>
      </div>
    </div>
  );
}

export function OverviewView({
  apiBase,
  backendStatus,
  health,
  onRefresh,
}: {
  apiBase: string;
  backendStatus: BackendStatus;
  health: HealthInfo | null;
  onRefresh: () => void;
}) {
  const [tab, setTab] = useState<"playground" | "benchmarks">("playground");

  const statusCards = [
    {
      icon: Server,
      label: "Backend mode",
      value: backendStatus === "live" ? (health?.configured_mode ?? health?.backend_mode ?? "live") : backendStatus === "checking" ? "checking…" : "offline",
      sub: backendStatus === "live" ? `${health?.provider ?? "deterministic fallback"} · ${health?.student_model ?? "student"}` : "fixture fallback active when API is unreachable",
    },
    {
      icon: Database,
      label: "Trace ledger",
      value: backendStatus === "live" ? `${health?.persisted_traces ?? 0} traces` : "—",
      sub: backendStatus === "live" ? (health?.ledger_wal ? "SQLite WAL enabled" : "in-memory ledger") : "starts with the local backend",
    },
    {
      icon: ShieldCheck,
      label: "Audit chain",
      value: backendStatus === "live" ? `${health?.audit_entries ?? 0} entries` : "—",
      sub: backendStatus === "live" ? `key ${health?.audit_key_id ?? "ephemeral"}` : "Ed25519 receipts via /v1/audit/verify",
    },
    {
      icon: Gauge,
      label: "Profiles & auth",
      value: backendStatus === "live" ? `${health?.profiles?.length ?? 0} profile${(health?.profiles?.length ?? 0) === 1 ? "" : "s"}` : "—",
      sub: backendStatus === "live" ? (health?.auth_configured ? "scoped API keys configured" : "dev mode · no API keys configured") : "default heuristic profile when running",
    },
  ];

  return (
    <ConsolePage
      kicker="Control plane · overview"
      title="Glass-box gateway & sandbox"
      description="Run a full scenario through the cascade, inspect stage timings, temporal citations, sandbox checks, and the offline benchmark snapshot."
      actions={
        <>
          <button type="button" onClick={onRefresh} className={btnSecondary}>
            {backendStatus === "checking" ? <Spinner /> : <RefreshCw className="h-3.5 w-3.5" />}
            Ping health
          </button>
          <Link
            to="/app/traces"
            className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-line bg-surface px-3.5 text-[12.5px] font-medium text-ink transition-colors hover:border-line-strong hover:bg-surface-2"
          >
            Open ledger
          </Link>
        </>
      }
    >
      <div className="grid gap-px overflow-hidden rounded-xl border border-line bg-line sm:grid-cols-2 xl:grid-cols-4">
        {statusCards.map((card) => (
          <div key={card.label} className="flex items-start gap-3 bg-surface px-4 py-3.5">
            <span className="mt-0.5 inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-line bg-bg">
              <card.icon className="h-3.5 w-3.5 text-muted" />
            </span>
            <div className="min-w-0">
              <div className="font-mono text-[9.5px] uppercase tracking-[0.12em] text-faint">
                {card.label}
              </div>
              <div className="mt-0.5 truncate font-mono text-[12.5px] text-ink">{card.value}</div>
              <div className="mt-0.5 line-clamp-1 text-[10.5px] text-faint">{card.sub}</div>
            </div>
          </div>
        ))}
      </div>

      {backendStatus === "offline" ? (
        <div className="mt-4">
          <InlineNote tone="violet">
            <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
              <SourceBadge kind="fixture" />
              The backend at <span className="font-mono text-ink/90">{apiBase || "same-origin"}</span>{" "}
              is not reachable. Interactive views use deterministic fixture fallbacks and label them.
              Start it with <span className="font-mono text-ink/90">uv run uvicorn aegis_trust.app:app --reload</span> or set an API base in Providers.
            </span>
          </InlineNote>
        </div>
      ) : null}

      <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
        <div
          className="inline-flex rounded-lg border border-line bg-surface p-0.5"
          role="tablist"
          aria-label="Overview panels"
        >
          {[
            { id: "playground" as const, label: "Live Playground" },
            { id: "benchmarks" as const, label: "Offline Benchmarks" },
          ].map((item) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={tab === item.id}
              onClick={() => setTab(item.id)}
              className={cx(
                "rounded-md px-3 py-1.5 text-[12px] font-medium transition-colors",
                tab === item.id ? "bg-surface-2 text-ink" : "text-faint hover:text-ink",
              )}
            >
              {item.label}
            </button>
          ))}
        </div>
        <span className="font-mono text-[10px] text-faint">
          Scenario traces also appear in{" "}
          <Link to="/app/traces" className="text-muted underline decoration-line-strong underline-offset-4 hover:text-ink">
            Traces &amp; Ledger
          </Link>
        </span>
      </div>

      <div className="mt-4">
        {tab === "playground" ? (
          <PlaygroundPanel apiBase={apiBase} backendStatus={backendStatus} onAfterRun={onRefresh} />
        ) : (
          <BenchmarkSnapshotPanel apiBase={apiBase} />
        )}
      </div>

      <div className="mt-5 flex flex-wrap items-center gap-4 border-t border-line pt-4">
        <Link to="/app/firewall" className={btnGhost}>
          Action Firewall →
        </Link>
        <Link to="/app/rag" className={btnGhost}>
          Temporal RAG →
        </Link>
        <Link to="/app/promotions" className={btnGhost}>
          Promotion Gate →
        </Link>
        <Link to="/app/providers" className={btnGhost}>
          Providers &amp; Residency →
        </Link>
      </div>
    </ConsolePage>
  );
}
