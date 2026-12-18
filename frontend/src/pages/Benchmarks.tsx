import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  CircleDot,
  Cpu,
  FlaskConical,
  Layers,
  Server,
  XCircle,
} from "lucide-react";
import { PageHero } from "../components/page";
import {
  Badge,
  CodeBlock,
  Eyebrow,
  PrimaryLink,
  SecondaryLink,
  SourceBadge,
  TextLink,
} from "../components/ui";
import {
  LIVE_BENCH_CODE,
  OFFLINE_BENCHMARK_ROWS,
  PAIRING_ROWS,
  type BenchmarkRow,
} from "../lib/data";

function sourceKind(source: BenchmarkRow["source"]) {
  if (source === "offline") return "offline" as const;
  if (source === "simulated") return "simulated" as const;
  if (source === "reference") return "reference" as const;
  return "synthetic" as const;
}

export default function Benchmarks() {
  return (
    <>
      <PageHero
        eyebrow="Benchmarks · provenance first"
        title="Honest numbers, separated by what actually ran."
        description="Offline and deterministic control-plane checks are separated from simulated pricing, live provider runs, and optional GPU distillation. Nothing in a pending lane is presented as a measured result."
        meta={
          <>
            <SourceBadge kind="offline" />
            <SourceBadge kind="simulated" />
            <SourceBadge kind="pending" />
            <SourceBadge kind="scaffolded" />
          </>
        }
      />

      <div className="mx-auto w-full max-w-[1200px] px-4 pt-10 sm:px-6 lg:px-8">
        <div className="flex items-start gap-3 rounded-xl border border-amber/25 bg-amber/[0.05] px-4 py-3.5">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber" />
          <p className="text-[12.5px] leading-relaxed text-muted">
            <span className="font-medium text-ink">Reading rule:</span> every row carries a
            provenance pill. Offline checks are deterministic CPU runs; simulated rows use a local
            simulated backend; live provider TTFT/cost, real judge agreement, and GPU-trained
            student speedups remain pending until you record artifacts from your own runs.
          </p>
        </div>
      </div>

      {/* Headline offline metrics */}
      <section className="mx-auto w-full max-w-[1200px] px-4 py-12 sm:px-6 sm:py-16 lg:px-8">
        <div className="grid gap-px overflow-hidden rounded-2xl border border-line bg-line sm:grid-cols-3">
          {[
            {
              value: "1.000 → 0.000",
              label: "Firewall attack success rate",
              detail: "4/4 adversarial fixtures blocked under deterministic firewall rules.",
              kind: "offline" as const,
            },
            {
              value: "1.000",
              label: "Replay determinism",
              detail: "4 forked traces reproduced identical outcomes under the same policy.",
              kind: "offline" as const,
            },
            {
              value: "0.8833",
              label: "Temporal ops MRR@5",
              detail: "Hybrid RRF on temporal ops ablation · 0 stale leaks · conflict accuracy 1.0000.",
              kind: "offline" as const,
            },
          ].map((item) => (
            <div key={item.label} className="flex flex-col bg-surface p-5 sm:p-6">
              <div className="font-mono text-[24px] font-medium leading-none tracking-tight text-ink tabular sm:text-[28px]">
                {item.value}
              </div>
              <div className="mt-3 text-[13px] font-medium text-ink">{item.label}</div>
              <p className="mt-1.5 flex-1 text-[12px] leading-relaxed text-muted">{item.detail}</p>
              <div className="mt-4">
                <SourceBadge kind={item.kind} />
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Offline / deterministic table */}
      <section className="border-y border-line bg-surface/30">
        <div className="mx-auto w-full max-w-[1200px] px-4 py-14 sm:px-6 sm:py-20 lg:px-8">
          <div className="flex flex-col justify-between gap-5 lg:flex-row lg:items-end">
            <div className="max-w-2xl">
              <Eyebrow>Lane 01 · CPU / offline</Eyebrow>
              <h2 className="mt-3 text-[26px] font-semibold tracking-tightest text-ink sm:text-[32px]">
                Offline & deterministic control-plane checks
              </h2>
              <p className="mt-3 text-[13.5px] leading-relaxed text-muted">
                Reproduce with <span className="font-mono text-[11.5px] text-ink/90">uv run python scripts/run_bench.py</span>.
                Rows marked reference or synthetic are explicitly not new measurements.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <Badge tone="cyan">Executed in repo</Badge>
              <Badge tone="amber">Simulated rows labeled</Badge>
            </div>
          </div>

          <div className="mt-8 overflow-hidden rounded-2xl border border-line bg-surface">
            <div className="overflow-x-auto">
              <table className="w-full min-w-[760px] border-collapse text-left">
                <thead>
                  <tr className="border-b border-line bg-surface-2/70">
                    <th className="px-4 py-3 font-mono text-[10px] font-medium uppercase tracking-[0.12em] text-faint sm:px-5">
                      Check
                    </th>
                    <th className="px-4 py-3 font-mono text-[10px] font-medium uppercase tracking-[0.12em] text-faint sm:px-5">
                      Result
                    </th>
                    <th className="px-4 py-3 font-mono text-[10px] font-medium uppercase tracking-[0.12em] text-faint sm:px-5">
                      Scope &amp; caveat
                    </th>
                    <th className="px-4 py-3 font-mono text-[10px] font-medium uppercase tracking-[0.12em] text-faint sm:px-5">
                      Provenance
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {OFFLINE_BENCHMARK_ROWS.map((row) => (
                    <tr
                      key={row.metric}
                      className="border-b border-line last:border-b-0 hover:bg-surface-2/40"
                    >
                      <td className="px-4 py-3.5 text-[13px] font-medium text-ink sm:px-5">
                        {row.metric}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5 font-mono text-[11.5px] text-ink/90 tabular sm:px-5">
                        {row.result}
                      </td>
                      <td className="max-w-[320px] px-4 py-3.5 text-[12px] leading-relaxed text-muted sm:px-5">
                        {row.scope}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5 sm:px-5">
                        <SourceBadge kind={sourceKind(row.source)} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          <p className="mt-3 font-mono text-[10.5px] leading-relaxed text-faint">
            Simulated TTFT and cost use SimulatedLocalBackend with a local pricing profile. They are
            not provider measurements and must not be quoted as live latency or invoice savings.
          </p>
        </div>
      </section>

      {/* Live provider + GPU distillation status */}
      <section className="mx-auto w-full max-w-[1200px] px-4 py-14 sm:px-6 sm:py-20 lg:px-8">
        <div className="max-w-2xl">
          <Eyebrow>Lane 02 &amp; 03 · pending / optional</Eyebrow>
          <h2 className="mt-3 text-[26px] font-semibold tracking-tightest text-ink sm:text-[32px]">
            Live provider runs and GPU distillation status
          </h2>
        </div>

        <div className="mt-8 grid gap-5 lg:grid-cols-2">
          <article className="flex min-w-0 flex-col rounded-2xl border border-line bg-surface p-5 sm:p-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <span className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-line bg-bg">
                  <Server className="h-4 w-4 text-cyan" />
                </span>
                <h3 className="text-[18px] font-semibold tracking-tightest text-ink">
                  Live provider runs
                </h3>
              </div>
              <SourceBadge kind="pending" />
            </div>
            <p className="mt-4 text-[13.5px] leading-relaxed text-muted">
              <span className="text-ink">Zero live provider runs recorded.</span> No live TTFT, TPOT,
              cost, or judge-agreement numbers are claimed. The benchmark script supports Groq,
              Gemini, OpenRouter, and local Ollama/vLLM through OpenAI-compatible endpoints, exits
              non-blocking when unconfigured, and keeps keys in your environment.
            </p>
            <ul className="mt-4 space-y-2">
              {[
                "Measures raw student, raw teacher, and the Radix-Cascade gateway on identical tasks.",
                "Uses real SSE TTFT/TPOT, sandboxed tests, a temporal fact check, and position-swapped judging.",
                "Writes live_*.json artifacts you can inspect and attach to your own review.",
              ].map((item) => (
                <li key={item} className="flex items-start gap-2.5 text-[12.5px] leading-relaxed text-ink/85">
                  <CircleDot className="mt-1 h-3 w-3 shrink-0 text-cyan" />
                  {item}
                </li>
              ))}
            </ul>
            <div className="mt-5">
              <CodeBlock code={LIVE_BENCH_CODE} language="bash" filename="run-live-benchmark.sh" />
            </div>
            <div className="mt-4 flex flex-wrap items-center gap-2 text-[11.5px] text-faint">
              <span>Judge note:</span>
              <span className="font-mono text-[10.5px] text-muted">
                κ = 0.75 in run_bench.py is a synthetic label-vector unit check, not live judge agreement.
              </span>
            </div>
          </article>

          <article className="flex min-w-0 flex-col rounded-2xl border border-line bg-surface p-5 sm:p-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <span className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-line bg-bg">
                  <FlaskConical className="h-4 w-4 text-amber" />
                </span>
                <h3 className="text-[18px] font-semibold tracking-tightest text-ink">
                  Optional GPU distillation
                </h3>
              </div>
              <SourceBadge kind="scaffolded" />
            </div>
            <p className="mt-4 text-[13.5px] leading-relaxed text-muted">
              <span className="text-ink">Scaffolded, not executed in CPU CI.</span> The export and
              promotion paths are CPU-tested; training code imports cleanly on CPU and requires the
              optional <span className="font-mono text-[11.5px] text-ink/90">[train]</span> extra for
              real GPU runs. No adapter weights, trained student, or speedup claim exists here.
            </p>

            <div className="mt-5 grid gap-px overflow-hidden rounded-xl border border-line bg-line sm:grid-cols-2">
              <div className="bg-bg p-3.5">
                <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-[0.12em] text-emerald">
                  <CheckCircle2 className="h-3 w-3" /> Verified on CPU
                </div>
                <ul className="mt-2.5 space-y-1.5 text-[12px] leading-relaxed text-muted">
                  <li>Deterministic dataset exporter + manifest hashes</li>
                  <li>Pinned read-only canaries + taint filtering</li>
                  <li>Five-check gate + Pareto lock + Promotion YAML</li>
                  <li>Frozen 3-arm scoring helper</li>
                </ul>
              </div>
              <div className="bg-bg p-3.5">
                <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-[0.12em] text-amber">
                  <XCircle className="h-3 w-3" /> Not claimed / not run
                </div>
                <ul className="mt-2.5 space-y-1.5 text-[12px] leading-relaxed text-muted">
                  <li>No real GPU-trained adapter in snapshot</li>
                  <li>No student accuracy / latency / cost improvement</li>
                  <li>No live GEPA / CAPO racing execution</li>
                  <li>No multi-GPU fine-tuning inside FastAPI</li>
                </ul>
              </div>
            </div>

            <div className="mt-5 flex flex-wrap items-center gap-2">
              <Badge tone="amber">Requires [train] extra</Badge>
              <Badge tone="neutral">Dry-run safe on CPU</Badge>
            </div>
            <div className="mt-auto pt-5">
              <TextLink to="/docs#distillation">See optional distillation commands</TextLink>
            </div>
          </article>
        </div>
      </section>

      {/* Pairing table */}
      <section className="border-y border-line bg-surface/30">
        <div className="mx-auto w-full max-w-[1200px] px-4 py-14 sm:px-6 sm:py-20 lg:px-8">
          <div className="flex flex-col justify-between gap-5 lg:flex-row lg:items-end">
            <div className="max-w-2xl">
              <Eyebrow>Neutral comparison</Eyebrow>
              <h2 className="mt-3 text-[26px] font-semibold tracking-tightest text-ink sm:text-[32px]">
                How AegisTrust pairs with Baseten &amp; gateways
              </h2>
              <p className="mt-3 text-[13.5px] leading-relaxed text-muted">
                AegisTrust is a model-agnostic control plane, not a GPU host or a replacement for an
                inference platform. It sits in front of model endpoints and adds tenant policy,
                temporal memory, action boundaries, receipts, and promotion governance.
              </p>
            </div>
            <div className="inline-flex items-center gap-2 rounded-lg border border-line bg-bg px-3 py-2 font-mono text-[10.5px] text-faint">
              <Layers className="h-3.5 w-3.5" /> Layers, not competitors
            </div>
          </div>

          <div className="mt-8 overflow-hidden rounded-2xl border border-line bg-surface">
            <div className="overflow-x-auto">
              <table className="w-full min-w-[860px] border-collapse text-left">
                <thead>
                  <tr className="border-b border-line bg-surface-2/70">
                    {["Layer", "Example systems", "Typical role", "How AegisTrust pairs"].map((heading) => (
                      <th
                        key={heading}
                        className="px-4 py-3 font-mono text-[10px] font-medium uppercase tracking-[0.12em] text-faint sm:px-5"
                      >
                        {heading}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {PAIRING_ROWS.map((row) => (
                    <tr key={row.layer} className="border-b border-line last:border-b-0 hover:bg-surface-2/40">
                      <td className="whitespace-nowrap px-4 py-4 text-[13px] font-medium text-ink sm:px-5">
                        {row.layer}
                      </td>
                      <td className="whitespace-nowrap px-4 py-4 font-mono text-[11px] text-muted sm:px-5">
                        {row.examples}
                      </td>
                      <td className="max-w-[280px] px-4 py-4 text-[12px] leading-relaxed text-muted sm:px-5">
                        {row.role}
                      </td>
                      <td className="max-w-[340px] px-4 py-4 text-[12px] leading-relaxed text-ink/80 sm:px-5">
                        {row.pairing}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <p className="mt-4 text-[11.5px] leading-relaxed text-faint">
            Baseten, vLLM, Ollama, Groq, Gemini, and OpenRouter are named only as examples of
            compatible infrastructure categories. No partnership, endorsement, resale, or relative
            performance claim is implied. Verify provider terms and data-residency guarantees
            directly with each provider.
          </p>
        </div>
      </section>

      <section className="mx-auto flex w-full max-w-[1200px] flex-col items-start justify-between gap-5 px-4 py-14 sm:flex-row sm:items-center sm:px-6 lg:px-8">
        <div>
          <div className="flex items-center gap-2 text-[14px] font-medium text-ink">
            <Cpu className="h-4 w-4 text-faint" />
            Reproduce the offline lane locally.
          </div>
          <p className="mt-1 text-[13px] text-muted">
            Full commands, sample configs, and optional GPU steps live in the quickstart.
          </p>
        </div>
        <div className="flex flex-wrap gap-3">
          <SecondaryLink to="/docs">
            Quickstart <ArrowRight className="h-3.5 w-3.5" />
          </SecondaryLink>
          <PrimaryLink to="/app">Open Console</PrimaryLink>
        </div>
      </section>
    </>
  );
}
