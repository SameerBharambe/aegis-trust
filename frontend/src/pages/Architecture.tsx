import { useState } from "react";
import {
  ArrowDown,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  FlaskConical,
  Layers,
  ShieldCheck,
  Workflow,
  XCircle,
} from "lucide-react";
import { PageHero } from "../components/page";
import {
  Badge,
  Eyebrow,
  PrimaryLink,
  SecondaryLink,
  SourceBadge,
  TextLink,
  cx,
} from "../components/ui";
import { ARCHITECTURE_LOOPS } from "../lib/data";

export default function Architecture() {
  const [openId, setOpenId] = useState<string>("online");

  return (
    <>
      <PageHero
        eyebrow="Architecture · four loops"
        title="Four loops. One verifiable control plane."
        description="Online serving, offline evolution, optional distillation, and the promotion gate share one evidence contract. Every loop is CPU-testable except the explicitly optional GPU training lane."
        meta={
          <>
            <Badge tone="emerald">Online: CPU</Badge>
            <Badge tone="cyan">Evolution: offline CPU</Badge>
            <Badge tone="amber">Distillation: scaffolded GPU</Badge>
            <Badge tone="violet">Promotion: CPU gate</Badge>
          </>
        }
      >
        <div className="flex flex-col gap-4 rounded-2xl border border-line bg-surface p-4 sm:flex-row sm:items-center sm:justify-between sm:p-5">
          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-muted">
            <span className="rounded-md border border-line bg-bg px-2.5 py-1.5 text-ink">
              01 Online Hot Path
            </span>
            <ArrowRight className="h-3.5 w-3.5 text-faint" />
            <span className="rounded-md border border-line bg-bg px-2.5 py-1.5 text-ink">
              02 Offline Evo Worker
            </span>
            <ArrowRight className="hidden h-3.5 w-3.5 text-faint sm:block" />
            <span className="rounded-md border border-line bg-bg px-2.5 py-1.5 text-ink">
              03 Optional Distillation
            </span>
            <ArrowRight className="hidden h-3.5 w-3.5 text-faint sm:block" />
            <span className="rounded-md border border-line bg-bg px-2.5 py-1.5 text-ink">
              04 Promotion Gate
            </span>
          </div>
          <div className="flex items-center gap-2 font-mono text-[10.5px] text-faint">
            <Workflow className="h-3.5 w-3.5" />
            approved changes return to shadow/canary, never silent enforce
          </div>
        </div>
      </PageHero>

      <section className="mx-auto w-full max-w-[1200px] px-4 py-14 sm:px-6 sm:py-20 lg:px-8">
        <div className="mb-8 max-w-2xl">
          <Eyebrow>Loop contracts</Eyebrow>
          <h2 className="mt-3 text-[26px] font-semibold tracking-tightest text-ink sm:text-[32px]">
            Expand any loop to inspect its boundaries.
          </h2>
        </div>

        <div className="space-y-5">
          {ARCHITECTURE_LOOPS.map((loop, loopIndex) => {
            const open = openId === loop.id;
            return (
              <article
                key={loop.id}
                className={cx(
                  "overflow-hidden rounded-2xl border bg-surface transition-colors",
                  open ? "border-line-strong" : "border-line hover:border-line-strong/70",
                )}
              >
                <button
                  type="button"
                  onClick={() => setOpenId(open ? "" : loop.id)}
                  aria-expanded={open}
                  aria-controls={`loop-details-${loop.id}`}
                  className="flex w-full items-start justify-between gap-4 p-5 text-left sm:p-6"
                >
                  <div className="flex min-w-0 items-start gap-4">
                    <span className="hidden h-11 w-11 shrink-0 items-center justify-center rounded-xl border border-line bg-bg font-mono text-[11px] text-muted sm:flex">
                      {loop.index.split(" ")[1]}
                    </span>
                    <span className="min-w-0">
                      <span className="flex flex-wrap items-center gap-2.5">
                        <span className="font-mono text-[10.5px] uppercase tracking-[0.14em] text-faint sm:hidden">
                          {loop.index}
                        </span>
                        <span className="text-[18px] font-semibold tracking-tightest text-ink sm:text-[21px]">
                          {loop.name}
                        </span>
                        <SourceBadge
                          kind={
                            loop.id === "online"
                              ? "cpu"
                              : loop.id === "evolution"
                                ? "offline"
                                : loop.id === "distillation"
                                  ? "scaffolded"
                                  : "gate"
                          }
                        />
                      </span>
                      <span className="mt-1.5 block font-mono text-[11px] text-faint">
                        {loop.index} · {loop.subtitle}
                      </span>
                      <span className="mt-3 block max-w-3xl text-[13.5px] leading-relaxed text-muted">
                        {loop.summary}
                      </span>
                    </span>
                  </div>
                  <span className="mt-1 inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-line bg-bg text-muted transition-colors hover:text-ink">
                    {open ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                  </span>
                </button>

                <div className="px-5 pb-5 sm:px-6 sm:pb-6 lg:pl-[92px]">
                  <div
                    className={cx(
                      "grid gap-2",
                      loop.nodes.length === 5
                        ? "sm:grid-cols-2 lg:grid-cols-5"
                        : "sm:grid-cols-2 lg:grid-cols-4",
                    )}
                  >
                    {loop.nodes.map((node, nodeIndex) => (
                      <div
                        key={node.title}
                        className="relative rounded-xl border border-line bg-bg px-3.5 py-3"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono text-[9.5px] text-faint">
                            {String(nodeIndex + 1).padStart(2, "0")}
                          </span>
                          {nodeIndex < loop.nodes.length - 1 ? (
                            <ArrowRight className="hidden h-3 w-3 text-faint lg:block" />
                          ) : null}
                        </div>
                        <div className="mt-1.5 text-[12.5px] font-medium leading-snug text-ink">
                          {node.title}
                        </div>
                        <div className="mt-1 text-[11px] leading-relaxed text-muted">
                          {node.detail}
                        </div>
                      </div>
                    ))}
                  </div>
                  {loopIndex < ARCHITECTURE_LOOPS.length - 1 ? (
                    <div className="mt-3 flex items-center gap-2 pl-1 font-mono text-[10px] text-faint lg:pl-0">
                      <ArrowDown className="h-3 w-3" />
                      evidence / artifacts flow to {ARCHITECTURE_LOOPS[loopIndex + 1].name}
                    </div>
                  ) : (
                    <div className="mt-3 flex items-center gap-2 pl-1 font-mono text-[10px] text-faint lg:pl-0">
                      <ArrowDown className="h-3 w-3" />
                      approved changes return to online via shadow → canary → enforce
                    </div>
                  )}
                </div>

                {open ? (
                  <div
                    id={`loop-details-${loop.id}`}
                    className="grid gap-6 border-t border-line bg-surface-2/40 p-5 sm:p-6 lg:grid-cols-[minmax(0,1.3fr)_minmax(0,0.7fr)] lg:pl-[92px]"
                  >
                    <div>
                      <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-faint">
                        Implementation details
                      </div>
                      <ul className="mt-3.5 space-y-2.5">
                        {loop.details.map((detail) => (
                          <li key={detail} className="flex items-start gap-2.5 text-[13px] leading-relaxed text-muted">
                            <CheckCircle2 className="mt-[3px] h-3.5 w-3.5 shrink-0 text-emerald" strokeWidth={1.8} />
                            <span>{detail}</span>
                          </li>
                        ))}
                      </ul>
                      <div className="mt-4 flex items-start gap-2.5 rounded-lg border border-amber/20 bg-amber/[0.06] px-3.5 py-2.5">
                        <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber" />
                        <p className="text-[12px] leading-relaxed text-muted">
                          <span className="font-mono text-[10.5px] uppercase tracking-wide text-amber">
                            Invariant ·{" "}
                          </span>
                          {loop.invariant}
                        </p>
                      </div>
                    </div>
                    <div>
                      <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-faint">
                        Primary artifacts
                      </div>
                      <div className="mt-3 space-y-1.5">
                        {loop.files.map((file) => (
                          <div
                            key={file}
                            className="rounded-md border border-line bg-bg px-2.5 py-1.5 font-mono text-[10.5px] text-muted"
                          >
                            {file}
                          </div>
                        ))}
                      </div>
                      <div className="mt-4 flex flex-wrap gap-2">
                        <TextLink to="/docs">Run locally</TextLink>
                        <TextLink to="/app">Inspect console</TextLink>
                      </div>
                    </div>
                  </div>
                ) : null}
              </article>
            );
          })}
        </div>
      </section>

      <section className="border-y border-line bg-surface/30">
        <div className="mx-auto w-full max-w-[1200px] px-4 py-14 sm:px-6 sm:py-20 lg:px-8">
          <Eyebrow>Scope boundaries</Eyebrow>
          <h2 className="mt-3 text-[26px] font-semibold tracking-tightest text-ink sm:text-[32px]">
            What is verified, what is optional, and what is out of scope.
          </h2>
          <div className="mt-8 grid gap-5 lg:grid-cols-3">
            <div className="rounded-2xl border border-line bg-surface p-5 sm:p-6">
              <div className="flex items-center gap-2">
                <Cpu className="h-4 w-4 text-emerald" />
                <h3 className="text-[15px] font-medium text-ink">Executed on CPU / offline</h3>
              </div>
              <ul className="mt-4 space-y-2.5 text-[13px] leading-relaxed text-muted">
                <li>Gateway cascade, radix routing, budgets, loop breaker, failover.</li>
                <li>Temporal RAG, action firewall, hash-chain ledger, Ed25519 receipts.</li>
                <li>Dataset exporter, five-check promotion gate, evolution planner, red-team fuzzer.</li>
                <li>Replay-as-CI policy diff and deterministic offline benchmarks.</li>
              </ul>
            </div>
            <div className="rounded-2xl border border-line bg-surface p-5 sm:p-6">
              <div className="flex items-center gap-2">
                <FlaskConical className="h-4 w-4 text-amber" />
                <h3 className="text-[15px] font-medium text-ink">Optional GPU lane</h3>
              </div>
              <ul className="mt-4 space-y-2.5 text-[13px] leading-relaxed text-muted">
                <li>Training dependencies live only under the optional <span className="font-mono text-[11.5px]">[train]</span> extra.</li>
                <li>QLoRA SFT, conditional DPO / GRPO, calibration/export, BYOM contract.</li>
                <li>Scaffolded and not executed in CPU CI — no adapter weights exist here.</li>
                <li>No distilled-model speedup or cost-reduction claim is made.</li>
              </ul>
            </div>
            <div className="rounded-2xl border border-line bg-surface p-5 sm:p-6">
              <div className="flex items-center gap-2">
                <XCircle className="h-4 w-4 text-rose" />
                <h3 className="text-[15px] font-medium text-ink">Explicitly out of scope</h3>
              </div>
              <ul className="mt-4 space-y-2.5 text-[13px] leading-relaxed text-muted">
                <li>Full microVM isolation or hardware TEE claims.</li>
                <li>Model training inside the core FastAPI runtime.</li>
                <li>Multi-GPU fine-tuning orchestration inside the gateway.</li>
                <li>Autonomous agents inside the action firewall.</li>
                <li>Unofficial provider APIs or scraped key lists.</li>
              </ul>
            </div>
          </div>
        </div>
      </section>

      <section className="mx-auto flex w-full max-w-[1200px] flex-col items-start justify-between gap-5 px-4 py-14 sm:flex-row sm:items-center sm:px-6 lg:px-8">
        <div>
          <div className="flex items-center gap-2 text-[14px] font-medium text-ink">
            <Layers className="h-4 w-4 text-faint" />
            See the boundaries in action.
          </div>
          <p className="mt-1 text-[13px] text-muted">
            Open the console with fixture fallback when no backend is running.
          </p>
        </div>
        <div className="flex flex-wrap gap-3">
          <SecondaryLink to="/security">
            <ShieldCheck className="h-3.5 w-3.5" /> Security model
          </SecondaryLink>
          <PrimaryLink to="/app">Open Console</PrimaryLink>
        </div>
      </section>

    </>
  );
}
