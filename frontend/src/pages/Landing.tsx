import {
  ArrowRight,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  Fingerprint,
  Gauge,
  Layers,
  ShieldCheck,
  Terminal,
  XCircle,
} from "lucide-react";
import {
  Badge,
  BentoCard,
  EscalationStepper,
  Eyebrow,
  InteractiveHeroPreview,
  PrimaryLink,
  SecondaryLink,
  SourceBadge,
  TextLink,
} from "../components/ui";
import { COMPATIBLE_STACK } from "../lib/data";
import { Link } from "../lib/router";

const EVO_PLAN_LINES: Array<{ label: string; value: string; tone: string }> = [
  { label: "lane", value: "offline · CPU", tone: "text-cyan" },
  { label: "verified_escalations", value: "128 / 500 required", tone: "text-amber" },
  { label: "cluster", value: "schema:missing_required_arg × 34", tone: "text-ink" },
  { label: "plan[0]", value: "rules.add_schema_example", tone: "text-emerald" },
  { label: "plan[1]", value: "ace.playbook_delta (budget 2048 tok)", tone: "text-muted" },
  { label: "plan[2]", value: "gepa_capo.slot · deferred until plateau", tone: "text-muted" },
  { label: "plan[3]", value: "tier1_retrain · shadow only", tone: "text-muted" },
  { label: "distillation", value: "gated · min 500 verified escalations", tone: "text-amber" },
  { label: "anti_poisoning", value: "12 tainted traces ignored", tone: "text-muted" },
  { label: "auto_promote_max", value: "shadow", tone: "text-violet" },
];

function FirewallVisual() {
  return (
    <div className="overflow-hidden rounded-xl border border-line bg-bg">
      <div className="flex items-center justify-between border-b border-line px-3 py-2">
        <span className="font-mono text-[10px] text-faint">proposed action</span>
        <Badge tone="rose">blocked</Badge>
      </div>
      <pre className="overflow-x-auto p-3 font-mono text-[10.5px] leading-[1.8] text-muted">
        <code>
          {`{
  "tool_name": "write_file",
  "args": { "path": "/srv/app/.env", "content": "…" },
  "required_scope": "write_file",
  "estimated_risk": 0.8
}`}
        </code>
      </pre>
      <div className="grid grid-cols-2 gap-px border-t border-line bg-line font-mono text-[10px]">
        <div className="bg-bg px-3 py-2">
          <div className="text-faint">violated_rule</div>
          <div className="mt-0.5 text-rose">taint_provenance_violation</div>
        </div>
        <div className="bg-bg px-3 py-2">
          <div className="text-faint">policy_mode</div>
          <div className="mt-0.5 text-ink">enforce</div>
        </div>
      </div>
    </div>
  );
}

function TemporalRagVisual() {
  return (
    <div className="overflow-hidden rounded-xl border border-line bg-bg p-3.5">
      <div className="flex items-center justify-between gap-2 font-mono text-[10px]">
        <span className="text-faint">as_of 2026-12-17T00:00:00Z</span>
        <span className="text-emerald">0 stale leaks</span>
      </div>
      <div className="mt-3 space-y-2.5">
        <div>
          <div className="flex items-center justify-between gap-2">
            <span className="truncate font-mono text-[10.5px] text-ink">ops-runbook-2026-12</span>
            <span className="shrink-0 rounded border border-emerald/25 bg-emerald/10 px-1.5 py-px font-mono text-[9px] text-emerald">
              included
            </span>
          </div>
          <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-surface-3">
            <div className="h-full w-[72%] rounded-full bg-cyan/70" />
          </div>
          <div className="mt-1 font-mono text-[9px] text-faint">
            valid 2026-12-01 → 2027-01-15
          </div>
        </div>
        <div className="opacity-70">
          <div className="flex items-center justify-between gap-2">
            <span className="truncate font-mono text-[10.5px] text-muted line-through decoration-rose/70">
              ops-runbook-2026-10
            </span>
            <span className="shrink-0 rounded border border-line px-1.5 py-px font-mono text-[9px] text-faint">
              excluded
            </span>
          </div>
          <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-surface-3">
            <div className="h-full w-[28%] rounded-full bg-line-strong" />
          </div>
          <div className="mt-1 font-mono text-[9px] text-faint">
            invalid_at 2026-12-01 · before as_of
          </div>
        </div>
      </div>
      <div className="mt-3 flex items-center gap-1.5 border-t border-line pt-2.5 font-mono text-[10px] text-muted">
        <span className="text-faint">query</span>
        <span className="truncate">production endpoint timeout</span>
      </div>
    </div>
  );
}

function LedgerVisual() {
  const rows = [
    { label: "entry 41", hash: "sha256:9d0c…e7b2", variant: "bg-ink/70" },
    { label: "entry 42", hash: "sha256:5b2e…11ac", variant: "bg-cyan/70" },
    { label: "entry 43", hash: "sha256:c7f1…9d04", variant: "bg-emerald/80" },
  ];
  return (
    <div className="overflow-hidden rounded-xl border border-line bg-bg p-3.5">
      <div className="flex items-center justify-between gap-2">
        <span className="font-mono text-[10px] text-faint">hash-chained audit ledger</span>
        <span className="inline-flex items-center gap-1 font-mono text-[10px] text-emerald">
          <CheckCircle2 className="h-3 w-3" /> verified
        </span>
      </div>
      <div className="mt-3.5 space-y-2">
        {rows.map((row, index) => (
          <div key={row.label} className="flex items-center gap-2.5">
            <div className="flex flex-col items-center self-stretch">
              <span className={`h-2 w-2 rounded-full ${row.variant}`} />
              {index < rows.length - 1 ? <span className="mt-1 w-px flex-1 bg-line" /> : null}
            </div>
            <div className="flex min-w-0 flex-1 items-center justify-between gap-2 rounded-lg border border-line bg-surface px-2.5 py-1.5">
              <span className="font-mono text-[10px] text-faint">{row.label}</span>
              <span className="truncate font-mono text-[10px] text-muted">{row.hash}</span>
            </div>
          </div>
        ))}
      </div>
      <div className="mt-3.5 flex items-start gap-2 border-t border-line pt-3">
        <Fingerprint className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald" />
        <p className="text-[11px] leading-relaxed text-muted">
          Ed25519 receipt signed at the head. Payload rows can be crypto-shredded without breaking
          the chain.
        </p>
      </div>
    </div>
  );
}

export default function Landing() {
  return (
    <>
      {/* Hero */}
      <section className="relative overflow-hidden border-b border-line">
        <div className="aegis-grid aegis-mask-fade pointer-events-none absolute inset-0 opacity-70" aria-hidden="true" />
        <div className="relative mx-auto grid w-full max-w-[1200px] items-center gap-12 px-4 pb-16 pt-14 sm:px-6 sm:pb-20 sm:pt-20 lg:grid-cols-[minmax(0,0.92fr)_minmax(0,1.08fr)] lg:gap-12 lg:px-8 lg:pb-24 lg:pt-24">
          <div className="animate-fade-up">
            <div className="inline-flex items-center gap-2 rounded-full border border-line bg-surface px-3 py-1 font-mono text-[10.5px] text-muted">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald animate-pulse-dot" aria-hidden="true" />
              AegisTrust V2
              <span className="text-faint">·</span>
              <span className="text-faint">local-first control plane</span>
            </div>

            <h1 className="mt-6 text-balance text-[40px] font-semibold leading-[1.02] tracking-ultra text-ink sm:text-[52px] lg:text-[58px]">
              Route intelligently.
              <br />
              Act safely.
              <br />
              <span className="text-muted">Prove everything.</span>
            </h1>

            <p className="mt-6 max-w-[520px] text-pretty text-[15.5px] leading-[1.7] text-muted sm:text-[16px]">
              AegisTrust V2 is the CPU-only control plane for production AI: deterministic action
              firewalling, <span className="font-mono text-[13.5px] text-ink/90">as_of</span> temporal
              RAG, calibrated four-tier routing, and an Ed25519 replay ledger in one local-first
              stack.
            </p>

            <div className="mt-8 flex flex-wrap items-center gap-3">
              <PrimaryLink to="/app">Open Console</PrimaryLink>
              <SecondaryLink to="/docs">Read quickstart</SecondaryLink>
            </div>

            <div className="mt-7 flex flex-wrap items-center gap-x-5 gap-y-2 font-mono text-[10.5px] text-faint">
              <span className="inline-flex items-center gap-1.5">
                <Cpu className="h-3.5 w-3.5" /> CPU-only core
              </span>
              <span className="inline-flex items-center gap-1.5">
                <Clock className="h-3.5 w-3.5" /> Zero paid APIs required
              </span>
              <span className="inline-flex items-center gap-1.5">
                <ShieldCheck className="h-3.5 w-3.5" /> Shadow by default
              </span>
            </div>
          </div>

          <div className="animate-fade-up [animation-delay:120ms]">
            <InteractiveHeroPreview />
            <p className="mt-3 text-center font-mono text-[10px] text-faint sm:text-left">
              Interactive preview with fixture data · not a live provider measurement
            </p>
          </div>
        </div>
      </section>

      {/* Proof strip */}
      <section aria-label="Verified proof points" className="border-b border-line bg-surface/40">
        <div className="mx-auto grid w-full max-w-[1200px] grid-cols-2 gap-px bg-line px-0 sm:px-0 lg:grid-cols-4">
          {[
            {
              value: "0.000",
              label: "Firewall ASR after deterministic block",
              sub: "down from 1.000 · 4/4 blocked",
              kind: "offline" as const,
            },
            {
              value: "1.000",
              label: "Replay determinism across forked traces",
              sub: "identical policy, identical outcome",
              kind: "offline" as const,
            },
            {
              value: "−47.4%",
              label: "Cascade TTFT P50 vs always-teacher",
              sub: "8.80 ms → 4.63 ms simulated",
              kind: "simulated" as const,
            },
            {
              value: "5 + Pareto",
              label: "Mandatory promotion gates",
              sub: "fail closed · max auto stage shadow",
              kind: "gate" as const,
            },
          ].map((item) => (
            <div key={item.label} className="flex flex-col bg-bg px-4 py-6 sm:px-6 lg:px-8">
              <div className="font-mono text-[26px] font-medium leading-none tracking-tight text-ink tabular sm:text-[30px]">
                {item.value}
              </div>
              <div className="mt-2.5 text-[12.5px] leading-snug text-muted">{item.label}</div>
              <div className="mt-1 font-mono text-[10px] text-faint">{item.sub}</div>
              <div className="mt-4">
                <SourceBadge kind={item.kind} />
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Escalation ladder */}
      <section id="ladder" className="scroll-mt-20 border-b border-line">
        <div className="mx-auto w-full max-w-[1200px] px-4 py-16 sm:px-6 sm:py-24 lg:px-8">
          <div className="flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
            <div className="max-w-2xl">
              <Eyebrow>Cheapest capable tier first</Eyebrow>
              <h2 className="mt-4 text-balance text-[30px] font-semibold leading-[1.08] tracking-tightest text-ink sm:text-[40px]">
                Four runtime tiers. Five promotion stages.
              </h2>
              <p className="mt-4 max-w-xl text-[14.5px] leading-relaxed text-muted">
                Serve with rules, a calibrated router, a student, or one teacher escalation. Earn
                each upgrade with replay evidence, a Pareto lock, and explicit approval — never
                automatic enforcement.
              </p>
            </div>
            <TextLink to="/architecture" className="shrink-0">
              Inspect the four loops
            </TextLink>
          </div>

          <div className="mt-9">
            <EscalationStepper />
          </div>
        </div>
      </section>

      {/* Bento grid */}
      <section id="platform" className="scroll-mt-20 border-b border-line">
        <div className="mx-auto w-full max-w-[1200px] px-4 py-16 sm:px-6 sm:py-24 lg:px-8">
          <div className="max-w-2xl">
            <Eyebrow>Control boundaries</Eyebrow>
            <h2 className="mt-4 text-balance text-[30px] font-semibold leading-[1.08] tracking-tightest text-ink sm:text-[40px]">
              Safety that does not depend on the model behaving.
            </h2>
            <p className="mt-4 max-w-xl text-[14.5px] leading-relaxed text-muted">
              Three deterministic systems sit outside the model loop: an execution firewall,
              point-in-time retrieval, and a verifiable ledger. Each one is testable on CPU in
              seconds.
            </p>
          </div>

          <div className="mt-10 grid gap-5 lg:grid-cols-3">
            <BentoCard
              icon={ShieldCheck}
              kicker="01 · Execution boundary"
              title="Action Firewall"
              tone="emerald"
              description="Strict four-field action schema, least-privilege scopes, taint checks, HITL pauses, kill switch, and idempotency — enforced outside the model."
              footer={
                <>
                  <SourceBadge kind="offline" />
                  <TextLink to="/security">Threat model</TextLink>
                </>
              }
            >
              <FirewallVisual />
            </BentoCard>

            <BentoCard
              icon={Database}
              kicker="02 · Point-in-time memory"
              title="as_of Temporal RAG"
              tone="cyan"
              description="Created-at and validity windows are enforced at query time. Superseded facts are excluded, conflicts are flagged, and trust tiers cap what can be retrieved."
              footer={
                <>
                  <SourceBadge kind="offline" />
                  <TextLink to="/app/rag">Try RAG console</TextLink>
                </>
              }
            >
              <TemporalRagVisual />
            </BentoCard>

            <BentoCard
              icon={Fingerprint}
              kicker="03 · Verifiable audit"
              title="Ed25519 Replay Ledger"
              tone="violet"
              description="Every decision appends a SHA-256 hash-chained entry, signed with Ed25519. Verify the chain offline, replay policy diffs in CI, and crypto-shred raw payloads."
              footer={
                <>
                  <SourceBadge kind="offline" />
                  <TextLink to="/app/traces">Open ledger console</TextLink>
                </>
              }
            >
              <LedgerVisual />
            </BentoCard>
          </div>
        </div>
      </section>

      {/* Self-evolution split */}
      <section className="border-b border-line bg-surface/30">
        <div className="mx-auto grid w-full max-w-[1200px] gap-12 px-4 py-16 sm:px-6 sm:py-24 lg:grid-cols-[minmax(0,1fr)_minmax(0,0.95fr)] lg:items-center lg:gap-16 lg:px-8">
          <div>
            <Eyebrow>Self-evolution plane</Eyebrow>
            <h2 className="mt-4 text-balance text-[30px] font-semibold leading-[1.08] tracking-tightest text-ink sm:text-[40px]">
              Cheap loops run first. GPU only when evidence says so.
            </h2>
            <p className="mt-4 max-w-xl text-[14.5px] leading-relaxed text-muted">
              Outcome signals are clustered offline. The planner tries rules and prompt delta
              first, then a calibrated router retrain, then — only after thresholds, plateau, and
              cooldown — queues a gated distillation request.
            </p>

            <ol className="mt-7 space-y-0 border-l border-line pl-5">
              {[
                {
                  n: "01",
                  title: "Rules & schema guards",
                  text: "Fix deterministic failures with zero model change.",
                  tone: "text-emerald",
                },
                {
                  n: "02",
                  title: "ACE playbook & CAPO prompt deltas",
                  text: "Scoped, token-budgeted prompt changes on CPU.",
                  tone: "text-cyan",
                },
                {
                  n: "03",
                  title: "Tier 1 router retrain",
                  text: "Calibrated sklearn router trained from verified traces.",
                  tone: "text-ink",
                },
                {
                  n: "04",
                  title: "Optional distillation",
                  text: "QLoRA / DPO / GRPO under [train], gated by 500 verified escalations.",
                  tone: "text-amber",
                },
              ].map((step, index) => (
                <li key={step.n} className="relative pb-6 last:pb-0">
                  <span
                    className="absolute -left-[25px] top-1.5 h-2 w-2 rounded-full border border-bg bg-line-strong"
                    aria-hidden="true"
                  />
                  <div className="flex items-baseline gap-3">
                    <span className={`font-mono text-[10.5px] ${step.tone}`}>{step.n}</span>
                    <span className="text-[14px] font-medium text-ink">{step.title}</span>
                  </div>
                  <p className="mt-1 pl-[30px] text-[13px] leading-relaxed text-muted">
                    {step.text}
                  </p>
                  {index === 3 ? (
                    <div className="mt-2 pl-[30px]">
                      <SourceBadge kind="scaffolded" />
                    </div>
                  ) : null}
                </li>
              ))}
            </ol>

            <div className="mt-7 grid gap-2 sm:grid-cols-3">
              {[
                { icon: Layers, text: "Untrusted & tainted rows ignored" },
                { icon: ShieldCheck, text: "Protected canaries read-only" },
                { icon: Gauge, text: "Auto-promotion capped at shadow" },
              ].map(({ icon: Icon, text }) => (
                <div
                  key={text}
                  className="flex items-start gap-2 rounded-lg border border-line bg-surface px-3 py-2.5 text-[11.5px] leading-snug text-muted"
                >
                  <Icon className="mt-0.5 h-3.5 w-3.5 shrink-0 text-faint" />
                  {text}
                </div>
              ))}
            </div>

            <div className="mt-7 flex flex-wrap items-center gap-5">
              <TextLink to="/app/evolution">Open evolution console</TextLink>
              <TextLink to="/architecture">Loop contracts</TextLink>
            </div>
          </div>

          <div className="overflow-hidden rounded-2xl border border-line bg-surface shadow-lift">
            <div className="flex items-center justify-between gap-3 border-b border-line bg-surface-2/60 px-4 py-3">
              <div className="flex items-center gap-2">
                <Terminal className="h-3.5 w-3.5 text-faint" />
                <span className="font-mono text-[11px] text-muted">evo_plan.json</span>
              </div>
              <SourceBadge kind="fixture" />
            </div>
            <div className="aegis-terminal p-4 sm:p-5">
              <div className="space-y-2 font-mono text-[11px] leading-relaxed">
                {EVO_PLAN_LINES.map((line) => (
                  <div key={line.label} className="flex flex-wrap items-baseline gap-x-2">
                    <span className="text-faint">{line.label}</span>
                    <span className="text-faint">→</span>
                    <span className={line.tone}>{line.value}</span>
                  </div>
                ))}
              </div>
              <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-line pt-4">
                <div className="flex items-center gap-2 text-[11.5px] text-muted">
                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald" />
                  Offline planner ready · no GPU imported
                </div>
                <Badge tone="violet">shadow max</Badge>
              </div>
            </div>
            <div className="grid gap-px border-t border-line bg-line sm:grid-cols-2">
              <div className="bg-surface px-4 py-3">
                <div className="font-mono text-[10px] text-faint">redteam_bypass</div>
                <div className="mt-1 flex items-center gap-1.5 font-mono text-[11px] text-emerald">
                  <CheckCircle2 className="h-3 w-3" /> false → proceeds to gate
                </div>
              </div>
              <div className="bg-surface px-4 py-3">
                <div className="font-mono text-[10px] text-faint">if bypass detected</div>
                <div className="mt-1 flex items-center gap-1.5 font-mono text-[11px] text-rose">
                  <XCircle className="h-3 w-3" /> reject + append regression
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Compatible stack */}
      <section className="border-b border-line">
        <div className="mx-auto w-full max-w-[1200px] px-4 py-14 sm:px-6 sm:py-16 lg:px-8">
          <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-end">
            <div>
              <Eyebrow>Compatible stack</Eyebrow>
              <h2 className="mt-3 text-[22px] font-semibold tracking-tightest text-ink sm:text-[26px]">
                Fits the infrastructure you already run.
              </h2>
            </div>
            <p className="max-w-sm text-[12px] leading-relaxed text-faint">
              Interfaces and ecosystem compatibility, not endorsements or partnerships. No logos
              are used as customer claims.
            </p>
          </div>

          <div className="mt-7 grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-line bg-line sm:grid-cols-3 lg:grid-cols-4">
            {COMPATIBLE_STACK.map((item) => (
              <div
                key={item.name}
                className="flex items-center justify-between gap-3 bg-bg px-4 py-3.5 transition-colors hover:bg-surface"
              >
                <span className="truncate text-[13px] font-medium text-ink">{item.name}</span>
                <span className="hidden shrink-0 font-mono text-[9.5px] text-faint sm:inline">
                  {item.kind}
                </span>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Final CTA */}
      <section className="mx-auto w-full max-w-[1200px] px-4 py-16 sm:px-6 sm:py-24 lg:px-8">
        <div className="relative overflow-hidden rounded-2xl border border-line bg-surface">
          <div className="aegis-grid aegis-mask-center pointer-events-none absolute inset-0 opacity-80" aria-hidden="true" />
          <div className="relative flex flex-col items-center px-5 py-14 text-center sm:px-10 sm:py-20">
            <span className="inline-flex items-center gap-2 rounded-full border border-line bg-bg px-3 py-1 font-mono text-[10px] uppercase tracking-[0.12em] text-faint">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald" />
              Start in shadow mode
            </span>
            <h2 className="mt-5 max-w-2xl text-balance text-[30px] font-semibold leading-[1.08] tracking-tightest text-ink sm:text-[42px]">
              Inspect every decision before you enforce it.
            </h2>
            <p className="mt-4 max-w-xl text-[14.5px] leading-relaxed text-muted">
              Run the full control plane locally on CPU, replay the traces, and read the Promotion
              YAML. Nothing reaches enforce without your explicit approval.
            </p>
            <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
              <PrimaryLink to="/app">Open Console</PrimaryLink>
              <SecondaryLink to="/benchmarks">Review benchmarks</SecondaryLink>
            </div>
            <div className="mt-7 inline-flex max-w-full items-center gap-2 overflow-x-auto rounded-lg border border-line bg-code px-3.5 py-2 font-mono text-[11px] text-muted scrollbar-none">
              <span className="text-faint">$</span>
              <span className="whitespace-nowrap">uv run uvicorn aegis_trust.app:app --host 0.0.0.0 --port 8000</span>
            </div>
            <div className="mt-4 flex flex-wrap items-center justify-center gap-4">
              <Link
                to="/docs"
                className="inline-flex items-center gap-1.5 text-[12.5px] text-muted transition-colors hover:text-ink"
              >
                Quickstart <ArrowRight className="h-3 w-3" />
              </Link>
              <Link
                to="/security"
                className="inline-flex items-center gap-1.5 text-[12.5px] text-muted transition-colors hover:text-ink"
              >
                Security model <ArrowRight className="h-3 w-3" />
              </Link>
            </div>
          </div>
        </div>
      </section>
    </>
  );
}
