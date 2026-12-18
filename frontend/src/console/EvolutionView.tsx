import { useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Lock,
  RotateCcw,
  ShieldCheck,
  Terminal,
  Workflow,
  XCircle,
} from "lucide-react";
import { Badge, CodeBlock, SourceBadge, cx } from "../components/ui";
import {
  EVOLUTION_FIXTURE,
} from "../lib/data";
import {
  ConsolePage,
  InlineNote,
  Panel,
  btnSecondary,
} from "./ui";

const CLI_COMMANDS = `# Offline evolution planner (CPU only)
uv run python scripts/evo_worker.py --ledger aegis_audit.db --out evo_plan.json
uv run python scripts/redteam_fuzz.py --out redteam_report.json

# Policy thresholds
cat configs/evo_policy.yaml`;

function MiniToggle({
  label,
  hint,
  checked,
  onChange,
  danger = false,
}: {
  label: string;
  hint: string;
  checked: boolean;
  onChange: (value: boolean) => void;
  danger?: boolean;
}) {
  return (
    <label
      className={cx(
        "flex cursor-pointer items-start gap-2.5 rounded-lg border px-3 py-2.5 transition-colors",
        checked
          ? danger
            ? "border-rose/30 bg-rose/[0.06]"
            : "border-amber/30 bg-amber/[0.06]"
          : "border-line bg-bg hover:border-line-strong/70",
      )}
    >
      <input
        type="checkbox"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
        className="mt-0.5 h-3.5 w-3.5 accent-[#10B981]"
      />
      <span>
        <span className="block font-mono text-[10.5px] text-ink">{label}</span>
        <span className="mt-0.5 block text-[10.5px] leading-snug text-faint">{hint}</span>
      </span>
    </label>
  );
}

export function EvolutionView() {
  const [escalations, setEscalations] = useState<number>(128);
  const [plateau, setPlateau] = useState(false);
  const [cooldownElapsed, setCooldownElapsed] = useState(true);
  const [redteamBypass, setRedteamBypass] = useState(false);
  const minEscalations = 500;

  const plan = useMemo(() => {
    const volumeReady = escalations >= minEscalations;
    const distillReady = volumeReady && plateau && cooldownElapsed && !redteamBypass;
    return [
      {
        id: "rules",
        speed: "Speed 1 · immediate",
        title: "Rules & schema examples",
        detail: "Add missing-argument examples + deterministic guard for cluster schema:missing_required_arg.",
        status: "proposed · offline" as const,
        tone: "emerald" as const,
        eligible: true,
      },
      {
        id: "ace",
        speed: "Speed 2 · prompt delta",
        title: "ACE playbook delta",
        detail: flags(plateau) + "Scoped to failing cluster · shadow only.",
        status: "proposed · shadow" as const,
        tone: "cyan" as const,
        eligible: true,
      },
      {
        id: "gepa",
        speed: "Speed 2b · prompt search",
        title: "GEPA + CAPO slot",
        detail: plateau
          ? "Plateau detected · offline slot eligible (live GEPA racing is not run in CPU CI)."
          : "Deferred: failure curve has not plateaued yet.",
        status: plateau ? "eligible · offline" : "deferred · plateau" as const,
        tone: plateau ? "cyan" as const : "neutral" as const,
        eligible: plateau,
      },
      {
        id: "router",
        speed: "Speed 3 · CPU retrain",
        title: "Tier 1 router retrain",
        detail: volumeReady
          ? `${escalations} verified escalations ≥ ${minEscalations} · calibrated sklearn router eligible for shadow evaluation.`
          : `Deferred: ${escalations} verified escalations, ${minEscalations} required.`,
        status: volumeReady ? "eligible · shadow" : "deferred · volume" as const,
        tone: volumeReady ? "emerald" as const : "neutral" as const,
        eligible: volumeReady,
      },
      {
        id: "distill",
        speed: "Slow lane · optional GPU",
        title: "Gated distillation request",
        detail: distillReady
          ? "All gates met · queue optional [train] run. Training is scaffolded, not executed in CPU CI."
          : !volumeReady
            ? `Deferred: ${escalations} / ${minEscalations} verified escalations.`
            : !plateau
              ? "Deferred: plateau required before distillation."
              : !cooldownElapsed
                ? "Deferred: 24 h cooldown has not elapsed."
                : "Rejected: red-team bypass detected; regression fixture appended.",
        status: distillReady
          ? "gated · ready"
          : redteamBypass && volumeReady && plateau && cooldownElapsed
            ? "rejected · bypass"
            : "deferred",
        tone: distillReady
          ? "amber" as const
          : redteamBypass && volumeReady && plateau && cooldownElapsed
            ? "rose" as const
            : "neutral" as const,
        eligible: distillReady,
      },
    ];
  }, [cooldownElapsed, escalations, plateau, redteamBypass]);

  const planDecision = redteamBypass ? "reject" : "plan_only_shadow";
  const ignoredRows = EVOLUTION_FIXTURE.ledger.taintedIgnored;

  return (
    <ConsolePage
      kicker="Control plane · evolution worker"
      title="Cheapest useful upgrade first"
      description="Cluster verified outcomes offline and plan rules, prompt deltas, router retrains, and only then gated distillation. Protected canaries stay read-only and auto-promotion stops at shadow."
      actions={
        <>
          <SourceBadge kind="fixture" label="Demo / Fixture Data · offline planner simulation" />
          <button
            type="button"
            onClick={() => {
              setEscalations(128);
              setPlateau(false);
              setCooldownElapsed(true);
              setRedteamBypass(false);
            }}
            className={btnSecondary}
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset fixture
          </button>
        </>
      }
    >
      <div className="grid gap-5 xl:grid-cols-[minmax(0,0.84fr)_minmax(0,1.16fr)]">
        {/* Left: signals + controls */}
        <div className="space-y-4">
          <Panel title="Outcome signals" subtitle="Fixture ledger summary · PII-free">
            <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-line bg-line sm:grid-cols-3">
              {[
                { label: "verified", value: EVOLUTION_FIXTURE.ledger.verified },
                { label: "escalated_tier3", value: EVOLUTION_FIXTURE.ledger.escalatedTier3 },
                { label: "schema_fail", value: EVOLUTION_FIXTURE.ledger.schemaFail },
                { label: "hitl_rejected", value: EVOLUTION_FIXTURE.ledger.hitlRejected },
                { label: "abstained", value: EVOLUTION_FIXTURE.ledger.abstained },
                { label: "blocked", value: EVOLUTION_FIXTURE.ledger.blocked },
              ].map((item) => (
                <div key={item.label} className="bg-bg px-3 py-2.5">
                  <dt className="font-mono text-[9px] uppercase tracking-[0.1em] text-faint">
                    {item.label}
                  </dt>
                  <dd className="mt-1 font-mono text-[15px] text-ink tabular">{item.value}</dd>
                </div>
              ))}
            </dl>
            <div className="mt-3 flex items-center gap-2 rounded-lg border border-line bg-bg px-3 py-2.5 text-[11.5px] text-muted">
              <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-emerald" />
              <span>
                <span className="font-mono text-ink/90">{ignoredRows} tainted rows</span> ignored
                before clustering — untrusted uploads never enter the evolution plan.
              </span>
            </div>
          </Panel>

          <Panel title="Planner controls" subtitle="Mirror evo_policy.yaml thresholds">
            <div className="space-y-4">
              <div>
                <div className="mb-1.5 flex items-center justify-between gap-2">
                  <label htmlFor="evo-escalations" className="font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                    new verified escalations
                  </label>
                  <span className="font-mono text-[11px] text-ink tabular">
                    {escalations} / {minEscalations}
                  </span>
                </div>
                <input
                  id="evo-escalations"
                  type="range"
                  min={0}
                  max={700}
                  step={4}
                  value={escalations}
                  onChange={(event) => setEscalations(Number(event.target.value))}
                  className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-surface-3 accent-[#10B981]"
                />
                <div className="mt-1.5 font-mono text-[9.5px] text-faint">
                  min_new_verified_escalations: {minEscalations} · replay_mix_ratio: 0.30
                </div>
              </div>

              <div className="grid gap-2">
                <MiniToggle
                  label="plateau = true"
                  hint="require_plateau: true · prompt/rules gains must plateau first"
                  checked={plateau}
                  onChange={setPlateau}
                />
                <MiniToggle
                  label="cooldown_elapsed = true"
                  hint="cooldown_hours: 24 · prevents rapid retraining loops"
                  checked={cooldownElapsed}
                  onChange={setCooldownElapsed}
                />
                <MiniToggle
                  label="redteam_bypass = true"
                  hint="Simulates redteam_fuzz finding a bypass; appends regression + rejects"
                  checked={redteamBypass}
                  onChange={setRedteamBypass}
                  danger
                />
              </div>

              <InlineNote tone="violet">
                Local fixture simulation of the offline planner. The authoritative plan comes from{" "}
                <span className="font-mono text-[10.5px] text-ink/90">scripts/evo_worker.py</span>{" "}
                and <span className="font-mono text-[10.5px] text-ink/90">configs/evo_policy.yaml</span>.
              </InlineNote>
            </div>
          </Panel>

          <Panel title="Protected canaries" subtitle="Read-only to the evolution worker">
            <ul className="space-y-2">
              {EVOLUTION_FIXTURE.canaries.map((path) => (
                <li
                  key={path.path}
                  className="flex items-start justify-between gap-3 rounded-lg border border-line bg-bg px-3 py-2.5"
                >
                  <div className="min-w-0">
                    <div className="truncate font-mono text-[10.5px] text-ink">{path.path}</div>
                    <div className="mt-0.5 text-[10.5px] text-faint">{path.role}</div>
                  </div>
                  <span className="inline-flex shrink-0 items-center gap-1 font-mono text-[9.5px] text-emerald">
                    <Lock className="h-3 w-3" /> read-only
                  </span>
                </li>
              ))}
            </ul>
          </Panel>
        </div>

        {/* Right: plan + clusters */}
        <div className="min-w-0 space-y-4" aria-live="polite">
          <Panel
            title="Evolution plan"
            subtitle="Cheapest-first ordering · offline lane"
            actions={<Badge tone={redteamBypass ? "rose" : "violet"}>{planDecision}</Badge>}
          >
            <div
              className={cx(
                "flex flex-wrap items-start justify-between gap-3 rounded-xl border p-4",
                redteamBypass
                  ? "border-rose/25 bg-rose/[0.06]"
                  : "border-emerald/25 bg-emerald/[0.05]",
              )}
            >
              <div className="flex items-start gap-3">
                {redteamBypass ? (
                  <XCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose" />
                ) : (
                  <Workflow className="mt-0.5 h-5 w-5 shrink-0 text-emerald" />
                )}
                <div>
                  <div
                    className={cx(
                      "text-[15px] font-semibold tracking-tight",
                      redteamBypass ? "text-rose" : "text-ink",
                    )}
                  >
                    {redteamBypass
                      ? "Plan rejected: red-team bypass detected"
                      : "Offline plan ready · automatic ceiling: shadow"}
                  </div>
                  <p className="mt-1 max-w-xl text-[12px] leading-relaxed text-muted">
                    {redteamBypass
                      ? "The bypass is appended to configs/redteam_regressions.jsonl as a new fixture. No candidate may advance until the regression passes."
                      : "Rules and prompt deltas run first. GPU distillation is queued only when volume, plateau, and cooldown gates all pass, and never auto-promotes above shadow."}
                  </p>
                </div>
              </div>
              <div className="flex flex-col items-end gap-1.5">
                <Badge tone="neutral">lane: offline</Badge>
                <Badge tone="emerald">max_auto_stage: shadow</Badge>
              </div>
            </div>

            <ol className="mt-4 space-y-2">
              {plan.map((step, index) => (
                <li
                  key={step.id}
                  className={cx(
                    "rounded-xl border p-3.5",
                    step.eligible || step.id === "rules" || step.id === "ace"
                      ? "border-line bg-bg"
                      : "border-line bg-bg/60",
                  )}
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="flex items-start gap-3">
                      <span className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-md border border-line bg-surface font-mono text-[10px] text-faint">
                        {String(index + 1).padStart(2, "0")}
                      </span>
                      <div>
                        <div className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">
                          {step.speed}
                        </div>
                        <div className="mt-0.5 text-[13px] font-medium text-ink">{step.title}</div>
                      </div>
                    </div>
                    <Badge tone={step.tone}>{step.status}</Badge>
                  </div>
                  <p className="mt-2 pl-9 text-[11.5px] leading-relaxed text-muted">{step.detail}</p>
                </li>
              ))}
            </ol>

            <div className="mt-4 grid gap-2 font-mono text-[10px] text-faint sm:grid-cols-2">
              <div className="flex items-center gap-2 rounded-lg border border-line bg-bg px-3 py-2">
                <Cpu className="h-3 w-3" /> prompt_token_budget: 2048
              </div>
              <div className="flex items-center gap-2 rounded-lg border border-line bg-bg px-3 py-2">
                <AlertTriangle className="h-3 w-3" /> live GEPA/CAPO racing: not run in CPU CI
              </div>
            </div>
          </Panel>

          <Panel title="Failure clusters" subtitle="Deterministic keys from policy-safe metadata">
            <div className="overflow-x-auto">
              <table className="w-full min-w-[520px] border-collapse text-left">
                <thead>
                  <tr className="border-b border-line">
                    {["Cluster key", "Signal", "Count", "Cheapest action"].map((heading) => (
                      <th
                        key={heading}
                        className="pb-2 pr-4 font-mono text-[9.5px] font-medium uppercase tracking-[0.1em] text-faint"
                      >
                        {heading}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {EVOLUTION_FIXTURE.clusters.map((cluster) => (
                    <tr key={cluster.id} className="border-b border-line last:border-b-0">
                      <td className="py-2.5 pr-4 font-mono text-[10.5px] text-ink/90">{cluster.id}</td>
                      <td className="py-2.5 pr-4 font-mono text-[10px] text-faint">{cluster.signal}</td>
                      <td className="py-2.5 pr-4 font-mono text-[11px] text-ink tabular">{cluster.count}</td>
                      <td className="py-2.5 text-[11.5px] text-muted">{cluster.cheapest}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="mt-3 flex flex-wrap items-center gap-2">
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald" />
              <span className="text-[11px] text-muted">
                Auto-promotion ceiling is shadow; human approval is required above it.
              </span>
            </div>
          </Panel>

          <Panel
            title="Run the authoritative worker"
            subtitle="CPU-only · no GPU packages imported"
            actions={
              <span className="inline-flex items-center gap-1.5 font-mono text-[10px] text-faint">
                <Terminal className="h-3 w-3" /> CLI
              </span>
            }
          >
            <CodeBlock code={CLI_COMMANDS} language="bash" filename="run-offline-evolution.sh" />
          </Panel>
        </div>
      </div>
    </ConsolePage>
  );
}

function flags(plateau: boolean): string {
  return plateau
    ? "Plateau reached · prompt budget 2048 tokens · "
    : "Always-eligible low-cost prompt step · ";
}
