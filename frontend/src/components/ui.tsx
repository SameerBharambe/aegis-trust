import {
  useEffect,
  useId,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  ArrowRight,
  ArrowUpRight,
  Check,
  CheckCircle2,
  Copy,
  FlaskConical,
  Moon,
  ShieldCheck,
  Sun,
  type LucideIcon,
} from "lucide-react";
import { Link } from "../lib/router";
import { useTheme } from "../lib/theme";
import {
  ESCALATION_STAGES,
  PARETO_POINTS_FIXTURE,
  PROMOTION_CHECKS_FIXTURE,
  TRACE_RECEIPT_FIXTURE,
  type Tone,
} from "../lib/data";

export function cx(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(" ");
}

const toneDot: Record<Tone, string> = {
  neutral: "bg-faint",
  emerald: "bg-emerald",
  amber: "bg-amber",
  cyan: "bg-cyan",
  violet: "bg-violet",
  rose: "bg-rose",
};

const toneChip: Record<Tone, string> = {
  neutral: "border-line-strong bg-surface-2 text-muted",
  emerald: "border-emerald/25 bg-emerald/10 text-emerald",
  amber: "border-amber/25 bg-amber/10 text-amber",
  cyan: "border-cyan/25 bg-cyan/10 text-cyan",
  violet: "border-violet/25 bg-violet/10 text-violet",
  rose: "border-rose/25 bg-rose/10 text-rose",
};

export function BrandMark({
  size = 28,
  className,
  animated = false,
}: {
  size?: number;
  className?: string;
  animated?: boolean;
}) {
  return (
    <span
      className={cx(
        "relative inline-flex shrink-0 items-center justify-center overflow-hidden rounded-[8px] border border-line bg-[#09090B] text-[#FAFAFA] shadow-hairline",
        className,
      )}
      style={{ width: size, height: size }}
      aria-hidden="true"
    >
      <svg viewBox="0 0 32 32" width={size} height={size} fill="none">
        <path
          d="M16 4.5 25 7.7v7.6c0 5.2-3.6 8.3-9 9.9-5.4-1.6-9-4.7-9-9.9V7.7L16 4.5Z"
          stroke="currentColor"
          strokeWidth="1.35"
          strokeLinejoin="round"
          opacity="0.92"
        />
        <path
          d="M11.4 17.3 16 10.1l4.6 7.2"
          stroke="currentColor"
          strokeWidth="1.9"
          strokeLinecap="round"
          strokeLinejoin="round"
          className={animated ? "animate-boot-sweep" : undefined}
          strokeDasharray={animated ? "240" : undefined}
        />
        <path d="M16 13.9v6.2" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" />
        <circle cx="16" cy="22.5" r="1.55" fill="#10B981" />
      </svg>
      {animated ? (
        <span className="pointer-events-none absolute inset-y-0 left-0 w-1/3 -skew-x-12 bg-white/[0.07] animate-scan-line" />
      ) : null}
    </span>
  );
}

export function ThemeToggle({ className }: { className?: string }) {
  const { theme, toggleTheme } = useTheme();
  return (
    <button
      type="button"
      onClick={toggleTheme}
      aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
      title={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
      className={cx(
        "inline-flex h-9 w-9 items-center justify-center rounded-lg border border-line bg-surface text-muted transition-colors hover:border-line-strong hover:text-ink",
        className,
      )}
    >
      {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
    </button>
  );
}

export function Badge({
  children,
  tone = "neutral",
  className,
}: {
  children: ReactNode;
  tone?: Tone;
  className?: string;
}) {
  return (
    <span
      className={cx(
        "inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 font-mono text-[10px] font-medium uppercase tracking-[0.08em]",
        toneChip[tone],
        className,
      )}
    >
      {children}
    </span>
  );
}

export type SourceKind =
  | "offline"
  | "simulated"
  | "fixture"
  | "scaffolded"
  | "reference"
  | "synthetic"
  | "pending"
  | "live"
  | "cpu"
  | "gate";

const SOURCE_MAP: Record<SourceKind, { label: string; tone: Tone }> = {
  offline: { label: "Offline Benchmark", tone: "cyan" },
  simulated: { label: "Simulated · Not Live", tone: "amber" },
  fixture: { label: "Demo / Fixture Data", tone: "violet" },
  scaffolded: { label: "Scaffolded · Not Executed", tone: "amber" },
  reference: { label: "Reference · Not Rerun", tone: "neutral" },
  synthetic: { label: "Synthetic Check", tone: "neutral" },
  pending: { label: "Live Run Pending", tone: "neutral" },
  live: { label: "Live API Response", tone: "emerald" },
  cpu: { label: "CPU · Offline", tone: "cyan" },
  gate: { label: "CPU CI Gate", tone: "violet" },
};

export function SourceBadge({
  kind,
  label,
  className,
}: {
  kind: SourceKind;
  label?: string;
  className?: string;
}) {
  const meta = SOURCE_MAP[kind];
  return (
    <span
      className={cx(
        "inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 font-mono text-[10px] font-medium leading-4 tracking-[0.02em]",
        toneChip[meta.tone],
        className,
      )}
    >
      <span className={cx("h-1.5 w-1.5 rounded-full", toneDot[meta.tone])} />
      {label ?? meta.label}
    </span>
  );
}

export function Eyebrow({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div
      className={cx(
        "flex items-center gap-2.5 font-mono text-[11px] font-medium uppercase tracking-[0.16em] text-faint",
        className,
      )}
    >
      <span className="h-px w-5 bg-line-strong" aria-hidden="true" />
      {children}
    </div>
  );
}

export function PrimaryLink({
  to,
  children,
  className,
}: {
  to: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <Link
      to={to}
      className={cx(
        "group inline-flex h-10 items-center justify-center gap-2 rounded-lg bg-ink px-4 text-[13.5px] font-medium text-bg transition-all hover:opacity-90 active:translate-y-px",
        className,
      )}
    >
      {children}
      <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
    </Link>
  );
}

export function SecondaryLink({
  to,
  children,
  className,
}: {
  to: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <Link
      to={to}
      className={cx(
        "inline-flex h-10 items-center justify-center gap-2 rounded-lg border border-line bg-surface px-4 text-[13.5px] font-medium text-ink transition-colors hover:border-line-strong hover:bg-surface-2",
        className,
      )}
    >
      {children}
    </Link>
  );
}

export function TextLink({
  to,
  children,
  className,
}: {
  to: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <Link
      to={to}
      className={cx(
        "group inline-flex items-center gap-1.5 text-[13px] font-medium text-ink transition-colors hover:text-emerald",
        className,
      )}
    >
      {children}
      <ArrowUpRight className="h-3.5 w-3.5 text-faint transition-all group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-emerald" />
    </Link>
  );
}

export async function copyToClipboard(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fall through to legacy path
  }
  try {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(area);
    return ok;
  } catch {
    return false;
  }
}

export function CopyButton({
  text,
  label = "Copy",
  className,
}: {
  text: string;
  label?: string;
  className?: string;
}) {
  const [copied, setCopied] = useState(false);
  const timer = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timer.current) window.clearTimeout(timer.current);
    };
  }, []);

  const handleCopy = async () => {
    const ok = await copyToClipboard(text);
    if (!ok) return;
    setCopied(true);
    if (timer.current) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <button
      type="button"
      onClick={handleCopy}
      aria-label={copied ? "Copied to clipboard" : label}
      className={cx(
        "inline-flex h-7 items-center gap-1.5 rounded-md border border-line bg-surface px-2 font-mono text-[10.5px] text-muted transition-colors hover:border-line-strong hover:text-ink",
        copied && "border-emerald/30 text-emerald",
        className,
      )}
    >
      {copied ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
      {copied ? "Copied" : label}
    </button>
  );
}

export function CodeBlock({
  code,
  language = "bash",
  filename,
  copyable = true,
  className,
}: {
  code: string;
  language?: string;
  filename?: string;
  copyable?: boolean;
  className?: string;
}) {
  return (
    <div
      className={cx(
        "overflow-hidden rounded-xl border border-line bg-code shadow-hairline",
        className,
      )}
    >
      <div className="flex items-center justify-between gap-3 border-b border-line px-3.5 py-2">
        <div className="flex min-w-0 items-center gap-2">
          <span className="flex gap-1" aria-hidden="true">
            <span className="h-1.5 w-1.5 rounded-full bg-line-strong" />
            <span className="h-1.5 w-1.5 rounded-full bg-line-strong" />
            <span className="h-1.5 w-1.5 rounded-full bg-line-strong" />
          </span>
          <span className="truncate font-mono text-[11px] text-muted">
            {filename ?? language}
          </span>
        </div>
        <div className="flex items-center gap-2">
          {filename ? (
            <span className="hidden rounded border border-line px-1.5 py-px font-mono text-[9.5px] uppercase tracking-wide text-faint sm:inline">
              {language}
            </span>
          ) : null}
          {copyable ? <CopyButton text={code} label="Copy" /> : null}
        </div>
      </div>
      <pre className="overflow-x-auto p-4 font-mono text-[11.5px] leading-[1.75] text-ink/90">
        <code>{code}</code>
      </pre>
    </div>
  );
}

export function BentoCard({
  icon: Icon,
  title,
  kicker,
  description,
  children,
  footer,
  tone = "emerald",
  className,
}: {
  icon: LucideIcon;
  title: string;
  kicker: string;
  description: string;
  children: ReactNode;
  footer?: ReactNode;
  tone?: Tone;
  className?: string;
}) {
  return (
    <article
      className={cx(
        "group relative flex flex-col overflow-hidden rounded-2xl border border-line bg-surface transition-all duration-300 hover:border-line-strong hover:shadow-lift",
        className,
      )}
    >
      <div className="p-5 sm:p-6">
        <div className="flex items-start justify-between gap-4">
          <span
            className={cx(
              "inline-flex h-9 w-9 items-center justify-center rounded-lg border bg-surface-2",
              toneChip[tone],
            )}
          >
            <Icon className="h-4 w-4" strokeWidth={1.8} />
          </span>
          <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-faint">
            {kicker}
          </span>
        </div>
        <h3 className="mt-5 text-[19px] font-semibold tracking-tightest text-ink">{title}</h3>
        <p className="mt-2 text-[13.5px] leading-relaxed text-muted">{description}</p>
      </div>
      <div className="mt-auto border-t border-line bg-surface-2/60 p-4 sm:p-5">{children}</div>
      {footer ? (
        <div className="flex items-center justify-between gap-3 border-t border-line px-5 py-3 sm:px-6">
          {footer}
        </div>
      ) : null}
    </article>
  );
}

export function EscalationStepper() {
  const [activeId, setActiveId] = useState(ESCALATION_STAGES[0].id);
  const active = ESCALATION_STAGES.find((s) => s.id === activeId) ?? ESCALATION_STAGES[0];

  return (
    <div className="overflow-hidden rounded-2xl border border-line bg-surface">
      <div
        className="grid grid-cols-1 gap-px bg-line sm:grid-cols-5"
        role="tablist"
        aria-label="Five-stage escalation ladder"
      >
        {ESCALATION_STAGES.map((stage, index) => {
          const selected = stage.id === active.id;
          return (
            <button
              key={stage.id}
              type="button"
              role="tab"
              aria-selected={selected}
              aria-controls="ladder-panel"
              id={`ladder-tab-${stage.id}`}
              onClick={() => setActiveId(stage.id)}
              onKeyDown={(event) => {
                if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
                event.preventDefault();
                const next =
                  event.key === "ArrowRight"
                    ? (index + 1) % ESCALATION_STAGES.length
                    : (index - 1 + ESCALATION_STAGES.length) % ESCALATION_STAGES.length;
                const target = ESCALATION_STAGES[next];
                setActiveId(target.id);
                document.getElementById(`ladder-tab-${target.id}`)?.focus();
              }}
              className={cx(
                "relative flex flex-col items-start gap-2 bg-surface px-4 py-4 text-left transition-colors sm:px-5 sm:py-5",
                selected ? "bg-surface-2" : "hover:bg-surface-2/60",
              )}
            >
              <span
                className={cx(
                  "absolute inset-x-0 top-0 h-[2px] transition-opacity",
                  selected ? "bg-emerald opacity-100" : "opacity-0",
                )}
                aria-hidden="true"
              />
              <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-faint">
                {stage.stage}
              </span>
              <span
                className={cx(
                  "text-[13.5px] font-medium leading-snug tracking-tight",
                  selected ? "text-ink" : "text-muted",
                )}
              >
                {stage.label}
              </span>
              <span className="flex items-center gap-1.5 font-mono text-[10px] text-faint">
                <span className={cx("h-1.5 w-1.5 rounded-full", toneDot[stage.badgeTone])} />
                {stage.badge}
              </span>
            </button>
          );
        })}
      </div>

      <div
        id="ladder-panel"
        role="tabpanel"
        aria-labelledby={`ladder-tab-${active.id}`}
        className="grid gap-8 p-5 sm:p-7 lg:grid-cols-[minmax(0,1.35fr)_minmax(0,0.65fr)] lg:min-h-[292px]"
      >
        <div className="animate-fade-in" key={active.id}>
          <div className="flex flex-wrap items-center gap-2.5">
            <Badge tone={active.badgeTone}>{active.badge}</Badge>
            <span className="font-mono text-[11px] text-faint">{active.runtime}</span>
          </div>
          <h3 className="mt-3.5 text-[24px] font-semibold tracking-tightest text-ink sm:text-[26px]">
            {active.label}
          </h3>
          <p className="mt-2 max-w-2xl text-[14px] leading-relaxed text-muted">{active.summary}</p>
          <p className="mt-3 max-w-2xl text-[13px] leading-relaxed text-muted/90">{active.detail}</p>
          <ul className="mt-5 space-y-2">
            {active.signals.map((signal) => (
              <li key={signal} className="flex items-start gap-2.5 text-[13px] text-ink/85">
                <CheckCircle2 className="mt-[3px] h-3.5 w-3.5 shrink-0 text-emerald" strokeWidth={1.8} />
                <span>{signal}</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="flex flex-col rounded-xl border border-line bg-bg p-4 sm:p-5">
          <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-faint">
            Stage economics
          </div>
          <div className="mt-4 flex items-baseline gap-2">
            <span className="font-mono text-[24px] font-medium tracking-tight text-ink tabular">
              {active.metric}
            </span>
          </div>
          <div className="mt-1 text-[12px] leading-snug text-muted">{active.metricLabel}</div>
          <div className="my-4 h-px bg-line" />
          <dl className="space-y-3 text-[12px]">
            <div className="flex items-center justify-between gap-3">
              <dt className="text-faint">Execution lane</dt>
              <dd className="text-right font-mono text-ink/90">{active.runtime}</dd>
            </div>
            <div className="flex items-center justify-between gap-3">
              <dt className="text-faint">Cost profile</dt>
              <dd className="text-right font-mono text-ink/90">{active.cost}</dd>
            </div>
          </dl>
          <div className="mt-auto pt-5">
            <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-faint">
              Artifacts
            </div>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {active.artifacts.map((artifact) => (
                <span
                  key={artifact}
                  className="rounded-md border border-line bg-surface-2 px-2 py-1 font-mono text-[10px] text-muted"
                >
                  {artifact}
                </span>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

const CHART = {
  w: 640,
  h: 252,
  left: 52,
  right: 22,
  top: 20,
  bottom: 40,
  xMin: 400,
  xMax: 950,
  yMin: 0.92,
  yMax: 0.97,
};

function chartX(p95: number): number {
  return (
    CHART.left +
    ((p95 - CHART.xMin) / (CHART.xMax - CHART.xMin)) * (CHART.w - CHART.left - CHART.right)
  );
}

function chartY(acc: number): number {
  return (
    CHART.top +
    ((CHART.yMax - acc) / (CHART.yMax - CHART.yMin)) * (CHART.h - CHART.top - CHART.bottom)
  );
}

export function InteractiveHeroPreview() {
  const [tab, setTab] = useState<"receipt" | "promotion" | "pareto">("receipt");
  const tabOrder: Array<"receipt" | "promotion" | "pareto"> = ["receipt", "promotion", "pareto"];
  const [verifyState, setVerifyState] = useState<"idle" | "verifying" | "verified">("idle");
  const [selectedPoint, setSelectedPoint] = useState("candidate");
  const baseId = useId();

  useEffect(() => {
    if (verifyState !== "verifying") return;
    const timer = window.setTimeout(() => setVerifyState("verified"), 700);
    return () => window.clearTimeout(timer);
  }, [verifyState]);

  const tabs: Array<{ id: typeof tab; label: string }> = [
    { id: "receipt", label: "Trace Receipt" },
    { id: "promotion", label: "Promotion Gate" },
    { id: "pareto", label: "Pareto Frontier" },
  ];

  const point = PARETO_POINTS_FIXTURE.find((p) => p.id === selectedPoint) ?? PARETO_POINTS_FIXTURE[2];
  const receipt = TRACE_RECEIPT_FIXTURE;

  return (
    <div className="overflow-hidden rounded-2xl border border-line bg-surface shadow-lift">
      <div className="flex items-center justify-between gap-3 border-b border-line bg-surface-2/60 px-3 py-2.5 sm:px-4">
        <div className="flex items-center gap-2">
          <span className="flex gap-1.5" aria-hidden="true">
            <span className="h-2 w-2 rounded-full bg-line-strong" />
            <span className="h-2 w-2 rounded-full bg-line-strong" />
            <span className="h-2 w-2 rounded-full bg-line-strong" />
          </span>
          <span className="ml-1 hidden font-mono text-[11px] text-faint sm:inline">
            aegis-trust / control-plane
          </span>
        </div>
        <SourceBadge kind="fixture" />
      </div>

      <div
        className="flex gap-1 overflow-x-auto border-b border-line px-2 pt-2 scrollbar-none sm:px-3"
        role="tablist"
        aria-label="Interactive product preview"
      >
        {tabs.map((item) => {
          const active = tab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              id={`${baseId}-tab-${item.id}`}
              aria-selected={active}
              aria-controls={`${baseId}-panel`}
              tabIndex={active ? 0 : -1}
              onClick={() => setTab(item.id)}
              onKeyDown={(event) => {
                if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
                event.preventDefault();
                const current = tabOrder.indexOf(item.id);
                const next =
                  event.key === "ArrowRight"
                    ? (current + 1) % tabOrder.length
                    : (current - 1 + tabOrder.length) % tabOrder.length;
                const nextId = tabOrder[next];
                setTab(nextId);
                document.getElementById(`${baseId}-tab-${nextId}`)?.focus();
              }}
              className={cx(
                "relative shrink-0 rounded-t-lg px-3 py-2.5 text-[12.5px] font-medium transition-colors sm:px-3.5",
                active ? "text-ink" : "text-faint hover:text-muted",
              )}
            >
              {item.label}
              <span
                className={cx(
                  "absolute inset-x-2 bottom-0 h-[2px] rounded-full transition-opacity",
                  active ? "bg-ink opacity-100" : "opacity-0",
                )}
                aria-hidden="true"
              />
            </button>
          );
        })}
      </div>

      <div
        id={`${baseId}-panel`}
        role="tabpanel"
        aria-labelledby={`${baseId}-tab-${tab}`}
        className="min-h-[418px] p-4 sm:min-h-[440px] sm:p-5"
      >
        {tab === "receipt" ? (
          <div className="animate-fade-in space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-faint">
                  Ed25519 trace receipt
                </div>
                <div className="mt-1 font-mono text-[13px] text-ink">
                  trace_id {receipt.trace_id}
                </div>
              </div>
              <Badge tone="emerald">action_verdict: allow</Badge>
            </div>

            <div className="overflow-hidden rounded-xl border border-line bg-bg">
              <dl className="grid grid-cols-2 gap-px bg-line text-[11.5px] sm:grid-cols-3">
                {[
                  ["tenant_id", receipt.tenant_id],
                  ["model", receipt.model],
                  ["model_tier", receipt.model_tier],
                  ["policy_version", receipt.policy_version],
                  ["as_of_timestamp", "2026-12-17T00:00:00Z"],
                  ["key_id", receipt.key_id],
                ].map(([label, value]) => (
                  <div key={label} className="bg-bg px-3 py-2.5">
                    <dt className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">
                      {label}
                    </dt>
                    <dd className="mt-1 truncate font-mono text-[11px] text-ink/90">{value}</dd>
                  </div>
                ))}
              </dl>
              <div className="grid grid-cols-1 gap-2 border-t border-line px-3 py-3 font-mono text-[10.5px] sm:grid-cols-2">
                <div className="truncate">
                  <span className="text-faint">prev_hash </span>
                  <span className="text-muted">{receipt.prev_hash}</span>
                </div>
                <div className="truncate">
                  <span className="text-faint">entry_hash </span>
                  <span className="text-ink">{receipt.entry_hash}</span>
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-line bg-surface-2/60 px-3.5 py-3">
              <div className="min-w-0">
                <div className="flex items-center gap-2 text-[12.5px] font-medium text-ink">
                  {verifyState === "verified" ? (
                    <>
                      <ShieldCheck className="h-4 w-4 text-emerald" />
                      Signature verified
                    </>
                  ) : (
                    <>
                      <FlaskConical className="h-4 w-4 text-violet" />
                      Canonical payload ready
                    </>
                  )}
                </div>
                <p className="mt-0.5 truncate font-mono text-[10.5px] text-faint">
                  {verifyState === "verified"
                    ? "ed25519:5c8e0a…f3a9 · chain head matches"
                    : `${receipt.signature} · independent verifier`}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setVerifyState(verifyState === "verified" ? "idle" : "verifying")}
                className={cx(
                  "inline-flex h-8 shrink-0 items-center gap-1.5 rounded-lg border px-3 font-mono text-[11px] transition-colors",
                  verifyState === "verified"
                    ? "border-emerald/30 bg-emerald/10 text-emerald"
                    : "border-line-strong bg-surface text-ink hover:bg-surface-2",
                )}
              >
                {verifyState === "verifying" ? (
                  <>
                    <span className="h-3 w-3 animate-spin rounded-full border border-line-strong border-t-ink" />
                    Verifying
                  </>
                ) : verifyState === "verified" ? (
                  <>
                    <Check className="h-3 w-3" /> Verified
                  </>
                ) : (
                  <>
                    <ShieldCheck className="h-3 w-3" /> Verify receipt
                  </>
                )}
              </button>
            </div>

            <div className="grid grid-cols-3 gap-px overflow-hidden rounded-xl border border-line bg-line">
              {[
                { label: "prev entry", hash: receipt.prev_hash, dot: "bg-faint" },
                { label: "this entry", hash: receipt.entry_hash, dot: "bg-violet" },
                { label: "signed head", hash: receipt.signature, dot: "bg-emerald" },
              ].map((node) => (
                <div key={node.label} className="min-w-0 bg-bg px-3 py-2.5">
                  <div className="flex items-center gap-1.5 font-mono text-[9px] uppercase tracking-[0.1em] text-faint">
                    <span className={cx("h-1.5 w-1.5 rounded-full", node.dot)} />
                    {node.label}
                  </div>
                  <div className="mt-1.5 truncate font-mono text-[10px] text-muted">{node.hash}</div>
                </div>
              ))}
            </div>
            <p className="font-mono text-[10px] leading-relaxed text-faint">
              Each entry commits to the previous hash. The head and trace receipt are signed with
              Ed25519; raw payloads can be crypto-shredded without breaking the chain.
            </p>
          </div>
        ) : null}

        {tab === "promotion" ? (
          <div className="animate-fade-in space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-faint">
                  5 mandatory checks + Pareto lock
                </div>
                <div className="mt-1 font-mono text-[13px] text-ink">
                  promo-fixture-7f3a
                </div>
              </div>
              <Badge tone="amber">decision: shadow</Badge>
            </div>

            <div className="grid gap-4 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,0.9fr)]">
              <ul className="space-y-2">
                {PROMOTION_CHECKS_FIXTURE.map((check) => (
                  <li
                    key={check.id}
                    className="rounded-lg border border-line bg-bg px-3 py-2.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[12px] font-medium text-ink">{check.name}</span>
                      <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald" />
                    </div>
                    <div className="mt-1 font-mono text-[10px] leading-relaxed text-muted">
                      {check.result}
                    </div>
                  </li>
                ))}
              </ul>

              <div className="overflow-hidden rounded-xl border border-line bg-bg">
                <div className="flex items-center justify-between border-b border-line px-3 py-2">
                  <span className="font-mono text-[10px] text-faint">promotion.yaml</span>
                  <span className="font-mono text-[9.5px] uppercase tracking-wide text-faint">
                    fixture
                  </span>
                </div>
                <pre className="overflow-x-auto p-3 font-mono text-[10px] leading-[1.75] text-muted">
                  <code>{`promotion_id: promo-fixture-7f3a
stage_upgraded: qlora_sft
decision: shadow
artifact:
  model_id: tier2-slm-ops-v2
  model_fingerprint: "sha256:1111…"
residency:
  allowed_providers: [ollama, groq]
pareto_targets:
  selective_accuracy: 0.96
  p95_ttft_ms: 520.0
checks:
  safety_security: true
  task_quality_honesty: true
  temporal_policy_integrity: true
  pareto_inference_economics: true
  compliance_provenance_residency: true`}</code>
                </pre>
              </div>
            </div>

            <p className="text-[11.5px] leading-relaxed text-faint">
              Passing candidates auto-promote at most to <span className="font-mono text-muted">shadow</span>.
              Canary and enforce require explicit approval. Fixture values shown for preview; run{" "}
              <span className="font-mono text-muted">scripts/promotion_gate.py</span> for real evidence.
            </p>
          </div>
        ) : null}

        {tab === "pareto" ? (
          <div className="animate-fade-in space-y-3">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-faint">
                  Pareto economics lock
                </div>
                <div className="mt-1 text-[13px] text-ink">
                  Accuracy vs P95 TTFT against baseline
                </div>
              </div>
              <div className="flex gap-3 font-mono text-[10px] text-faint">
                <span className="flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-emerald" /> candidate
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-ink" /> baseline
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-rose" /> reject
                </span>
              </div>
            </div>

            <div className="overflow-hidden rounded-xl border border-line bg-bg p-1">
              <svg
                viewBox={`0 0 ${CHART.w} ${CHART.h}`}
                className="h-auto w-full"
                role="img"
                aria-label="Pareto frontier fixture: selective accuracy versus P95 time to first token."
              >
                {[0.92, 0.93, 0.94, 0.95, 0.96, 0.97].map((tick) => (
                  <g key={tick}>
                    <line
                      x1={CHART.left}
                      x2={CHART.w - CHART.right}
                      y1={chartY(tick)}
                      y2={chartY(tick)}
                      stroke="rgb(var(--line) / 0.7)"
                      strokeWidth="1"
                    />
                    <text
                      x={CHART.left - 8}
                      y={chartY(tick) + 3}
                      textAnchor="end"
                      fontFamily="ui-monospace, monospace"
                      fontSize="9"
                      fill="rgb(var(--faint))"
                    >
                      {tick.toFixed(2)}
                    </text>
                  </g>
                ))}
                {[400, 550, 700, 850, 950].map((tick) => (
                  <g key={tick}>
                    <line
                      x1={chartX(tick)}
                      x2={chartX(tick)}
                      y1={CHART.top}
                      y2={CHART.h - CHART.bottom}
                      stroke="rgb(var(--line) / 0.55)"
                      strokeWidth="1"
                    />
                    <text
                      x={chartX(tick)}
                      y={CHART.h - CHART.bottom + 16}
                      textAnchor="middle"
                      fontFamily="ui-monospace, monospace"
                      fontSize="9"
                      fill="rgb(var(--faint))"
                    >
                      {tick}
                    </text>
                  </g>
                ))}
                <text
                  x={(CHART.left + CHART.w - CHART.right) / 2}
                  y={CHART.h - 5}
                  textAnchor="middle"
                  fontFamily="ui-monospace, monospace"
                  fontSize="9"
                  fill="rgb(var(--faint))"
                >
                  p95 TTFT (ms) · fixture
                </text>
                <text
                  x={10}
                  y={CHART.top + 4}
                  fontFamily="ui-monospace, monospace"
                  fontSize="9"
                  fill="rgb(var(--faint))"
                >
                  accuracy
                </text>

                <line
                  x1={chartX(850)}
                  x2={chartX(850)}
                  y1={CHART.top}
                  y2={CHART.h - CHART.bottom}
                  stroke="#F59E0B"
                  strokeOpacity="0.55"
                  strokeDasharray="4 4"
                />
                <text
                  x={chartX(850) - 5}
                  y={CHART.top + 10}
                  textAnchor="end"
                  fontFamily="ui-monospace, monospace"
                  fontSize="8.5"
                  fill="#F59E0B"
                >
                  max p95 850
                </text>
                <line
                  x1={CHART.left}
                  x2={CHART.w - CHART.right}
                  y1={chartY(0.94)}
                  y2={chartY(0.94)}
                  stroke="#10B981"
                  strokeOpacity="0.45"
                  strokeDasharray="4 4"
                />
                <text
                  x={CHART.left + 5}
                  y={chartY(0.94) - 5}
                  fontFamily="ui-monospace, monospace"
                  fontSize="8.5"
                  fill="#10B981"
                >
                  min selective accuracy 0.94
                </text>

                {PARETO_POINTS_FIXTURE.map((p) => {
                  const x = chartX(p.p95);
                  const y = chartY(p.accuracy);
                  const selected = p.id === selectedPoint;
                  const fill =
                    p.role === "candidate"
                      ? "#10B981"
                      : p.role === "baseline"
                        ? "rgb(var(--ink))"
                        : p.role === "anchor"
                          ? "#F59E0B"
                          : "#F43F5E";
                  return (
                    <g
                      key={p.id}
                      role="button"
                      tabIndex={0}
                      aria-label={`${p.label}: ${p.accuracy.toFixed(3)} accuracy, ${p.p95} ms P95`}
                      onClick={() => setSelectedPoint(p.id)}
                      onMouseEnter={() => setSelectedPoint(p.id)}
                      onFocus={() => setSelectedPoint(p.id)}
                      onKeyDown={(event) => {
                        if (event.key === "Enter" || event.key === " ") {
                          event.preventDefault();
                          setSelectedPoint(p.id);
                        }
                      }}
                      className="cursor-pointer"
                    >
                      <circle cx={x} cy={y} r={selected ? 13 : 9} fill={fill} opacity={selected ? 0.16 : 0} />
                      <circle
                        cx={x}
                        cy={y}
                        r={selected ? 5 : 4}
                        fill={fill}
                        stroke="rgb(var(--bg))"
                        strokeWidth="2"
                      />
                      {(p.role === "candidate" || p.role === "baseline" || p.role === "anchor") && (
                        <text
                          x={x + (p.role === "baseline" ? -9 : 9)}
                          y={y + (p.role === "anchor" ? -9 : 4)}
                          textAnchor={p.role === "baseline" ? "end" : "start"}
                          fontFamily="ui-monospace, monospace"
                          fontSize="8.5"
                          fill={p.role === "candidate" ? "#10B981" : "rgb(var(--muted))"}
                        >
                          {p.role === "candidate" ? "candidate" : p.role}
                        </text>
                      )}
                    </g>
                  );
                })}
              </svg>
            </div>

            <div className="grid gap-3 rounded-xl border border-line bg-surface-2/60 p-3.5 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-center">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-[12.5px] font-medium text-ink">{point.label}</span>
                  <Badge
                    tone={
                      point.role === "candidate"
                        ? "emerald"
                        : point.role === "baseline"
                          ? "neutral"
                          : point.role === "anchor"
                            ? "amber"
                            : "rose"
                    }
                  >
                    {point.role}
                  </Badge>
                </div>
                <p className="mt-1 text-[11.5px] leading-relaxed text-muted">{point.note}</p>
              </div>
              <dl className="grid grid-cols-3 gap-3 font-mono text-[10.5px] sm:text-right">
                <div>
                  <dt className="text-faint">p95</dt>
                  <dd className="mt-0.5 text-ink tabular">{point.p95} ms</dd>
                </div>
                <div>
                  <dt className="text-faint">accuracy</dt>
                  <dd className="mt-0.5 text-ink tabular">{point.accuracy.toFixed(3)}</dd>
                </div>
                <div>
                  <dt className="text-faint">cost/task</dt>
                  <dd className="mt-0.5 text-ink tabular">{point.cost}</dd>
                </div>
              </dl>
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );
}

export function BootLoader() {
  const [phase, setPhase] = useState<"visible" | "leaving" | "done">("visible");

  useEffect(() => {
    const leave = window.setTimeout(() => setPhase("leaving"), 720);
    const done = window.setTimeout(() => setPhase("done"), 1120);
    return () => {
      window.clearTimeout(leave);
      window.clearTimeout(done);
    };
  }, []);

  if (phase === "done") return null;

  return (
    <div
      aria-label="Loading AegisTrust control plane"
      role="status"
      className={cx(
        "fixed inset-0 z-[100] flex flex-col items-center justify-center bg-bg transition-opacity duration-500",
        phase === "leaving" ? "pointer-events-none opacity-0" : "opacity-100",
      )}
    >
      <div className="aegis-grid-fine aegis-mask-center absolute inset-0 opacity-60" aria-hidden="true" />
      <div className="relative flex flex-col items-center">
        <div className="relative">
          <BrandMark size={52} animated className="rounded-[14px]" />
          <span
            className="absolute -inset-4 -z-10 rounded-3xl border border-line/70"
            aria-hidden="true"
          />
        </div>
        <div className="mt-5 text-[19px] font-semibold tracking-ultra text-ink">
          Aegis<span className="text-muted">Trust</span>
        </div>
        <div className="mt-1.5 font-mono text-[10px] uppercase tracking-[0.22em] text-faint">
          Initializing control plane
        </div>
        <div className="mt-5 h-px w-44 overflow-hidden bg-line">
          <div className="h-full w-full origin-left animate-bar-shimmer bg-ink/80" />
        </div>
      </div>
      <div className="absolute bottom-6 flex items-center gap-2 font-mono text-[10px] text-faint">
        <span className="h-1.5 w-1.5 rounded-full bg-emerald animate-pulse-dot" />
        V2 · local-first · CPU-only core
      </div>
    </div>
  );
}

export { toneChip, toneDot };
