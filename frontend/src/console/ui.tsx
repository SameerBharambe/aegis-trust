import type { ReactNode } from "react";
import { Loader2 } from "lucide-react";
import { Badge, cx, type SourceKind, SourceBadge } from "../components/ui";
import type { BackendStatus } from "./api";

export const inputClass =
  "h-9 w-full rounded-lg border border-line bg-bg px-3 font-mono text-[12px] text-ink placeholder:text-faint/70 transition-colors focus:border-line-strong disabled:opacity-50";

export const textareaClass =
  "w-full rounded-lg border border-line bg-bg p-3 font-mono text-[11.5px] leading-relaxed text-ink placeholder:text-faint/70 transition-colors focus:border-line-strong disabled:opacity-50";

export const btnPrimary =
  "inline-flex h-9 items-center justify-center gap-2 rounded-lg bg-ink px-3.5 text-[12.5px] font-medium text-bg transition-all hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50";

export const btnSecondary =
  "inline-flex h-9 items-center justify-center gap-2 rounded-lg border border-line bg-surface px-3.5 text-[12.5px] font-medium text-ink transition-colors hover:border-line-strong hover:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-50";

export const btnGhost =
  "inline-flex h-8 items-center justify-center gap-1.5 rounded-lg px-2.5 font-mono text-[11px] text-muted transition-colors hover:bg-surface-2 hover:text-ink disabled:cursor-not-allowed disabled:opacity-50";

export function Spinner({ className }: { className?: string }) {
  return <Loader2 className={cx("h-3.5 w-3.5 animate-spin", className)} />;
}

export function ConsolePage({
  kicker,
  title,
  description,
  actions,
  children,
}: {
  kicker: string;
  title: string;
  description: string;
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="mx-auto w-full max-w-[1360px] px-4 py-6 sm:px-6 sm:py-8">
      <div className="flex flex-col justify-between gap-4 md:flex-row md:items-end">
        <div className="min-w-0">
          <div className="font-mono text-[10.5px] uppercase tracking-[0.15em] text-faint">
            {kicker}
          </div>
          <h1 className="mt-2 text-[24px] font-semibold tracking-tightest text-ink sm:text-[28px]">
            {title}
          </h1>
          <p className="mt-1.5 max-w-2xl text-[13px] leading-relaxed text-muted">{description}</p>
        </div>
        {actions ? <div className="flex shrink-0 flex-wrap items-center gap-2">{actions}</div> : null}
      </div>
      <div className="mt-6">{children}</div>
    </div>
  );
}

export function Panel({
  title,
  subtitle,
  actions,
  children,
  className,
  bodyClassName,
}: {
  title?: string;
  subtitle?: string;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  bodyClassName?: string;
}) {
  return (
    <section
      className={cx(
        "overflow-hidden rounded-xl border border-line bg-surface shadow-hairline",
        className,
      )}
    >
      {title ? (
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-4 py-3 sm:px-5">
          <div className="min-w-0">
            <h2 className="text-[13.5px] font-medium tracking-tight text-ink">{title}</h2>
            {subtitle ? (
              <p className="mt-0.5 text-[11.5px] leading-relaxed text-faint">{subtitle}</p>
            ) : null}
          </div>
          {actions ? <div className="flex shrink-0 flex-wrap items-center gap-2">{actions}</div> : null}
        </div>
      ) : null}
      <div className={bodyClassName ?? "p-4 sm:p-5"}>{children}</div>
    </section>
  );
}

export function ModeBadge({
  status,
  liveLabel = "Live API",
  offlineLabel = "Demo / Fixture Data",
}: {
  status: BackendStatus;
  liveLabel?: string;
  offlineLabel?: string;
}) {
  if (status === "checking") {
    return (
      <Badge tone="neutral">
        <Spinner className="h-2.5 w-2.5" /> Checking API
      </Badge>
    );
  }
  if (status === "live") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-md border border-emerald/25 bg-emerald/10 px-2 py-0.5 font-mono text-[10px] font-medium leading-4 tracking-[0.02em] text-emerald">
        <span className="h-1.5 w-1.5 rounded-full bg-emerald" />
        {liveLabel}
      </span>
    );
  }
  const kind: SourceKind = "fixture";
  return <SourceBadge kind={kind} label={offlineLabel} />;
}

export function KV({
  label,
  value,
  mono = true,
  tone,
}: {
  label: string;
  value: ReactNode;
  mono?: boolean;
  tone?: string;
}) {
  return (
    <div className="min-w-0">
      <dt className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">{label}</dt>
      <dd
        className={cx(
          "mt-1 truncate text-[12px] text-ink/90",
          mono && "font-mono tabular",
          tone,
        )}
      >
        {value}
      </dd>
    </div>
  );
}

export function InlineNote({
  children,
  tone = "neutral",
}: {
  children: ReactNode;
  tone?: "neutral" | "amber" | "emerald" | "rose" | "violet";
}) {
  const styles: Record<string, string> = {
    neutral: "border-line bg-bg text-muted",
    amber: "border-amber/25 bg-amber/[0.05] text-muted",
    emerald: "border-emerald/25 bg-emerald/[0.05] text-muted",
    rose: "border-rose/25 bg-rose/[0.05] text-muted",
    violet: "border-violet/25 bg-violet/[0.05] text-muted",
  };
  return (
    <div className={cx("rounded-lg border px-3 py-2.5 text-[11.5px] leading-relaxed", styles[tone])}>
      {children}
    </div>
  );
}
