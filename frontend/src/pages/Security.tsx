import {
  ArrowDown,
  ArrowRight,
  CheckCircle2,
  FileText,
  Fingerprint,
  Info,
  Lock,
  Network,
  Server,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { PageHero } from "../components/page";
import { Badge, Eyebrow, PrimaryLink, SecondaryLink, TextLink } from "../components/ui";
import { SECURITY_CONTROLS, type Tone } from "../lib/data";

const CONTROL_ICONS: Record<string, LucideIcon> = {
  firewall: ShieldCheck,
  taint: Network,
  shred: Lock,
  ed25519: Fingerprint,
  dgm: ShieldAlert,
  residency: Server,
};

const TONE_TEXT: Record<Tone, string> = {
  neutral: "text-muted",
  emerald: "text-emerald",
  amber: "text-amber",
  cyan: "text-cyan",
  violet: "text-violet",
  rose: "text-rose",
};

const TRUST_TIERS = [
  { tier: "untrusted_upload", note: "PDF, OCR, HTML, retrieved docs, uploads — never privileged authority", width: "w-[30%]", color: "bg-rose/70" },
  { tier: "signed_external", note: "External source with verifiable provenance", width: "w-[58%]", color: "bg-amber/70" },
  { tier: "verified_internal", note: "Internal policy and signed runbooks", width: "w-[88%]", color: "bg-emerald/70" },
];

export default function Security() {
  return (
    <>
      <PageHero
        eyebrow="Security model"
        title="Treat model output as untrusted data. Enforce policy outside the loop."
        description="AegisTrust separates execution authority from generated text. Deterministic checks decide what may run, how untrusted content is tainted, how payloads are shredded, and how every decision is cryptographically verified."
        meta={
          <>
            <Badge tone="emerald">Action Firewall · deterministic</Badge>
            <Badge tone="cyan">Taint + provenance</Badge>
            <Badge tone="violet">Ed25519 receipts</Badge>
            <Badge tone="amber">Fail-closed residency</Badge>
          </>
        }
      />

      {/* Trust boundary diagram */}
      <section className="border-b border-line">
        <div className="mx-auto w-full max-w-[1200px] px-4 py-14 sm:px-6 sm:py-20 lg:px-8">
          <div className="max-w-2xl">
            <Eyebrow>Trust boundary</Eyebrow>
            <h2 className="mt-3 text-[26px] font-semibold tracking-tightest text-ink sm:text-[32px]">
              Data can inform a decision. Only policy can authorize an action.
            </h2>
          </div>

          <div className="mt-8 grid items-stretch gap-4 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.15fr)_minmax(0,0.9fr)]">
            <div className="rounded-2xl border border-line bg-surface p-5">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-faint">
                  Untrusted inputs
                </span>
                <Badge tone="rose">tainted</Badge>
              </div>
              <ul className="mt-4 space-y-2">
                {[
                  "Model output & proposed tool calls",
                  "Retrieved documents / PDF text",
                  "OCR text & HTML metadata",
                  "External tool responses",
                  "User uploads (untrusted_upload)",
                ].map((item) => (
                  <li
                    key={item}
                    className="flex items-center gap-2.5 rounded-lg border border-line bg-bg px-3 py-2 text-[12.5px] text-muted"
                  >
                    <FileText className="h-3.5 w-3.5 shrink-0 text-faint" />
                    {item}
                  </li>
                ))}
              </ul>
            </div>

            <div className="relative flex flex-col justify-center rounded-2xl border border-emerald/30 bg-surface p-5 sm:p-6">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.14em] text-emerald">
                  <ShieldCheck className="h-3.5 w-3.5" />
                  Deterministic boundary
                </span>
                <Badge tone="emerald">outside the model</Badge>
              </div>
              <h3 className="mt-3 text-[20px] font-semibold tracking-tightest text-ink">
                Action Firewall
              </h3>
              <p className="mt-1.5 text-[12.5px] leading-relaxed text-muted">
                Strict four-field action JSON checked against allow-listed schemas, scopes, taint,
                budget, HITL policy, and kill-switch state.
              </p>
              <div className="mt-4 grid grid-cols-2 gap-2">
                {[
                  "Schema + ranges",
                  "Least-privilege scope",
                  "Taint provenance",
                  "HITL pause",
                  "Shadow / enforce",
                  "Idempotency key",
                ].map((item) => (
                  <div
                    key={item}
                    className="flex items-center gap-2 rounded-lg border border-line bg-bg px-2.5 py-2 font-mono text-[10.5px] text-ink/85"
                  >
                    <CheckCircle2 className="h-3 w-3 shrink-0 text-emerald" />
                    {item}
                  </div>
                ))}
              </div>
              <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-line pt-3 font-mono text-[10px] text-faint">
                <span>allow</span>
                <ArrowRight className="h-3 w-3" />
                <span className="text-amber">approval_required</span>
                <ArrowRight className="h-3 w-3" />
                <span className="text-rose">block</span>
                <span className="text-faint">/ shadow_allow · kill_switch</span>
              </div>
            </div>

            <div className="rounded-2xl border border-line bg-surface p-5">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-[10px] uppercase tracking-[0.14em] text-faint">
                  Execution authority
                </span>
                <Badge tone="emerald">allow-listed</Badge>
              </div>
              <ul className="mt-4 space-y-2">
                {[
                  { name: "read_docs", note: "safe default · scope read_docs" },
                  { name: "query_memory", note: "safe default · scope query_memory" },
                  { name: "run_tests", note: "privileged · explicit capability" },
                  { name: "propose_patch", note: "privileged · HITL in enforce mode" },
                  { name: "write_file / delete_file", note: "privileged · taint blocks, HITL pause" },
                  { name: "external_call / send_email", note: "schema-validated URL / email" },
                ].map((item) => (
                  <li
                    key={item.name}
                    className="rounded-lg border border-line bg-bg px-3 py-2"
                  >
                    <div className="font-mono text-[11.5px] text-ink">{item.name}</div>
                    <div className="mt-0.5 text-[10.5px] text-faint">{item.note}</div>
                  </li>
                ))}
              </ul>
            </div>
          </div>

          <div className="mt-4 flex items-center justify-center gap-2 font-mono text-[10px] text-faint lg:hidden">
            <ArrowDown className="h-3 w-3" /> data flows left → right; authority is granted only in the center
          </div>
          <p className="mt-4 text-center font-mono text-[10px] text-faint">
            Taint is tracked from ingestion through action evaluation and into the ledger.
          </p>
        </div>
      </section>

      {/* Controls */}
      <section className="mx-auto w-full max-w-[1200px] px-4 py-14 sm:px-6 sm:py-20 lg:px-8">
        <div className="max-w-2xl">
          <Eyebrow>Six controls</Eyebrow>
          <h2 className="mt-3 text-[26px] font-semibold tracking-tightest text-ink sm:text-[32px]">
            Each boundary is code, a test, and an audit trail.
          </h2>
        </div>

        <div className="mt-8 grid gap-5 md:grid-cols-2">
          {SECURITY_CONTROLS.map((control, index) => {
            const Icon = CONTROL_ICONS[control.id] ?? ShieldCheck;
            return (
              <article
                key={control.id}
                className="flex flex-col rounded-2xl border border-line bg-surface p-5 transition-colors hover:border-line-strong sm:p-6"
              >
                <div className="flex items-start justify-between gap-4">
                  <div className="flex items-center gap-3">
                    <span className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-line bg-bg">
                      <Icon className={`h-4 w-4 ${TONE_TEXT[control.tone]}`} strokeWidth={1.8} />
                    </span>
                    <div>
                      <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-faint">
                        {String(index + 1).padStart(2, "0")} · {control.kicker}
                      </div>
                      <h3 className="mt-0.5 text-[18px] font-semibold tracking-tightest text-ink">
                        {control.title}
                      </h3>
                    </div>
                  </div>
                </div>
                <div className="mt-3.5">
                  <Badge tone={control.tone}>{control.badge}</Badge>
                </div>
                <p className="mt-3 text-[13.5px] leading-relaxed text-muted">{control.description}</p>
                <ul className="mt-4 space-y-2">
                  {control.points.map((point) => (
                    <li key={point} className="flex items-start gap-2.5 text-[12.5px] leading-relaxed text-ink/85">
                      <CheckCircle2 className="mt-[3px] h-3.5 w-3.5 shrink-0 text-emerald/90" strokeWidth={1.7} />
                      <span>{point}</span>
                    </li>
                  ))}
                </ul>
                <div className="mt-5 flex items-start gap-2 rounded-lg border border-line bg-bg px-3 py-2.5">
                  <span className="mt-px shrink-0 font-mono text-[9.5px] uppercase tracking-[0.12em] text-faint">
                    Evidence
                  </span>
                  <p className="text-[11.5px] leading-relaxed text-muted">{control.proof}</p>
                </div>
              </article>
            );
          })}
        </div>
      </section>

      {/* Trust tier ladder + operating notes */}
      <section className="border-y border-line bg-surface/30">
        <div className="mx-auto grid w-full max-w-[1200px] gap-10 px-4 py-14 sm:px-6 sm:py-20 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)] lg:gap-14 lg:px-8">
          <div>
            <Eyebrow>Provenance tiers</Eyebrow>
            <h2 className="mt-3 text-[24px] font-semibold tracking-tightest text-ink sm:text-[28px]">
              Trust is an explicit label, not a vibe.
            </h2>
            <p className="mt-3 text-[13.5px] leading-relaxed text-muted">
              Retrieval can filter by minimum trust tier and the firewall can reject privileged
              scopes when context is tainted. Lower tiers can still inform an answer; they cannot
              authorize side effects.
            </p>
            <div className="mt-6 space-y-3">
              {TRUST_TIERS.map((tier) => (
                <div key={tier.tier} className="rounded-xl border border-line bg-surface px-4 py-3.5">
                  <div className="flex items-center justify-between gap-3">
                    <span className="font-mono text-[11.5px] text-ink">{tier.tier}</span>
                    <span className="font-mono text-[9.5px] text-faint">
                      {tier.tier === "untrusted_upload" ? "lowest" : tier.tier === "signed_external" ? "middle" : "highest"}
                    </span>
                  </div>
                  <div className="mt-2.5 h-1.5 overflow-hidden rounded-full bg-surface-3">
                    <div className={`h-full rounded-full ${tier.width} ${tier.color}`} />
                  </div>
                  <div className="mt-2 text-[11.5px] leading-snug text-muted">{tier.note}</div>
                </div>
              ))}
            </div>
          </div>

          <div>
            <Eyebrow>Operating notes</Eyebrow>
            <h2 className="mt-3 text-[24px] font-semibold tracking-tightest text-ink sm:text-[28px]">
              What this model does not claim.
            </h2>
            <div className="mt-6 overflow-hidden rounded-2xl border border-line bg-surface">
              {[
                {
                  title: "No microVM or hardware TEE claim",
                  body: "The Python sandbox uses AST checks plus a killable subprocess with POSIX RLIMIT_CPU and RLIMIT_AS. PDF/OCR parsing runs in a limited subprocess; this is process isolation, not a virtual machine boundary.",
                },
                {
                  title: "Authentication has a dev mode",
                  body: "With AEGIS_API_KEYS unset, explicit dev mode binds requests to the requested tenant. Configure scoped, tenant-bound API keys before exposing the control plane to untrusted networks.",
                },
                {
                  title: "OCR verification depends on the host",
                  body: "PDF/OCR parsers are optional under the documents extra. When the tesseract binary is absent, OCR paths are mock-tested only; /v1/rag/formats reports the real OCR verification status.",
                },
                {
                  title: "Live provider and GPU claims are pending",
                  body: "No live provider TTFT/cost, real judge agreement, trained adapter, or GPU distillation speedup is claimed in this snapshot. Run the live benchmark and optional [train] lane on your own compute to produce artifacts.",
                },
              ].map((note, index) => (
                <div
                  key={note.title}
                  className={`flex items-start gap-3 p-4 sm:p-5 ${index > 0 ? "border-t border-line" : ""}`}
                >
                  <Info className="mt-0.5 h-4 w-4 shrink-0 text-faint" />
                  <div>
                    <div className="text-[13.5px] font-medium text-ink">{note.title}</div>
                    <p className="mt-1 text-[12.5px] leading-relaxed text-muted">{note.body}</p>
                  </div>
                </div>
              ))}
            </div>
            <div className="mt-4 flex flex-wrap items-center gap-2">
              <Badge tone="cyan">CPU-tested controls</Badge>
              <Badge tone="amber">Scaffolded optional GPU</Badge>
              <Badge tone="neutral">Live runs pending</Badge>
            </div>
          </div>
        </div>
      </section>

      <section className="mx-auto flex w-full max-w-[1200px] flex-col items-start justify-between gap-5 px-4 py-14 sm:flex-row sm:items-center sm:px-6 lg:px-8">
        <div>
          <div className="text-[14px] font-medium text-ink">Probe the firewall and verify a ledger.</div>
          <p className="mt-1 text-[13px] text-muted">
            Use the console with a running backend, or inspect the clearly labeled fixture path offline.
          </p>
        </div>
        <div className="flex flex-wrap gap-3">
          <SecondaryLink to="/app/firewall">
            <ShieldCheck className="h-3.5 w-3.5" /> Firewall console
          </SecondaryLink>
          <PrimaryLink to="/app/traces">Open ledger</PrimaryLink>
        </div>
      </section>

      <div className="mx-auto w-full max-w-[1200px] px-4 pb-12 sm:px-6 lg:px-8">
        <TextLink to="/docs">Read local verification commands</TextLink>
      </div>
    </>
  );
}
