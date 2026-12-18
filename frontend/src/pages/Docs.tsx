import { ArrowRight, ShieldCheck, Terminal } from "lucide-react";
import { PageHero } from "../components/page";
import {
  Badge,
  CodeBlock,
  Eyebrow,
  PrimaryLink,
  SourceBadge,
  TextLink,
} from "../components/ui";
import {
  API_SURFACE,
  DISTILL_COMMANDS,
  ORG_PROFILE_YAML,
  PROMOTION_YAML_SAMPLE,
  QUICKSTART_CODE,
  VERIFY_CODE,
} from "../lib/data";
import { CONSOLE_VIEWS } from "../components/layout";
import { Link } from "../lib/router";

const TOC = [
  { id: "quickstart", label: "Quickstart" },
  { id: "verify", label: "Verify locally" },
  { id: "org-profile", label: "org_profile.yaml" },
  { id: "promotion-yaml", label: "promotion.yaml" },
  { id: "distillation", label: "Optional GPU lane" },
  { id: "api", label: "Console & API" },
];

const VIEW_NOTES: Record<string, string> = {
  "/app": "Glass-box scenario run, waterfall, benchmark snapshot",
  "/app/traces": "Ledger table, chain verification, Ed25519 receipt",
  "/app/firewall": "Evaluate proposed actions in shadow or enforce",
  "/app/rag": "Temporal queries with as_of, coverage, trust tiers",
  "/app/promotions": "Five checks, Pareto lock, Promotion YAML",
  "/app/evolution": "Cheapest-first plan, clusters, protected canaries",
  "/app/providers": "Provider catalog, residency allowlists, failover rules",
};

export default function Docs() {
  return (
    <>
      <PageHero
        eyebrow="Docs · quickstart"
        title="Run the full control plane locally on CPU."
        description="Two terminals, no paid API keys, no external database. Start the FastAPI backend and Vite frontend, or build the static frontend and serve the whole site from one Uvicorn process."
        meta={
          <>
            <Badge tone="emerald">Python 3.12 + uv</Badge>
            <Badge tone="neutral">Node + npm</Badge>
            <Badge tone="cyan">CPU-only core</Badge>
            <Badge tone="amber">GPU lane isolated</Badge>
          </>
        }
      />

      <div className="mx-auto grid w-full max-w-[1200px] gap-10 px-4 py-12 sm:px-6 lg:grid-cols-[minmax(0,200px)_minmax(0,1fr)] lg:gap-14 lg:px-8 lg:py-16">
        {/* TOC */}
        <aside className="lg:sticky lg:top-24 lg:self-start">
          <div className="font-mono text-[10px] uppercase tracking-[0.16em] text-faint">On this page</div>
          <nav className="mt-3 flex flex-wrap gap-2 lg:flex-col lg:gap-1" aria-label="Docs sections">
            {TOC.map((item) => (
              <a
                key={item.id}
                href={`#${item.id}`}
                className="rounded-md px-2 py-1.5 text-[12.5px] text-muted transition-colors hover:bg-surface-2 hover:text-ink"
              >
                {item.label}
              </a>
            ))}
          </nav>
          <div className="mt-6 hidden rounded-xl border border-line bg-surface p-3.5 lg:block">
            <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-[0.12em] text-faint">
              <ShieldCheck className="h-3.5 w-3.5 text-emerald" />
              Default posture
            </div>
            <p className="mt-2 text-[11.5px] leading-relaxed text-muted">
              Firewall policy defaults to a safe posture; Promotion Gate defaults to{" "}
              <span className="font-mono text-ink/90">shadow</span>. Enforce requires explicit
              configuration and approval.
            </p>
          </div>
        </aside>

        {/* Content */}
        <div className="min-w-0">
          <section id="quickstart" className="scroll-mt-24 border-b border-line pb-12">
            <Eyebrow>01 · Quickstart</Eyebrow>
            <h2 className="mt-3 text-[26px] font-semibold tracking-tightest text-ink sm:text-[30px]">
              Start the API and the web app.
            </h2>
            <p className="mt-3 max-w-2xl text-[14px] leading-relaxed text-muted">
              The backend defaults to deterministic fallback mode when no provider key is set, so
              every console view is usable offline. The Vite dev server proxies{" "}
              <span className="font-mono text-[12px] text-ink/90">/healthz</span>,{" "}
              <span className="font-mono text-[12px] text-ink/90">/v1</span>, and{" "}
              <span className="font-mono text-[12px] text-ink/90">/metrics</span> to port 8000.
            </p>
            <div className="mt-5">
              <CodeBlock
                code={QUICKSTART_CODE}
                language="bash"
                filename="local-quickstart.sh"
              />
            </div>
            <div className="mt-4 grid gap-3 sm:grid-cols-3">
              {[
                { label: "Marketing site", value: "http://localhost:8000/" },
                { label: "Console", value: "http://localhost:8000/app" },
                { label: "OpenAPI docs", value: "http://localhost:8000/api/docs" },
              ].map((item) => (
                <div key={item.label} className="rounded-xl border border-line bg-surface px-3.5 py-3">
                  <div className="font-mono text-[10px] uppercase tracking-[0.12em] text-faint">
                    {item.label}
                  </div>
                  <div className="mt-1 break-all font-mono text-[11px] text-ink/90">{item.value}</div>
                </div>
              ))}
            </div>
            <p className="mt-4 text-[12.5px] leading-relaxed text-faint">
              Note: the interactive OpenAPI reference lives at{" "}
              <span className="font-mono text-[11.5px] text-muted">/api/docs</span> so the public
              documentation page can own <span className="font-mono text-[11.5px] text-muted">/docs</span>.
              The schema stays at <span className="font-mono text-[11.5px] text-muted">/openapi.json</span>.
            </p>
          </section>

          <section id="verify" className="scroll-mt-24 border-b border-line py-12">
            <Eyebrow>02 · Verification</Eyebrow>
            <h2 className="mt-3 text-[26px] font-semibold tracking-tightest text-ink sm:text-[30px]">
              Verify locally, CPU-only.
            </h2>
            <p className="mt-3 max-w-2xl text-[14px] leading-relaxed text-muted">
              Lint, format check, security scan, lock check, tests, deterministic benchmark suite,
              and frontend typecheck, lint, and production build.
            </p>
            <div className="mt-5">
              <CodeBlock code={VERIFY_CODE} language="bash" filename="verify.sh" />
            </div>
          </section>

          <section id="org-profile" className="scroll-mt-24 border-b border-line py-12">
            <Eyebrow>03 · Runtime profile</Eyebrow>
            <h2 className="mt-3 text-[26px] font-semibold tracking-tightest text-ink sm:text-[30px]">
              Sample <span className="font-mono text-[22px] sm:text-[25px]">org_profile.yaml</span>
            </h2>
            <p className="mt-3 max-w-2xl text-[14px] leading-relaxed text-muted">
              Point <span className="font-mono text-[12px] text-ink/90">AEGIS_ORG_PROFILES</span> at
              a YAML or JSON file. Profiles bind each tenant to a router, models, confidence and
              abstention thresholds, budget envelope, policy mode, and provider/region allowlists.
            </p>
            <div className="mt-5">
              <CodeBlock
                code={ORG_PROFILE_YAML}
                language="yaml"
                filename="configs/org_profile.yaml"
              />
            </div>
            <div className="mt-4 grid gap-3 sm:grid-cols-3">
              {[
                {
                  title: "Routing & honesty",
                  text: "router_type selects heuristic or sklearn_logreg. Abstention floor and minimum retrieval coverage let the gateway decline low-confidence answers.",
                },
                {
                  title: "Residency allowlists",
                  text: "Failover chooses only providers and regions listed in the tenant profile. Residency mismatch fails the promotion gate.",
                },
                {
                  title: "Shadow first",
                  text: "policy_mode: shadow logs what would block without stopping actions. Switch to enforce only after reviewing shadow traces.",
                },
              ].map((item) => (
                <div key={item.title} className="rounded-xl border border-line bg-surface p-4">
                  <div className="text-[12.5px] font-medium text-ink">{item.title}</div>
                  <p className="mt-1.5 text-[11.5px] leading-relaxed text-muted">{item.text}</p>
                </div>
              ))}
            </div>
            <p className="mt-3 font-mono text-[10.5px] text-faint">
              Example values only — replace tenant identifiers, models, and allowlists for your deployment.
            </p>
          </section>

          <section id="promotion-yaml" className="scroll-mt-24 border-b border-line py-12">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <Eyebrow>04 · Release evidence</Eyebrow>
                <h2 className="mt-3 text-[26px] font-semibold tracking-tightest text-ink sm:text-[30px]">
                  Sample <span className="font-mono text-[22px] sm:text-[25px]">promotion.yaml</span>
                </h2>
              </div>
              <SourceBadge kind="fixture" />
            </div>
            <p className="mt-3 max-w-2xl text-[14px] leading-relaxed text-muted">
              Emitted by <span className="font-mono text-[12px] text-ink/90">scripts/promotion_gate.py</span>{" "}
              after five mandatory checks and a Pareto economics lock. Passing candidates default to{" "}
              <span className="font-mono text-[12px] text-ink/90">decision: shadow</span>. Advancing to
              canary or enforce requires explicit approval and cannot skip a stage; rollback returns
              the old fingerprint and enables the kill switch.
            </p>
            <div className="mt-5">
              <CodeBlock
                code={PROMOTION_YAML_SAMPLE}
                language="yaml"
                filename="promotion.yaml"
              />
            </div>
            <div className="mt-4 flex flex-wrap items-center gap-2 font-mono text-[10.5px]">
              <span className="rounded-md border border-line bg-surface px-2.5 py-1.5 text-muted">
                shadow
              </span>
              <ArrowRight className="h-3 w-3 text-faint" />
              <span className="rounded-md border border-amber/25 bg-amber/10 px-2.5 py-1.5 text-amber">
                canary · explicit approval
              </span>
              <ArrowRight className="h-3 w-3 text-faint" />
              <span className="rounded-md border border-emerald/25 bg-emerald/10 px-2.5 py-1.5 text-emerald">
                enforce · explicit approval
              </span>
            </div>
            <p className="mt-3 text-[11.5px] leading-relaxed text-faint">
              Values above are a documentation fixture. Real gate output requires candidate,
              baseline, and replay-diff evidence; missing evidence fails closed.
            </p>
          </section>

          <section id="distillation" className="scroll-mt-24 border-b border-line py-12">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <Eyebrow>05 · Optional plane</Eyebrow>
                <h2 className="mt-3 text-[26px] font-semibold tracking-tightest text-ink sm:text-[30px]">
                  Export, evolution, and optional GPU commands.
                </h2>
              </div>
              <SourceBadge kind="scaffolded" />
            </div>
            <p className="mt-3 max-w-2xl text-[14px] leading-relaxed text-muted">
              Exporter, evolution planner, red-team fuzzer, and promotion gate run on CPU. Training
              is scaffolded under the optional <span className="font-mono text-[12px] text-ink/90">[train]</span>{" "}
              extra and is not executed in CPU CI. No trained adapter or speedup is claimed until an
              actual GPU artifact and frozen benchmark exist.
            </p>
            <div className="mt-5">
              <CodeBlock
                code={DISTILL_COMMANDS}
                language="bash"
                filename="evolution-plane.sh"
              />
            </div>
            <div className="mt-4 flex flex-wrap items-center gap-3 text-[12px] text-muted">
              <Terminal className="h-3.5 w-3.5 text-faint" />
              Policy thresholds live in{" "}
              <span className="font-mono text-[11px] text-ink/90">configs/evo_policy.yaml</span>.
              <Link to="/app/evolution" className="text-ink underline decoration-line-strong underline-offset-4 hover:text-emerald">
                Inspect the evolution console
              </Link>
            </div>
          </section>

          <section id="api" className="scroll-mt-24 pt-12">
            <Eyebrow>06 · Control plane</Eyebrow>
            <h2 className="mt-3 text-[26px] font-semibold tracking-tightest text-ink sm:text-[30px]">
              Seven console views &amp; API surface.
            </h2>
            <p className="mt-3 max-w-2xl text-[14px] leading-relaxed text-muted">
              Every console view works against the local backend and falls back to clearly labeled
              fixture data when the API is unreachable.
            </p>

            <div className="mt-6 grid gap-2 sm:grid-cols-2">
              {CONSOLE_VIEWS.map((view) => (
                <Link
                  key={view.path}
                  to={view.path}
                  className="group flex items-start justify-between gap-3 rounded-xl border border-line bg-surface px-4 py-3.5 transition-colors hover:border-line-strong hover:bg-surface-2"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-[13px] font-medium text-ink">{view.label}</span>
                      <span className="font-mono text-[10px] text-faint">{view.path}</span>
                    </div>
                    <p className="mt-1 text-[11.5px] leading-relaxed text-muted">
                      {VIEW_NOTES[view.path]}
                    </p>
                  </div>
                  <ArrowRight className="mt-1 h-3.5 w-3.5 shrink-0 text-faint transition-transform group-hover:translate-x-0.5 group-hover:text-ink" />
                </Link>
              ))}
            </div>

            <div className="mt-8 overflow-hidden rounded-2xl border border-line bg-surface">
              <div className="flex items-center justify-between gap-3 border-b border-line bg-surface-2/60 px-4 py-3 sm:px-5">
                <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-faint">
                  Selected HTTP endpoints
                </span>
                <span className="inline-flex items-center gap-1.5 font-mono text-[10.5px] text-faint">
                  OpenAPI UI: <span className="text-muted">&lt;backend&gt;/api/docs</span>
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[620px] border-collapse text-left">
                  <tbody>
                    {API_SURFACE.map((endpoint) => (
                      <tr key={endpoint.path} className="border-b border-line last:border-b-0">
                        <td className="w-[86px] whitespace-nowrap px-4 py-3 font-mono text-[10px] text-cyan sm:px-5">
                          {endpoint.method}
                        </td>
                        <td className="whitespace-nowrap px-4 py-3 font-mono text-[11px] text-ink/90 sm:px-5">
                          {endpoint.path}
                        </td>
                        <td className="px-4 py-3 text-[12px] leading-relaxed text-muted sm:px-5">
                          {endpoint.purpose}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="mt-8 flex flex-wrap items-center gap-3">
              <PrimaryLink to="/app">Open Console</PrimaryLink>
              <TextLink to="/security">Security model</TextLink>
              <TextLink to="/benchmarks">Benchmarks</TextLink>
            </div>
          </section>
        </div>
      </div>
    </>
  );
}
