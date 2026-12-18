import { useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Globe,
  RefreshCw,
  Server,
  ShieldCheck,
} from "lucide-react";
import { Badge, CodeBlock, SourceBadge, cx } from "../components/ui";
import { PROVIDERS_CATALOG } from "../lib/data";
import type { BackendStatus, HealthInfo } from "./api";
import {
  ConsolePage,
  InlineNote,
  KV,
  ModeBadge,
  Panel,
  Spinner,
  btnPrimary,
  btnSecondary,
  inputClass,
} from "./ui";

const ALL_REGIONS = ["local", "us", "eu", "global"];

function buildProfileYaml(params: {
  tenant: string;
  routerType: string;
  policyMode: string;
  providers: string[];
  regions: string[];
}): string {
  return `profiles:
  ${params.tenant}:
    tenant_id: ${params.tenant}
    name: Acme Operations
    router_type: ${params.routerType}
    student_model: qwen2.5-coder-3b
    teacher_model: qwen2.5-coder-32b
    confidence_cutoff: 0.72
    abstention_floor: 0.35
    min_retrieval_coverage: 0.25
    policy_mode: ${params.policyMode}
    budget_envelope:
      max_tokens: 8192
      max_usd: 0.05
      max_tool_calls: 8
      max_retries: 2
    allowed_providers: [${params.providers.join(", ")}]
    allowed_provider_regions: [${params.regions.join(", ")}]`;
}

export function ProvidersView({
  apiBase,
  onApplyApiBase,
  backendStatus,
  health,
  onRefresh,
}: {
  apiBase: string;
  onApplyApiBase: (nextBase: string) => void;
  backendStatus: BackendStatus;
  health: HealthInfo | null;
  onRefresh: () => void;
}) {
  const [draftBase, setDraftBase] = useState(apiBase);
  const [tenant, setTenant] = useState("acme-ops");
  const [routerType, setRouterType] = useState("sklearn_logreg");
  const [policyMode, setPolicyMode] = useState<"shadow" | "enforce">("shadow");
  const [providers, setProviders] = useState<string[]>(["ollama", "groq", "custom"]);
  const [regions, setRegions] = useState<string[]>(["local", "us"]);

  const toggleProvider = (id: string) => {
    setProviders((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
    );
  };

  const toggleRegion = (region: string) => {
    setRegions((prev) =>
      prev.includes(region) ? prev.filter((item) => item !== region) : [...prev, region],
    );
  };

  const eligible = useMemo(
    () =>
      PROVIDERS_CATALOG.filter(
        (provider) =>
          providers.includes(provider.id) && regions.includes(provider.region),
      ),
    [providers, regions],
  );

  const yaml = useMemo(
    () =>
      buildProfileYaml({
        tenant: tenant.trim() || "default",
        routerType,
        policyMode,
        providers: providers.length > 0 ? providers : ["<none>"],
        regions: regions.length > 0 ? regions : ["<none>"],
      }),
    [policyMode, providers, regions, routerType, tenant],
  );

  const applyApiBase = () => {
    const next = draftBase.trim().replace(/\/+$/, "");
    onApplyApiBase(next);
  };

  return (
    <ConsolePage
      kicker="Control plane · providers & residency"
      title="Failover stays inside the tenant allowlist"
      description="Define allowed providers, regions, router type, and policy mode per tenant. Fallback selects only eligible in-region providers; if none match, requests fail closed."
      actions={
        <>
          <ModeBadge status={backendStatus} offlineLabel="Backend offline · fixture mode" />
          <button type="button" onClick={onRefresh} className={btnSecondary}>
            {backendStatus === "checking" ? <Spinner /> : <RefreshCw className="h-3.5 w-3.5" />}
            Refresh health
          </button>
        </>
      }
    >
      <div className="grid gap-5 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        {/* Left: config */}
        <div className="space-y-4">
          <Panel title="Backend connection" subtitle="Same-origin by default; set VITE_API_BASE_URL for split deploys">
            <div className="flex flex-col gap-2 sm:flex-row">
              <input
                aria-label="API base URL"
                value={draftBase}
                onChange={(event) => setDraftBase(event.target.value)}
                placeholder="same-origin (empty) e.g. http://127.0.0.1:8000"
                className={cx(inputClass, "flex-1")}
              />
              <button type="button" onClick={applyApiBase} className={btnPrimary}>
                Apply &amp; ping
              </button>
            </div>
            {apiBase ? (
              <p className="mt-2 font-mono text-[10px] text-faint">
                Current API base: <span className="text-muted">{apiBase}</span>. CORS must allow this
                origin on the backend.
              </p>
            ) : (
              <p className="mt-2 font-mono text-[10px] text-faint">
                Current API base: same-origin (Vite dev proxy or FastAPI static hosting).
              </p>
            )}

            <dl className="mt-4 grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-line bg-line sm:grid-cols-3">
              {backendStatus === "live" && health ? (
                <>
                  <div className="bg-bg px-3 py-2.5">
                    <dt className="font-mono text-[9px] uppercase tracking-[0.1em] text-faint">mode</dt>
                    <dd className="mt-1 truncate font-mono text-[10.5px] text-ink/90">
                      {health.configured_mode ?? health.backend_mode ?? "live"}
                    </dd>
                  </div>
                  <div className="bg-bg px-3 py-2.5">
                    <dt className="font-mono text-[9px] uppercase tracking-[0.1em] text-faint">provider</dt>
                    <dd className="mt-1 truncate font-mono text-[10.5px] text-ink/90">
                      {health.provider ?? "—"}
                    </dd>
                  </div>
                  <div className="bg-bg px-3 py-2.5">
                    <dt className="font-mono text-[9px] uppercase tracking-[0.1em] text-faint">ledger</dt>
                    <dd className="mt-1 truncate font-mono text-[10.5px] text-ink/90">
                      {health.ledger_wal ? "SQLite WAL" : "memory"} · {health.persisted_traces ?? 0}
                    </dd>
                  </div>
                </>
              ) : (
                <div className="bg-bg px-3 py-2.5 sm:col-span-3">
                  <dt className="font-mono text-[9px] uppercase tracking-[0.1em] text-faint">healthz</dt>
                  <dd className="mt-1 text-[10.5px] leading-relaxed text-muted">
                    {backendStatus === "checking"
                      ? "Checking /healthz…"
                      : "Backend unreachable. Fixture data is used in interactive console views."}
                  </dd>
                </div>
              )}
            </dl>
          </Panel>

          <Panel title="Tenant profile" subtitle="Example profile · local preview">
            <div className="space-y-4">
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label htmlFor="prov-tenant" className="mb-1.5 block font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                    tenant_id
                  </label>
                  <input
                    id="prov-tenant"
                    value={tenant}
                    onChange={(event) => setTenant(event.target.value.replace(/\s+/g, "-").toLowerCase())}
                    className={inputClass}
                  />
                </div>
                <div>
                  <label htmlFor="prov-router" className="mb-1.5 block font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                    router_type
                  </label>
                  <select
                    id="prov-router"
                    value={routerType}
                    onChange={(event) => setRouterType(event.target.value)}
                    className={inputClass}
                  >
                    <option value="sklearn_logreg">sklearn_logreg</option>
                    <option value="heuristic">heuristic</option>
                  </select>
                </div>
              </div>

              <div>
                <div className="mb-1.5 font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                  policy_mode
                </div>
                <div className="inline-flex rounded-lg border border-line bg-bg p-0.5">
                  {(["shadow", "enforce"] as const).map((item) => (
                    <button
                      key={item}
                      type="button"
                      onClick={() => setPolicyMode(item)}
                      className={cx(
                        "h-8 rounded-md px-3 font-mono text-[11px] transition-colors",
                        policyMode === item ? "bg-surface-2 text-ink" : "text-faint hover:text-ink",
                      )}
                    >
                      {item}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="mb-1.5 font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                  allowed_providers
                </div>
                <div className="grid gap-2 sm:grid-cols-2">
                  {PROVIDERS_CATALOG.map((provider) => {
                    const checked = providers.includes(provider.id);
                    return (
                      <label
                        key={provider.id}
                        className={cx(
                          "flex cursor-pointer items-start gap-2.5 rounded-lg border px-3 py-2.5 transition-colors",
                          checked
                            ? "border-emerald/25 bg-emerald/[0.05]"
                            : "border-line bg-bg hover:border-line-strong/70",
                        )}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleProvider(provider.id)}
                          className="mt-0.5 h-3.5 w-3.5 accent-[#10B981]"
                        />
                        <span className="min-w-0">
                          <span className="flex items-center gap-1.5 font-mono text-[11px] text-ink">
                            {provider.id}
                            <span className="text-[9.5px] text-faint">· {provider.region}</span>
                          </span>
                          <span className="mt-0.5 block text-[10px] leading-snug text-faint">
                            {provider.kind}
                          </span>
                        </span>
                      </label>
                    );
                  })}
                </div>
              </div>

              <div>
                <div className="mb-1.5 font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                  allowed_provider_regions
                </div>
                <div className="flex flex-wrap gap-2">
                  {ALL_REGIONS.map((region) => {
                    const checked = regions.includes(region);
                    return (
                      <label
                        key={region}
                        className={cx(
                          "flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-1.5 font-mono text-[11px] transition-colors",
                          checked
                            ? "border-cyan/25 bg-cyan/[0.06] text-ink"
                            : "border-line bg-bg text-faint hover:text-muted",
                        )}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleRegion(region)}
                          className="h-3 w-3 accent-[#06B6D4]"
                        />
                        {region}
                      </label>
                    );
                  })}
                </div>
              </div>
            </div>
          </Panel>
        </div>

        {/* Right: provider matrix + failover + yaml */}
        <div className="min-w-0 space-y-4">
          <Panel
            title="Provider catalog"
            subtitle="Explicit endpoints only · no unofficial provider lists"
            actions={<Badge tone="neutral">live benchmarks pending</Badge>}
          >
            <div className="overflow-x-auto">
              <table className="w-full min-w-[560px] border-collapse text-left">
                <thead>
                  <tr className="border-b border-line">
                    {["Provider", "Kind", "Region", "Notes", "Allowed"].map((heading) => (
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
                  {PROVIDERS_CATALOG.map((provider) => {
                    const allowed = providers.includes(provider.id) && regions.includes(provider.region);
                    return (
                      <tr key={provider.id} className="border-b border-line last:border-b-0">
                        <td className="py-3 pr-4 font-mono text-[11px] text-ink">{provider.name}</td>
                        <td className="py-3 pr-4 text-[11.5px] text-muted">{provider.kind}</td>
                        <td className="py-3 pr-4 font-mono text-[10.5px] text-muted">{provider.region}</td>
                        <td className="py-3 pr-4 text-[11px] leading-relaxed text-faint">{provider.note}</td>
                        <td className="py-3">
                          {allowed ? (
                            <Badge tone="emerald">eligible</Badge>
                          ) : (
                            <Badge tone="neutral">excluded</Badge>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Panel>

          <Panel
            title="Residency-safe failover"
            subtitle="Only allowlisted providers in allowlisted regions are candidates"
            actions={
              eligible.length > 0 ? (
                <Badge tone="emerald">{eligible.length} eligible</Badge>
              ) : (
                <Badge tone="rose">fail closed</Badge>
              )
            }
          >
            {eligible.length === 0 ? (
              <div className="flex items-start gap-2.5 rounded-xl border border-rose/25 bg-rose/[0.05] p-3.5">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose" />
                <div className="text-[12px] leading-relaxed text-muted">
                  <span className="font-medium text-rose">No eligible provider.</span> Fallback must
                  not leave the allowlist, so requests fail closed. Add a provider whose region is
                  allowed, or allow that region.
                </div>
              </div>
            ) : (
              <>
                <div className="flex flex-wrap items-center gap-2">
                  {eligible.map((provider, index) => (
                    <div key={provider.id} className="flex items-center gap-2">
                      <div className="rounded-lg border border-line bg-bg px-3 py-2">
                        <div className="flex items-center gap-2 font-mono text-[11px] text-ink">
                          <Server className="h-3 w-3 text-faint" />
                          {provider.id}
                        </div>
                        <div className="mt-0.5 font-mono text-[9.5px] text-faint">
                          {provider.kind} · {provider.region}
                        </div>
                      </div>
                      {index < eligible.length - 1 ? (
                        <span className="font-mono text-[10px] text-faint">→</span>
                      ) : null}
                    </div>
                  ))}
                </div>
                <p className="mt-3 text-[11.5px] leading-relaxed text-faint">
                  Failover walks only eligible providers in catalog order and stops at the first
                  healthy endpoint. A failure never expands beyond{" "}
                  <span className="font-mono text-muted">
                    allowed_providers × allowed_provider_regions
                  </span>
                  . Disallowed providers are excluded before health checks.
                </p>
              </>
            )}
            <div className="mt-4 grid gap-2 sm:grid-cols-3">
              {[
                { icon: ShieldCheck, label: "Residency mismatch", value: "hard gate failure" },
                { icon: Globe, label: "Provider APIs", value: "explicit endpoints only" },
                { icon: CheckCircle2, label: "Live provider runs", value: "pending · none claimed" },
              ].map((item) => (
                <div key={item.label} className="rounded-lg border border-line bg-bg px-3 py-2.5">
                  <div className="flex items-center gap-1.5 font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">
                    <item.icon className="h-3 w-3" /> {item.label}
                  </div>
                  <div className="mt-1 text-[11px] text-muted">{item.value}</div>
                </div>
              ))}
            </div>
          </Panel>

          <Panel
            title="org_profile.yaml"
            subtitle="Preview generated from the controls on the left"
            actions={<SourceBadge kind="fixture" label="Example profile preview" />}
          >
            <CodeBlock code={yaml} language="yaml" filename="configs/org_profile.yaml" />
            <div className="mt-4">
              <InlineNote tone="amber">
                Example values only. Save this under{" "}
                <span className="font-mono text-[10.5px] text-ink/90">AEGIS_ORG_PROFILES</span> and
                set <span className="font-mono text-[10.5px] text-ink/90">policy_mode: shadow</span>{" "}
                first. Restart the backend to load the profile; live benchmark numbers for these
                providers are pending until you record a provider run.
              </InlineNote>
            </div>
            {backendStatus === "live" ? (
              <div className="mt-4">
                <dl className="grid gap-4 sm:grid-cols-2">
                  <KV label="student_model" value={health?.student_model ?? "—"} />
                  <KV label="teacher_model" value={health?.teacher_model ?? "—"} />
                  <KV label="judge_mode" value={health?.judge_mode ?? "—"} />
                  <KV label="auth_configured" value={String(health?.auth_configured ?? false)} />
                </dl>
              </div>
            ) : null}
          </Panel>
        </div>
      </div>
    </ConsolePage>
  );
}
