import { useCallback, useEffect, useState, type ReactNode } from "react";
import { RefreshCw, Wifi, WifiOff } from "lucide-react";
import { Link, useRouter } from "../lib/router";
import { CONSOLE_VIEWS, ConsoleShell } from "../components/layout";
import { Badge, SourceBadge, cx } from "../components/ui";
import {
  apiErrorText,
  getJson,
  type BackendStatus,
  type HealthInfo,
} from "./api";
import { ConsolePage, Spinner, btnGhost } from "./ui";
import { EvolutionView } from "./EvolutionView";
import { FirewallView } from "./FirewallView";
import { OverviewView } from "./OverviewView";
import { PromotionsView } from "./PromotionsView";
import { ProvidersView } from "./ProvidersView";
import { RagView } from "./RagView";
import { TracesView } from "./TracesView";

const DEFAULT_API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

function HealthControl({
  status,
  health,
  onRefresh,
}: {
  status: BackendStatus;
  health: HealthInfo | null;
  onRefresh: () => void;
}) {
  const label =
    status === "live"
      ? `Live · ${health?.configured_mode ?? health?.backend_mode ?? "backend"}`
      : status === "checking"
        ? "Checking API"
        : "Offline · fixtures";
  return (
    <button
      type="button"
      onClick={onRefresh}
      title={
        status === "live"
          ? "Backend reachable. Click to refresh /healthz."
          : "Backend unreachable. Console views use labeled fixture data. Click to retry."
      }
      className={cx(
        "inline-flex h-8 items-center gap-1.5 rounded-lg border px-2.5 font-mono text-[10.5px] transition-colors",
        status === "live"
          ? "border-emerald/25 bg-emerald/[0.06] text-emerald hover:border-emerald/40"
          : status === "checking"
            ? "border-line bg-surface text-muted"
            : "border-amber/25 bg-amber/[0.05] text-amber hover:border-amber/40",
      )}
    >
      {status === "live" ? (
        <Wifi className="h-3 w-3" />
      ) : status === "checking" ? (
        <Spinner className="h-3 w-3" />
      ) : (
        <WifiOff className="h-3 w-3" />
      )}
      <span className="hidden sm:inline">{label}</span>
      {status === "live" ? null : <RefreshCw className="h-2.5 w-2.5 opacity-60" />}
    </button>
  );
}

function ConsoleNotFound({ pathname }: { pathname: string }) {
  return (
    <ConsolePage
      kicker="Control plane · not found"
      title="This console view does not exist"
      description={`No view is registered for ${pathname}. Use one of the seven control-plane views below.`}
    >
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {CONSOLE_VIEWS.map((view) => {
          const Icon = view.icon;
          return (
            <Link
              key={view.path}
              to={view.path}
              className="group flex items-center justify-between gap-3 rounded-xl border border-line bg-surface px-4 py-3.5 transition-colors hover:border-line-strong hover:bg-surface-2"
            >
              <span className="flex items-center gap-2.5">
                <Icon className="h-4 w-4 text-muted" />
                <span>
                  <span className="block text-[13px] font-medium text-ink">{view.label}</span>
                  <span className="mt-0.5 block font-mono text-[10px] text-faint">{view.path}</span>
                </span>
              </span>
              <span className="font-mono text-[10px] text-faint group-hover:text-ink">open →</span>
            </Link>
          );
        })}
      </div>
      <div className="mt-5">
        <Link to="/" className={btnGhost}>
          ← Back to website
        </Link>
      </div>
    </ConsolePage>
  );
}

export default function Console() {
  const { pathname } = useRouter();
  const activePath = pathname === "/dashboard" ? "/app" : pathname;
  const [apiBase, setApiBase] = useState(DEFAULT_API_BASE);
  const [backendStatus, setBackendStatus] = useState<BackendStatus>("checking");
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const refreshHealth = useCallback(async () => {
    setBackendStatus("checking");
    setHealthError(null);
    try {
      const data = await getJson<HealthInfo>(apiBase, "/healthz", 4500);
      setHealth(data);
      setBackendStatus("live");
    } catch (err) {
      setHealth(null);
      setHealthError(apiErrorText(err));
      setBackendStatus("offline");
    }
  }, [apiBase]);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  const applyApiBase = (nextBase: string) => {
    setApiBase(nextBase);
  };

  let view: ReactNode;
  if (activePath === "/app" || activePath === "/app/") {
    view = (
      <OverviewView
        apiBase={apiBase}
        backendStatus={backendStatus}
        health={health}
        onRefresh={() => void refreshHealth()}
      />
    );
  } else if (activePath === "/app/traces") {
    view = <TracesView apiBase={apiBase} backendStatus={backendStatus} />;
  } else if (activePath === "/app/firewall") {
    view = <FirewallView apiBase={apiBase} />;
  } else if (activePath === "/app/rag") {
    view = <RagView apiBase={apiBase} />;
  } else if (activePath === "/app/promotions") {
    view = <PromotionsView />;
  } else if (activePath === "/app/evolution") {
    view = <EvolutionView />;
  } else if (activePath === "/app/providers") {
    view = (
      <ProvidersView
        apiBase={apiBase}
        onApplyApiBase={applyApiBase}
        backendStatus={backendStatus}
        health={health}
        onRefresh={() => void refreshHealth()}
      />
    );
  } else {
    view = <ConsoleNotFound pathname={activePath} />;
  }

  return (
    <ConsoleShell
      activePath={activePath}
      statusSlot={<HealthControl status={backendStatus} health={health} onRefresh={() => void refreshHealth()} />}
    >
      {backendStatus === "offline" && healthError && activePath === "/app" ? (
        <span className="sr-only">Backend offline: {healthError}</span>
      ) : null}
      {view}
      <div className="mx-auto w-full max-w-[1360px] px-4 pb-8 sm:px-6">
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line pt-4">
          <span className="font-mono text-[10px] text-faint">
            AegisTrust V2 control plane · shadow by default · fixture data is always labeled
          </span>
          <div className="flex flex-wrap items-center gap-2">
            <SourceBadge kind="offline" label="Offline checks reproducible" />
            <Badge tone={backendStatus === "live" ? "emerald" : "neutral"}>
              {backendStatus === "live" ? "API connected" : "fixture fallback"}
            </Badge>
          </div>
        </div>
      </div>
    </ConsoleShell>
  );
}
