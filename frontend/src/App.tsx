import type { ComponentType } from "react";
import { BootLoader, PrimaryLink, SecondaryLink } from "./components/ui";
import { MarketingLayout } from "./components/layout";
import { RouterProvider, isConsolePath, useRouter } from "./lib/router";
import Console from "./console/Console";
import Architecture from "./pages/Architecture";
import Benchmarks from "./pages/Benchmarks";
import Docs from "./pages/Docs";
import Landing from "./pages/Landing";
import Security from "./pages/Security";

const MARKETING_ROUTES: Record<string, ComponentType> = {
  "/": Landing,
  "/architecture": Architecture,
  "/security": Security,
  "/benchmarks": Benchmarks,
  "/docs": Docs,
};

function RouteProgress() {
  const { pathname } = useRouter();
  return (
    <div
      key={pathname}
      className="pointer-events-none fixed inset-x-0 top-0 z-[70] h-[2px] origin-left animate-route-progress bg-emerald"
      aria-hidden="true"
    />
  );
}

function MarketingNotFound() {
  return (
    <section className="relative overflow-hidden">
      <div className="aegis-grid aegis-mask-fade pointer-events-none absolute inset-0 opacity-60" aria-hidden="true" />
      <div className="relative mx-auto flex min-h-[62vh] w-full max-w-[1200px] flex-col items-start justify-center px-4 py-20 sm:px-6 lg:px-8">
        <div className="font-mono text-[10.5px] uppercase tracking-[0.16em] text-faint">
          404 · route not found
        </div>
        <h1 className="mt-4 max-w-2xl text-balance text-[34px] font-semibold leading-[1.05] tracking-ultra text-ink sm:text-[46px]">
          This page is not part of the control plane.
        </h1>
        <p className="mt-4 max-w-xl text-[14.5px] leading-relaxed text-muted">
          The public site covers architecture, security, benchmarks, docs, and the seven-view
          console. Pick a valid route below.
        </p>
        <div className="mt-7 flex flex-wrap gap-3">
          <PrimaryLink to="/">Back to overview</PrimaryLink>
          <SecondaryLink to="/app">Open Console</SecondaryLink>
        </div>
      </div>
    </section>
  );
}

function AppRoutes() {
  const { pathname } = useRouter();

  if (isConsolePath(pathname) || pathname === "/dashboard") {
    return <Console />;
  }

  const Page = MARKETING_ROUTES[pathname];
  return <MarketingLayout>{Page ? <Page /> : <MarketingNotFound />}</MarketingLayout>;
}

export default function App() {
  return (
    <RouterProvider>
      <BootLoader />
      <RouteProgress />
      <AppRoutes />
    </RouterProvider>
  );
}
