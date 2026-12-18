import { useEffect, useState, type ReactNode } from "react";
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  ArrowUpRight,
  Database,
  Gauge,
  Menu,
  Scale,
  Server,
  ShieldCheck,
  Workflow,
  X,
  type LucideIcon,
} from "lucide-react";
import { Link, useRouter } from "../lib/router";
import { Badge, BrandMark, ThemeToggle, cx } from "./ui";

const MARKETING_LINKS = [
  { to: "/architecture", label: "Architecture" },
  { to: "/security", label: "Security" },
  { to: "/benchmarks", label: "Benchmarks" },
  { to: "/docs", label: "Docs" },
];

export function Navbar() {
  const { pathname } = useRouter();
  const [open, setOpen] = useState(false);

  useEffect(() => {
    setOpen(false);
  }, [pathname]);

  return (
    <header className="sticky top-0 z-40 border-b border-line bg-bg/85 backdrop-blur-xl">
      <div className="mx-auto flex h-16 w-full max-w-[1200px] items-center justify-between gap-6 px-4 sm:px-6 lg:px-8">
        <div className="flex items-center gap-8">
          <Link
            to="/"
            aria-label="AegisTrust V2 home"
            className="inline-flex items-center gap-2.5 rounded-md"
          >
            <BrandMark size={28} />
            <span className="inline-flex items-baseline gap-1.5 text-[16.5px] font-semibold tracking-ultra text-ink">
              Aegis<span className="text-muted">Trust</span>
              <span className="rounded border border-line bg-surface-2 px-1 py-px font-mono text-[9.5px] font-medium leading-[1.35] tracking-normal text-faint">
                V2
              </span>
            </span>
          </Link>

          <nav className="hidden items-center gap-1 md:flex" aria-label="Primary">
            {MARKETING_LINKS.map((item) => {
              const active = pathname === item.to || pathname.startsWith(`${item.to}/`);
              return (
                <Link
                  key={item.to}
                  to={item.to}
                  aria-current={active ? "page" : undefined}
                  className={cx(
                    "relative rounded-md px-3 py-2 text-[13.5px] font-medium transition-colors",
                    active ? "text-ink" : "text-muted hover:text-ink",
                  )}
                >
                  {item.label}
                  {active ? (
                    <span
                      className="absolute inset-x-3 -bottom-[21px] h-px bg-ink"
                      aria-hidden="true"
                    />
                  ) : null}
                </Link>
              );
            })}
          </nav>
        </div>

        <div className="flex items-center gap-2">
          <ThemeToggle />
          <Link
            to="/app"
            className="group hidden h-9 items-center gap-1.5 rounded-lg bg-ink px-3.5 text-[13px] font-medium text-bg transition-opacity hover:opacity-90 sm:inline-flex"
          >
            Open Console
            <ArrowRight className="h-3.5 w-3.5 transition-transform group-hover:translate-x-0.5" />
          </Link>
          <button
            type="button"
            onClick={() => setOpen((prev) => !prev)}
            aria-label={open ? "Close navigation menu" : "Open navigation menu"}
            aria-expanded={open}
            aria-controls="mobile-nav"
            className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-line bg-surface text-muted transition-colors hover:text-ink md:hidden"
          >
            {open ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </div>
      </div>

      {open ? (
        <div id="mobile-nav" className="border-t border-line bg-bg md:hidden">
          <nav
            className="mx-auto flex w-full max-w-[1200px] flex-col px-4 py-3 sm:px-6"
            aria-label="Mobile"
          >
            {MARKETING_LINKS.map((item) => {
              const active = pathname === item.to;
              return (
                <Link
                  key={item.to}
                  to={item.to}
                  className={cx(
                    "flex items-center justify-between rounded-lg px-2 py-3 text-[14px] font-medium transition-colors",
                    active ? "bg-surface-2 text-ink" : "text-muted hover:bg-surface-2 hover:text-ink",
                  )}
                >
                  {item.label}
                  <ArrowUpRight className="h-3.5 w-3.5 text-faint" />
                </Link>
              );
            })}
            <Link
              to="/app"
              className="mt-2 inline-flex h-10 items-center justify-center gap-2 rounded-lg bg-ink px-4 text-[13.5px] font-medium text-bg"
            >
              Open Console
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </nav>
        </div>
      ) : null}
    </header>
  );
}

export function Footer() {
  const columns: Array<{ title: string; links: Array<{ label: string; to: string; external?: boolean }> }> = [
    {
      title: "Product",
      links: [
        { label: "Overview", to: "/" },
        { label: "Architecture", to: "/architecture" },
        { label: "Benchmarks", to: "/benchmarks" },
        { label: "Open Console", to: "/app" },
      ],
    },
    {
      title: "Governance",
      links: [
        { label: "Security model", to: "/security" },
        { label: "Action Firewall", to: "/app/firewall" },
        { label: "Promotion Gate", to: "/app/promotions" },
        { label: "Replay Ledger", to: "/app/traces" },
      ],
    },
    {
      title: "Resources",
      links: [
        { label: "Quickstart", to: "/docs" },
        { label: "Org profile YAML", to: "/docs#org-profile" },
        { label: "Promotion YAML", to: "/docs#promotion-yaml" },
        { label: "API endpoints", to: "/docs#api" },
      ],
    },
  ];

  return (
    <footer className="border-t border-line bg-bg">
      <div className="mx-auto w-full max-w-[1200px] px-4 py-12 sm:px-6 lg:px-8">
        <div className="flex flex-col justify-between gap-6 border-b border-line pb-10 md:flex-row md:items-end">
          <div className="max-w-md">
            <Link
              to="/"
              aria-label="AegisTrust V2 home"
              className="inline-flex items-center gap-2.5 rounded-md"
            >
              <BrandMark size={28} />
              <span className="inline-flex items-baseline gap-1.5 text-[16.5px] font-semibold tracking-ultra text-ink">
                Aegis<span className="text-muted">Trust</span>
                <span className="rounded border border-line bg-surface-2 px-1 py-px font-mono text-[9.5px] font-medium leading-[1.35] tracking-normal text-faint">
                  V2
                </span>
              </span>
            </Link>
            <p className="mt-3 text-[13px] leading-relaxed text-muted">
              The local-first, verifiable control plane for production AI. CPU-only core, zero paid
              APIs required, and every demo or fixture metric labeled.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone="emerald">Core: CPU-only</Badge>
            <Badge tone="neutral">License: see repository</Badge>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-10 py-10 sm:grid-cols-3">
          {columns.map((column) => (
            <div key={column.title}>
              <h3 className="font-mono text-[10.5px] font-medium uppercase tracking-[0.16em] text-faint">
                {column.title}
              </h3>
              <ul className="mt-4 space-y-3">
                {column.links.map((link) =>
                  link.external ? (
                    <li key={link.label}>
                      <a
                        href={link.to}
                        className="group inline-flex items-center gap-1.5 text-[13.5px] text-muted transition-colors hover:text-ink"
                      >
                        {link.label}
                        <ArrowUpRight className="h-3 w-3 text-faint transition-colors group-hover:text-ink" />
                      </a>
                    </li>
                  ) : (
                    <li key={link.label}>
                      <Link
                        to={link.to}
                        className="text-[13.5px] text-muted transition-colors hover:text-ink"
                      >
                        {link.label}
                      </Link>
                    </li>
                  ),
                )}
              </ul>
            </div>
          ))}
        </div>

        <div className="flex flex-col items-start justify-between gap-3 border-t border-line pt-6 sm:flex-row sm:items-center">
          <p className="font-mono text-[11px] text-faint">
            © 2026 AegisTrust V2 · No fabricated metrics · Fixture data is labeled
          </p>
          <p className="flex items-center gap-2 font-mono text-[11px] text-faint">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald" aria-hidden="true" />
            Shadow → canary → enforce
          </p>
        </div>
      </div>
    </footer>
  );
}

export function MarketingLayout({ children }: { children: ReactNode }) {
  return (
    <div className="flex min-h-screen flex-col bg-bg">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-ink focus:px-4 focus:py-2 focus:text-sm focus:text-bg"
      >
        Skip to content
      </a>
      <Navbar />
      <main id="main-content" className="flex-1">
        {children}
      </main>
      <Footer />
    </div>
  );
}

export const CONSOLE_VIEWS: Array<{
  path: string;
  label: string;
  shortLabel: string;
  icon: LucideIcon;
}> = [
  { path: "/app", label: "Overview", shortLabel: "Overview", icon: Gauge },
  { path: "/app/traces", label: "Traces & Ledger", shortLabel: "Traces", icon: Activity },
  { path: "/app/firewall", label: "Action Firewall", shortLabel: "Firewall", icon: ShieldCheck },
  { path: "/app/rag", label: "Temporal RAG", shortLabel: "RAG", icon: Database },
  { path: "/app/promotions", label: "Promotion Gate", shortLabel: "Promotions", icon: Scale },
  { path: "/app/evolution", label: "Evolution Worker", shortLabel: "Evolution", icon: Workflow },
  { path: "/app/providers", label: "Providers & Residency", shortLabel: "Providers", icon: Server },
];

export function ConsoleShell({
  activePath,
  statusSlot,
  children,
}: {
  activePath: string;
  statusSlot?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="flex min-h-screen flex-col bg-bg">
      <header className="sticky top-0 z-40 border-b border-line bg-bg/90 backdrop-blur-xl">
        <div className="mx-auto flex h-14 w-full max-w-[1360px] items-center justify-between gap-3 px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <Link to="/" aria-label="AegisTrust home" className="inline-flex items-center gap-2.5 rounded-md">
              <BrandMark size={26} />
              <span className="inline-flex items-baseline gap-1.5 text-[15.5px] font-semibold tracking-ultra text-ink">
                Aegis<span className="text-muted">Trust</span>
              </span>
            </Link>
            <span className="hidden h-4 w-px bg-line sm:inline-block" aria-hidden="true" />
            <Badge tone="neutral" className="hidden sm:inline-flex">
              Control Plane
            </Badge>
          </div>

          <div className="flex items-center gap-2">
            {statusSlot}
            <Link
              to="/"
              className="hidden h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-2.5 font-mono text-[11px] text-muted transition-colors hover:border-line-strong hover:text-ink lg:inline-flex"
            >
              <ArrowLeft className="h-3 w-3" />
              Website
            </Link>
            <ThemeToggle className="h-8 w-8" />
          </div>
        </div>

        <div className="border-t border-line">
          <nav
            aria-label="Console views"
            className="mx-auto flex w-full max-w-[1360px] items-center gap-1 overflow-x-auto px-3 py-1.5 scrollbar-none sm:px-5"
          >
            {CONSOLE_VIEWS.map((view) => {
              const active = activePath === view.path;
              const Icon = view.icon;
              return (
                <Link
                  key={view.path}
                  to={view.path}
                  aria-current={active ? "page" : undefined}
                  className={cx(
                    "inline-flex h-8 shrink-0 items-center gap-1.5 rounded-md px-2.5 text-[12.5px] font-medium transition-colors",
                    active
                      ? "bg-surface-2 text-ink shadow-hairline"
                      : "text-faint hover:bg-surface-2/60 hover:text-ink",
                  )}
                >
                  <Icon className={cx("h-3.5 w-3.5", active ? "text-emerald" : "text-faint")} />
                  <span className="hidden sm:inline">{view.label}</span>
                  <span className="sm:hidden">{view.shortLabel}</span>
                </Link>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="flex-1">{children}</main>
    </div>
  );
}
