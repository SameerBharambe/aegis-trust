import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  Fingerprint,
  RefreshCw,
  Search,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import type { LedgerRow } from "../scenarios";
import { Badge, SourceBadge, cx } from "../components/ui";
import {
  LEDGER_FIXTURE_ROWS,
  TRACE_RECEIPT_FIXTURE,
} from "../lib/data";
import {
  apiErrorText,
  getJson,
  type BackendStatus,
} from "./api";
import {
  ConsolePage,
  InlineNote,
  KV,
  Panel,
  Spinner,
  btnPrimary,
  btnSecondary,
  inputClass,
} from "./ui";

interface LedgerResponse {
  count: number;
  traces: LedgerRow[];
}

interface AuditVerifyResponse {
  valid?: boolean;
  entries_checked?: number;
  first_broken_index?: number | null;
  reason?: string;
  public_key_hex?: string;
  key_id?: string;
  head_receipt_verified?: boolean;
  head_receipt?: Record<string, unknown> | null;
}

interface AuditTraceResponse {
  trace_id?: string;
  tenant_id?: string;
  entry_count?: number;
  entries?: Array<Record<string, unknown>>;
  replay_snapshot?: unknown;
}

function fmtTimestamp(epoch: number): string {
  if (!Number.isFinite(epoch)) return String(epoch);
  const date = new Date(epoch > 10_000_000_000 ? epoch : epoch * 1000);
  if (Number.isNaN(date.getTime())) return String(epoch);
  return date.toISOString().replace("T", " ").slice(0, 19);
}

const FIXTURE_VERIFY: AuditVerifyResponse = {
  valid: true,
  entries_checked: 3,
  first_broken_index: null,
  reason: "fixture_chain_ok",
  public_key_hex: "ed25519:7b4a8c2e91d0f5a6c3b1e8d4f7a2c6b90e1d3f5a7c9b2e4d6f8a0c2e4b6d8f0a",
  key_id: TRACE_RECEIPT_FIXTURE.key_id,
  head_receipt_verified: true,
  head_receipt: null,
};

export function TracesView({
  apiBase,
  backendStatus,
}: {
  apiBase: string;
  backendStatus: BackendStatus;
}) {
  const [rows, setRows] = useState<LedgerRow[]>(LEDGER_FIXTURE_ROWS);
  const [count, setCount] = useState<number>(LEDGER_FIXTURE_ROWS.length);
  const [loading, setLoading] = useState(false);
  const [isFixture, setIsFixture] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [selectedId, setSelectedId] = useState<string>(LEDGER_FIXTURE_ROWS[0].trace_id);

  const [verify, setVerify] = useState<AuditVerifyResponse>(FIXTURE_VERIFY);
  const [verifyFixture, setVerifyFixture] = useState(true);
  const [verifying, setVerifying] = useState(false);
  const [verifyError, setVerifyError] = useState<string | null>(null);

  const [detail, setDetail] = useState<AuditTraceResponse | null>(null);
  const [receipt, setReceipt] = useState<Record<string, unknown> | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  const loadLedger = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getJson<LedgerResponse>(apiBase, "/v1/ledger/traces?limit=30");
      const fetched = data.traces ?? [];
      setRows(fetched);
      setCount(Number(data.count ?? fetched.length));
      setIsFixture(false);
      setSelectedId(fetched.length > 0 ? fetched[0].trace_id : "");
    } catch (err) {
      setRows(LEDGER_FIXTURE_ROWS);
      setCount(LEDGER_FIXTURE_ROWS.length);
      setIsFixture(true);
      setSelectedId(LEDGER_FIXTURE_ROWS[0].trace_id);
      setError(apiErrorText(err));
    } finally {
      setLoading(false);
    }
  }, [apiBase]);

  const verifyChain = useCallback(async () => {
    setVerifying(true);
    setVerifyError(null);
    try {
      const data = await getJson<AuditVerifyResponse>(apiBase, "/v1/audit/verify");
      setVerify(data);
      setVerifyFixture(false);
    } catch (err) {
      setVerify(FIXTURE_VERIFY);
      setVerifyFixture(true);
      setVerifyError(apiErrorText(err));
    } finally {
      setVerifying(false);
    }
  }, [apiBase]);

  useEffect(() => {
    void loadLedger();
    void verifyChain();
  }, [loadLedger, verifyChain]);

  const loadDetail = useCallback(
    async (traceId: string) => {
      setDetailError(null);
      if (isFixture || !traceId) {
        setDetail(null);
        setReceipt(null);
        return;
      }
      setDetailLoading(true);
      setDetail(null);
      setReceipt(null);
      try {
        const [traceData, receiptData] = await Promise.allSettled([
          getJson<AuditTraceResponse>(apiBase, `/v1/audit/traces/${encodeURIComponent(traceId)}`),
          getJson<Record<string, unknown>>(
            apiBase,
            `/v1/audit/traces/${encodeURIComponent(traceId)}/receipt`,
          ),
        ]);
        if (traceData.status === "fulfilled") setDetail(traceData.value);
        if (receiptData.status === "fulfilled") setReceipt(receiptData.value);
        if (traceData.status === "rejected" && receiptData.status === "rejected") {
          setDetailError(
            `Detail unavailable for this trace: ${apiErrorText(traceData.reason)}`,
          );
        }
      } finally {
        setDetailLoading(false);
      }
    },
    [apiBase, isFixture],
  );

  useEffect(() => {
    if (selectedId) void loadDetail(selectedId);
  }, [loadDetail, selectedId]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return rows;
    return rows.filter((row) =>
      [row.trace_id, row.tenant_id, row.tier, row.model, row.worker_id]
        .join(" ")
        .toLowerCase()
        .includes(q),
    );
  }, [query, rows]);

  const selectedRow = rows.find((row) => row.trace_id === selectedId) ?? rows[0];
  const fixtureReceipt = {
    ...TRACE_RECEIPT_FIXTURE,
    trace_id: selectedRow?.trace_id ?? TRACE_RECEIPT_FIXTURE.trace_id,
  };

  return (
    <ConsolePage
      kicker="Control plane · traces & ledger"
      title="Tamper-evident trace ledger"
      description="Inspect persisted gateway traces, verify the SHA-256 hash chain and Ed25519 head receipt, and review per-trace audit metadata."
      actions={
        <>
          <button type="button" onClick={() => void loadLedger()} disabled={loading} className={btnSecondary}>
            {loading ? <Spinner /> : <RefreshCw className="h-3.5 w-3.5" />}
            Refresh ledger
          </button>
          <button type="button" onClick={() => void verifyChain()} disabled={verifying} className={btnPrimary}>
            {verifying ? <Spinner /> : <ShieldCheck className="h-3.5 w-3.5" />}
            Verify chain
          </button>
        </>
      }
    >
      <div className="mb-4 flex flex-wrap items-center gap-2">
        {isFixture ? (
          <SourceBadge kind="fixture" label="Demo / Fixture Data · ledger API offline" />
        ) : (
          <SourceBadge kind="live" label="Live API · /v1/ledger/traces" />
        )}
        <span className="font-mono text-[10.5px] text-faint">
          backend: {backendStatus === "live" ? "live" : "offline"} · persisted traces {isFixture ? "—" : count}
        </span>
      </div>

      {error ? (
        <div className="mb-4">
          <InlineNote tone="amber">
            Could not load `/v1/ledger/traces` ({error}). Showing three fixture rows instead; no
            server data is implied.
          </InlineNote>
        </div>
      ) : null}

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.4fr)_minmax(0,0.82fr)]">
        <div className="min-w-0 space-y-4">
          <Panel
            title="Recent traces"
            subtitle={`${filtered.length} shown${isFixture ? "" : ` of ${count} persisted`}`}
            actions={
              <div className="relative w-full sm:w-64">
                <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-faint" />
                <input
                  aria-label="Filter traces"
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  placeholder="Filter trace, tenant, tier…"
                  className={cx(inputClass, "h-8 pl-8 text-[11px]")}
                />
              </div>
            }
            bodyClassName="p-0"
          >
            <div className="overflow-x-auto">
              <table className="w-full min-w-[760px] border-collapse text-left">
                <thead>
                  <tr className="border-b border-line bg-bg">
                    {["Trace", "Created", "Tenant", "Tier / model", "TTFT", "Cost", "Provenance"].map(
                      (heading) => (
                        <th
                          key={heading}
                          className="px-4 py-2.5 font-mono text-[9.5px] font-medium uppercase tracking-[0.1em] text-faint"
                        >
                          {heading}
                        </th>
                      ),
                    )}
                  </tr>
                </thead>
                <tbody>
                  {filtered.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="px-4 py-10 text-center text-[12px] text-faint">
                        No traces match this filter.
                      </td>
                    </tr>
                  ) : (
                    filtered.map((row) => {
                      const active = row.trace_id === selectedId;
                      return (
                        <tr
                          key={row.trace_id}
                          className={cx(
                            "border-b border-line last:border-b-0 transition-colors",
                            active ? "bg-surface-2" : "hover:bg-surface-2/50",
                          )}
                        >
                          <td className="px-4 py-3">
                            <button
                              type="button"
                              onClick={() => setSelectedId(row.trace_id)}
                              aria-pressed={active}
                              className="max-w-[140px] truncate font-mono text-[11px] text-ink underline decoration-line-strong underline-offset-4 hover:text-emerald"
                            >
                              {row.trace_id}
                            </button>
                          </td>
                          <td className="whitespace-nowrap px-4 py-3 font-mono text-[10.5px] text-muted">
                            {fmtTimestamp(row.created_at)}
                          </td>
                          <td className="whitespace-nowrap px-4 py-3 font-mono text-[10.5px] text-muted">
                            {row.tenant_id}
                          </td>
                          <td className="px-4 py-3">
                            <div className="flex items-center gap-1.5">
                              <Badge
                                tone={
                                  row.tier === "teacher"
                                    ? "amber"
                                    : row.tier === "tier0"
                                      ? "cyan"
                                      : row.tier === "tier2"
                                        ? "emerald"
                                        : "neutral"
                                }
                              >
                                {row.tier}
                              </Badge>
                              {row.escalated ? <Badge tone="amber">escalated</Badge> : null}
                            </div>
                            <div className="mt-1 max-w-[150px] truncate font-mono text-[10px] text-faint">
                              {row.model}
                            </div>
                          </td>
                          <td className="whitespace-nowrap px-4 py-3 font-mono text-[11px] text-ink/90 tabular">
                            {Number(row.ttft_ms).toFixed(2)} ms
                          </td>
                          <td className="whitespace-nowrap px-4 py-3 font-mono text-[11px] text-ink/90 tabular">
                            ${Number(row.estimated_cost_usd).toFixed(6)}
                          </td>
                          <td className="max-w-[140px] truncate px-4 py-3 font-mono text-[10px] text-faint">
                            {row.provenance_hash}
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </Panel>

          {/* Chain verification */}
          <Panel
            title="Hash-chain & head receipt"
            subtitle="GET /v1/audit/verify · signed with Ed25519"
            actions={
              verifyFixture ? (
                <SourceBadge kind="fixture" />
              ) : (
                <SourceBadge kind="live" />
              )
            }
          >
            {verifyError ? (
              <div className="mb-3">
                <InlineNote tone="amber">
                  `/v1/audit/verify` unreachable ({verifyError}). Fixture verification shown below.
                </InlineNote>
              </div>
            ) : null}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-line bg-bg px-3.5 py-3">
              <div className="flex items-center gap-2.5">
                {verify.valid ? (
                  <CheckCircle2 className="h-5 w-5 text-emerald" />
                ) : (
                  <XCircle className="h-5 w-5 text-rose" />
                )}
                <div>
                  <div className={cx("text-[13px] font-medium", verify.valid ? "text-emerald" : "text-rose")}>
                    {verify.valid ? "Chain valid" : "Chain verification failed"}
                  </div>
                  <div className="mt-0.5 font-mono text-[10.5px] text-faint">
                    entries_checked {verify.entries_checked ?? 0} · reason {verify.reason ?? "—"}
                    {verify.first_broken_index != null ? ` · first_broken_index ${verify.first_broken_index}` : ""}
                  </div>
                </div>
              </div>
              <Badge tone={verify.head_receipt_verified ? "emerald" : "amber"}>
                head receipt {verify.head_receipt_verified ? "verified" : "unverified"}
              </Badge>
            </div>
            <dl className="mt-4 grid gap-4 sm:grid-cols-2">
              <KV label="key_id" value={verify.key_id ?? "—"} />
              <KV label="public_key_hex" value={verify.public_key_hex ?? "—"} />
            </dl>
            <p className="mt-3 text-[11.5px] leading-relaxed text-faint">
              Each entry commits to the previous entry hash and a canonical payload hash. Raw
              payloads live separately and can be crypto-shredded without breaking verification.
            </p>
          </Panel>
        </div>

        {/* Inspector */}
        <div className="min-w-0">
          <Panel
            title="Trace inspector"
            subtitle={selectedRow ? selectedRow.trace_id : "Select a trace"}
            actions={
              <Badge tone={isFixture ? "violet" : "emerald"}>
                {isFixture ? "fixture" : "live"}
              </Badge>
            }
          >
            {detailLoading ? (
              <div className="flex items-center justify-center gap-2 py-12 font-mono text-[11px] text-muted">
                <Spinner /> Loading trace metadata…
              </div>
            ) : !isFixture && !selectedRow ? (
              <div className="flex flex-col items-center justify-center gap-2 rounded-lg border border-line bg-bg px-4 py-12 text-center">
                <Fingerprint className="h-4 w-4 text-faint" />
                <div className="text-[12.5px] font-medium text-ink">No persisted traces yet</div>
                <p className="max-w-sm text-[11.5px] leading-relaxed text-muted">
                  Run a gateway or firewall request to append an audit entry. Trace receipts and
                  editable metadata appear here once a trace is selected.
                </p>
              </div>
            ) : isFixture ? (
              <div className="space-y-4">
                <div className="flex items-start gap-2.5 rounded-lg border border-violet/20 bg-violet/[0.05] px-3 py-2.5">
                  <Fingerprint className="mt-0.5 h-4 w-4 shrink-0 text-violet" />
                  <p className="text-[11.5px] leading-relaxed text-muted">
                    Fixture receipt preview for the selected demo row. Start the backend and refresh
                    to resolve real trace metadata and receipts.
                  </p>
                </div>
                <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-line bg-line">
                  {[
                    ["trace_id", fixtureReceipt.trace_id],
                    ["tenant_id", selectedRow?.tenant_id ?? fixtureReceipt.tenant_id],
                    ["model", selectedRow?.model ?? fixtureReceipt.model],
                    ["model_tier", selectedRow?.tier ?? fixtureReceipt.model_tier],
                    ["policy_version", fixtureReceipt.policy_version],
                    ["router_version", fixtureReceipt.router_version],
                    ["model_fingerprint", fixtureReceipt.model_fingerprint],
                    ["as_of_timestamp", "2026-12-17T00:00:00Z"],
                  ].map(([label, value]) => (
                    <div key={label} className="min-w-0 bg-bg px-3 py-2.5">
                      <div className="font-mono text-[9px] uppercase tracking-[0.1em] text-faint">
                        {label}
                      </div>
                      <div className="mt-1 truncate font-mono text-[10.5px] text-ink/90">{value}</div>
                    </div>
                  ))}
                </dl>
                <div className="rounded-lg border border-line bg-code p-3">
                  <div className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">
                    hash chain & signature
                  </div>
                  <div className="mt-2 space-y-1.5 break-all font-mono text-[10px] leading-relaxed">
                    <div><span className="text-faint">prev_hash </span><span className="text-muted">{fixtureReceipt.prev_hash}</span></div>
                    <div><span className="text-faint">entry_hash </span><span className="text-ink">{fixtureReceipt.entry_hash}</span></div>
                    <div><span className="text-faint">signature </span><span className="text-emerald">{fixtureReceipt.signature}</span></div>
                    <div><span className="text-faint">key_id </span><span className="text-muted">{fixtureReceipt.key_id}</span></div>
                  </div>
                </div>
                <div className="flex items-center justify-between gap-2 rounded-lg border border-emerald/25 bg-emerald/[0.05] px-3 py-2.5">
                  <span className="inline-flex items-center gap-2 text-[12px] font-medium text-emerald">
                    <ShieldCheck className="h-4 w-4" /> Receipt verified (fixture)
                  </span>
                  <span className="font-mono text-[10px] text-faint">action_verdict: allow</span>
                </div>
                <div className="flex flex-wrap gap-2">
                  <a
                    href={`/v1/audit/traces/${encodeURIComponent(fixtureReceipt.trace_id)}/receipt`}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex h-8 items-center rounded-lg border border-line bg-bg px-2.5 font-mono text-[10.5px] text-muted transition-colors hover:text-ink"
                  >
                    Open receipt endpoint ↗
                  </a>
                </div>
              </div>
            ) : (
              <div className="space-y-4">
                {detailError ? (
                  <InlineNote tone="amber">{detailError}</InlineNote>
                ) : null}
                <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-line bg-line">
                  {[
                    ["trace_id", selectedId],
                    ["tenant_id", selectedRow?.tenant_id ?? "—"],
                    ["model", selectedRow?.model ?? "—"],
                    ["tier", selectedRow?.tier ?? "—"],
                    ["entries", detail?.entry_count != null ? String(detail.entry_count) : "—"],
                    ["TTFT", selectedRow ? `${Number(selectedRow.ttft_ms).toFixed(2)} ms` : "—"],
                  ].map(([label, value]) => (
                    <div key={label} className="min-w-0 bg-bg px-3 py-2.5">
                      <div className="font-mono text-[9px] uppercase tracking-[0.1em] text-faint">
                        {label}
                      </div>
                      <div className="mt-1 truncate font-mono text-[10.5px] text-ink/90">{value}</div>
                    </div>
                  ))}
                </dl>

                {receipt ? (
                  <div className="rounded-lg border border-line bg-bg p-3">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">
                        Ed25519 trace receipt
                      </span>
                      <Badge tone={receipt.offline_verified ? "emerald" : "amber"}>
                        {receipt.offline_verified ? "offline verified" : "unverified"}
                      </Badge>
                    </div>
                    <pre className="mt-2 max-h-72 overflow-auto font-mono text-[10px] leading-relaxed text-muted">
                      <code>{JSON.stringify(receipt, null, 2)}</code>
                    </pre>
                  </div>
                ) : (
                  <InlineNote>
                    No trace receipt returned for this id. Gateway and firewall calls append audit
                    entries; `/v1/control-plane/run` traces may only appear in the telemetry ledger.
                  </InlineNote>
                )}

                {detail?.entries && detail.entries.length > 0 ? (
                  <div>
                    <div className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">
                      Audit entries
                    </div>
                    <div className="mt-2 space-y-2">
                      {detail.entries.map((entry, index) => (
                        <div key={index} className="rounded-lg border border-line bg-bg p-3">
                          <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] text-faint">
                            <span>step {String(entry.step_index ?? index)}</span>
                            <span>{String(entry.model_tier ?? "")} · {String(entry.action_verdict ?? "")}</span>
                          </div>
                          <div className="mt-2 break-all font-mono text-[10px] text-muted">
                            entry_hash: <span className="text-ink/90">{String(entry.entry_hash ?? "—")}</span>
                          </div>
                          <div className="mt-1 break-all font-mono text-[10px] text-faint">
                            payload_available: {String(entry.payload_available ?? false)}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                ) : null}
              </div>
            )}
          </Panel>
        </div>
      </div>
    </ConsolePage>
  );
}
