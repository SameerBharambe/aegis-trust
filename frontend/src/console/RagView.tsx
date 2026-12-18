import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Clock,
  Database,
  Search,
  ShieldCheck,
} from "lucide-react";
import { Badge, SourceBadge, cx } from "../components/ui";
import {
  RAG_FIXTURE_HITS,
  RAG_QUERY_PRESETS,
  type RagFixtureHit,
} from "../lib/data";
import { apiErrorText, postJson } from "./api";
import {
  ConsolePage,
  InlineNote,
  Panel,
  Spinner,
  btnPrimary,
  inputClass,
  textareaClass,
} from "./ui";

interface RagHit {
  chunk_id: string;
  doc_id: string;
  rrf_score: number;
  bm25_score: number;
  dense_score: number;
  valid_from?: number | null;
  valid_to?: number | null;
  created_at?: number | null;
  trust_tier?: string;
  conflict?: boolean;
  text: string;
}

interface RagQueryResponse {
  trace_id: string;
  tenant_id: string;
  as_of_timestamp?: number | null;
  coverage: number;
  temporal_conflict: boolean;
  grounded_context?: string;
  hits: RagHit[];
}

interface RagInput {
  query: string;
  namespace: string;
  asOf: string;
  topK: number;
  minTrust: string;
}

const TRUST_RANK: Record<string, number> = {
  untrusted_upload: 0,
  signed_external: 1,
  verified_internal: 2,
};

const TRUST_TONE: Record<string, "rose" | "amber" | "emerald" | "neutral"> = {
  untrusted_upload: "rose",
  signed_external: "amber",
  verified_internal: "emerald",
};

function fixtureQuery(input: RagInput): RagQueryResponse {
  const asOfNum = input.asOf.trim() === "" ? Number.POSITIVE_INFINITY : Number(input.asOf);
  const cutoff = Number.isFinite(asOfNum) ? asOfNum : Number.POSITIVE_INFINITY;
  const minRank = input.minTrust ? (TRUST_RANK[input.minTrust] ?? 0) : -1;
  const tokens = input.query
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((token) => token.length > 1);

  const hits: RagFixtureHit[] = RAG_FIXTURE_HITS.filter((hit) => {
    const createdAt = hit.created_at ?? hit.valid_from ?? 0;
    const validFrom = hit.valid_from ?? 0;
    const withinWindow =
      createdAt <= cutoff &&
      validFrom <= cutoff &&
      (hit.valid_to === null || cutoff < hit.valid_to);
    const trustRank = TRUST_RANK[hit.trust_tier] ?? 0;
    const textTokens = new Set(hit.text.toLowerCase().split(/[^a-z0-9]+/));
    const overlaps = tokens.filter((token) => textTokens.has(token)).length;
    return withinWindow && trustRank >= minRank && (overlaps > 0 || tokens.length === 0);
  })
    .sort((a, b) => b.rrf_score - a.rrf_score)
    .slice(0, input.topK)
    .map((hit) => ({ ...hit }));

  const queryTokens = new Set(tokens);
  const covered = new Set<string>();
  hits.forEach((hit) => {
    hit.text
      .toLowerCase()
      .split(/[^a-z0-9]+/)
      .forEach((token) => covered.add(token));
  });
  const coverage =
    queryTokens.size === 0
      ? 0
      : Number(
          (
            [...queryTokens].filter((token) => covered.has(token)).length / queryTokens.size
          ).toFixed(4),
        );

  return {
    trace_id: "demo-rag-trace",
    tenant_id: "demo-rag",
    as_of_timestamp: Number.isFinite(asOfNum) ? asOfNum : null,
    coverage,
    temporal_conflict: hits.some((hit) => hit.conflict),
    grounded_context: hits.map((hit) => `[${hit.chunk_id}] ${hit.text}`).join("\n"),
    hits,
  };
}

export function RagView({ apiBase }: { apiBase: string }) {
  const preset = RAG_QUERY_PRESETS[0];
  const [query, setQuery] = useState(preset.query);
  const [namespace, setNamespace] = useState("ops");
  const [asOf, setAsOf] = useState(preset.asOf);
  const [topK, setTopK] = useState(5);
  const [minTrust, setMinTrust] = useState(preset.minTrust);
  const [presetId, setPresetId] = useState(preset.id);

  const [response, setResponse] = useState<RagQueryResponse | null>(null);
  const [source, setSource] = useState<"live" | "fixture">("fixture");
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);

  const runQuery = useCallback(
    async (input: RagInput) => {
      setRunning(true);
      setError(null);
      const parsedAsOf =
        input.asOf.trim() === "" ? null : Number(input.asOf);
      const payload = {
        namespace: input.namespace.trim() || "default",
        query: input.query,
        top_k: input.topK,
        as_of_timestamp: parsedAsOf !== null && Number.isFinite(parsedAsOf) ? parsedAsOf : null,
        min_trust_tier: input.minTrust || null,
      };
      try {
        const data = await postJson<RagQueryResponse>(apiBase, "/v1/rag/query", payload, 10000);
        setResponse(data);
        setSource("live");
      } catch (err) {
        setError(apiErrorText(err));
        setResponse(fixtureQuery(input));
        setSource("fixture");
      } finally {
        setRunning(false);
      }
    },
    [apiBase],
  );

  const initRef = useRef(false);
  useEffect(() => {
    if (initRef.current) return;
    initRef.current = true;
    void runQuery({
      query: preset.query,
      namespace: "ops",
      asOf: preset.asOf,
      topK: 5,
      minTrust: preset.minTrust,
    });
  }, [preset, runQuery]);

  const applyPreset = (id: string) => {
    const next = RAG_QUERY_PRESETS.find((item) => item.id === id) ?? RAG_QUERY_PRESETS[0];
    setPresetId(next.id);
    setQuery(next.query);
    setAsOf(next.asOf);
    setMinTrust(next.minTrust);
    setNamespace("ops");
    void runQuery({
      query: next.query,
      namespace: "ops",
      asOf: next.asOf,
      topK,
      minTrust: next.minTrust,
    });
  };

  const hits = response?.hits ?? [];

  return (
    <ConsolePage
      kicker="Control plane · temporal RAG"
      title="Point-in-time retrieval with explicit trust"
      description="Query only facts valid at as_of, flag conflicts, filter by minimum trust tier, and inspect BM25, dense, and RRF scores for every hit."
      actions={
        <Badge tone="cyan">
          <Clock className="h-3 w-3" /> strict as_of window
        </Badge>
      }
    >
      <div className="grid gap-5 xl:grid-cols-[minmax(0,0.82fr)_minmax(0,1.18fr)]">
        {/* Query builder */}
        <div className="space-y-4">
          <Panel title="Query presets" subtitle="Fixture slices over seeded temporal docs">
            <div className="grid gap-2 sm:grid-cols-2">
              {RAG_QUERY_PRESETS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => applyPreset(item.id)}
                  disabled={running}
                  className={cx(
                    "rounded-lg border px-3 py-2.5 text-left transition-colors disabled:opacity-60",
                    presetId === item.id
                      ? "border-line-strong bg-surface-2"
                      : "border-line bg-bg hover:border-line-strong/70",
                  )}
                >
                  <div className="text-[12px] font-medium text-ink">{item.label}</div>
                  <div className="mt-0.5 font-mono text-[10px] text-faint">
                    as_of {item.asOf || "now"} · min trust {item.minTrust || "any"}
                  </div>
                </button>
              ))}
            </div>
          </Panel>

          <Panel title="Query" subtitle="POST /v1/rag/query">
            <div className="space-y-3.5">
              <div>
                <label htmlFor="rag-query" className="mb-1.5 block font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                  query
                </label>
                <textarea
                  id="rag-query"
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  rows={3}
                  className={textareaClass}
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label htmlFor="rag-ns" className="mb-1.5 block font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                    namespace
                  </label>
                  <input
                    id="rag-ns"
                    value={namespace}
                    onChange={(event) => setNamespace(event.target.value)}
                    className={inputClass}
                  />
                </div>
                <div>
                  <label htmlFor="rag-asof" className="mb-1.5 block font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                    as_of_timestamp
                  </label>
                  <input
                    id="rag-asof"
                    value={asOf}
                    onChange={(event) => setAsOf(event.target.value)}
                    placeholder="blank = now"
                    inputMode="decimal"
                    className={inputClass}
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label htmlFor="rag-trust" className="mb-1.5 block font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                    min_trust_tier
                  </label>
                  <select
                    id="rag-trust"
                    value={minTrust}
                    onChange={(event) => setMinTrust(event.target.value)}
                    className={inputClass}
                  >
                    <option value="">any trust tier</option>
                    <option value="untrusted_upload">untrusted_upload</option>
                    <option value="signed_external">signed_external</option>
                    <option value="verified_internal">verified_internal</option>
                  </select>
                </div>
                <div>
                  <label htmlFor="rag-topk" className="mb-1.5 block font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                    top_k
                  </label>
                  <input
                    id="rag-topk"
                    type="number"
                    min={1}
                    max={20}
                    value={topK}
                    onChange={(event) => setTopK(Math.min(20, Math.max(1, Number(event.target.value) || 1)))}
                    className={inputClass}
                  />
                </div>
              </div>

              <div className="rounded-lg border border-line bg-bg px-3 py-2.5 font-mono text-[10px] leading-relaxed text-faint">
                inclusion rule: created_at ≤ as_of, valid_from ≤ as_of, and (valid_to is null or as_of &lt; valid_to).
                Blank as_of uses server time.
              </div>

              {error ? (
                <InlineNote tone="amber">
                  <span className="flex items-start gap-2">
                    <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber" />
                    <span>
                      Live RAG API unavailable ({error}). Showing fixture hits filtered locally with
                      the same temporal rule; this is not server output.
                    </span>
                  </span>
                </InlineNote>
              ) : null}

              <button
                type="button"
                onClick={() => void runQuery({ query, namespace, asOf, topK, minTrust })}
                disabled={running || query.trim().length === 0}
                className={cx(btnPrimary, "w-full")}
              >
                {running ? <Spinner /> : <Search className="h-3.5 w-3.5" />}
                {running ? "Retrieving" : "Run temporal query"}
              </button>
            </div>
          </Panel>
        </div>

        {/* Results */}
        <div className="min-w-0 space-y-4" aria-live="polite">
          <Panel
            title="Retrieval result"
            subtitle={
              response
                ? `trace ${response.trace_id} · tenant ${response.tenant_id} · as_of ${response.as_of_timestamp ?? "now"}`
                : "Run a query to inspect hits"
            }
            actions={
              source === "live" ? (
                <SourceBadge kind="live" />
              ) : (
                <SourceBadge kind="fixture" label="Demo / Fixture Data · local temporal filter" />
              )
            }
          >
            {!response ? (
              <div className="flex items-center justify-center gap-2 py-14 font-mono text-[11px] text-muted">
                {running ? <Spinner /> : <Database className="h-4 w-4 text-faint" />}
                {running ? "Querying temporal index…" : "No query yet."}
              </div>
            ) : (
              <>
                <div className="grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-line bg-line sm:grid-cols-4">
                  <div className="bg-bg px-3.5 py-3">
                    <div className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">hits</div>
                    <div className="mt-1 font-mono text-[15px] text-ink tabular">{hits.length}</div>
                  </div>
                  <div className="bg-bg px-3.5 py-3">
                    <div className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">coverage</div>
                    <div className="mt-1 font-mono text-[15px] text-ink tabular">
                      {response.coverage.toFixed(4)}
                    </div>
                  </div>
                  <div className="bg-bg px-3.5 py-3">
                    <div className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">as_of</div>
                    <div className="mt-1 font-mono text-[13px] text-ink tabular">
                      {response.as_of_timestamp ?? "now"}
                    </div>
                  </div>
                  <div className="bg-bg px-3.5 py-3">
                    <div className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">temporal conflict</div>
                    <div
                      className={cx(
                        "mt-1 font-mono text-[13px]",
                        response.temporal_conflict ? "text-amber" : "text-emerald",
                      )}
                    >
                      {String(response.temporal_conflict)}
                    </div>
                  </div>
                </div>

                <div className="mt-4 space-y-2.5">
                  {hits.length === 0 ? (
                    <div className="rounded-xl border border-line bg-bg p-6 text-center">
                      <div className="text-[13px] font-medium text-ink">No hits inside this as_of window</div>
                      <p className="mx-auto mt-1.5 max-w-md text-[11.5px] leading-relaxed text-muted">
                        {source === "live"
                          ? `No chunks in namespace "${namespace}" matched the query, trust floor, and temporal window. Ingest docs via POST /v1/rag/ingest or try a seeded namespace such as "ops".`
                          : "No fixture chunks matched the query, trust floor, and temporal window. Try a different cutoff (for example t=150 or t=250) or trust tier."}
                      </p>
                    </div>
                  ) : (
                    hits.map((hit) => (
                      <div key={hit.chunk_id} className="rounded-xl border border-line bg-bg p-3.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex min-w-0 items-center gap-2">
                            <span className="truncate font-mono text-[11.5px] text-ink">{hit.doc_id}</span>
                            <Badge tone={TRUST_TONE[hit.trust_tier ?? "untrusted_upload"] ?? "neutral"}>
                              {hit.trust_tier ?? "untrusted_upload"}
                            </Badge>
                            {hit.conflict ? <Badge tone="amber">conflict</Badge> : null}
                          </div>
                          <span className="font-mono text-[9.5px] text-faint">{hit.chunk_id}</span>
                        </div>
                        <p className="mt-2.5 text-[12.5px] leading-relaxed text-ink/85">{hit.text}</p>
                        <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-line pt-2.5 font-mono text-[10px] text-faint">
                          <span>rrf <span className="text-cyan">{hit.rrf_score.toFixed(4)}</span></span>
                          <span>bm25 <span className="text-muted">{hit.bm25_score.toFixed(2)}</span></span>
                          <span>dense <span className="text-muted">{hit.dense_score.toFixed(2)}</span></span>
                          <span>
                            valid [{hit.valid_from ?? "−∞"}, {hit.valid_to ?? "∞"})
                          </span>
                        </div>
                      </div>
                    ))
                  )}
                </div>

                {response.grounded_context && hits.length > 0 ? (
                  <details className="mt-4 rounded-xl border border-line bg-code">
                    <summary className="flex cursor-pointer items-center justify-between gap-2 px-3.5 py-2.5 font-mono text-[10px] uppercase tracking-[0.1em] text-muted">
                      <span>grounded_context</span>
                      <span className="text-faint">click to expand</span>
                    </summary>
                    <pre className="overflow-x-auto border-t border-line p-3 font-mono text-[10.5px] leading-relaxed text-muted">
                      <code>{response.grounded_context}</code>
                    </pre>
                  </details>
                ) : null}
              </>
            )}
          </Panel>

          <Panel title="Temporal & trust rules" subtitle="Why a stale or untrusted hit is excluded">
            <div className="grid gap-3 sm:grid-cols-3">
              {[
                {
                  icon: Clock,
                  title: "Strict as_of",
                  text: "Created-at and validity windows are enforced at query time. Future and superseded facts are excluded, not merely down-ranked.",
                },
                {
                  icon: ShieldCheck,
                  title: "Trust floor",
                  text: "min_trust_tier filters before ranking: untrusted_upload < signed_external < verified_internal.",
                },
                {
                  icon: Database,
                  title: "Hybrid signals",
                  text: "BM25 and hashed/TF-IDF dense retrievers fuse via RRF. Offline ops ablation: MRR@5 0.8833 with 0 stale leaks.",
                },
              ].map((item) => (
                <div key={item.title} className="rounded-lg border border-line bg-bg p-3">
                  <div className="flex items-center gap-2 text-[12px] font-medium text-ink">
                    <item.icon className="h-3.5 w-3.5 text-faint" />
                    {item.title}
                  </div>
                  <p className="mt-1.5 text-[11px] leading-relaxed text-muted">{item.text}</p>
                </div>
              ))}
            </div>
          </Panel>
        </div>
      </div>
    </ConsolePage>
  );
}
