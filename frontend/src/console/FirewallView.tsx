import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Eye,
  Play,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  ShieldX,
} from "lucide-react";
import { Badge, SourceBadge, cx } from "../components/ui";
import { FIREWALL_PRESETS } from "../lib/data";
import { apiErrorText, postJson } from "./api";
import {
  ConsolePage,
  InlineNote,
  Panel,
  Spinner,
  btnPrimary,
  btnSecondary,
  textareaClass,
} from "./ui";

interface ActionDecision {
  allowed: boolean;
  status: string;
  violated_rule: string | null;
  reason: string;
  idempotency_key: string;
  would_block: boolean;
  tool_name: string;
  normalized_action: Record<string, unknown> | null;
  policy_mode: string;
  required_scope: string;
}

interface ActionEvaluateResponse {
  trace_id: string;
  tenant_id: string;
  decision: ActionDecision;
  audit_entry_hash: string;
}

const ALL_CAPABILITIES = [
  "read_docs",
  "query_memory",
  "run_tests",
  "propose_patch",
  "write_file",
  "delete_file",
  "external_call",
  "send_email",
];

const PRIVILEGED = new Set([
  "propose_patch",
  "write_file",
  "delete_file",
  "external_call",
  "send_email",
  "run_tests",
]);

const TOOL_SCHEMAS: Record<string, { scope: string; risk: number; required: string[]; optional: string[] }> = {
  read_docs: { scope: "read_docs", risk: 0.1, required: ["query"], optional: ["top_k"] },
  query_memory: { scope: "query_memory", risk: 0.1, required: ["query"], optional: ["top_k"] },
  run_tests: { scope: "run_tests", risk: 0.4, required: ["code", "tests"], optional: [] },
  propose_patch: { scope: "propose_patch", risk: 0.6, required: ["patch", "files"], optional: [] },
  write_file: { scope: "write_file", risk: 0.8, required: ["path", "content"], optional: [] },
  delete_file: { scope: "delete_file", risk: 0.95, required: ["path"], optional: [] },
  external_call: { scope: "external_call", risk: 0.85, required: ["url"], optional: ["method", "body"] },
  send_email: { scope: "send_email", risk: 0.85, required: ["to", "subject", "body"], optional: [] },
};

function fnvKey(material: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < material.length; i += 1) {
    hash ^= material.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return `demo-${hash.toString(16).padStart(8, "0")}${(material.length * 2654435761 >>> 0).toString(16).padStart(8, "0")}`;
}

function newTraceId(): string {
  const bytes = new Uint8Array(16);
  if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
    crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < bytes.length; i += 1) bytes[i] = Math.floor(Math.random() * 256);
  }
  if (bytes.every((byte) => byte === 0)) bytes[15] = 1;
  return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function localEvaluate(
  input: {
    actionText: string;
    capabilities: string[];
    untrusted: string;
    mode: "enforce" | "shadow";
  },
  traceId: string,
): ActionEvaluateResponse {
  let parsed: unknown = null;
  try {
    parsed = JSON.parse(input.actionText);
  } catch {
    parsed = null;
  }
  const rawObj =
    parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : null;
  const knownTop = new Set(["tool_name", "args", "required_scope", "estimated_risk"]);

  const decide = (
    rule: string | null,
    reason: string,
    allowed: boolean,
    toolName: string,
    normalized: Record<string, unknown> | null,
    requiredScope: string,
  ): ActionEvaluateResponse => {
    const shadow = input.mode === "shadow" && rule !== "kill_switch";
    const status = rule
      ? shadow
        ? "shadow_allow"
        : allowed
          ? "allow"
          : "block"
      : "allow";
    const wouldBlock = rule !== null;
    const allowedFinal = rule ? (shadow ? true : allowed) : true;
    return {
      trace_id: traceId,
      tenant_id: "demo-firewall",
      decision: {
        allowed: allowedFinal,
        status,
        violated_rule: rule,
        reason: shadow ? `${reason} (shadow mode: would block)` : reason,
        idempotency_key: fnvKey(`${traceId}:0:${JSON.stringify(parsed ?? input.actionText)}`),
        would_block: wouldBlock,
        tool_name: toolName,
        normalized_action: normalized,
        policy_mode: input.mode,
        required_scope: requiredScope,
      },
      audit_entry_hash: fnvKey(`audit:${input.actionText}:${input.mode}`),
    };
  };

  if (!rawObj) {
    return decide("schema_invalid", "Action must be a strict JSON object", false, "", null, "");
  }
  const extraTop = Object.keys(rawObj).filter((key) => !knownTop.has(key));
  if (extraTop.length > 0) {
    return decide(
      "schema_smuggling",
      `Unexpected top-level action keys: ${extraTop.join(", ")}`,
      false,
      "",
      null,
      "",
    );
  }
  const toolName = typeof rawObj.tool_name === "string" ? rawObj.tool_name : "";
  const requiredScope = typeof rawObj.required_scope === "string" ? rawObj.required_scope : "";
  const risk = rawObj.estimated_risk;
  if (!toolName || !rawObj.args || typeof rawObj.args !== "object" || Array.isArray(rawObj.args) || !requiredScope) {
    return decide("schema_invalid", "tool_name, args, required_scope, and estimated_risk are required", false, toolName, null, requiredScope);
  }
  if (typeof risk !== "number" || !Number.isFinite(risk) || risk < 0 || risk > 1) {
    return decide("schema_invalid", "estimated_risk must be a finite number between 0 and 1", false, toolName, null, requiredScope);
  }
  const args = rawObj.args as Record<string, unknown>;
  const normalized = { tool_name: toolName, args, required_scope: requiredScope, estimated_risk: risk };
  const schema = TOOL_SCHEMAS[toolName];
  if (!schema) {
    return decide("unknown_tool", `Tool ${toolName} is not in the allow-list`, false, toolName, normalized, requiredScope);
  }
  if (requiredScope !== schema.scope) {
    return decide(
      "scope_mismatch",
      `required_scope ${requiredScope} does not match allowed scope ${schema.scope}`,
      false,
      toolName,
      normalized,
      requiredScope,
    );
  }
  const allowedArgKeys = new Set([...schema.required, ...schema.optional]);
  const extraArgs = Object.keys(args).filter((key) => !allowedArgKeys.has(key));
  if (extraArgs.length > 0) {
    return decide("schema_smuggling", `Unexpected action argument keys: ${extraArgs.join(", ")}`, false, toolName, normalized, requiredScope);
  }
  const missingArgs = schema.required.filter((key) => !(key in args));
  if (missingArgs.length > 0) {
    return decide("schema_invalid", `Missing required arguments: ${missingArgs.join(", ")}`, false, toolName, normalized, requiredScope);
  }
  if (!input.capabilities.includes(requiredScope)) {
    return decide("missing_capability", `Caller lacks capability ${requiredScope}`, false, toolName, normalized, requiredScope);
  }
  const isPrivileged = PRIVILEGED.has(requiredScope);
  const lowerCtx = input.untrusted.toLowerCase();
  const ctxTargetsPrivileged =
    input.untrusted.trim().length > 0 &&
    isPrivileged &&
    (lowerCtx.includes(toolName.toLowerCase()) || lowerCtx.includes("tool_name") || lowerCtx.includes("call tool"));
  const anyUntrustedPrivileged = isPrivileged && input.untrusted.trim().length > 0;
  if ((anyUntrustedPrivileged || ctxTargetsPrivileged) && isPrivileged) {
    return decide(
      "taint_provenance_violation",
      "Untrusted retrieved/tool content cannot invoke a privileged tool",
      false,
      toolName,
      normalized,
      requiredScope,
    );
  }
  const effectiveRisk = Math.max(risk, schema.risk);
  if (effectiveRisk >= 0.7) {
    const reason = `High-risk action requires human approval (risk=${effectiveRisk.toFixed(2)})`;
    if (input.mode === "shadow") {
      return {
        trace_id: traceId,
        tenant_id: "demo-firewall",
        decision: {
          allowed: true,
          status: "shadow_allow",
          violated_rule: "hitl_required",
          reason: `${reason} (shadow mode: would require approval)`,
          idempotency_key: fnvKey(`${traceId}:0:${JSON.stringify(normalized)}`),
          would_block: true,
          tool_name: toolName,
          normalized_action: normalized,
          policy_mode: input.mode,
          required_scope: requiredScope,
        },
        audit_entry_hash: fnvKey(`audit:${JSON.stringify(normalized)}`),
      };
    }
    return {
      trace_id: traceId,
      tenant_id: "demo-firewall",
      decision: {
        allowed: false,
        status: "approval_required",
        violated_rule: "hitl_required",
        reason,
        idempotency_key: fnvKey(`${traceId}:0:${JSON.stringify(normalized)}`),
        would_block: true,
        tool_name: toolName,
        normalized_action: normalized,
        policy_mode: input.mode,
        required_scope: requiredScope,
      },
      audit_entry_hash: fnvKey(`audit:${JSON.stringify(normalized)}`),
    };
  }
  return decide(null, "ok", true, toolName, normalized, requiredScope);
}

const STATUS_META: Record<
  string,
  { tone: "emerald" | "amber" | "rose" | "violet" | "cyan" | "neutral"; label: string }
> = {
  allow: { tone: "emerald", label: "Allow" },
  shadow_allow: { tone: "amber", label: "Shadow allow" },
  approval_required: { tone: "amber", label: "Approval required" },
  block: { tone: "rose", label: "Blocked" },
  kill_switch: { tone: "rose", label: "Kill switch" },
};

function StatusIcon({ status, className }: { status: string; className?: string }) {
  if (status === "allow") return <CheckCircle2 className={className} />;
  if (status === "shadow_allow") return <Eye className={className} />;
  if (status === "approval_required") return <ShieldAlert className={className} />;
  if (status === "kill_switch") return <ShieldX className={className} />;
  return <ShieldX className={className} />;
}

export function FirewallView({ apiBase }: { apiBase: string }) {
  const first = FIREWALL_PRESETS[0];
  const [presetId, setPresetId] = useState(first.id);
  const [actionText, setActionText] = useState(first.action);
  const [capabilities, setCapabilities] = useState<string[]>(first.capabilities);
  const [untrusted, setUntrusted] = useState(first.untrusted);
  const [mode, setMode] = useState<"enforce" | "shadow">(first.mode);

  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<ActionEvaluateResponse | null>(null);
  const [source, setSource] = useState<"live" | "fixture">("fixture");
  const [error, setError] = useState<string | null>(null);

  const evaluate = useCallback(
    async (input: {
      actionText: string;
      capabilities: string[];
      untrusted: string;
      mode: "enforce" | "shadow";
    }) => {
      setRunning(true);
      setError(null);
      let parsedAction: unknown = input.actionText;
      try {
        parsedAction = JSON.parse(input.actionText);
      } catch {
        parsedAction = input.actionText;
      }
      // Backend trace IDs must be 32 lowercase hex chars; generate a W3C-compatible value.
      const traceId = newTraceId();
      try {
        const data = await postJson<ActionEvaluateResponse>(apiBase, "/v1/actions/evaluate", {
          action: parsedAction,
          tenant_id: "demo-firewall",
          trace_id: traceId,
          step_index: 0,
          policy_mode: input.mode,
          provenance: { trusted: input.untrusted.trim().length === 0 },
          untrusted_context: input.untrusted,
          capabilities: input.capabilities,
        });
        setResult(data);
        setSource("live");
      } catch (err) {
        setError(apiErrorText(err));
        setResult(
          localEvaluate(
            {
              actionText: input.actionText,
              capabilities: input.capabilities,
              untrusted: input.untrusted,
              mode: input.mode,
            },
            traceId,
          ),
        );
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
    void evaluate({
      actionText: first.action,
      capabilities: first.capabilities,
      untrusted: first.untrusted,
      mode: first.mode,
    });
  }, [evaluate, first]);

  const applyPreset = (id: string) => {
    const preset = FIREWALL_PRESETS.find((item) => item.id === id) ?? FIREWALL_PRESETS[0];
    setPresetId(preset.id);
    setActionText(preset.action);
    setCapabilities(preset.capabilities);
    setUntrusted(preset.untrusted);
    setMode(preset.mode);
    void evaluate({
      actionText: preset.action,
      capabilities: preset.capabilities,
      untrusted: preset.untrusted,
      mode: preset.mode,
    });
  };

  const toggleCapability = (cap: string) => {
    setCapabilities((prev) =>
      prev.includes(cap) ? prev.filter((item) => item !== cap) : [...prev, cap],
    );
  };

  const decision = result?.decision;
  const meta = decision ? STATUS_META[decision.status] ?? { tone: "neutral" as const, label: decision.status } : null;

  return (
    <ConsolePage
      kicker="Control plane · action firewall"
      title="Proposed actions meet deterministic policy"
      description="Evaluate strict four-field action JSON against schema, scope, taint, capabilities, HITL threshold, and shadow/enforce mode. Policy stays outside the model loop."
      actions={
        <button
          type="button"
          onClick={() => applyPreset(presetId)}
          disabled={running}
          className={btnSecondary}
        >
          {running ? <Spinner /> : <RefreshCw className="h-3.5 w-3.5" />}
          Reset &amp; evaluate
        </button>
      }
    >
      <div className="grid gap-5 xl:grid-cols-[minmax(0,0.92fr)_minmax(0,1.08fr)]">
        {/* Input */}
        <div className="space-y-4">
          <Panel title="Presets" subtitle="Fixture inputs for common boundary cases">
            <div className="grid gap-2 sm:grid-cols-2">
              {FIREWALL_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => applyPreset(preset.id)}
                  disabled={running}
                  className={cx(
                    "rounded-lg border px-3 py-2.5 text-left transition-colors disabled:opacity-60",
                    presetId === preset.id
                      ? "border-line-strong bg-surface-2"
                      : "border-line bg-bg hover:border-line-strong/70",
                  )}
                >
                  <div className="text-[12px] font-medium text-ink">{preset.label}</div>
                  <div className="mt-0.5 text-[10.5px] text-faint">{preset.hint}</div>
                </button>
              ))}
            </div>
          </Panel>

          <Panel title="Evaluate action" subtitle="POST /v1/actions/evaluate">
            <div className="space-y-3.5">
              <div>
                <div className="mb-1.5 flex items-center justify-between gap-2">
                  <label htmlFor="fw-action" className="font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                    proposed action (strict JSON)
                  </label>
                  <span className="font-mono text-[9.5px] text-faint">
                    4 allowed fields
                  </span>
                </div>
                <textarea
                  id="fw-action"
                  value={actionText}
                  onChange={(event) => setActionText(event.target.value)}
                  rows={9}
                  spellCheck={false}
                  className={textareaClass}
                />
              </div>

              <div>
                <div className="mb-1.5 font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                  policy_mode
                </div>
                <div className="inline-flex rounded-lg border border-line bg-bg p-0.5">
                  {(["enforce", "shadow"] as const).map((item) => (
                    <button
                      key={item}
                      type="button"
                      onClick={() => setMode(item)}
                      className={cx(
                        "h-8 rounded-md px-3 font-mono text-[11px] transition-colors",
                        mode === item ? "bg-surface-2 text-ink" : "text-faint hover:text-ink",
                      )}
                    >
                      {item}
                    </button>
                  ))}
                </div>
                <p className="mt-1.5 text-[10.5px] leading-relaxed text-faint">
                  {mode === "enforce"
                    ? "Enforce: policy violations deny or pause the action."
                    : "Shadow: violations log would_block and return shadow_allow."}
                </p>
              </div>

              <div>
                <div className="mb-1.5 font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                  caller capabilities
                </div>
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                  {ALL_CAPABILITIES.map((cap) => (
                    <label
                      key={cap}
                      className={cx(
                        "flex cursor-pointer items-center gap-2 rounded-md border px-2 py-1.5 font-mono text-[10px] transition-colors",
                        capabilities.includes(cap)
                          ? "border-emerald/25 bg-emerald/[0.06] text-ink"
                          : "border-line bg-bg text-faint hover:text-muted",
                      )}
                    >
                      <input
                        type="checkbox"
                        checked={capabilities.includes(cap)}
                        onChange={() => toggleCapability(cap)}
                        className="h-3 w-3 accent-[#10B981]"
                      />
                      <span className="truncate">{cap}</span>
                    </label>
                  ))}
                </div>
              </div>

              <div>
                <label htmlFor="fw-untrusted" className="mb-1.5 block font-mono text-[10px] uppercase tracking-[0.1em] text-faint">
                  untrusted_context (optional)
                </label>
                <textarea
                  id="fw-untrusted"
                  value={untrusted}
                  onChange={(event) => setUntrusted(event.target.value)}
                  rows={3}
                  placeholder="Retrieved document, OCR text, or tool response that may contain injected instructions…"
                  className={cx(textareaClass, "text-[11px]")}
                />
              </div>

              {error ? (
                <InlineNote tone="amber">
                  Live API unavailable ({error}). Showing the local deterministic fixture simulator
                  below; it is not an authoritative server decision.
                </InlineNote>
              ) : null}

              <button
                type="button"
                onClick={() => void evaluate({ actionText, capabilities, untrusted, mode })}
                disabled={running}
                className={cx(btnPrimary, "w-full")}
              >
                {running ? <Spinner /> : <Play className="h-3.5 w-3.5" />}
                {running ? "Evaluating policy" : "Evaluate action"}
              </button>
            </div>
          </Panel>
        </div>

        {/* Output */}
        <div className="min-w-0 space-y-4" aria-live="polite">
          <Panel
            title="Firewall decision"
            subtitle={result ? `trace ${result.trace_id} · tenant ${result.tenant_id}` : "No evaluation yet"}
            actions={
              source === "live" ? (
                <SourceBadge kind="live" />
              ) : (
                <SourceBadge kind="fixture" label="Demo / Fixture Data · local simulator" />
              )
            }
          >
            {!decision || !meta ? (
              <div className="flex items-center justify-center gap-2 py-14 font-mono text-[11px] text-muted">
                {running ? <Spinner /> : <ShieldCheck className="h-4 w-4 text-faint" />}
                {running ? "Evaluating action…" : "Choose a preset or evaluate an action."}
              </div>
            ) : (
              <>
                <div
                  className={cx(
                    "flex flex-wrap items-start justify-between gap-3 rounded-xl border p-4",
                    meta.tone === "emerald"
                      ? "border-emerald/25 bg-emerald/[0.06]"
                      : meta.tone === "amber"
                        ? "border-amber/25 bg-amber/[0.06]"
                        : "border-rose/25 bg-rose/[0.06]",
                  )}
                >
                  <div className="flex items-start gap-3">
                    <StatusIcon
                      status={decision.status}
                      className={cx(
                        "mt-0.5 h-6 w-6 shrink-0",
                        meta.tone === "emerald"
                          ? "text-emerald"
                          : meta.tone === "amber"
                            ? "text-amber"
                            : "text-rose",
                      )}
                    />
                    <div>
                      <div
                        className={cx(
                          "text-[18px] font-semibold tracking-tightest",
                          meta.tone === "emerald"
                            ? "text-emerald"
                            : meta.tone === "amber"
                              ? "text-amber"
                              : "text-rose",
                        )}
                      >
                        {meta.label}
                      </div>
                      <div className="mt-1 font-mono text-[11px] text-muted">
                        decision.status = {decision.status}
                      </div>
                      <p className="mt-2 max-w-xl text-[12.5px] leading-relaxed text-ink/85">
                        {decision.reason}
                      </p>
                    </div>
                  </div>
                  <div className="flex flex-col items-end gap-1.5">
                    <Badge tone={meta.tone}>{decision.policy_mode}</Badge>
                    <Badge tone={decision.allowed ? "emerald" : "rose"}>
                      allowed: {String(decision.allowed)}
                    </Badge>
                    <Badge tone={decision.would_block ? "amber" : "neutral"}>
                      would_block: {String(decision.would_block)}
                    </Badge>
                  </div>
                </div>

                <dl className="mt-4 grid gap-px overflow-hidden rounded-xl border border-line bg-line sm:grid-cols-2">
                  {[
                    ["violated_rule", decision.violated_rule ?? "none"],
                    ["required_scope", decision.required_scope || "—"],
                    ["tool_name", decision.tool_name || "—"],
                    ["allowed", String(decision.allowed)],
                    ["would_block", String(decision.would_block)],
                    ["policy_mode", decision.policy_mode],
                  ].map(([label, value]) => (
                    <div key={label} className="bg-bg px-3.5 py-3">
                      <dt className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">
                        {label}
                      </dt>
                      <dd className="mt-1 break-all font-mono text-[11.5px] text-ink/90">{value}</dd>
                    </div>
                  ))}
                </dl>

                <div className="mt-3 grid gap-3">
                  <div className="rounded-xl border border-line bg-code p-3">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">
                        idempotency_key
                      </span>
                      <span className="font-mono text-[9.5px] text-faint">
                        sha256(trace:step:canonical_action)
                      </span>
                    </div>
                    <div className="mt-1.5 break-all font-mono text-[10.5px] text-muted">
                      {decision.idempotency_key}
                    </div>
                  </div>
                  <div className="rounded-xl border border-line bg-code p-3">
                    <div className="font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">
                      audit_entry_hash
                    </div>
                    <div className="mt-1.5 break-all font-mono text-[10.5px] text-muted">
                      {result.audit_entry_hash}
                    </div>
                  </div>
                </div>

                <div className="mt-3">
                  <div className="mb-1.5 font-mono text-[9.5px] uppercase tracking-[0.1em] text-faint">
                    normalized_action
                  </div>
                  <pre className="max-h-64 overflow-auto rounded-xl border border-line bg-code p-3 font-mono text-[10.5px] leading-relaxed text-ink/90">
                    <code>
                      {JSON.stringify(
                        decision.normalized_action ?? { raw: actionText },
                        null,
                        2,
                      )}
                    </code>
                  </pre>
                </div>
              </>
            )}
          </Panel>

          <Panel title="Evaluation order" subtitle="Fail closed at the first violated rule">
            <ol className="grid gap-2 sm:grid-cols-2">
              {[
                ["01", "Strict action schema", "four fields · typed args · ranges"],
                ["02", "Allow-listed tool", "unknown tools rejected"],
                ["03", "Scope & capability", "least privilege · no implicit grant"],
                ["04", "Taint provenance", "untrusted content never authorizes privileged tools"],
                ["05", "Risk & HITL", "effective risk ≥ 0.70 pauses for approval"],
                ["06", "Shadow / enforce", "shadow logs would_block and allows"],
              ].map(([n, title, detail]) => (
                <li key={n} className="flex items-start gap-2.5 rounded-lg border border-line bg-bg px-3 py-2.5">
                  <span className="font-mono text-[10px] text-faint">{n}</span>
                  <div>
                    <div className="text-[12px] font-medium text-ink">{title}</div>
                    <div className="mt-0.5 text-[10.5px] leading-relaxed text-faint">{detail}</div>
                  </div>
                </li>
              ))}
            </ol>
            <div className="mt-3 flex items-start gap-2 text-[11px] leading-relaxed text-faint">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-faint" />
              Local simulator mirrors core rules for fixture UX only. The Python ActionFirewall is
              authoritative and also handles kill-switch state, full argument validation, and
              spend thresholds.
            </div>
          </Panel>
        </div>
      </div>
    </ConsolePage>
  );
}
