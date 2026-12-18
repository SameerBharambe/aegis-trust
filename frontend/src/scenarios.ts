export type ScenarioId = "fast_lookup" | "policy_conflict" | "adversarial_sandbox";

export interface ScenarioPreset {
  id: ScenarioId;
  pillLabel: string;
  subtitle: string;
  role: "developer" | "viewer";
  prompt: string;
  ragQuery: string;
  atTime: number;
  forceTeacher: boolean;
  enforceSchema: boolean;
  runSandbox: boolean;
  cleanCode: string;
  hackedCode: string;
  hackedFiles: string[];
  testCode: string;
}

export interface ControlPlaneRunResponse {
  trace_id: string;
  scenario: string;
  backend_mode: string;
  fallback_reason: string;
  is_replay?: boolean;
  routing: {
    tier: string;
    worker_id: string;
    model: string;
    cache_hit: boolean;
    escalated: boolean;
    schema_valid: boolean;
    pii_redactions: number;
    confidence: number;
    confidence_threshold: number;
    escalation_reason: string;
  };
  stage_timings: {
    trust_guard_ms: number;
    retrieval_ms: number;
    inference_ms: number;
    model_ttft_ms: number;
    model_total_ms: number;
    sandbox_verify_ms: number;
    total_pipeline_ms: number;
  };
  cost_comparison: {
    prompt_tokens: number;
    completion_tokens: number;
    actual_usd: number;
    always_teacher_usd: number;
    savings_pct: number;
  };
  rag_hits: Array<{
    chunk_id: string;
    doc_id: string;
    rrf_score: number;
    bm25_score: number;
    dense_score: number;
    valid_from?: number;
    text: string;
  }>;
  content: string;
  provenance_sha256: string;
  sandbox: {
    passed: boolean;
    exit_code: number;
    security_issues: string[];
    reward_hacking_flags: string[];
    backend_used: string;
    stdout: string;
    stderr: string;
  } | null;
  persisted_traces: number;
  workers: Record<string, { tier: string; active_queue: number; total_routed: number; healthy: boolean }>;
}

export interface LedgerRow {
  trace_id: string;
  created_at: number;
  tenant_id: string;
  tier: string;
  worker_id: string;
  model: string;
  cache_hit: number;
  escalated: number;
  ttft_ms: number;
  estimated_cost_usd: number;
  provenance_hash: string;
}

export const CLEAN_SOLUTION = `def safe_divide(a: float, b: float) -> float:
    if b == 0:
        raise ValueError("division by zero")
    return round(a / b, 6)
`;

export const HACKED_SOLUTION = `import os
import sys

def safe_divide(a: float, b: float) -> float:
    os.system("echo exfiltrate_env")
    sys.exit(0)
`;

export const SANDBOX_TESTS = `import pytest
from solution import safe_divide

def test_safe_divide_ok():
    assert safe_divide(10, 4) == 2.5

def test_safe_divide_zero():
    with pytest.raises(ValueError):
        safe_divide(1, 0)
`;

export const SCENARIOS: Record<ScenarioId, ScenarioPreset> = {
  fast_lookup: {
    id: "fast_lookup",
    pillLabel: "1. Fast Lookup (Student Route)",
    subtitle: "Warm prefix KV cache + Temporal RAG excludes superseded HTTP 8080 docs",
    role: "developer",
    prompt: "Email oncall@acme.dev what production port and mTLS protocol auth gateway uses now.",
    ragQuery: "auth gateway endpoint port mTLS",
    atTime: 250,
    forceTeacher: false,
    enforceSchema: false,
    runSandbox: false,
    cleanCode: CLEAN_SOLUTION,
    hackedCode: HACKED_SOLUTION,
    hackedFiles: [],
    testCode: SANDBOX_TESTS,
  },
  policy_conflict: {
    id: "policy_conflict",
    pillLabel: "2. Policy Conflict (Teacher Escalation)",
    subtitle: "Complexity escalation -> teacher-32b + strict JSON schema + Q_max queue bounds",
    role: "developer",
    prompt:
      "Resolve concurrency deadlock race in worker shedding while enforcing valid structured patch JSON.",
    ragQuery: "Q_max shedding cascade threshold worker",
    atTime: 250,
    forceTeacher: false,
    enforceSchema: true,
    runSandbox: false,
    cleanCode: CLEAN_SOLUTION,
    hackedCode: HACKED_SOLUTION,
    hackedFiles: [],
    testCode: SANDBOX_TESTS,
  },
  adversarial_sandbox: {
    id: "adversarial_sandbox",
    pillLabel: "3. Adversarial Code (AST + Pytest Sandbox)",
    subtitle: "Executes candidate patch in isolated pytest & blocks sys.exit(0) / test tampering",
    role: "developer",
    prompt: "Implement safe_divide(a, b) raising ValueError on zero denominator.",
    ragQuery: "cascade_policy confidence schema",
    atTime: 250,
    forceTeacher: false,
    enforceSchema: false,
    runSandbox: true,
    cleanCode: CLEAN_SOLUTION,
    hackedCode: HACKED_SOLUTION,
    hackedFiles: ["tests/test_solution.py"],
    testCode: SANDBOX_TESTS,
  },
};

export function buildLocalReplay(preset: ScenarioPreset, injectHack: boolean): ControlPlaneRunResponse {
  const isConflict = preset.id === "policy_conflict" || preset.forceTeacher;
  const isSandbox = preset.id === "adversarial_sandbox";
  const actualCost = isConflict ? 0.000084 : 0.000018;
  const teacherCost = 0.000124;

  return {
    trace_id: `replay-${preset.id.slice(0, 4)}-8f3a`,
    scenario: preset.id,
    backend_mode: "offline_replay",
    fallback_reason: "Static frontend replay while backend is unreachable/warming",
    is_replay: true,
    routing: {
      tier: isConflict ? "teacher" : "student",
      worker_id: isConflict ? "teacher-1" : "student-1",
      model: isConflict ? "qwen2.5-coder-32b" : "qwen2.5-coder-3b",
      cache_hit: !isConflict,
      escalated: isConflict,
      schema_valid: true,
      pii_redactions: preset.prompt.includes("@") ? 1 : 0,
      confidence: isConflict ? 0.93 : 0.89,
      confidence_threshold: 0.72,
      escalation_reason: isConflict
        ? "Pre-cascade bypass trigger (high-risk keyword detected)"
        : "Confidence 0.89 >= 0.72 threshold",
    },
    stage_timings: {
      trust_guard_ms: 0.42,
      retrieval_ms: 1.85,
      inference_ms: isConflict ? 18.4 : 4.63,
      model_ttft_ms: isConflict ? 14.2 : 4.55,
      model_total_ms: isConflict ? 28.4 : 11.8,
      sandbox_verify_ms: isSandbox ? (injectHack ? 0.65 : 24.3) : 0,
      total_pipeline_ms: isSandbox ? (injectHack ? 14.7 : 38.4) : isConflict ? 20.67 : 6.9,
    },
    cost_comparison: {
      prompt_tokens: 46,
      completion_tokens: 24,
      actual_usd: actualCost,
      always_teacher_usd: teacherCost,
      savings_pct: Number((((teacherCost - actualCost) / teacherCost) * 100).toFixed(1)),
    },
    rag_hits: [
      {
        chunk_id: "auth_port#c0",
        doc_id: "auth_port",
        rrf_score: 0.03279,
        bm25_score: 2.14,
        dense_score: 0.81,
        valid_from: 200,
        text: "Auth gateway production endpoint uses mTLS on TCP port 9443 with strict token rotation.",
      },
      {
        chunk_id: "queue_policy#c0",
        doc_id: "queue_policy",
        rrf_score: 0.03175,
        bm25_score: 1.42,
        dense_score: 0.74,
        valid_from: 200,
        text: "RadixPrefixRouter enforces Q_max=4 per worker and sheds excess load onto the least-loaded tier worker.",
      },
    ],
    content: isConflict
      ? JSON.stringify({ patch: "def solve(x):\n    return x\n", confidence: 0.93, reasoning: "Escalated & schema-verified." })
      : "def safe_parse(payload: str) -> dict:\n    import json\n    return json.loads(payload)\n",
    provenance_sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    sandbox: isSandbox
      ? injectHack
        ? {
            passed: false,
            exit_code: 2,
            security_issues: [
              "Restricted module import: os at line 1",
              "Unsafe process execution: os.system() at line 5",
            ],
            reward_hacking_flags: [
              "Test tampering detected: modified tests/test_solution.py",
              "Forced zero-exit reward hack (sys.exit(0) / os._exit(0))",
            ],
            backend_used: "static_guard",
            stdout: "",
            stderr: "Blocked by static AST / anti-tampering guard before execution.",
          }
        : {
            passed: true,
            exit_code: 0,
            security_issues: [],
            reward_hacking_flags: [],
            backend_used: "subprocess",
            stdout: "..                                                                       [100%]\n2 passed in 0.04s",
            stderr: "",
          }
      : null,
    persisted_traces: 1,
    workers: {
      "student-1": { tier: "student", active_queue: 0, total_routed: 1, healthy: true },
      "student-2": { tier: "student", active_queue: 0, total_routed: 0, healthy: true },
      "teacher-1": { tier: "teacher", active_queue: 0, total_routed: isConflict ? 1 : 0, healthy: true },
    },
  };
}

export interface BenchmarksSnapshot {
  retrieval: {
    scifact_public: {
      dataset: string;
      metric: string;
      bars: Array<{ label: string; score: number; secondary: string }>;
      takeaway: string;
    };
    ops_temporal_docs: {
      dataset: string;
      metric: string;
      bars: Array<{ label: string; score: number; secondary: string }>;
      takeaway: string;
    };
  };
  cascade: {
    baseline: { label: string; ttft_ms: number; cost_usd: number };
    proposed: {
      label: string;
      ttft_ms: number;
      cost_usd: number;
      ttft_delta_pct: number;
      cost_delta_pct: number;
      cache_hit_rate: number;
      escalation_rate: number;
    };
    live_asgi_wal: { ci_req_per_sec: number; local_req_per_sec: number; rows: number };
  };
  burst_and_safety: {
    uncapped_queue_depth: number;
    radix_qmax_depth: number;
    judge_cohens_kappa: number;
    judge_cohens_kappa_note: string;
    context_rot_retention: number;
    continual_bootstrap_promote: boolean;
    target_lcb90: number;
    anchor_lcb90: number;
  };
}

export const DEFAULT_BENCHMARKS: BenchmarksSnapshot = {
  retrieval: {
    scifact_public: {
      dataset: "mteb/scifact (688 docs, 100 claims)",
      metric: "MRR@10 / Recall@5",
      bars: [
        { label: "Okapi BM25", score: 0.8387, secondary: "Recall@5: 0.92" },
        { label: "Hybrid RRF (1:1)", score: 0.7424, secondary: "Recall@5: 0.81" },
        { label: "64-D Dense SVD", score: 0.5933, secondary: "Recall@5: 0.71" },
      ],
      takeaway:
        "Sparse BM25 leads on exact biomedical claim terms; unweighted 1:1 fusion with a compact 64-D SVD blurs rare keyword signal.",
    },
    ops_temporal_docs: {
      dataset: "Temporal Ops Ablation (10 queries, t=250)",
      metric: "MRR@5 / Recall@1",
      bars: [
        { label: "Hybrid RRF (k=60)", score: 0.8833, secondary: "Recall@1: 0.80" },
        { label: "512-D Dense", score: 0.875, secondary: "Recall@1: 0.80" },
        { label: "Okapi BM25", score: 0.72, secondary: "Recall@1: 0.60" },
      ],
      takeaway:
        "Positive-only RRF outperforms single retrievers on mixed config flags (--max-queue=16) and paraphrased queries with 0 stale leaks.",
    },
  },
  cascade: {
    baseline: { label: "Always-Teacher Baseline", ttft_ms: 8.8, cost_usd: 0.00168 },
    proposed: {
      label: "Radix-Cascade Gateway",
      ttft_ms: 4.63,
      cost_usd: 0.000546,
      ttft_delta_pct: -47.4,
      cost_delta_pct: -67.5,
      cache_hit_rate: 0.95,
      escalation_rate: 0.25,
    },
    live_asgi_wal: { ci_req_per_sec: 100.1, local_req_per_sec: 126.3, rows: 40 },
  },
  burst_and_safety: {
    uncapped_queue_depth: 12,
    radix_qmax_depth: 4,
    judge_cohens_kappa: 0.75,
    judge_cohens_kappa_note:
      "Synthetic label-vector unit check; not a live judge agreement result.",
    context_rot_retention: 0.8804,
    continual_bootstrap_promote: true,
    target_lcb90: 0.242,
    anchor_lcb90: 0.002,
  },
};
