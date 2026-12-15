"""Reproducible Hybrid RAG Ablation: BM25-only vs Dense-only vs Hybrid RRF + Temporal Filter."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aegis_trust.memory_engine.hybrid_rag import HybridRAGPipeline


def _rank_single_mode(
    rag: HybridRAGPipeline, namespace: str, query: str, at_time: float, mode: str, top_k: int = 1
) -> list[str]:
    hits = rag.retrieve(namespace, query, top_k=50, at_time=at_time)
    # Break score ties explicitly by doc_id so Timsort does not inherit RRF ordering.
    if mode == "bm25":
        hits.sort(key=lambda h: (h.bm25_score, h.doc_id), reverse=True)
    elif mode == "dense":
        hits.sort(key=lambda h: (h.dense_score, h.doc_id), reverse=True)
    else:
        hits.sort(key=lambda h: (h.rrf_score, h.doc_id), reverse=True)
    return [h.doc_id for h in hits[:top_k]]


def main() -> None:
    rag = HybridRAGPipeline(chunk_words=40, chunk_overlap=10, rrf_k=60)
    docs = [
        ("auth_port", "Auth gateway legacy staging endpoint listened on HTTP port 8080.", 100.0),
        ("auth_port", "Auth gateway production endpoint uses mTLS on TCP port 9443.", 200.0),
        (
            "kv_cache",
            "Paged prefix tree router preserves shared system KV blocks via Q_max load shedding.",
            200.0,
        ),
        (
            "judge_eval",
            "Dual-order swapped pairwise judge calibrates Cohen kappa against human verdicts.",
            200.0,
        ),
        (
            "sandbox_sast",
            "Isolated container sandbox detects AST vulnerabilities and exit code spoofing.",
            200.0,
        ),
        (
            "rl_gate",
            "Stratified replay flywheel gates LoRA adapters via paired bootstrap confidence bounds.",
            200.0,
        ),
        (
            "otel_obs",
            "OpenTelemetry spans and Prometheus histograms export TTFT P50 P95 and inter-token latency.",
            200.0,
        ),
        (
            "pii_guard",
            "Pre-execution TrustPolicyGuard redacts secrets and signs SHA256 provenance manifests.",
            200.0,
        ),
        (
            "dml_causal",
            "Orthogonalized Double ML estimates CATE uplift with Placebo and subset refutations.",
            200.0,
        ),
        (
            "spsc_ring",
            "Wait-free C++20 SPSC ring buffer avoids false sharing via 64-byte cache-line alignment.",
            200.0,
        ),
    ]
    for doc_id, text, ts in docs:
        rag.ingest_document("corp", doc_id, text, ts=ts)

    # Mix exact technical identifiers + inflected/morphological queries across 10 docs at Recall@1.
    eval_queries = [
        ("TCP 9443", {"auth_port"}),
        ("Q_max", {"kv_cache"}),
        ("swapping pairwise ordering", {"judge_eval"}),
        ("isolating vulnerable spoofed exits", {"sandbox_sast"}),
        ("bootstrapping LoRA promotions", {"rl_gate"}),
        ("exporting telemetry latencies", {"otel_obs"}),
        ("redacting credential signatures", {"pii_guard"}),
        ("orthogonally refuting placebo uplifts", {"dml_causal"}),
        ("64-byte lock-free buffer", {"spsc_ring"}),
        ("mTLS authentication endpoint", {"auth_port"}),
    ]

    for mode in ("bm25", "dense", "hybrid_rrf"):
        got_lists = [
            _rank_single_mode(rag, "corp", q, at_time=250.0, mode=mode, top_k=1)
            for q, _ in eval_queries
        ]
        rels = [rel for _, rel in eval_queries]
        metrics = rag.evaluate_retrieval(got_lists, rels)
        mrr_full = rag.evaluate_retrieval(
            [
                _rank_single_mode(rag, "corp", q, at_time=250.0, mode=mode, top_k=5)
                for q, _ in eval_queries
            ],
            rels,
        )
        print(
            f"RAG Mode={mode:<10} | Recall@1={metrics.recall_at_k:.4f} | MRR@5={mrr_full.mrr:.4f}"
        )


if __name__ == "__main__":
    main()
