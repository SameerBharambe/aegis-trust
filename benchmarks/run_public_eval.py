"""Public IR benchmark evaluation for AegisTrust HybridRAGPipeline on BeIR SciFact (mteb/scifact)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aegis_trust.memory_engine.hybrid_rag import HybridRAGPipeline, TfidfSvdEmbedder


def _rank_mode(
    rag: HybridRAGPipeline, namespace: str, query: str, at_time: float, mode: str, top_k: int = 10
) -> list[str]:
    hits = rag.retrieve(namespace, query, top_k=200, at_time=at_time)
    if mode == "bm25":
        hits.sort(key=lambda h: (h.bm25_score, h.doc_id), reverse=True)
    elif mode == "dense":
        hits.sort(key=lambda h: (h.dense_score, h.doc_id), reverse=True)
    else:
        hits.sort(key=lambda h: (h.rrf_score, h.doc_id), reverse=True)
    out: list[str] = []
    for h in hits:
        if h.doc_id not in out:
            out.append(h.doc_id)
        if len(out) >= top_k:
            break
    return out


def run_scifact_eval(max_docs: int = 600, max_queries: int = 100) -> dict[str, object]:
    """Evaluates BM25 vs TfidfSvd Dense vs Hybrid RRF on public mteb/scifact."""
    from datasets import load_dataset

    corpus_ds = load_dataset("mteb/scifact", "corpus", split="corpus")
    queries_ds = load_dataset("mteb/scifact", "queries", split="queries")
    qrels_ds = load_dataset("mteb/scifact", "default", split="test")

    query_map = {str(row["_id"]): str(row["text"]) for row in queries_ds}
    qrels: dict[str, set[str]] = {}
    for row in qrels_ds:
        if float(row.get("score", 1.0)) <= 0:
            continue
        qid = str(row["query-id"])
        qrels.setdefault(qid, set()).add(str(row["corpus-id"]))

    # Ensure all positive docs for selected queries are included alongside distractors.
    selected_qids = [qid for qid in qrels if qid in query_map][:max_queries]
    required_cids = {cid for qid in selected_qids for cid in qrels[qid]}

    docs: dict[str, str] = {}
    for row in corpus_ds:
        cid = str(row["_id"])
        txt = f"{row.get('title', '')} {row.get('text', '')}".strip()
        if cid in required_cids or len(docs) < max_docs:
            docs[cid] = txt
        if len(docs) >= max_docs and required_cids.issubset(docs):
            break

    svd = TfidfSvdEmbedder(dim=64).fit(list(docs.values()))
    rag = HybridRAGPipeline(chunk_words=180, chunk_overlap=20, rrf_k=60, embedder=svd)
    for cid, txt in docs.items():
        rag.ingest_document("scifact", cid, txt, ts=100.0)

    metrics: dict[str, dict[str, float]] = {}
    for mode in ("bm25", "dense", "hybrid_rrf"):
        rr_sum = 0.0
        recall5_sum = 0.0
        for qid in selected_qids:
            ranked = _rank_mode(rag, "scifact", query_map[qid], at_time=200.0, mode=mode, top_k=10)
            rel = qrels[qid]
            if any(doc in rel for doc in ranked[:5]):
                recall5_sum += 1.0
            for rank, doc in enumerate(ranked, start=1):
                if doc in rel:
                    rr_sum += 1.0 / rank
                    break
        n = max(1, len(selected_qids))
        metrics[mode] = {
            "mrr_10": round(rr_sum / n, 4),
            "recall_5": round(recall5_sum / n, 4),
        }

    return {
        "dataset": "mteb/scifact",
        "docs_indexed": len(docs),
        "queries_evaluated": len(selected_qids),
        "bm25": metrics["bm25"],
        "dense_svd": metrics["dense"],
        "hybrid_rrf": metrics["hybrid_rrf"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-docs", type=int, default=600)
    parser.add_argument("--max-queries", type=int, default=100)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    res = run_scifact_eval(max_docs=args.max_docs, max_queries=args.max_queries)
    print(json.dumps(res, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
