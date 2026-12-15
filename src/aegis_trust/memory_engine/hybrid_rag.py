"""Hybrid Retrieval-Augmented Generation (BM25 + Dense Embeddings + RRF + Temporal Filter)."""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

_WORD_RE = re.compile(r"[a-zA-Z0-9_]{2,}")


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _WORD_RE.findall(text)]


class EmbeddingProvider(Protocol):
    """Protocol for dense text embedders used by HybridRAGPipeline."""

    def embed(self, text: str) -> np.ndarray: ...


class HashedDenseEmbedder:
    """Deterministic local dense embedder using signed token + bigram feature hashing.

    Provides zero-dependency semantic/subword vector similarity in offline environments
    and can be swapped for any OpenAI-compatible or sentence-transformer embedder via
    the ``EmbeddingProvider`` protocol.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float64)
        tokens = _tokenize(text)
        weighted_feats: list[tuple[str, float]] = [(tok, 2.0) for tok in tokens]
        weighted_feats.extend((f"{tokens[i]}_{tokens[i + 1]}", 1.5) for i in range(len(tokens) - 1))
        # Character 4-grams bridge morphological variants cleanly in high-dimensional hash space.
        for tok in tokens:
            if len(tok) >= 4:
                weighted_feats.extend((tok[j : j + 4], 1.0) for j in range(len(tok) - 3))
        for feat, weight in weighted_feats:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else vec


class TfidfSvdEmbedder:
    """Corpus-fit Latent Semantic Analysis (TF-IDF + truncated SVD) dense embedder."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = max(2, dim)
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None
        self._proj: np.ndarray | None = None

    def fit(self, documents: Sequence[str]) -> TfidfSvdEmbedder:
        tokenized = [_tokenize(doc) for doc in documents]
        vocab: dict[str, int] = {}
        df: Counter[str] = Counter()
        for toks in tokenized:
            for tok in set(toks):
                if tok not in vocab:
                    vocab[tok] = len(vocab)
                df[tok] += 1
        if not vocab:
            self._vocab = {}
            return self

        n_docs = len(tokenized)
        n_terms = len(vocab)
        idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df[t])) + 1.0 for t in vocab],
            dtype=np.float64,
        )
        mat = np.zeros((n_docs, n_terms), dtype=np.float64)
        for row_idx, toks in enumerate(tokenized):
            counts = Counter(toks)
            for tok, cnt in counts.items():
                col = vocab[tok]
                mat[row_idx, col] = (1.0 + math.log(cnt)) * idf[col]

        # SVD on term-document transpose yields semantic basis vectors in R^(n_terms x k).
        _, _, vt = np.linalg.svd(mat, full_matrices=False)
        k = min(self.dim, vt.shape[0])
        self._vocab = vocab
        self._idf = idf
        self._proj = vt[:k].T  # (n_terms, k)
        return self

    def embed(self, text: str) -> np.ndarray:
        if not self._vocab or self._idf is None or self._proj is None:
            return np.zeros(self.dim, dtype=np.float64)
        vec = np.zeros(len(self._vocab), dtype=np.float64)
        counts = Counter(_tokenize(text))
        for tok, cnt in counts.items():
            idx = self._vocab.get(tok)
            if idx is not None:
                vec[idx] = (1.0 + math.log(cnt)) * self._idf[idx]
        dense = vec @ self._proj
        if len(dense) < self.dim:
            dense = np.pad(dense, (0, self.dim - len(dense)))
        norm = float(np.linalg.norm(dense))
        return dense / norm if norm > 1e-12 else dense


@dataclass
class RAGChunk:
    doc_id: str
    chunk_id: str
    namespace: str
    text: str
    valid_from: float
    valid_to: float | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    def is_valid_at(self, ts: float) -> bool:
        if ts < self.valid_from:
            return False
        return not (self.valid_to is not None and ts >= self.valid_to)


@dataclass(frozen=True)
class RAGHit:
    chunk_id: str
    doc_id: str
    text: str
    rrf_score: float
    bm25_score: float
    dense_score: float
    valid_from: float


@dataclass(frozen=True)
class RAGEvalMetrics:
    recall_at_k: float
    mrr: float
    faithfulness: float


class HybridRAGPipeline:
    """Production Hybrid RAG combining Okapi BM25, dense cosine retrieval, RRF, and temporal validity."""

    def __init__(
        self,
        embedder: EmbeddingProvider | None = None,
        chunk_words: int = 80,
        chunk_overlap: int = 20,
        rrf_k: int = 60,
    ) -> None:
        self.embedder = embedder or HashedDenseEmbedder()
        self.chunk_words = max(16, chunk_words)
        self.chunk_overlap = min(chunk_overlap, self.chunk_words // 2)
        self.rrf_k = max(1, rrf_k)
        self._chunks: list[RAGChunk] = []
        self._tokens: list[list[str]] = []
        self._vectors: list[np.ndarray] = []
        self._lock = threading.RLock()

    def _chunk_text(self, text: str) -> list[str]:
        words = text.split()
        if not words:
            return []
        if len(words) <= self.chunk_words:
            return [" ".join(words)]
        step = max(1, self.chunk_words - self.chunk_overlap)
        chunks: list[str] = []
        for start in range(0, len(words), step):
            piece = words[start : start + self.chunk_words]
            if piece:
                chunks.append(" ".join(piece))
            if start + self.chunk_words >= len(words):
                break
        return chunks

    def ingest_document(
        self,
        namespace: str,
        doc_id: str,
        text: str,
        ts: float | None = None,
        supersede_doc: bool = True,
        metadata: dict[str, str] | None = None,
    ) -> list[RAGChunk]:
        now = ts if ts is not None else time.time()
        pieces = self._chunk_text(text)
        created: list[RAGChunk] = []
        with self._lock:
            if supersede_doc:
                for chunk in self._chunks:
                    if (
                        chunk.namespace == namespace
                        and chunk.doc_id == doc_id
                        and chunk.valid_to is None
                    ):
                        chunk.valid_to = now

            for idx, piece in enumerate(pieces):
                chunk_id = f"{doc_id}#c{idx}"
                chunk = RAGChunk(
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    namespace=namespace,
                    text=piece,
                    valid_from=now,
                    valid_to=None,
                    metadata=dict(metadata or {}),
                )
                self._chunks.append(chunk)
                self._tokens.append(_tokenize(piece))
                self._vectors.append(self.embedder.embed(piece))
                created.append(chunk)
        return created

    def retrieve(
        self,
        namespace: str,
        query: str,
        top_k: int = 5,
        at_time: float | None = None,
    ) -> list[RAGHit]:
        ts = at_time if at_time is not None else time.time()
        q_tokens = _tokenize(query)
        q_vec = self.embedder.embed(query)

        with self._lock:
            active_indices = [
                i
                for i, c in enumerate(self._chunks)
                if c.namespace == namespace and c.is_valid_at(ts)
            ]
            if not active_indices:
                return []

            # Compute Okapi BM25 scores over active corpus slice.
            n_docs = len(active_indices)
            df: Counter[str] = Counter()
            lengths: list[int] = []
            for idx in active_indices:
                toks = self._tokens[idx]
                lengths.append(len(toks))
                df.update(set(toks))
            avgdl = max(1.0, sum(lengths) / n_docs)

            k1, b = 1.5, 0.75
            bm25_scores: dict[int, float] = {}
            dense_scores: dict[int, float] = {}
            for pos, idx in enumerate(active_indices):
                toks = self._tokens[idx]
                tf = Counter(toks)
                dl = lengths[pos]
                bm = 0.0
                for term in q_tokens:
                    if term not in tf:
                        continue
                    idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                    freq = tf[term]
                    denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
                    bm += idf * (freq * (k1 + 1.0) / max(1e-9, denom))
                bm25_scores[idx] = bm
                dense_scores[idx] = float(np.dot(q_vec, self._vectors[idx]))

            bm25_ranked = sorted(active_indices, key=lambda i: bm25_scores[i], reverse=True)
            dense_ranked = sorted(active_indices, key=lambda i: dense_scores[i], reverse=True)

            rrf_scores: dict[int, float] = {i: 0.0 for i in active_indices}
            for rank, idx in enumerate(bm25_ranked, start=1):
                if bm25_scores[idx] > 0.0:
                    rrf_scores[idx] += 1.0 / (self.rrf_k + rank)
            for rank, idx in enumerate(dense_ranked, start=1):
                if dense_scores[idx] > 0.0:
                    rrf_scores[idx] += 1.0 / (self.rrf_k + rank)

            fused = sorted(active_indices, key=lambda i: rrf_scores[i], reverse=True)[:top_k]
            return [
                RAGHit(
                    chunk_id=self._chunks[i].chunk_id,
                    doc_id=self._chunks[i].doc_id,
                    text=self._chunks[i].text,
                    rrf_score=round(rrf_scores[i], 6),
                    bm25_score=round(bm25_scores[i], 4),
                    dense_score=round(dense_scores[i], 4),
                    valid_from=self._chunks[i].valid_from,
                )
                for i in fused
            ]

    @staticmethod
    def build_grounded_context(hits: Sequence[RAGHit]) -> str:
        """Formats retrieved chunks with explicit provenance citation tags."""
        return "\n".join(f"[{h.chunk_id}] {h.text}" for h in hits)

    @staticmethod
    def score_faithfulness(answer: str, hits: Sequence[RAGHit]) -> float:
        """Measures fraction of informative answer tokens grounded in retrieved evidence."""
        ans_tokens = set(_tokenize(answer))
        if not ans_tokens or not hits:
            return 0.0
        ctx_tokens: set[str] = set()
        for hit in hits:
            ctx_tokens.update(_tokenize(hit.text))
        return round(len(ans_tokens & ctx_tokens) / len(ans_tokens), 4)

    @staticmethod
    def evaluate_retrieval(
        retrieved_doc_ids: Sequence[Sequence[str]],
        relevant_doc_ids: Sequence[set[str]],
        answers: Sequence[str] | None = None,
        hits_per_query: Sequence[Sequence[RAGHit]] | None = None,
    ) -> RAGEvalMetrics:
        """Computes Recall@K, Mean Reciprocal Rank (MRR), and mean Faithfulness."""
        if len(retrieved_doc_ids) != len(relevant_doc_ids) or not retrieved_doc_ids:
            raise ValueError("Retrieved and relevant sequences must be non-empty and equal length")

        recalls: list[float] = []
        rrs: list[float] = []
        for got, rel in zip(retrieved_doc_ids, relevant_doc_ids, strict=True):
            hit_set = set(got) & rel
            recalls.append(len(hit_set) / max(1, len(rel)))
            rr = 0.0
            for rank, doc_id in enumerate(got, start=1):
                if doc_id in rel:
                    rr = 1.0 / rank
                    break
            rrs.append(rr)

        faith = 0.0
        if answers and hits_per_query:
            scores = [
                HybridRAGPipeline.score_faithfulness(ans, hits)
                for ans, hits in zip(answers, hits_per_query, strict=True)
            ]
            faith = sum(scores) / max(1, len(scores))

        return RAGEvalMetrics(
            recall_at_k=round(sum(recalls) / len(recalls), 4),
            mrr=round(sum(rrs) / len(rrs), 4),
            faithfulness=round(faith, 4),
        )
