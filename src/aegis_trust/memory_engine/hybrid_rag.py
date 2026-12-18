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
from typing import Any, Protocol

import numpy as np

from .document_sandbox import extract_document_isolated
from .documents import ExtractedDocument, extract_document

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


_TRUST_ORDER = {
    "untrusted_upload": 0,
    "signed_external": 1,
    "verified_internal": 2,
}


@dataclass
class RAGChunk:
    doc_id: str
    chunk_id: str
    namespace: str
    text: str
    valid_from: float
    valid_to: float | None = None
    created_at: float | None = None
    supersedes_id: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def valid_at(self) -> float:
        return self.valid_from

    @property
    def invalid_at(self) -> float | None:
        return self.valid_to

    def is_valid_at(self, ts: float) -> bool:
        created = self.created_at if self.created_at is not None else self.valid_from
        if ts < created or ts < self.valid_from:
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
    valid_to: float | None = None
    created_at: float | None = None
    supersedes_id: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def valid_at(self) -> float:
        return self.valid_from

    @property
    def invalid_at(self) -> float | None:
        return self.valid_to


@dataclass
class PromptPart:
    role: str
    content: str
    priority: float = 0.5
    tokens_est: int = 0
    pinned: bool = False
    expired: bool = False
    score: float = 0.0
    timestamp: float | None = None

    def __post_init__(self) -> None:
        if self.tokens_est <= 0:
            self.tokens_est = max(1, len(self.content.split())) if self.content else 0


@dataclass
class AssembledPrompt:
    text: str
    parts: list[PromptPart]
    dropped_parts: list[PromptPart]
    token_count: int
    dropped_count: int


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split())) if text.strip() else 0


class PromptAssembler:
    """Prefix-stable prompt assembly with deterministic token-budget pruning.

    Static system instructions and pinned policies are ordered first so repeated calls share
    the same upstream prefix. Dynamic retrieved chunks, episodic turns, timestamps, and the
    user query come last. The trimmer drops expired and lowest-priority episodic turns first,
    then lowest-scoring retrieved chunks, and never drops system or pinned policies.
    """

    def __init__(
        self,
        system_instructions: str = "",
        pinned_policies: Sequence[str] = (),
        retrieved_chunks: Sequence[RAGHit | str] = (),
        episodic_turns: Sequence[dict[str, Any] | str] = (),
        user_query: str = "",
        as_of_timestamp: float | None = None,
        token_budget: int = 2048,
    ) -> None:
        self.system_instructions = system_instructions
        self.pinned_policies = list(pinned_policies)
        self.retrieved_chunks = list(retrieved_chunks)
        self.episodic_turns = list(episodic_turns)
        self.user_query = user_query
        self.as_of_timestamp = as_of_timestamp
        self.token_budget = max(0, int(token_budget))

    def assemble(self) -> AssembledPrompt:
        parts: list[PromptPart] = []
        if self.system_instructions.strip():
            parts.append(
                PromptPart(
                    role="system",
                    content=self.system_instructions.strip(),
                    priority=1.0,
                    pinned=True,
                )
            )
        for policy in self.pinned_policies:
            if policy and policy.strip():
                parts.append(
                    PromptPart(
                        role="pinned_policy",
                        content=policy.strip(),
                        priority=1.0,
                        pinned=True,
                    )
                )
        for item in self.retrieved_chunks:
            if isinstance(item, RAGHit):
                content = f"[{item.chunk_id}] {item.text}"
                score = float(item.rrf_score)
            else:
                content = str(item)
                score = 0.5
            if content.strip():
                parts.append(
                    PromptPart(
                        role="retrieved",
                        content=content.strip(),
                        priority=0.5 + max(0.0, min(1.0, score)),
                        score=score,
                    )
                )
        for turn in self.episodic_turns:
            if isinstance(turn, dict):
                content = str(turn.get("content", ""))
                timestamp = turn.get("timestamp")
                expires_at = turn.get("expires_at")
                expired = bool(turn.get("expired", False))
                if (
                    not expired
                    and expires_at is not None
                    and self.as_of_timestamp is not None
                    and float(expires_at) <= float(self.as_of_timestamp)
                ):
                    expired = True
                score = float(turn.get("score", 0.0))
                priority = float(turn.get("priority", 0.2 + min(0.1, max(0.0, score) * 0.1)))
            else:
                content = str(turn)
                timestamp = self.as_of_timestamp if self.as_of_timestamp is not None else None
                expires_at = None
                expired = False
                score = 0.0
                priority = 0.2
            if content.strip():
                parts.append(
                    PromptPart(
                        role="episodic",
                        content=content.strip(),
                        priority=0.0 if expired else priority,
                        expired=expired,
                        score=score,
                        timestamp=float(timestamp) if timestamp is not None else None,
                    )
                )
        if self.as_of_timestamp is not None:
            parts.append(
                PromptPart(
                    role="timestamp",
                    content=f"[as_of_timestamp={self.as_of_timestamp}]",
                    priority=0.95,
                    timestamp=self.as_of_timestamp,
                )
            )
        if self.user_query.strip():
            parts.append(
                PromptPart(
                    role="user",
                    content=self.user_query.strip(),
                    priority=1.0,
                    pinned=True,
                )
            )

        kept: list[PromptPart] = []
        dropped: list[PromptPart] = []
        for part in parts:
            if part.expired and not part.pinned:
                dropped.append(part)
            else:
                kept.append(part)

        total = sum(part.tokens_est for part in kept)
        while total > self.token_budget:
            candidates = [(index, part) for index, part in enumerate(kept) if not part.pinned]
            if not candidates:
                break
            drop_index, drop_part = min(candidates, key=lambda item: (item[1].priority, -item[0]))
            kept.pop(drop_index)
            dropped.append(drop_part)
            total -= drop_part.tokens_est

        text = "\n\n".join(part.content for part in kept)
        return AssembledPrompt(
            text=text,
            parts=kept,
            dropped_parts=dropped,
            token_count=total,
            dropped_count=len(dropped),
        )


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
        self.last_conflicts: list[dict[str, Any]] = []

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

    def _supersede_doc(self, namespace: str, doc_id: str, now: float) -> None:
        for chunk in self._chunks:
            if chunk.namespace == namespace and chunk.doc_id == doc_id and chunk.valid_to is None:
                chunk.valid_to = now
                chunk.metadata["valid_to"] = str(now)
                chunk.metadata["invalid_at"] = str(now)

    @staticmethod
    def _validate_trust_tier(trust_tier: str) -> str:
        if trust_tier not in _TRUST_ORDER:
            raise ValueError(
                f"Invalid trust_tier {trust_tier!r}; expected one of {sorted(_TRUST_ORDER)}"
            )
        return trust_tier

    def find_conflicts(
        self,
        namespace: str,
        doc_id: str,
        topic_key: str | None = None,
        valid_from: float = 0.0,
        valid_to: float | None = None,
        exclude_chunk_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Finds overlapping active validity windows for the same doc_id or topic_key."""
        excluded = exclude_chunk_ids or set()
        new_end = float("inf") if valid_to is None else float(valid_to)
        conflicts: list[dict[str, Any]] = []
        with self._lock:
            for chunk in self._chunks:
                if chunk.namespace != namespace or chunk.chunk_id in excluded:
                    continue
                same_doc = chunk.doc_id == doc_id
                same_topic = bool(topic_key) and chunk.metadata.get("topic_key") == topic_key
                if not (same_doc or same_topic):
                    continue
                old_start = float(chunk.valid_from)
                old_end = float("inf") if chunk.valid_to is None else float(chunk.valid_to)
                if max(old_start, float(valid_from)) < min(old_end, new_end):
                    conflicts.append(
                        {
                            "chunk_id": chunk.chunk_id,
                            "doc_id": chunk.doc_id,
                            "valid_from": chunk.valid_from,
                            "valid_to": chunk.valid_to,
                            "topic_key": chunk.metadata.get("topic_key", ""),
                        }
                    )
        return sorted(conflicts, key=lambda item: item["chunk_id"])

    @staticmethod
    def _chunk_metadata(
        metadata: dict[str, str] | None,
        doc_id: str,
        now: float,
        page_number: int | None = None,
        *,
        valid_to: float | None = None,
        created_at: float | None = None,
        supersedes_id: str | None = None,
        topic_key: str | None = None,
        trust_tier: str = "untrusted_upload",
        provenance_manifest_present: bool | None = None,
        conflict: bool = False,
        conflicting_chunk_ids: Sequence[str] = (),
    ) -> dict[str, str]:
        merged = dict(metadata or {})
        valid_to_text = "" if valid_to is None else str(valid_to)
        created_text = str(now if created_at is None else created_at)
        merged.update(
            {
                "doc_id": doc_id,
                "valid_from": str(now),
                "valid_to": valid_to_text,
                "valid_at": str(now),
                "invalid_at": valid_to_text,
                "created_at": created_text,
                "trust_tier": trust_tier,
                "conflict": "true" if conflict else "false",
            }
        )
        if page_number is not None:
            merged["page_number"] = str(page_number)
        if supersedes_id:
            merged["supersedes_id"] = str(supersedes_id)
        if topic_key:
            merged["topic_key"] = str(topic_key)
        if provenance_manifest_present is not None:
            merged["provenance_manifest_present"] = (
                "true" if provenance_manifest_present else "false"
            )
        if conflicting_chunk_ids:
            merged["conflicting_chunk_ids"] = ",".join(str(item) for item in conflicting_chunk_ids)
        else:
            merged.pop("conflicting_chunk_ids", None)
        return merged

    def ingest_document(
        self,
        namespace: str,
        doc_id: str,
        text: str,
        ts: float | None = None,
        supersede_doc: bool = True,
        metadata: dict[str, str] | None = None,
        *,
        valid_to: float | None = None,
        created_at: float | None = None,
        supersedes_id: str | None = None,
        topic_key: str | None = None,
        trust_tier: str = "untrusted_upload",
        provenance_manifest_present: bool | None = None,
    ) -> list[RAGChunk]:
        self._validate_trust_tier(trust_tier)
        now = ts if ts is not None else time.time()
        created = created_at if created_at is not None else now
        pieces = self._chunk_text(text)
        created_chunks: list[RAGChunk] = []
        with self._lock:
            if supersede_doc:
                self._supersede_doc(namespace, doc_id, now)
            conflicts = self.find_conflicts(
                namespace, doc_id, topic_key=topic_key, valid_from=now, valid_to=valid_to
            )
            self.last_conflicts = list(conflicts)
            conflict_ids = [item["chunk_id"] for item in conflicts]

            for idx, piece in enumerate(pieces):
                chunk_id = f"{doc_id}#c{idx}"
                chunk = RAGChunk(
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    namespace=namespace,
                    text=piece,
                    valid_from=now,
                    valid_to=valid_to,
                    created_at=created,
                    supersedes_id=supersedes_id,
                    metadata=self._chunk_metadata(
                        metadata,
                        doc_id,
                        now,
                        valid_to=valid_to,
                        created_at=created,
                        supersedes_id=supersedes_id,
                        topic_key=topic_key,
                        trust_tier=trust_tier,
                        provenance_manifest_present=provenance_manifest_present,
                        conflict=bool(conflicts),
                        conflicting_chunk_ids=conflict_ids,
                    ),
                )
                self._chunks.append(chunk)
                self._tokens.append(_tokenize(piece))
                self._vectors.append(self.embedder.embed(piece))
                created_chunks.append(chunk)
        return created_chunks

    def ingest_pages(
        self,
        namespace: str,
        doc_id: str,
        pages: Sequence[str],
        ts: float | None = None,
        supersede_doc: bool = True,
        metadata: dict[str, str] | None = None,
        *,
        valid_to: float | None = None,
        created_at: float | None = None,
        supersedes_id: str | None = None,
        topic_key: str | None = None,
        trust_tier: str = "untrusted_upload",
        provenance_manifest_present: bool | None = None,
    ) -> list[RAGChunk]:
        """Indexes page-bounded chunks with doc_id, page_number, and validity metadata."""
        self._validate_trust_tier(trust_tier)
        now = ts if ts is not None else time.time()
        created = created_at if created_at is not None else now
        created_chunks: list[RAGChunk] = []
        with self._lock:
            if supersede_doc:
                self._supersede_doc(namespace, doc_id, now)
            conflicts = self.find_conflicts(
                namespace, doc_id, topic_key=topic_key, valid_from=now, valid_to=valid_to
            )
            self.last_conflicts = list(conflicts)
            conflict_ids = [item["chunk_id"] for item in conflicts]
            for page_number, page_text in enumerate(pages, start=1):
                for local_idx, piece in enumerate(self._chunk_text(page_text)):
                    chunk_id = f"{doc_id}#p{page_number}#c{local_idx}"
                    chunk = RAGChunk(
                        doc_id=doc_id,
                        chunk_id=chunk_id,
                        namespace=namespace,
                        text=piece,
                        valid_from=now,
                        valid_to=valid_to,
                        created_at=created,
                        supersedes_id=supersedes_id,
                        metadata=self._chunk_metadata(
                            metadata,
                            doc_id,
                            now,
                            page_number,
                            valid_to=valid_to,
                            created_at=created,
                            supersedes_id=supersedes_id,
                            topic_key=topic_key,
                            trust_tier=trust_tier,
                            provenance_manifest_present=provenance_manifest_present,
                            conflict=bool(conflicts),
                            conflicting_chunk_ids=conflict_ids,
                        ),
                    )
                    self._chunks.append(chunk)
                    self._tokens.append(_tokenize(piece))
                    self._vectors.append(self.embedder.embed(piece))
                    created_chunks.append(chunk)
        return created_chunks

    def ingest_file(
        self,
        namespace: str,
        doc_id: str,
        filename: str,
        data: bytes,
        ts: float | None = None,
        supersede_doc: bool = True,
        metadata: dict[str, str] | None = None,
        isolate: bool = True,
        *,
        valid_to: float | None = None,
        created_at: float | None = None,
        supersedes_id: str | None = None,
        topic_key: str | None = None,
        trust_tier: str = "untrusted_upload",
        provenance_manifest_present: bool | None = None,
    ) -> tuple[ExtractedDocument, list[RAGChunk]]:
        """Extracts a supported document and indexes it with format/provenance metadata."""
        doc = (
            extract_document_isolated(filename, data)
            if isolate
            else extract_document(filename, data)
        )
        merged = dict(doc.metadata)
        for key, value in (metadata or {}).items():
            merged[str(key)] = str(value)
        if doc.pages:
            chunks = self.ingest_pages(
                namespace=namespace,
                doc_id=doc_id,
                pages=doc.pages,
                ts=ts,
                supersede_doc=supersede_doc,
                metadata=merged,
                valid_to=valid_to,
                created_at=created_at,
                supersedes_id=supersedes_id,
                topic_key=topic_key,
                trust_tier=trust_tier,
                provenance_manifest_present=provenance_manifest_present,
            )
        else:
            chunks = self.ingest_document(
                namespace=namespace,
                doc_id=doc_id,
                text=doc.text,
                ts=ts,
                supersede_doc=supersede_doc,
                metadata=merged,
                valid_to=valid_to,
                created_at=created_at,
                supersedes_id=supersedes_id,
                topic_key=topic_key,
                trust_tier=trust_tier,
                provenance_manifest_present=provenance_manifest_present,
            )
        return doc, chunks

    def retrieve(
        self,
        namespace: str,
        query: str,
        top_k: int = 5,
        at_time: float | None = None,
        as_of_timestamp: float | None = None,
        min_trust_tier: str | None = None,
    ) -> list[RAGHit]:
        ts = (
            as_of_timestamp
            if as_of_timestamp is not None
            else (at_time if at_time is not None else time.time())
        )
        trust_floor = None
        if min_trust_tier is not None:
            trust_floor = _TRUST_ORDER[self._validate_trust_tier(min_trust_tier)]
        q_tokens = _tokenize(query)
        q_vec = self.embedder.embed(query)

        with self._lock:
            active_indices = [
                i
                for i, c in enumerate(self._chunks)
                if c.namespace == namespace
                and c.is_valid_at(ts)
                and (
                    trust_floor is None
                    or _TRUST_ORDER.get(c.metadata.get("trust_tier", "untrusted_upload"), 0)
                    >= trust_floor
                )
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
                    valid_to=self._chunks[i].valid_to,
                    created_at=self._chunks[i].created_at,
                    supersedes_id=self._chunks[i].supersedes_id,
                    metadata=dict(self._chunks[i].metadata),
                )
                for i in fused
            ]

    @staticmethod
    def coverage(query: str, hits: Sequence[RAGHit]) -> float:
        """Returns deterministic lexical coverage of query terms in retrieved hits."""
        q_tokens = set(_tokenize(query))
        if not q_tokens or not hits:
            return 0.0
        covered: set[str] = set()
        for hit in hits:
            covered.update(_tokenize(hit.text))
        return round(len(q_tokens & covered) / len(q_tokens), 4)

    @staticmethod
    def assemble_prompt(
        system_instructions: str = "",
        pinned_policies: Sequence[str] = (),
        retrieved_chunks: Sequence[RAGHit | str] = (),
        episodic_turns: Sequence[dict[str, Any] | str] = (),
        user_query: str = "",
        as_of_timestamp: float | None = None,
        token_budget: int = 2048,
    ) -> AssembledPrompt:
        return PromptAssembler(
            system_instructions=system_instructions,
            pinned_policies=pinned_policies,
            retrieved_chunks=retrieved_chunks,
            episodic_turns=episodic_turns,
            user_query=user_query,
            as_of_timestamp=as_of_timestamp,
            token_budget=token_budget,
        ).assemble()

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
