"""Graphon & Supermemory-inspired Multimodal Temporal Relational Memory Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import uuid


_STOPWORDS = {
    "the", "is", "at", "of", "on", "and", "a", "an", "to", "in", "for", "with", "by", "as"
}


def _tokenize(text: str) -> Set[str]:
    return {
        t for t in re.findall(r"[a-z0-9_]+", text.lower()) if len(t) > 1 and t not in _STOPWORDS
    }


@dataclass
class TemporalRelationEdge:
    """Schema-free relational edge with temporal validity windows (valid_from/valid_to)."""

    edge_id: str
    namespace: str
    subject: str
    relation: str
    obj: str
    modality: str  # "code", "doc", "log", "image_meta", "audio_meta", "video_meta"
    confidence: float = 1.0
    valid_from: float = field(default_factory=time.time)
    valid_to: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_valid_at(self, ts: float) -> bool:
        if ts < self.valid_from:
            return False
        if self.valid_to is not None and ts >= self.valid_to:
            return False
        return True


class TemporalRelationalMemory:
    """Persistent schema-free multimodal memory with temporal superseding & graphon density scoring.

    Prevents stale-fact poisoning by invalidating (``valid_to = ts``) superseded
    ``(namespace, subject, relation)`` facts while keeping historical snapshots queryable.
    Scores candidates using lexical/semantic overlap + graphon-style neighborhood edge density.
    """

    def __init__(self) -> None:
        self._edges: List[TemporalRelationEdge] = []
        self._adj: Dict[str, Set[str]] = {}
        self._lock = threading.RLock()

    def ingest_fact(
        self,
        namespace: str,
        subject: str,
        relation: str,
        obj: str,
        modality: str = "doc",
        confidence: float = 1.0,
        ts: Optional[float] = None,
        supersede_existing: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TemporalRelationEdge:
        now = ts if ts is not None else time.time()
        with self._lock:
            if supersede_existing:
                for edge in self._edges:
                    if (
                        edge.namespace == namespace
                        and edge.subject.lower() == subject.lower()
                        and edge.relation.lower() == relation.lower()
                        and edge.valid_to is None
                        and edge.obj != obj
                    ):
                        edge.valid_to = now

            new_edge = TemporalRelationEdge(
                edge_id=uuid.uuid4().hex[:12],
                namespace=namespace,
                subject=subject,
                relation=relation,
                obj=obj,
                modality=modality,
                confidence=confidence,
                valid_from=now,
                valid_to=None,
                metadata=metadata or {},
            )
            self._edges.append(new_edge)
            s_key = f"{namespace}:{subject.lower()}"
            o_key = f"{namespace}:{obj.lower()}"
            self._adj.setdefault(s_key, set()).add(o_key)
            self._adj.setdefault(o_key, set()).add(s_key)
            return new_edge

    def _graph_density_boost(self, namespace: str, subject: str, obj: str) -> float:
        s_deg = len(self._adj.get(f"{namespace}:{subject.lower()}", ()))
        o_deg = len(self._adj.get(f"{namespace}:{obj.lower()}", ()))
        return min(0.35, 0.08 * math.log1p(s_deg + o_deg))

    def query(
        self,
        namespace: str,
        query_text: str,
        at_time: Optional[float] = None,
        top_k: int = 5,
        modality_filter: Optional[str] = None,
    ) -> List[Tuple[TemporalRelationEdge, float]]:
        ts = at_time if at_time is not None else time.time()
        q_tokens = _tokenize(query_text)
        scored: List[Tuple[TemporalRelationEdge, float]] = []

        with self._lock:
            for edge in self._edges:
                if edge.namespace != namespace or not edge.is_valid_at(ts):
                    continue
                if modality_filter and edge.modality != modality_filter:
                    continue
                edge_tokens = _tokenize(f"{edge.subject} {edge.relation} {edge.obj}")
                if not edge_tokens:
                    continue
                overlap = len(q_tokens & edge_tokens)
                if q_tokens and overlap == 0:
                    continue
                jaccard = overlap / max(1, len(q_tokens | edge_tokens))
                density = self._graph_density_boost(namespace, edge.subject, edge.obj)
                score = round((0.75 * jaccard + density) * edge.confidence, 4)
                scored.append((edge, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def mcp_tool_call(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Minimal MCP-compatible tool interface (memory.put / memory.search)."""
        if tool_name == "memory.put":
            edge = self.ingest_fact(
                namespace=arguments["namespace"],
                subject=arguments["subject"],
                relation=arguments["relation"],
                obj=arguments["object"],
                modality=arguments.get("modality", "doc"),
                ts=arguments.get("ts"),
            )
            return {"status": "stored", "edge_id": edge.edge_id, "valid_from": edge.valid_from}
        if tool_name == "memory.search":
            hits = self.query(
                namespace=arguments["namespace"],
                query_text=arguments["query"],
                at_time=arguments.get("at_time"),
                top_k=int(arguments.get("top_k", 5)),
            )
            return {
                "results": [
                    {
                        "subject": e.subject,
                        "relation": e.relation,
                        "object": e.obj,
                        "modality": e.modality,
                        "valid_from": e.valid_from,
                        "valid_to": e.valid_to,
                        "score": s,
                    }
                    for e, s in hits
                ]
            }
        raise ValueError(f"Unsupported MCP memory tool: {tool_name!r}")
