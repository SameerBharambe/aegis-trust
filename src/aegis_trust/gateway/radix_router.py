"""Radix-Trie Longest-Prefix KV-Cache Router with queue-depth load shedding."""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, field


@dataclass
class WorkerState:
    """Tracks live load, health, and prefix-affinity metrics for an inference worker."""

    worker_id: str
    endpoint: str
    tier: str = "student"  # "student" or "teacher"
    max_queue_depth: int = 8
    active_requests: int = 0
    healthy: bool = True
    total_routed: int = 0
    cache_hits: int = 0

    @property
    def has_capacity(self) -> bool:
        return self.healthy and self.active_requests < self.max_queue_depth


@dataclass
class _RadixNode:
    children: dict[str, _RadixNode] = field(default_factory=dict)
    edge_label: str = ""
    affinity_workers: list[str] = field(default_factory=list)
    hit_count: int = 0


@dataclass(frozen=True)
class RouteDecision:
    worker: WorkerState
    matched_prefix_tokens: int
    cache_hit: bool
    load_shed_fallback: bool
    prefix_hash: str


class RadixPrefixRouter:
    """Thread-safe Radix Trie routing requests to warm KV-cache workers.

    Tokenizes prompts into coarse block chunks (default 16 whitespace/word tokens per
    radix edge) to match real paged KV-block boundaries while bounding tree depth.
    If the preferred KV-affinity worker exceeds ``max_queue_depth``, load-sheds to
    the least-loaded healthy worker in the target tier.
    """

    def __init__(self, block_size: int = 8, max_affinity_per_node: int = 2) -> None:
        self.block_size = max(1, block_size)
        self.max_affinity_per_node = max(1, max_affinity_per_node)
        self._root = _RadixNode()
        self._workers: dict[str, WorkerState] = {}
        self._lock = threading.RLock()

    def register_worker(self, worker: WorkerState) -> None:
        with self._lock:
            self._workers[worker.worker_id] = worker

    def set_worker_health(self, worker_id: str, healthy: bool) -> None:
        with self._lock:
            if worker_id in self._workers:
                self._workers[worker_id].healthy = healthy

    def _chunk_prompt(self, prompt: str) -> list[str]:
        tokens = prompt.strip().split()
        if not tokens:
            return ["<empty>"]
        return [
            " ".join(tokens[i : i + self.block_size])
            for i in range(0, len(tokens), self.block_size)
        ]

    @staticmethod
    def _prefix_hash(chunks: list[str]) -> str:
        joined = "\n".join(chunks).encode("utf-8")
        return hashlib.sha256(joined).hexdigest()[:16]

    def _find_longest_prefix(self, chunks: list[str]) -> tuple[_RadixNode, int]:
        node = self._root
        matched_blocks = 0
        deepest_with_affinity: tuple[_RadixNode, int] | None = None

        for idx, chunk in enumerate(chunks):
            matched_child = node.children.get(chunk)
            if matched_child is None:
                break
            node = matched_child
            matched_blocks = idx + 1
            if node.affinity_workers:
                deepest_with_affinity = (node, matched_blocks)

        if deepest_with_affinity is not None:
            return deepest_with_affinity
        return node, matched_blocks

    def _insert_affinity(self, chunks: list[str], worker_id: str) -> None:
        node = self._root
        for chunk in chunks:
            if chunk not in node.children:
                node.children[chunk] = _RadixNode(edge_label=chunk)
            node = node.children[chunk]
            node.hit_count += 1
            if worker_id in node.affinity_workers:
                node.affinity_workers.remove(worker_id)
            node.affinity_workers.insert(0, worker_id)
            del node.affinity_workers[self.max_affinity_per_node :]

    def select_worker(self, prompt: str, tier: str = "student") -> RouteDecision:
        with self._lock:
            candidates = [w for w in self._workers.values() if w.tier == tier and w.healthy]
            if not candidates:
                raise RuntimeError(f"No healthy workers registered for tier={tier!r}")

            chunks = self._chunk_prompt(prompt)
            node, matched_blocks = self._find_longest_prefix(chunks)
            matched_tokens = matched_blocks * self.block_size

            # Prefer warm KV-cache worker if under Q_max queue bound.
            for wid in node.affinity_workers:
                worker = self._workers.get(wid)
                if worker and worker.tier == tier and worker.has_capacity:
                    worker.active_requests += 1
                    worker.total_routed += 1
                    worker.cache_hits += 1
                    self._insert_affinity(chunks, worker.worker_id)
                    return RouteDecision(
                        worker=worker,
                        matched_prefix_tokens=matched_tokens,
                        cache_hit=matched_blocks > 0,
                        load_shed_fallback=False,
                        prefix_hash=self._prefix_hash(chunks[: max(1, matched_blocks)]),
                    )

            # Fallback: least-loaded worker with capacity (load-shedding).
            available = [w for w in candidates if w.has_capacity]
            load_shed = bool(node.affinity_workers)
            pool = available if available else candidates
            chosen = min(pool, key=lambda w: (w.active_requests, w.total_routed))
            chosen.active_requests += 1
            chosen.total_routed += 1
            self._insert_affinity(chunks, chosen.worker_id)

            return RouteDecision(
                worker=chosen,
                matched_prefix_tokens=matched_tokens if not load_shed else 0,
                cache_hit=False,
                load_shed_fallback=load_shed,
                prefix_hash=self._prefix_hash(chunks),
            )

    def release_worker(self, worker_id: str) -> None:
        with self._lock:
            worker = self._workers.get(worker_id)
            if worker and worker.active_requests > 0:
                worker.active_requests -= 1

    def fingerprint(self) -> str:
        """Stable hash of router configuration and registered worker identities."""
        import json

        with self._lock:
            config = {
                "block_size": self.block_size,
                "max_affinity_per_node": self.max_affinity_per_node,
                "workers": sorted(
                    (worker_id, worker.tier, worker.endpoint)
                    for worker_id, worker in self._workers.items()
                ),
            }
        payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def stats(self) -> dict[str, dict]:
        with self._lock:
            return {
                wid: {
                    "tier": w.tier,
                    "healthy": w.healthy,
                    "active_requests": w.active_requests,
                    "total_routed": w.total_routed,
                    "cache_hits": w.cache_hits,
                    "hit_rate": round(w.cache_hits / w.total_routed, 4) if w.total_routed else 0.0,
                }
                for wid, w in self._workers.items()
            }
