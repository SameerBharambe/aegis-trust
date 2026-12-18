"""Durable SQLite WAL trace & provenance ledger surviving gateway restarts."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .telemetry import TraceEvent


class SQLiteTraceLedger:
    """Thread-safe SQLite WAL persistence for routed inference traces and HMAC manifests."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trace_ledger (
                    trace_id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    tenant_id TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    worker_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    cache_hit INTEGER NOT NULL,
                    escalated INTEGER NOT NULL,
                    schema_valid INTEGER NOT NULL,
                    ttft_ms REAL NOT NULL,
                    tpot_ms REAL NOT NULL,
                    total_ms REAL NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    provenance_hash TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_trace_tenant ON trace_ledger(tenant_id, created_at);"
            )
            self._conn.commit()

    def write(self, ev: TraceEvent) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO trace_ledger (
                    trace_id, created_at, tenant_id, tier, worker_id, model,
                    cache_hit, escalated, schema_valid, ttft_ms, tpot_ms,
                    total_ms, estimated_cost_usd, provenance_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev.trace_id,
                    time.time(),
                    ev.tenant_id,
                    ev.tier,
                    ev.worker_id,
                    ev.model,
                    int(ev.cache_hit),
                    int(ev.escalated),
                    int(ev.schema_valid),
                    float(ev.ttft_ms),
                    float(ev.tpot_ms),
                    float(ev.total_ms),
                    float(ev.estimated_cost_usd),
                    ev.provenance_hash,
                ),
            )
            self._conn.commit()

    def recent(self, limit: int = 20, tenant_id: str | None = None) -> list[dict[str, Any]]:
        safe_limit = max(1, min(500, int(limit)))
        with self._lock:
            if tenant_id:
                rows = self._conn.execute(
                    "SELECT * FROM trace_ledger WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?",
                    (tenant_id, safe_limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM trace_ledger ORDER BY created_at DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM trace_ledger").fetchone()
            return int(row["cnt"]) if row else 0

    def training_rows(
        self, tenant_id: str | None = None, limit: int = 1000
    ) -> list[dict[str, Any]]:
        """Returns trace rows shaped for Tier 1 router training (easy=student, not escalated)."""
        rows = self.recent(limit=limit, tenant_id=tenant_id)
        shaped: list[dict[str, Any]] = []
        for row in rows:
            student_ok = (
                row.get("tier") == "student"
                and not bool(row.get("escalated"))
                and bool(row.get("schema_valid"))
            )
            shaped.append(
                {
                    "prompt": "",
                    "task_type": "general",
                    "retrieval_margin": 1.0 if student_ok else 0.0,
                    "lexical_overlap": 1.0 if student_ok else 0.0,
                    "token_count": int(row.get("prompt_tokens") or 0)
                    + int(row.get("completion_tokens") or 0),
                    "accepted": student_ok,
                    "escalated": bool(row.get("escalated")),
                    "tier": row.get("tier", "student"),
                    "model": row.get("model", ""),
                    "tenant_id": row.get("tenant_id", "default"),
                    "cost_usd": float(row.get("estimated_cost_usd") or 0.0),
                }
            )
        return shaped

    def close(self) -> None:
        with self._lock:
            self._conn.close()
