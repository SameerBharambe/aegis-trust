"""Tamper-evident SQLite WAL replay/fork ledger with Ed25519 receipts and crypto-shredding.

The immutable chain stores only hashes and routing/policy metadata. Raw prompts, retrieved
text, and tool payloads live in a separate deletable table, so crypto-shredding a payload
does not break hash-chain verification. Every append runs inside ``BEGIN IMMEDIATE`` and
atomically updates the chain, the signed global head receipt, and the per-trace receipt.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from .evolution import (
    FAILURE_OUTCOME_SIGNALS,
    VALID_OUTCOME_SIGNALS,
    compute_failure_cluster_key,
    derive_outcome_signal,
)

GENESIS_HASH = "0" * 64
HASHED_FIELDS: tuple[str, ...] = (
    "tenant_id",
    "trace_id",
    "step_index",
    "prompt_hash",
    "retrieved_doc_hashes",
    "model_id",
    "model_tier",
    "router_version",
    "policy_version",
    "routing_score",
    "action_verdict",
    "tool_io_hash",
    "timestamp",
    "as_of_timestamp",
)
_HEAD_SIGNED_FIELDS = (
    "type",
    "chain_head",
    "entry_count",
    "model_id",
    "router_version",
    "policy_version",
    "timestamp",
    "public_key",
    "key_id",
)
_TRACE_SIGNED_FIELDS = (
    "type",
    "trace_id",
    "tenant_id",
    "entry_hashes",
    "chain_head",
    "model_id",
    "router_version",
    "policy_version",
    "timestamp",
    "public_key",
    "key_id",
)


def canonical_json(value: Any) -> str:
    """Stable compact JSON used for hashes and signatures."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_entry_hash(prev_hash: str, payload: dict[str, Any]) -> str:
    """Computes entry_hash = SHA256(prev_hash + canonical_json(hashed_fields))."""
    hashed_payload = {field: payload.get(field) for field in HASHED_FIELDS}
    material = prev_hash + canonical_json(hashed_payload)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _canonical_verdict(verdict: Any) -> str:
    if isinstance(verdict, str):
        return verdict
    return canonical_json(verdict)


def _normalize_public_key(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().lower()
    return cleaned or None


def _load_private_key(private_key: Any = None) -> Ed25519PrivateKey:
    material = private_key
    if material is None:
        material = os.environ.get("AEGIS_AUDIT_ED25519_PRIVATE_KEY", "").strip() or None
    if material is None:
        return Ed25519PrivateKey.generate()
    if isinstance(material, Ed25519PrivateKey):
        return material
    if isinstance(material, bytes):
        raw_bytes = material
        raw_text: str | None = None
    else:
        raw_text = str(material).strip()
        raw_bytes = raw_text.encode("utf-8")
    if b"BEGIN" in raw_bytes:
        loaded = serialization.load_pem_private_key(raw_bytes, password=None)
        if not isinstance(loaded, Ed25519PrivateKey):
            raise ValueError("AEGIS_AUDIT_ED25519_PRIVATE_KEY is not an Ed25519 key")
        return loaded
    if len(raw_bytes) == 32:
        return Ed25519PrivateKey.from_private_bytes(raw_bytes)
    if raw_text is not None:
        try:
            decoded = bytes.fromhex(raw_text)
            if len(decoded) == 32:
                return Ed25519PrivateKey.from_private_bytes(decoded)
        except ValueError:
            pass
        padded = raw_text + "=" * (-len(raw_text) % 4)
        try:
            decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
            if len(decoded) == 32:
                return Ed25519PrivateKey.from_private_bytes(decoded)
        except (binascii.Error, ValueError):
            pass
    raise ValueError(
        "AEGIS_AUDIT_ED25519_PRIVATE_KEY must be a 32-byte hex/base64 seed or Ed25519 PEM"
    )


def _public_key_hex(private_key: Ed25519PrivateKey) -> str:
    raw = private_key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    return raw.hex()


def _key_id(public_key_hex: str) -> str:
    return hashlib.sha256(bytes.fromhex(public_key_hex)).hexdigest()


def _sign_hex(private_key: Ed25519PrivateKey, message: str) -> str:
    return private_key.sign(message.encode("utf-8")).hex()


def verify_signature(public_key_hex: str, message: str, signature_hex: str) -> bool:
    try:
        public_key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex))
        public_key.verify(bytes.fromhex(signature_hex), message.encode("utf-8"))
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False


def verify_receipt(receipt: dict[str, Any], expected_public_key: str | None = None) -> bool:
    """Offline verification of a signed global head or trace receipt."""
    try:
        signed_payload = receipt["signed_payload"]
        signature = receipt["signature"]
        public_key = str(receipt["public_key"])
    except (KeyError, TypeError):
        return False
    if expected_public_key is not None:
        expected = _normalize_public_key(expected_public_key)
        if public_key.strip().lower() != expected:
            return False
    if not isinstance(signed_payload, str) or not isinstance(signature, str):
        return False
    if not verify_signature(public_key, signed_payload, signature):
        return False
    try:
        parsed = json.loads(signed_payload)
    except json.JSONDecodeError:
        return False
    if not isinstance(parsed, dict):
        return False
    if receipt.get("key_id") is not None and receipt.get("key_id") != _key_id(public_key):
        return False
    for key in _HEAD_SIGNED_FIELDS + _TRACE_SIGNED_FIELDS:
        if key in receipt and key in parsed and receipt[key] != parsed[key]:
            return False
    return True


class AuditLedger:
    """SQLite WAL hash-chained audit ledger with Ed25519 receipts and payload shredding."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        private_key: Any = None,
        trusted_public_key: str | None = None,
    ) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._private_key = _load_private_key(private_key)
        self.public_key_hex = _public_key_hex(self._private_key)
        self.key_id = _key_id(self.public_key_hex)
        self._trusted_public_key_hex = (
            _normalize_public_key(trusted_public_key) or self.public_key_hex
        )
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
            isolation_level=None,
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=30000;")
            self._create_schema()
            payload_columns = {
                str(row["name"])
                for row in self._conn.execute("PRAGMA table_info(audit_payloads)").fetchall()
            }
            if "raw_completion" not in payload_columns:
                self._conn.execute(
                    "ALTER TABLE audit_payloads ADD COLUMN raw_completion TEXT NOT NULL DEFAULT ''"
                )
            entry_columns = {
                str(row["name"])
                for row in self._conn.execute("PRAGMA table_info(audit_entries)").fetchall()
            }
            if "outcome_signal" not in entry_columns:
                self._conn.execute(
                    "ALTER TABLE audit_entries ADD COLUMN outcome_signal TEXT NOT NULL DEFAULT ''"
                )
            if "failure_cluster_key" not in entry_columns:
                self._conn.execute(
                    "ALTER TABLE audit_entries ADD COLUMN failure_cluster_key TEXT NOT NULL DEFAULT ''"
                )
            if "trust_tier" not in entry_columns:
                self._conn.execute(
                    "ALTER TABLE audit_entries ADD COLUMN trust_tier TEXT NOT NULL DEFAULT 'verified_internal'"
                )
            if "tainted" not in entry_columns:
                self._conn.execute(
                    "ALTER TABLE audit_entries ADD COLUMN tainted INTEGER NOT NULL DEFAULT 0"
                )
            if "doc_id" not in entry_columns:
                self._conn.execute(
                    "ALTER TABLE audit_entries ADD COLUMN doc_id TEXT NOT NULL DEFAULT ''"
                )
            if "topic_key" not in entry_columns:
                self._conn.execute(
                    "ALTER TABLE audit_entries ADD COLUMN topic_key TEXT NOT NULL DEFAULT ''"
                )

    def _create_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS audit_entries (
                seq INTEGER PRIMARY KEY,
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL UNIQUE,
                tenant_id TEXT NOT NULL,
                trace_id TEXT NOT NULL,
                step_index INTEGER NOT NULL,
                prompt_hash TEXT NOT NULL,
                retrieved_doc_hashes TEXT NOT NULL,
                model_id TEXT NOT NULL,
                model_tier TEXT NOT NULL,
                router_version TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                routing_score REAL NOT NULL,
                action_verdict TEXT NOT NULL,
                tool_io_hash TEXT NOT NULL,
                timestamp REAL NOT NULL,
                as_of_timestamp REAL,
                payload_id TEXT NOT NULL,
                ttft_ms REAL NOT NULL DEFAULT 0,
                output_tokens_per_sec REAL NOT NULL DEFAULT 0,
                gateway_overhead_ms REAL NOT NULL DEFAULT 0,
                provider_latency_ms REAL NOT NULL DEFAULT 0,
                outcome_signal TEXT NOT NULL DEFAULT '',
                failure_cluster_key TEXT NOT NULL DEFAULT '',
                trust_tier TEXT NOT NULL DEFAULT 'verified_internal',
                tainted INTEGER NOT NULL DEFAULT 0,
                doc_id TEXT NOT NULL DEFAULT '',
                topic_key TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_audit_trace
                ON audit_entries(trace_id, step_index, seq);
            CREATE INDEX IF NOT EXISTS idx_audit_tenant
                ON audit_entries(tenant_id, timestamp);

            CREATE TABLE IF NOT EXISTS audit_payloads (
                payload_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                trace_id TEXT NOT NULL,
                raw_prompt TEXT NOT NULL DEFAULT '',
                retrieved_text TEXT NOT NULL DEFAULT '',
                tool_payload TEXT NOT NULL DEFAULT '',
                raw_completion TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_audit_payload_tenant
                ON audit_payloads(tenant_id);

            CREATE TABLE IF NOT EXISTS audit_heads (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                chain_head TEXT NOT NULL,
                entry_count INTEGER NOT NULL,
                model_id TEXT NOT NULL,
                router_version TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                timestamp REAL NOT NULL,
                public_key TEXT NOT NULL,
                key_id TEXT NOT NULL,
                signed_payload TEXT NOT NULL,
                signature TEXT NOT NULL,
                receipt_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_trace_receipts (
                trace_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                receipt_json TEXT NOT NULL
            );
            """
        )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        try:
            doc_hashes = json.loads(row["retrieved_doc_hashes"])
        except (TypeError, json.JSONDecodeError):
            doc_hashes = []
        return {
            "seq": int(row["seq"]),
            "prev_hash": row["prev_hash"],
            "entry_hash": row["entry_hash"],
            "tenant_id": row["tenant_id"],
            "trace_id": row["trace_id"],
            "step_index": int(row["step_index"]),
            "prompt_hash": row["prompt_hash"],
            "retrieved_doc_hashes": doc_hashes,
            "model_id": row["model_id"],
            "model_tier": row["model_tier"],
            "router_version": row["router_version"],
            "policy_version": row["policy_version"],
            "routing_score": float(row["routing_score"]),
            "action_verdict": row["action_verdict"],
            "tool_io_hash": row["tool_io_hash"],
            "timestamp": float(row["timestamp"]),
            "as_of_timestamp": (
                None if row["as_of_timestamp"] is None else float(row["as_of_timestamp"])
            ),
            "payload_id": row["payload_id"],
            "ttft_ms": float(row["ttft_ms"]),
            "output_tokens_per_sec": float(row["output_tokens_per_sec"]),
            "gateway_overhead_ms": float(row["gateway_overhead_ms"]),
            "provider_latency_ms": float(row["provider_latency_ms"]),
            "outcome_signal": str(row["outcome_signal"]),
            "failure_cluster_key": str(row["failure_cluster_key"]),
            "trust_tier": str(row["trust_tier"] or ""),
            "tainted": bool(row["tainted"]),
            "doc_id": str(row["doc_id"] or ""),
            "topic_key": str(row["topic_key"] or ""),
        }

    def _row_hashed_payload(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "tenant_id": row["tenant_id"],
            "trace_id": row["trace_id"],
            "step_index": int(row["step_index"]),
            "prompt_hash": row["prompt_hash"],
            "retrieved_doc_hashes": json.loads(row["retrieved_doc_hashes"]),
            "model_id": row["model_id"],
            "model_tier": row["model_tier"],
            "router_version": row["router_version"],
            "policy_version": row["policy_version"],
            "routing_score": float(row["routing_score"]),
            "action_verdict": row["action_verdict"],
            "tool_io_hash": row["tool_io_hash"],
            "timestamp": float(row["timestamp"]),
            "as_of_timestamp": (
                None if row["as_of_timestamp"] is None else float(row["as_of_timestamp"])
            ),
        }

    def _head_receipt(
        self,
        chain_head: str,
        entry_count: int,
        model_id: str,
        router_version: str,
        policy_version: str,
        timestamp: float,
    ) -> dict[str, Any]:
        payload = {
            "type": "aegis_audit_head_v1",
            "chain_head": chain_head,
            "entry_count": entry_count,
            "model_id": model_id,
            "router_version": router_version,
            "policy_version": policy_version,
            "timestamp": timestamp,
            "public_key": self.public_key_hex,
            "key_id": self.key_id,
        }
        signed_payload = canonical_json(payload)
        signature = _sign_hex(self._private_key, signed_payload)
        receipt = dict(payload)
        receipt["signature"] = signature
        receipt["signed_payload"] = signed_payload
        return receipt

    def _trace_receipt(
        self,
        trace_id: str,
        tenant_id: str,
        rows: list[sqlite3.Row],
        chain_head: str,
        timestamp: float,
    ) -> dict[str, Any]:
        latest = rows[-1]
        payload = {
            "type": "aegis_audit_trace_receipt_v1",
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "entry_hashes": [row["entry_hash"] for row in rows],
            "chain_head": chain_head,
            "model_id": latest["model_id"],
            "router_version": latest["router_version"],
            "policy_version": latest["policy_version"],
            "timestamp": timestamp,
            "public_key": self.public_key_hex,
            "key_id": self.key_id,
        }
        signed_payload = canonical_json(payload)
        signature = _sign_hex(self._private_key, signed_payload)
        receipt = dict(payload)
        receipt["signature"] = signature
        receipt["signed_payload"] = signed_payload
        return receipt

    def _write_head_and_trace_receipt(
        self,
        *,
        trace_id: str,
        tenant_id: str,
        chain_head: str,
        entry_count: int,
        model_id: str,
        router_version: str,
        policy_version: str,
        timestamp: float,
    ) -> None:
        head = self._head_receipt(
            chain_head, entry_count, model_id, router_version, policy_version, timestamp
        )
        self._conn.execute(
            """
            INSERT INTO audit_heads (
                id, chain_head, entry_count, model_id, router_version, policy_version,
                timestamp, public_key, key_id, signed_payload, signature, receipt_json
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                chain_head=excluded.chain_head,
                entry_count=excluded.entry_count,
                model_id=excluded.model_id,
                router_version=excluded.router_version,
                policy_version=excluded.policy_version,
                timestamp=excluded.timestamp,
                public_key=excluded.public_key,
                key_id=excluded.key_id,
                signed_payload=excluded.signed_payload,
                signature=excluded.signature,
                receipt_json=excluded.receipt_json
            """,
            (
                chain_head,
                entry_count,
                model_id,
                router_version,
                policy_version,
                timestamp,
                head["public_key"],
                head["key_id"],
                head["signed_payload"],
                head["signature"],
                canonical_json(head),
            ),
        )

        trace_rows = self._conn.execute(
            "SELECT * FROM audit_entries WHERE trace_id = ? ORDER BY step_index ASC, seq ASC",
            (trace_id,),
        ).fetchall()
        if trace_rows:
            receipt = self._trace_receipt(trace_id, tenant_id, trace_rows, chain_head, timestamp)
            self._conn.execute(
                """
                INSERT INTO audit_trace_receipts (trace_id, tenant_id, receipt_json)
                VALUES (?, ?, ?)
                ON CONFLICT(trace_id) DO UPDATE SET
                    tenant_id=excluded.tenant_id,
                    receipt_json=excluded.receipt_json
                """,
                (trace_id, tenant_id, canonical_json(receipt)),
            )

    def append(
        self,
        *,
        tenant_id: str = "default",
        trace_id: str,
        step_index: int = 0,
        raw_prompt: str = "",
        prompt_hash: str | None = None,
        retrieved_doc_hashes: list[str] | None = None,
        retrieved_text: str = "",
        raw_completion: str = "",
        model_id: str = "unknown",
        model_tier: str = "student",
        router_version: str = "unknown",
        policy_version: str = "unknown",
        routing_score: float = 0.0,
        action_verdict: Any = "allow",
        tool_payload: str = "",
        tool_io_hash: str | None = None,
        timestamp: float | None = None,
        as_of_timestamp: float | None = None,
        payload_id: str | None = None,
        ttft_ms: float = 0.0,
        output_tokens_per_sec: float = 0.0,
        gateway_overhead_ms: float = 0.0,
        provider_latency_ms: float = 0.0,
        outcome_signal: str = "",
        failure_cluster_key: str = "",
        trust_tier: str = "verified_internal",
        tainted: bool = False,
        doc_id: str = "",
        topic_key: str = "",
    ) -> dict[str, Any]:
        if not trace_id:
            raise ValueError("trace_id is required")
        ts = float(time.time() if timestamp is None else timestamp)
        as_of = None if as_of_timestamp is None else float(as_of_timestamp)
        verdict = _canonical_verdict(action_verdict)
        normalized_outcome = derive_outcome_signal(verdict, str(model_tier), outcome_signal or None)
        normalized_cluster = failure_cluster_key.strip()
        if not normalized_cluster and normalized_outcome in FAILURE_OUTCOME_SIGNALS:
            normalized_cluster = compute_failure_cluster_key(normalized_outcome, verdict)
        doc_hashes = [str(item) for item in (retrieved_doc_hashes or [])]
        prompt_digest = prompt_hash or sha256_text(raw_prompt)
        tool_digest = tool_io_hash or sha256_text(tool_payload)
        pid = payload_id or uuid.uuid4().hex

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                last = self._conn.execute(
                    "SELECT seq, entry_hash FROM audit_entries ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                prev_hash = str(last["entry_hash"]) if last else GENESIS_HASH
                seq = int(last["seq"]) + 1 if last else 1
                hashed_payload = {
                    "tenant_id": tenant_id,
                    "trace_id": trace_id,
                    "step_index": int(step_index),
                    "prompt_hash": prompt_digest,
                    "retrieved_doc_hashes": doc_hashes,
                    "model_id": model_id,
                    "model_tier": model_tier,
                    "router_version": router_version,
                    "policy_version": policy_version,
                    "routing_score": float(routing_score),
                    "action_verdict": verdict,
                    "tool_io_hash": tool_digest,
                    "timestamp": ts,
                    "as_of_timestamp": as_of,
                }
                entry_hash = compute_entry_hash(prev_hash, hashed_payload)
                self._conn.execute(
                    """
                    INSERT INTO audit_entries (
                        seq, prev_hash, entry_hash, tenant_id, trace_id, step_index,
                        prompt_hash, retrieved_doc_hashes, model_id, model_tier,
                        router_version, policy_version, routing_score, action_verdict,
                        tool_io_hash, timestamp, as_of_timestamp, payload_id,
                        ttft_ms, output_tokens_per_sec, gateway_overhead_ms, provider_latency_ms,
                        outcome_signal, failure_cluster_key,
                        trust_tier, tainted, doc_id, topic_key
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        seq,
                        prev_hash,
                        entry_hash,
                        tenant_id,
                        trace_id,
                        int(step_index),
                        prompt_digest,
                        canonical_json(doc_hashes),
                        model_id,
                        model_tier,
                        router_version,
                        policy_version,
                        float(routing_score),
                        verdict,
                        tool_digest,
                        ts,
                        as_of,
                        pid,
                        float(ttft_ms),
                        float(output_tokens_per_sec),
                        float(gateway_overhead_ms),
                        float(provider_latency_ms),
                        normalized_outcome,
                        normalized_cluster,
                        str(trust_tier or "verified_internal").strip().lower()
                        or "verified_internal",
                        1 if bool(tainted) else 0,
                        str(doc_id or ""),
                        str(topic_key or ""),
                    ),
                )
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO audit_payloads (
                        payload_id, tenant_id, trace_id, raw_prompt, retrieved_text,
                        tool_payload, raw_completion, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pid,
                        tenant_id,
                        trace_id,
                        raw_prompt,
                        retrieved_text,
                        tool_payload,
                        raw_completion,
                        ts,
                    ),
                )
                self._write_head_and_trace_receipt(
                    trace_id=trace_id,
                    tenant_id=tenant_id,
                    chain_head=entry_hash,
                    entry_count=seq,
                    model_id=model_id,
                    router_version=router_version,
                    policy_version=policy_version,
                    timestamp=ts,
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return {
            "seq": seq,
            "prev_hash": prev_hash,
            "entry_hash": entry_hash,
            "tenant_id": tenant_id,
            "trace_id": trace_id,
            "step_index": int(step_index),
            "prompt_hash": prompt_digest,
            "retrieved_doc_hashes": doc_hashes,
            "model_id": model_id,
            "model_tier": model_tier,
            "router_version": router_version,
            "policy_version": policy_version,
            "routing_score": float(routing_score),
            "action_verdict": verdict,
            "tool_io_hash": tool_digest,
            "timestamp": ts,
            "as_of_timestamp": as_of,
            "payload_id": pid,
            "ttft_ms": float(ttft_ms),
            "output_tokens_per_sec": float(output_tokens_per_sec),
            "gateway_overhead_ms": float(gateway_overhead_ms),
            "provider_latency_ms": float(provider_latency_ms),
            "outcome_signal": normalized_outcome,
            "failure_cluster_key": normalized_cluster,
            "trust_tier": str(trust_tier or "verified_internal").strip().lower()
            or "verified_internal",
            "tainted": bool(tainted),
            "doc_id": str(doc_id or ""),
            "topic_key": str(topic_key or ""),
        }

    def record_outcome(
        self,
        trace_id: str,
        outcome_signal: str,
        *,
        tenant_id: str | None = None,
        step_index: int | None = None,
        failure_cluster_key: str | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        """Updates lightweight, PII-free outcome tags for a logged trace step."""
        signal = str(outcome_signal).strip().lower()
        if signal not in VALID_OUTCOME_SIGNALS:
            raise ValueError(f"Unknown outcome_signal: {outcome_signal!r}")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._trace_rows(trace_id)
                if not rows:
                    raise KeyError(f"Unknown trace_id: {trace_id}")
                self._check_trace_tenant(rows, tenant_id)
                target = None
                for row in rows:
                    if step_index is None or int(row["step_index"]) == int(step_index):
                        target = row
                        break
                if target is None:
                    raise KeyError(f"Unknown step_index: {step_index}")
                cluster = failure_cluster_key
                if cluster is None:
                    cluster = (
                        compute_failure_cluster_key(signal, str(target["action_verdict"]), reason)
                        if signal in FAILURE_OUTCOME_SIGNALS
                        else ""
                    )
                self._conn.execute(
                    "UPDATE audit_entries SET outcome_signal = ?, failure_cluster_key = ? "
                    "WHERE seq = ?",
                    (signal, str(cluster), int(target["seq"])),
                )
                updated = self._conn.execute(
                    "SELECT * FROM audit_entries WHERE seq = ?", (int(target["seq"]),)
                ).fetchone()
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return self._row_to_dict(updated) if updated is not None else {}

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM audit_entries").fetchone()
            return int(row["cnt"]) if row else 0

    def get_entry(self, seq: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM audit_entries WHERE seq = ?", (int(seq),)
            ).fetchone()
        return self._row_to_dict(row) if row else None

    def get_payload(self, payload_id: str, tenant_id: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM audit_payloads WHERE payload_id = ?", (payload_id,)
            ).fetchone()
        if row is None:
            return None
        if tenant_id is not None and row["tenant_id"] != tenant_id:
            raise PermissionError("Payload belongs to a different tenant")
        return dict(row)

    def delete_payload(self, payload_id: str, tenant_id: str | None = None) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT tenant_id FROM audit_payloads WHERE payload_id = ?", (payload_id,)
            ).fetchone()
            if row is None:
                return False
            if tenant_id is not None and row["tenant_id"] != tenant_id:
                raise PermissionError("Payload belongs to a different tenant")
            cur = self._conn.execute(
                "DELETE FROM audit_payloads WHERE payload_id = ?", (payload_id,)
            )
            return cur.rowcount > 0

    def delete_tenant_payloads(self, tenant_id: str) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM audit_payloads WHERE tenant_id = ?", (tenant_id,))
            return int(cur.rowcount)

    def _trace_rows(self, trace_id: str) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM audit_entries WHERE trace_id = ? ORDER BY step_index ASC, seq ASC",
            (trace_id,),
        ).fetchall()

    @staticmethod
    def _check_trace_tenant(rows: list[sqlite3.Row], tenant_id: str | None) -> None:
        if tenant_id is None:
            return
        tenants = {row["tenant_id"] for row in rows}
        if tenants != {tenant_id}:
            raise PermissionError("Trace belongs to a different tenant")

    def get_trace(self, trace_id: str, tenant_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            rows = self._trace_rows(trace_id)
            if not rows:
                raise KeyError(f"Unknown trace_id: {trace_id}")
            self._check_trace_tenant(rows, tenant_id)
            entries: list[dict[str, Any]] = []
            for row in rows:
                item = self._row_to_dict(row)
                payload = self.get_payload(row["payload_id"], tenant_id=row["tenant_id"])
                item["payload_available"] = payload is not None
                item["payload"] = payload
                entries.append(item)
            snapshot = self.replay(trace_id, tenant_id=tenant_id)
        return {
            "trace_id": trace_id,
            "tenant_id": rows[0]["tenant_id"],
            "entry_count": len(entries),
            "entries": entries,
            "replay_snapshot": snapshot,
        }

    def get_trace_receipt(self, trace_id: str, tenant_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            rows = self._trace_rows(trace_id)
            if not rows:
                raise KeyError(f"Unknown trace_id: {trace_id}")
            self._check_trace_tenant(rows, tenant_id)
            row = self._conn.execute(
                "SELECT * FROM audit_trace_receipts WHERE trace_id = ?", (trace_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Missing receipt for trace_id: {trace_id}")
        if tenant_id is not None and row["tenant_id"] != tenant_id:
            raise PermissionError("Receipt belongs to a different tenant")
        return json.loads(row["receipt_json"])

    def get_head_receipt(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT receipt_json FROM audit_heads WHERE id = 1").fetchone()
        return json.loads(row["receipt_json"]) if row else None

    def verify_receipt(
        self, receipt: dict[str, Any], expected_public_key: str | None = None
    ) -> bool:
        expected = expected_public_key or self._trusted_public_key_hex
        return verify_receipt(receipt, expected_public_key=expected)

    def verify(self, trusted_public_key: str | None = None) -> dict[str, Any]:
        trusted = _normalize_public_key(trusted_public_key) or self._trusted_public_key_hex
        with self._lock:
            rows = self._conn.execute("SELECT * FROM audit_entries ORDER BY seq ASC").fetchall()
            checked = 0
            if not rows:
                head = self._conn.execute("SELECT * FROM audit_heads WHERE id = 1").fetchone()
                if head is not None and int(head["entry_count"]) != 0:
                    return {
                        "valid": False,
                        "entries_checked": 0,
                        "first_broken_index": 1,
                        "reason": "missing_entries",
                    }
                return {
                    "valid": True,
                    "entries_checked": 0,
                    "first_broken_index": None,
                    "reason": "empty_chain",
                }

            expected_prev = GENESIS_HASH
            expected_seq = 1
            for row in rows:
                if int(row["seq"]) != expected_seq:
                    return {
                        "valid": False,
                        "entries_checked": checked,
                        "first_broken_index": expected_seq,
                        "reason": "sequence_gap",
                    }
                if row["prev_hash"] != expected_prev:
                    return {
                        "valid": False,
                        "entries_checked": checked,
                        "first_broken_index": int(row["seq"]),
                        "reason": "prev_hash_mismatch",
                    }
                try:
                    hashed_payload = self._row_hashed_payload(row)
                except (TypeError, ValueError, json.JSONDecodeError):
                    return {
                        "valid": False,
                        "entries_checked": checked,
                        "first_broken_index": int(row["seq"]),
                        "reason": "invalid_row",
                    }
                if compute_entry_hash(expected_prev, hashed_payload) != row["entry_hash"]:
                    return {
                        "valid": False,
                        "entries_checked": checked,
                        "first_broken_index": int(row["seq"]),
                        "reason": "hash_mismatch",
                    }
                expected_prev = str(row["entry_hash"])
                expected_seq += 1
                checked += 1

            head = self._conn.execute("SELECT * FROM audit_heads WHERE id = 1").fetchone()
            if head is None:
                return {
                    "valid": False,
                    "entries_checked": checked,
                    "first_broken_index": int(rows[0]["seq"]),
                    "reason": "missing_head",
                }
            last = rows[-1]
            head_matches = (
                head["chain_head"] == expected_prev
                and int(head["entry_count"]) == len(rows)
                and head["model_id"] == last["model_id"]
                and head["router_version"] == last["router_version"]
                and head["policy_version"] == last["policy_version"]
            )
            if not head_matches:
                return {
                    "valid": False,
                    "entries_checked": checked,
                    "first_broken_index": int(rows[0]["seq"]),
                    "reason": "head_mismatch",
                }
            head_public = _normalize_public_key(head["public_key"])
            if head_public != trusted:
                return {
                    "valid": False,
                    "entries_checked": checked,
                    "first_broken_index": int(rows[0]["seq"]),
                    "reason": "public_key_mismatch",
                }
            if not verify_signature(head["public_key"], head["signed_payload"], head["signature"]):
                return {
                    "valid": False,
                    "entries_checked": checked,
                    "first_broken_index": int(rows[0]["seq"]),
                    "reason": "signature_invalid",
                }
            try:
                signed = json.loads(head["signed_payload"])
            except json.JSONDecodeError:
                signed = None
            if not isinstance(signed, dict):
                signed_mismatch = True
            else:
                signed_mismatch = any(
                    field != "type" and signed.get(field) != head[field]
                    for field in _HEAD_SIGNED_FIELDS
                )
            if signed_mismatch:
                return {
                    "valid": False,
                    "entries_checked": checked,
                    "first_broken_index": int(rows[0]["seq"]),
                    "reason": "signed_payload_mismatch",
                }

            trace_ids = sorted({row["trace_id"] for row in rows})
            for trace_id in trace_ids:
                trace_rows = sorted(
                    (row for row in rows if row["trace_id"] == trace_id),
                    key=lambda row: (int(row["step_index"]), int(row["seq"])),
                )
                receipt_row = self._conn.execute(
                    "SELECT * FROM audit_trace_receipts WHERE trace_id = ?", (trace_id,)
                ).fetchone()
                first_seq = min(int(row["seq"]) for row in trace_rows)
                if receipt_row is None:
                    return {
                        "valid": False,
                        "entries_checked": checked,
                        "first_broken_index": first_seq,
                        "reason": "missing_trace_receipt",
                    }
                try:
                    receipt = json.loads(receipt_row["receipt_json"])
                except json.JSONDecodeError:
                    receipt = None
                if not isinstance(receipt, dict) or not verify_receipt(
                    receipt, expected_public_key=trusted
                ):
                    return {
                        "valid": False,
                        "entries_checked": checked,
                        "first_broken_index": first_seq,
                        "reason": "trace_receipt_invalid",
                    }
                expected_hashes = [row["entry_hash"] for row in trace_rows]
                if receipt.get("entry_hashes") != expected_hashes:
                    return {
                        "valid": False,
                        "entries_checked": checked,
                        "first_broken_index": first_seq,
                        "reason": "trace_receipt_mismatch",
                    }
            return {
                "valid": True,
                "entries_checked": checked,
                "first_broken_index": None,
                "reason": "ok",
            }

    @staticmethod
    def _override_verdict(
        current_verdict: str,
        payload: dict[str, Any] | None,
        policy_override: Any,
    ) -> tuple[str, bool]:
        """Returns (new_verdict, would_block) for a candidate policy override."""
        if policy_override is None:
            return current_verdict, current_verdict == "blocked"
        if isinstance(policy_override, str):
            return policy_override, policy_override == "blocked"
        if not isinstance(policy_override, dict):
            return current_verdict, current_verdict == "blocked"

        blocked = bool(policy_override.get("force_block", False))
        action: dict[str, Any] = {}
        if payload and payload.get("tool_payload"):
            try:
                parsed = json.loads(payload["tool_payload"])
                if isinstance(parsed, dict):
                    action = parsed
            except (TypeError, json.JSONDecodeError):
                action = {}
        tool_name = str(action.get("tool_name", ""))
        blocked_tools = policy_override.get("blocked_tools") or []
        if tool_name and tool_name in blocked_tools:
            blocked = True
        max_risk = policy_override.get("max_risk")
        if max_risk is not None:
            try:
                risk = float(action.get("estimated_risk", 0.0))
                if risk > float(max_risk):
                    blocked = True
            except (TypeError, ValueError):
                pass
        explicit = policy_override.get("action_verdict")
        if isinstance(explicit, str) and not blocked:
            return explicit, explicit == "blocked"
        if blocked:
            if policy_override.get("policy_mode") == "shadow":
                return "shadow_allow", True
            return "blocked", True
        return current_verdict, False

    def replay(
        self,
        trace_id: str,
        from_step: int = 0,
        policy_override: Any = None,
        model_tier_override: str | None = None,
        evaluator: Callable[..., dict[str, Any]] | None = None,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            rows = self._trace_rows(trace_id)
            if not rows:
                raise KeyError(f"Unknown trace_id: {trace_id}")
            self._check_trace_tenant(rows, tenant_id)
            start = max(0, int(from_step))
            steps: list[dict[str, Any]] = []
            any_fork = False
            overrides_present = bool(
                policy_override is not None
                or model_tier_override is not None
                or evaluator is not None
            )
            for row in rows:
                payload = self.get_payload(row["payload_id"], tenant_id=row["tenant_id"])
                step = self._row_to_dict(row)
                step["payload_available"] = payload is not None
                step["forked"] = False
                step_index = int(row["step_index"])
                if step_index >= start and overrides_present:
                    if callable(evaluator):
                        override = evaluator(
                            dict(step),
                            payload,
                            policy_override,
                            model_tier_override,
                        )
                        if isinstance(override, dict):
                            step.update(override)
                        any_fork = True
                    else:
                        new_tier = model_tier_override or step["model_tier"]
                        new_verdict, would_block = self._override_verdict(
                            step["action_verdict"], payload, policy_override
                        )
                        if new_tier != step["model_tier"]:
                            step["model_tier"] = new_tier
                            any_fork = True
                        if new_verdict != step["action_verdict"] or would_block:
                            step["action_verdict"] = new_verdict
                            step["would_block"] = would_block
                            any_fork = True
                    step["forked"] = True
                steps.append(step)
            replay_hash = hashlib.sha256(canonical_json(steps).encode("utf-8")).hexdigest()
        return {
            "trace_id": trace_id,
            "tenant_id": rows[0]["tenant_id"],
            "from_step": start,
            "forked": bool(start > 0 or any_fork),
            "entry_count": len(steps),
            "steps": steps,
            "replay_hash": replay_hash,
        }

    def training_rows(self, tenant_id: str | None = None) -> list[dict[str, Any]]:
        """Returns joined trace/payload metadata for offline router training."""
        with self._lock:
            if tenant_id is None:
                rows = self._conn.execute(
                    """
                    SELECT e.*, p.raw_prompt
                    FROM audit_entries e
                    JOIN audit_payloads p ON p.payload_id = e.payload_id
                    ORDER BY e.seq ASC
                    """
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT e.*, p.raw_prompt
                    FROM audit_entries e
                    JOIN audit_payloads p ON p.payload_id = e.payload_id
                    WHERE e.tenant_id = ?
                    ORDER BY e.seq ASC
                    """,
                    (tenant_id,),
                ).fetchall()
        output: list[dict[str, Any]] = []
        for row in rows:
            verdict = str(row["action_verdict"])
            accepted = verdict not in {"blocked", "denied", "approval_required"}
            output.append(
                {
                    "seq": int(row["seq"]),
                    "tenant_id": row["tenant_id"],
                    "trace_id": row["trace_id"],
                    "step_index": int(row["step_index"]),
                    "prompt": row["raw_prompt"],
                    "prompt_hash": row["prompt_hash"],
                    "model_id": row["model_id"],
                    "model_tier": row["model_tier"],
                    "routing_score": float(row["routing_score"]),
                    "retrieved_doc_hashes": json.loads(row["retrieved_doc_hashes"]),
                    "action_verdict": verdict,
                    "accepted": accepted,
                    "label": 1 if accepted and row["model_tier"] == "student" else 0,
                    "as_of_timestamp": row["as_of_timestamp"],
                    "timestamp": float(row["timestamp"]),
                    "outcome_signal": str(row["outcome_signal"]),
                    "failure_cluster_key": str(row["failure_cluster_key"]),
                    "trust_tier": str(row["trust_tier"] or ""),
                    "tainted": bool(row["tainted"]),
                    "doc_id": str(row["doc_id"] or ""),
                    "topic_key": str(row["topic_key"] or ""),
                }
            )
        return output

    def close(self) -> None:
        with self._lock:
            self._conn.close()


__all__ = [
    "GENESIS_HASH",
    "HASHED_FIELDS",
    "AuditLedger",
    "canonical_json",
    "compute_entry_hash",
    "sha256_text",
    "verify_receipt",
    "verify_signature",
]
