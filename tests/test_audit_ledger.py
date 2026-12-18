import base64
import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from aegis_trust.audit_ledger import (
    GENESIS_HASH,
    AuditLedger,
    canonical_json,
    compute_entry_hash,
    sha256_text,
    verify_receipt,
)

KEY_A = b"\x11" * 32
KEY_B = b"\x22" * 32


def _append_basic(ledger: AuditLedger, trace_id: str = "trace-1", **overrides):
    kwargs = {
        "tenant_id": "tenant-a",
        "trace_id": trace_id,
        "step_index": 0,
        "raw_prompt": "hello world",
        "retrieved_text": "doc text",
        "model_id": "student-3b",
        "model_tier": "student",
        "router_version": "router-v1",
        "policy_version": "policy-v1",
        "routing_score": 0.91,
        "action_verdict": "allow",
        "timestamp": 1000.0,
        "as_of_timestamp": 900.0,
    }
    kwargs.update(overrides)
    return ledger.append(**kwargs)


def test_hash_formula_matches_exact_canonical_payload() -> None:
    payload = {
        "tenant_id": "t",
        "trace_id": "tr",
        "step_index": 2,
        "prompt_hash": "a" * 64,
        "retrieved_doc_hashes": ["b" * 64],
        "model_id": "m",
        "model_tier": "teacher",
        "router_version": "r",
        "policy_version": "p",
        "routing_score": 0.5,
        "action_verdict": "allow",
        "tool_io_hash": "c" * 64,
        "timestamp": 123.0,
        "as_of_timestamp": None,
    }
    expected_canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    expected = hashlib.sha256((GENESIS_HASH + expected_canonical).encode("utf-8")).hexdigest()
    assert compute_entry_hash(GENESIS_HASH, payload) == expected
    assert canonical_json(payload) == expected_canonical
    assert sha256_text("abc") == hashlib.sha256(b"abc").hexdigest()


def test_concurrent_append_integrity(tmp_path: Path) -> None:
    db = tmp_path / "concurrent.db"
    ledger = AuditLedger(db_path=db, private_key=KEY_A)
    try:

        def worker(idx: int) -> str:
            return ledger.append(
                tenant_id="tenant-c",
                trace_id=f"trace-{idx % 4}",
                step_index=idx,
                raw_prompt=f"prompt {idx}",
                model_id="student",
                model_tier="student",
                router_version="r1",
                policy_version="p1",
                timestamp=float(idx),
            )["entry_hash"]

        with ThreadPoolExecutor(max_workers=8) as pool:
            hashes = list(pool.map(worker, range(32)))
        assert len(set(hashes)) == 32
        assert ledger.count() == 32
        result = ledger.verify()
        assert result["valid"] is True
        assert result["entries_checked"] == 32
        assert result["first_broken_index"] is None
    finally:
        ledger.close()


def test_tampered_row_is_detected(tmp_path: Path) -> None:
    db = tmp_path / "tamper.db"
    ledger = AuditLedger(db_path=db, private_key=KEY_A)
    try:
        _append_basic(ledger, step_index=0, timestamp=1.0)
        _append_basic(ledger, step_index=1, timestamp=2.0)
        _append_basic(ledger, step_index=2, timestamp=3.0)
        assert ledger.verify()["valid"] is True

        conn = sqlite3.connect(db)
        conn.execute(
            "UPDATE audit_entries SET prompt_hash = ? WHERE seq = 2",
            ("f" * 64,),
        )
        conn.commit()
        conn.close()

        result = ledger.verify()
        assert result["valid"] is False
        assert result["first_broken_index"] == 2
        assert result["reason"] == "hash_mismatch"
    finally:
        ledger.close()


def test_deleted_row_is_detected(tmp_path: Path) -> None:
    db = tmp_path / "delete.db"
    ledger = AuditLedger(db_path=db, private_key=KEY_A)
    try:
        _append_basic(ledger, step_index=0, timestamp=1.0)
        _append_basic(ledger, step_index=1, timestamp=2.0)
        _append_basic(ledger, step_index=2, timestamp=3.0)

        conn = sqlite3.connect(db)
        conn.execute("DELETE FROM audit_entries WHERE seq = 2")
        conn.commit()
        conn.close()

        result = ledger.verify()
        assert result["valid"] is False
        assert result["first_broken_index"] == 2
        assert result["reason"] == "sequence_gap"
    finally:
        ledger.close()


def test_full_file_rewrite_fails_ed25519_verification(tmp_path: Path) -> None:
    db = tmp_path / "rewrite.db"
    ledger = AuditLedger(db_path=db, private_key=KEY_A)
    try:
        _append_basic(ledger, trace_id="original", step_index=0, timestamp=1.0)
        original_pub = ledger.public_key_hex
        assert ledger.verify()["valid"] is True

        # Simulate an attacker who rewrites the whole SQLite file from row 0 with a
        # fresh consistent chain signed by their own key.
        conn = sqlite3.connect(db)
        for table in (
            "audit_entries",
            "audit_payloads",
            "audit_heads",
            "audit_trace_receipts",
        ):
            conn.execute(f"DELETE FROM {table}")
        conn.commit()
        conn.close()

        attacker = AuditLedger(db_path=db, private_key=KEY_B)
        try:
            _append_basic(attacker, trace_id="forged", step_index=0, timestamp=2.0)
            attacker_receipt = attacker.get_trace_receipt("forged")
            assert verify_receipt(attacker_receipt, expected_public_key=attacker.public_key_hex)
            assert not verify_receipt(attacker_receipt, expected_public_key=original_pub)
        finally:
            attacker.close()

        result = ledger.verify()
        assert result["valid"] is False
        assert result["reason"] == "public_key_mismatch"
        # Even if the head key is changed to the attacker key, verification against the
        # pinned original key must fail.
        result_pinned = ledger.verify(trusted_public_key=original_pub)
        assert result_pinned["valid"] is False
    finally:
        ledger.close()


def test_missing_head_and_receipt_signature_tamper_are_detected(tmp_path: Path) -> None:
    db = tmp_path / "head.db"
    ledger = AuditLedger(db_path=db, private_key=KEY_A)
    try:
        _append_basic(ledger, trace_id="trace-head", step_index=0, timestamp=1.0)
        receipt = ledger.get_trace_receipt("trace-head")
        assert verify_receipt(receipt, expected_public_key=ledger.public_key_hex)
        receipt["trace_id"] = "changed"
        assert not verify_receipt(receipt, expected_public_key=ledger.public_key_hex)

        conn = sqlite3.connect(db)
        conn.execute("DELETE FROM audit_heads WHERE id = 1")
        conn.commit()
        conn.close()
        result = ledger.verify()
        assert result["valid"] is False
        assert result["reason"] == "missing_head"
    finally:
        ledger.close()


def test_fingerprint_pinning_changes_entry_hash() -> None:
    base = {
        "tenant_id": "t",
        "trace_id": "tr",
        "step_index": 0,
        "prompt_hash": "a" * 64,
        "retrieved_doc_hashes": [],
        "model_id": "m1",
        "model_tier": "student",
        "router_version": "r1",
        "policy_version": "p1",
        "routing_score": 0.7,
        "action_verdict": "allow",
        "tool_io_hash": "b" * 64,
        "timestamp": 1.0,
        "as_of_timestamp": None,
    }
    baseline = compute_entry_hash(GENESIS_HASH, base)
    for field, value in (
        ("model_id", "m2"),
        ("router_version", "r2"),
        ("policy_version", "p2"),
        ("as_of_timestamp", 0.5),
    ):
        changed = dict(base)
        changed[field] = value
        assert compute_entry_hash(GENESIS_HASH, changed) != baseline


def test_crypto_shredding_preserves_chain_and_replay(tmp_path: Path) -> None:
    db = tmp_path / "shred.db"
    ledger = AuditLedger(db_path=db, private_key=KEY_A)
    try:
        entry = _append_basic(
            ledger,
            trace_id="trace-shred",
            step_index=0,
            raw_prompt="secret prompt value",
            retrieved_text="secret retrieved text",
            tool_payload='{"tool_name":"read_docs"}',
            timestamp=10.0,
        )
        assert ledger.verify()["valid"] is True
        assert ledger.get_payload(entry["payload_id"])["raw_prompt"] == "secret prompt value"

        assert ledger.delete_payload(entry["payload_id"], tenant_id="tenant-a") is True
        assert ledger.get_payload(entry["payload_id"]) is None
        assert ledger.verify()["valid"] is True
        trace = ledger.get_trace("trace-shred", tenant_id="tenant-a")
        assert trace["entries"][0]["payload_available"] is False
        replay = ledger.replay("trace-shred", tenant_id="tenant-a")
        assert replay["steps"][0]["payload_available"] is False

        other = _append_basic(
            ledger,
            tenant_id="tenant-b",
            trace_id="trace-b",
            step_index=0,
            raw_prompt="tenant b secret",
            timestamp=11.0,
        )
        assert ledger.delete_tenant_payloads("tenant-b") == 1
        assert ledger.get_payload(other["payload_id"]) is None
        assert ledger.verify()["valid"] is True
    finally:
        ledger.close()


def test_step_n_fork_replay_is_deterministic_and_applies_overrides(tmp_path: Path) -> None:
    db = tmp_path / "replay.db"
    ledger = AuditLedger(db_path=db, private_key=KEY_A)
    try:
        action_payloads = [
            json.dumps(
                {
                    "tool_name": "read_docs",
                    "args": {"query": "policy"},
                    "required_scope": "read_docs",
                    "estimated_risk": 0.1,
                }
            ),
            json.dumps(
                {
                    "tool_name": "delete_file",
                    "args": {"path": "/tmp/x"},
                    "required_scope": "delete_file",
                    "estimated_risk": 0.9,
                }
            ),
            json.dumps(
                {
                    "tool_name": "query_memory",
                    "args": {"query": "x"},
                    "required_scope": "query_memory",
                    "estimated_risk": 0.2,
                }
            ),
        ]
        for idx, tool_payload in enumerate(action_payloads):
            _append_basic(
                ledger,
                trace_id="fork-me",
                step_index=idx,
                raw_prompt=f"step {idx}",
                tool_payload=tool_payload,
                action_verdict="allow",
                timestamp=float(100 + idx),
                as_of_timestamp=50.0,
            )

        original = ledger.replay("fork-me", tenant_id="tenant-a")
        assert original["forked"] is False
        assert [step["action_verdict"] for step in original["steps"]] == [
            "allow",
            "allow",
            "allow",
        ]

        policy = {"blocked_tools": ["delete_file"], "policy_mode": "enforce"}
        fork1 = ledger.replay(
            "fork-me",
            from_step=1,
            policy_override=policy,
            model_tier_override="teacher",
            tenant_id="tenant-a",
        )
        fork2 = ledger.replay(
            "fork-me",
            from_step=1,
            policy_override=policy,
            model_tier_override="teacher",
            tenant_id="tenant-a",
        )
        assert fork1["forked"] is True
        assert fork1["steps"][0]["forked"] is False
        assert fork1["steps"][0]["model_tier"] == "student"
        assert fork1["steps"][0]["action_verdict"] == "allow"
        assert fork1["steps"][1]["forked"] is True
        assert fork1["steps"][1]["model_tier"] == "teacher"
        assert fork1["steps"][1]["action_verdict"] == "blocked"
        assert fork1["steps"][1]["would_block"] is True
        assert fork1["steps"][2]["model_tier"] == "teacher"
        assert fork1["steps"][2]["action_verdict"] == "allow"
        assert fork1["replay_hash"] == fork2["replay_hash"]
        assert fork1["replay_hash"] != original["replay_hash"]

        shadow = ledger.replay(
            "fork-me",
            from_step=1,
            policy_override={"blocked_tools": ["delete_file"], "policy_mode": "shadow"},
            tenant_id="tenant-a",
        )
        assert shadow["steps"][1]["action_verdict"] == "shadow_allow"
        assert shadow["steps"][1]["would_block"] is True
    finally:
        ledger.close()


def test_receipts_env_keys_tenant_isolation_and_training_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "receipts.db"
    monkeypatch.setenv("AEGIS_AUDIT_ED25519_PRIVATE_KEY", KEY_A.hex())
    ledger = AuditLedger(db_path=db)
    try:
        entry = _append_basic(ledger, trace_id="t-tenant", step_index=0)
        receipt = ledger.get_trace_receipt("t-tenant", tenant_id="tenant-a")
        assert ledger.verify_receipt(receipt) is True
        assert verify_receipt(receipt, expected_public_key=ledger.public_key_hex) is True
        assert receipt["model_id"] == "student-3b"
        assert receipt["router_version"] == "router-v1"
        assert receipt["policy_version"] == "policy-v1"

        with pytest.raises(PermissionError):
            ledger.get_trace("t-tenant", tenant_id="tenant-b")
        with pytest.raises(PermissionError):
            ledger.get_trace_receipt("t-tenant", tenant_id="tenant-b")
        with pytest.raises(PermissionError):
            ledger.get_payload(entry["payload_id"], tenant_id="tenant-b")
        with pytest.raises(PermissionError):
            ledger.delete_payload(entry["payload_id"], tenant_id="tenant-b")

        rows = ledger.training_rows(tenant_id="tenant-a")
        assert len(rows) == 1
        assert rows[0]["prompt"] == "hello world"
        assert rows[0]["accepted"] is True
    finally:
        ledger.close()

    # Base64 seed is also accepted.
    monkeypatch.setenv("AEGIS_AUDIT_ED25519_PRIVATE_KEY", base64.b64encode(KEY_A).decode("ascii"))
    ledger2 = AuditLedger(db_path=":memory:")
    try:
        _append_basic(ledger2, trace_id="t2")
        assert ledger2.verify()["valid"] is True
    finally:
        ledger2.close()
