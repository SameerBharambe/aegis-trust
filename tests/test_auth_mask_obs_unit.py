from __future__ import annotations

import json
import re
import time

import pytest

from aegis_trust.auth import AuthContext, ScopedKeyStore, redact_key
from aegis_trust.lanes import LaneBusyError, LaneController
from aegis_trust.masking import ReversibleMasker
from aegis_trust.observability import (
    SpanRecorder,
    format_traceparent,
    latency_breakdown,
    new_w3c_trace_id,
    parse_traceparent,
)


def test_scoped_key_store_dev_mode_and_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = ScopedKeyStore(keys={})
    assert dev.configured is False
    assert dev.authenticate("Bearer anything", None) is None
    context, error = dev.authorize("tenant-a", "write", None)
    assert error is None
    assert context is not None
    assert context.tenant_id == "tenant-a"
    assert context.scopes == frozenset({"*"})
    assert context.authenticated is False

    env_keys = {
        "env-key": {"tenant_id": "env-tenant", "scopes": ["read", "query"]},
        "env-string-key": "string-tenant:ingest,audit",
    }
    monkeypatch.setenv("AEGIS_TEST_API_KEYS", json.dumps(env_keys))
    store = ScopedKeyStore(env_var="AEGIS_TEST_API_KEYS")
    assert store.configured is True
    env_ctx = store.authenticate(None, "env-key")
    assert env_ctx is not None
    assert env_ctx.tenant_id == "env-tenant"
    assert env_ctx.scopes == frozenset({"read", "query"})
    assert env_ctx.authenticated is True
    assert env_ctx.key_id and "env-key" not in env_ctx.key_id
    string_ctx = store.authenticate("Bearer env-string-key", None)
    assert string_ctx is not None
    assert string_ctx.tenant_id == "string-tenant"
    assert string_ctx.scopes == frozenset({"ingest", "audit"})


def test_scoped_key_authorize_tenant_and_scope_errors() -> None:
    store = ScopedKeyStore(
        keys={
            "key-one": {"tenant_id": "tenant-a", "scopes": ["read", "query"]},
            "key-two": "tenant-b:ingest",
        }
    )
    assert store.configured is True
    ctx, err = store.authenticate_detailed(None, None)
    assert ctx is None and err == "missing_api_key"
    ctx, err = store.authenticate_detailed("Bearer wrong-key", None)
    assert ctx is None and err == "invalid_api_key"

    auth = store.authenticate("Bearer key-one", None)
    assert auth is not None
    authorized, error = store.authorize("tenant-a", "read", auth)
    assert error is None and authorized is not None and authorized.tenant_id == "tenant-a"
    _, mismatch = store.authorize("tenant-b", "read", auth)
    assert mismatch == "tenant_mismatch"
    _, missing_scope = store.authorize("tenant-a", "write", auth)
    assert missing_scope == "insufficient_scope"
    _, missing = store.authorize("tenant-a", "read", None)
    assert missing == "missing_api_key"
    _, invalid = store.authorize("tenant-a", "read", None, auth_error="invalid_api_key")
    assert invalid == "invalid_api_key"

    admin = AuthContext("tenant-a", frozenset({"admin"}), "admin-id", True)
    authorized, error = store.authorize("tenant-a", "delete_file", admin)
    assert error is None and authorized is not None


def test_redact_key_never_exposes_raw_value() -> None:
    raw = "sk-super-secret-value-1234567890"
    redacted = redact_key(raw)
    assert raw not in redacted
    assert redacted.startswith("key#")
    assert redact_key(None) == "<missing>"


def test_reversible_masker_round_trip_and_storage_redaction() -> None:
    masker = ReversibleMasker()
    raw = (
        "Email alice@example.com, key sk-abcdefghijklmnop1234, "
        "Bearer tokenvalue123456, password=hunter2, SSN 123-45-6789, phone 213-555-1234."
    )
    result = masker.mask(raw, session_id="s1")
    assert result.count >= 6
    assert "alice@example.com" not in result.masked_text
    assert "sk-abcdefghijklmnop1234" not in result.masked_text
    assert "tokenvalue123456" not in result.masked_text
    assert "hunter2" not in result.masked_text
    assert "123-45-6789" not in result.masked_text
    assert "213-555-1234" not in result.masked_text
    assert "[AEGIS_EMAIL_1]" in result.masked_text
    assert "[AEGIS_SECRET_" in result.masked_text
    assert result.mapping
    raw_secrets = [
        "alice@example.com",
        "sk-abcdefghijklmnop1234",
        "tokenvalue123456",
        "hunter2",
        "123-45-6789",
        "213-555-1234",
    ]
    assert all(
        secret not in placeholder for secret in raw_secrets for placeholder in result.mapping
    )
    assert all(placeholder in result.masked_text for placeholder in result.mapping)

    assert masker.unmask(result.masked_text, session_id="s1", authorized=True) == raw
    assert (
        masker.unmask(result.masked_text, session_id="s1", authorized=False) == result.masked_text
    )
    assert (
        masker.unmask(result.masked_text, session_id="unknown", authorized=True)
        == result.masked_text
    )

    second = masker.mask("Again alice@example.com", session_id="s1")
    assert "[AEGIS_EMAIL_1]" in second.masked_text
    assert "alice@example.com" not in second.masked_text
    assert masker.mapping_size_for_session("s1") == 6

    stored = masker.redact_for_storage(raw)
    assert "alice@example.com" not in stored
    assert "hunter2" not in stored
    assert "sk-abcdefghijklmnop1234" not in stored
    assert stored != result.masked_text
    assert "[AEGIS_REDACTED_EMAIL]" in stored

    masker.clear_session("s1")
    assert masker.unmask(result.masked_text, session_id="s1", authorized=True) == result.masked_text
    assert masker.mapping_size == 0


def test_reversible_masker_custom_pattern_and_mapping_cap() -> None:
    masker = ReversibleMasker(patterns=[("ACCOUNT", r"ACCT-\d{6}")], max_mapping=1)
    first = masker.mask("ACCT-123456 and ACCT-654321", session_id="cap")
    assert "ACCT-123456" not in first.masked_text
    assert "ACCT-654321" not in first.masked_text
    assert masker.mapping_size_for_session("cap") <= 1
    assert "[AEGIS_ACCOUNT_1]" in first.masked_text
    assert "[AEGIS_ACCOUNT_LIMIT]" in first.masked_text
    restored = masker.unmask(first.masked_text, session_id="cap", authorized=True)
    assert "ACCT-123456" in restored
    assert "ACCT-654321" not in restored


def test_w3c_traceparent_and_span_recorder_latency() -> None:
    trace_id = new_w3c_trace_id()
    assert re.fullmatch(r"[0-9a-f]{32}", trace_id)
    assert trace_id != "0" * 32

    header = format_traceparent(trace_id)
    assert re.fullmatch(r"00-[0-9a-f]{32}-[0-9a-f]{16}-01", header)
    assert parse_traceparent(header) == trace_id
    assert parse_traceparent(f"00-{'0' * 32}-{'1' * 16}-01") is None
    assert parse_traceparent(f"ff-{trace_id}-{'1' * 16}-01") is None
    assert parse_traceparent("garbage") is None
    assert parse_traceparent(None) is None

    recorder = SpanRecorder(max_spans=3)
    recorder.record_span(
        "retrieval",
        trace_id,
        {"ttft_ms": 10.0, "gateway_overhead_ms": 2.0, "provider_latency_ms": 8.0},
    )
    with recorder.start_span("routing", trace_id, {"total_ms": 12.0}) as attrs:
        attrs["output_tokens_per_sec"] = 50.0
        time.sleep(0.001)
    recorder.record_span(
        "firewall",
        trace_id,
        {
            "ttft_ms": 20.0,
            "output_tokens_per_sec": 70.0,
            "gateway_overhead_ms": 4.0,
            "provider_latency_ms": 16.0,
            "total_ms": 22.0,
        },
    )
    assert len(recorder.spans) == 3
    assert recorder.recent(2)[-1]["name"] == "firewall"

    breakdown = latency_breakdown(recorder.spans)
    assert breakdown["ttft_ms"]["count"] == 2
    assert breakdown["ttft_ms"]["p50"] == 15.0
    assert breakdown["ttft_ms"]["p95"] >= 19.0
    assert breakdown["provider_latency_ms"]["p99"] >= 15.0
    assert breakdown["output_tokens_per_sec"]["count"] == 2
    empty = latency_breakdown([])
    assert empty["total_ms"] == {"p50": None, "p95": None, "p99": None, "count": 0}


def test_lane_controller_separates_online_and_offline() -> None:
    lanes = LaneController(online_limit=1, offline_limit=1)
    assert lanes.acquire("online") is True
    try:
        assert lanes.acquire("online") is False
        assert lanes.acquire("offline") is True
        try:
            with pytest.raises(LaneBusyError), lanes.slot("offline"):
                pass
            assert lanes.stats()["online"]["active"] == 1
            assert lanes.stats()["offline"]["active"] == 1
            assert lanes.stats()["offline"]["available"] == 0
        finally:
            lanes.release("offline")
    finally:
        lanes.release("online")
    with lanes.slot("online"):
        assert lanes.stats()["online"]["active"] == 1
    assert lanes.stats()["online"]["active"] == 0
    with pytest.raises(ValueError, match="unknown lane"):
        lanes.acquire("batch")
