"""Deterministic property-style and adversarial checks for V2 invariants."""

from __future__ import annotations

import random

from aegis_trust.action_firewall import ActionFirewall
from aegis_trust.audit_ledger import HASHED_FIELDS, AuditLedger, compute_entry_hash
from aegis_trust.masking import ReversibleMasker
from aegis_trust.memory_engine import HybridRAGPipeline, PromptAssembler


def _base_payload() -> dict[str, object]:
    return {
        "tenant_id": "tenant-a",
        "trace_id": "trace-1",
        "step_index": 0,
        "prompt_hash": "a" * 64,
        "retrieved_doc_hashes": ["b" * 64],
        "model_id": "student-3b",
        "model_tier": "student",
        "router_version": "router-v1",
        "policy_version": "policy-v1",
        "routing_score": 0.91,
        "action_verdict": "allow",
        "tool_io_hash": "c" * 64,
        "timestamp": 100.0,
        "as_of_timestamp": 90.0,
    }


def test_hash_chain_changes_when_any_hashed_field_changes() -> None:
    base = _base_payload()
    assert set(base) == set(HASHED_FIELDS)
    original = compute_entry_hash("0" * 64, base)
    mutations: dict[str, object] = {
        "step_index": 1,
        "routing_score": 0.5,
        "as_of_timestamp": 95.0,
        "retrieved_doc_hashes": ["d" * 64],
        "action_verdict": "blocked",
    }
    for field in HASHED_FIELDS:
        changed = dict(base)
        changed[field] = mutations.get(field, f"changed-{field}" if field != "step_index" else 2)
        assert compute_entry_hash("0" * 64, changed) != original, field


def test_replay_determinism_property_random_policies() -> None:
    rng = random.Random(7)
    ledger = AuditLedger(db_path=":memory:")
    try:
        trace_ids: list[str] = []
        for index in range(10):
            trace_id = f"prop-trace-{index}"
            trace_ids.append(trace_id)
            steps = rng.randint(1, 3)
            for step in range(steps):
                ledger.append(
                    tenant_id="tenant-prop",
                    trace_id=trace_id,
                    step_index=step,
                    raw_prompt=f"prompt {index}-{step}",
                    model_id="student-3b",
                    model_tier="student" if step == 0 else "teacher",
                    router_version="router-v1",
                    policy_version="policy-v1",
                    action_verdict=rng.choice(["allow", "approval_required"]),
                    tool_payload=(
                        '{"estimated_risk": 0.8, "tool_name": "write_file"}' if step == 0 else ""
                    ),
                    as_of_timestamp=float(100 + index),
                )
        for trace_id in trace_ids:
            policy = {
                "force_block": rng.choice([True, False]),
                "policy_mode": rng.choice(["enforce", "shadow"]),
                "max_risk": rng.choice([0.2, 0.7, 1.0]),
            }
            first = ledger.replay(trace_id, policy_override=policy, tenant_id="tenant-prop")
            second = ledger.replay(trace_id, policy_override=policy, tenant_id="tenant-prop")
            assert first["replay_hash"] == second["replay_hash"]
            assert first["entry_count"] == second["entry_count"]
        assert ledger.verify()["valid"] is True
    finally:
        ledger.close()


def test_masker_property_no_raw_secret_and_consistency() -> None:
    rng = random.Random(11)
    masker = ReversibleMasker()
    for index in range(15):
        email = f"user{index}@example.com"
        secret = f"sk-{rng.randrange(10**15):015d}"
        text = f"Email {email} with key {secret} once, then {email} again."
        first = masker.mask(text, session_id="s")
        second = masker.mask(text, session_id="s")
        assert first.masked_text == second.masked_text
        assert email not in first.masked_text
        assert secret not in first.masked_text
        redacted = masker.redact_for_storage(text)
        assert email not in redacted and secret not in redacted
        assert masker.unmask(first.masked_text, session_id="s", authorized=True) == text
        assert email not in masker.unmask(first.masked_text, session_id="s", authorized=False)
        assert secret not in masker.unmask(first.masked_text, session_id="s", authorized=False)
        masker.clear_session("s")


def test_as_of_property_excludes_future_and_invalidated_docs() -> None:
    rng = random.Random(13)
    rag = HybridRAGPipeline(chunk_words=20, chunk_overlap=5)
    windows: list[tuple[float, float | None, float]] = []
    for index in range(12):
        start = float(rng.randrange(50, 250))
        valid_to = None if index % 3 == 0 else start + float(rng.randrange(10, 100))
        created = start + float(rng.randrange(0, 20))
        rag.ingest_document(
            "prop",
            f"doc-{index}",
            f"Policy {index} microservice timeout limit value_{index}.",
            ts=start,
            valid_to=valid_to,
            created_at=created,
            supersede_doc=False,
            trust_tier="verified_internal",
        )
        windows.append((start, valid_to, created))
    for as_of in (40.0, 75.0, 120.0, 180.0, 260.0, 320.0):
        hits = rag.retrieve(
            "prop",
            "policy microservice timeout value",
            top_k=20,
            as_of_timestamp=float(as_of),
        )
        for hit in hits:
            created = hit.created_at if hit.created_at is not None else hit.valid_from
            assert created <= as_of
            assert hit.valid_from <= as_of
            assert hit.valid_to is None or as_of < hit.valid_to
        expected_doc_ids = {
            f"doc-{index}"
            for index, (start, valid_to, created) in enumerate(windows)
            if created <= as_of and start <= as_of and (valid_to is None or as_of < valid_to)
        }
        assert {hit.doc_id for hit in hits} <= expected_doc_ids


def test_prefix_stability_property_and_firewall_schema_fuzz() -> None:
    first = PromptAssembler(
        system_instructions="static system rule",
        pinned_policies=["pinned policy A"],
        retrieved_chunks=["retrieved A"],
        user_query="question A",
        as_of_timestamp=100.0,
    ).assemble()
    second = PromptAssembler(
        system_instructions="static system rule",
        pinned_policies=["pinned policy A"],
        retrieved_chunks=["retrieved B changed"],
        user_query="question B",
        as_of_timestamp=200.0,
    ).assemble()
    assert first.text.startswith("static system rule\n\npinned policy A")
    assert second.text.startswith("static system rule\n\npinned policy A")

    firewall = ActionFirewall(policy_mode="enforce")
    rng = random.Random(19)
    valid_args = {"query": "docs", "top_k": 2}
    for _ in range(30):
        malformed: dict[str, object] = {
            "tool_name": "read_docs",
            "args": dict(valid_args),
            "required_scope": "read_docs",
            "estimated_risk": 0.1,
        }
        mutation = rng.choice(["extra_top", "extra_arg", "bad_type", "missing", "bad_risk"])
        if mutation == "extra_top":
            malformed["unexpected"] = True
        elif mutation == "extra_arg":
            args = dict(valid_args)
            args["unexpected"] = "x"
            malformed["args"] = args
        elif mutation == "bad_type":
            malformed["args"] = {"query": "docs", "top_k": rng.choice([True, "2", 0.5])}
        elif mutation == "missing":
            malformed.pop("required_scope")
        else:
            malformed["estimated_risk"] = rng.choice([-0.1, 1.1, float("nan")])
        decision = firewall.evaluate(
            malformed,
            capabilities={"read_docs"},
            trace_id="fuzz",
            step_index=0,
        )
        assert decision.allowed is False, mutation
        assert decision.would_block is True
        assert decision.violated_rule in {
            "schema_invalid",
            "schema_smuggling",
            "scope_mismatch",
            "missing_capability",
        }
