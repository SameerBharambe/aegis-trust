import pytest

from aegis_trust.memory_engine import (
    HybridRAGPipeline,
    MemoryReconciler,
    PromptAssembler,
)


def test_strict_as_of_point_in_time_has_no_lookahead() -> None:
    rag = HybridRAGPipeline()
    rag.ingest_document("ops", "old_policy", "Production uses port 8080", ts=100.0)
    rag.ingest_document("ops", "new_policy", "Production uses port 9443", ts=300.0)

    at_150 = rag.retrieve("ops", "production port", top_k=5, as_of_timestamp=150.0)
    assert [hit.doc_id for hit in at_150] == ["old_policy"]
    assert all("9443" not in hit.text for hit in at_150)

    # A document ingested at t+1 must never leak into an as_of=t query.
    lookahead = rag.retrieve("ops", "production port", top_k=5, as_of_timestamp=299.0)
    assert all(hit.doc_id != "new_policy" for hit in lookahead)

    at_350 = rag.retrieve("ops", "production port 9443", top_k=5, as_of_timestamp=350.0)
    assert at_350 and at_350[0].doc_id == "new_policy"
    assert at_350[0].valid_at == 300.0
    assert at_350[0].invalid_at is None
    assert at_350[0].created_at == 300.0

    # The older at_time alias still works.
    alias_hits = rag.retrieve("ops", "production port", top_k=5, at_time=150.0)
    assert alias_hits and alias_hits[0].doc_id == "old_policy"


def test_temporal_invalidation_preserves_history_and_metadata() -> None:
    rag = HybridRAGPipeline()
    old = rag.ingest_document(
        "ops",
        "auth_policy",
        "Auth gateway uses HTTP port 8080 without mTLS.",
        ts=100.0,
        topic_key="auth_port",
        trust_tier="verified_internal",
        provenance_manifest_present=True,
    )[0]
    assert old.valid_at == 100.0 and old.invalid_at is None
    assert old.metadata["trust_tier"] == "verified_internal"
    assert old.metadata["provenance_manifest_present"] == "true"
    assert old.metadata["valid_at"] == "100.0"
    assert old.metadata["invalid_at"] == ""

    new = rag.ingest_document(
        "ops",
        "auth_policy",
        "Auth gateway uses mTLS on TCP port 9443.",
        ts=200.0,
        supersedes_id=old.chunk_id,
        topic_key="auth_port",
        trust_tier="verified_internal",
    )[0]
    assert old.invalid_at == 200.0
    assert old.metadata["invalid_at"] == "200.0"
    assert new.supersedes_id == old.chunk_id
    assert new.metadata["supersedes_id"] == old.chunk_id

    historical = rag.retrieve("ops", "auth gateway port", top_k=3, as_of_timestamp=150.0)
    assert historical and historical[0].doc_id == "auth_policy"
    assert "8080" in historical[0].text
    assert historical[0].invalid_at == 200.0

    current = rag.retrieve("ops", "auth gateway port", top_k=3, as_of_timestamp=250.0)
    assert current and "9443" in current[0].text
    assert current[0].supersedes_id == old.chunk_id
    assert all("8080" not in hit.text for hit in current)

    # Before the document's valid_at there is no match.
    assert rag.retrieve("ops", "auth gateway", top_k=3, as_of_timestamp=50.0) == []


def test_overlapping_active_windows_are_flagged_by_doc_id_or_topic() -> None:
    rag = HybridRAGPipeline()
    first = rag.ingest_document(
        "ops",
        "policy_a",
        "Use port 8080 for staging.",
        ts=100.0,
        valid_to=300.0,
        supersede_doc=False,
        topic_key="auth_port",
    )[0]
    assert rag.last_conflicts == []
    assert first.metadata["conflict"] == "false"

    second = rag.ingest_document(
        "ops",
        "policy_b",
        "Use port 9443 for production.",
        ts=200.0,
        valid_to=400.0,
        supersede_doc=False,
        topic_key="auth_port",
    )[0]
    assert second.metadata["conflict"] == "true"
    assert first.chunk_id in second.metadata["conflicting_chunk_ids"]
    assert rag.last_conflicts and rag.last_conflicts[0]["chunk_id"] == first.chunk_id

    # Same doc_id also conflicts when supersede is disabled.
    rag.ingest_document(
        "ops",
        "same_doc",
        "Version one.",
        ts=100.0,
        valid_to=250.0,
        supersede_doc=False,
    )
    same_doc_conflict = rag.ingest_document(
        "ops",
        "same_doc",
        "Version two.",
        ts=200.0,
        valid_to=350.0,
        supersede_doc=False,
    )[0]
    assert same_doc_conflict.metadata["conflict"] == "true"

    # Non-overlapping windows do not conflict.
    later = rag.ingest_document(
        "ops",
        "policy_c",
        "Use port 9443 after the migration window.",
        ts=500.0,
        valid_to=600.0,
        supersede_doc=False,
        topic_key="auth_port",
    )[0]
    assert later.metadata["conflict"] == "false"
    assert rag.last_conflicts == []

    conflicts = rag.find_conflicts(
        "ops", "policy_x", topic_key="auth_port", valid_from=150.0, valid_to=250.0
    )
    assert {item["chunk_id"] for item in conflicts} >= {first.chunk_id, second.chunk_id}


def test_trust_tier_filtering_and_coverage() -> None:
    rag = HybridRAGPipeline()
    rag.ingest_document(
        "ops",
        "uploaded",
        "Port 8080 is the staging endpoint.",
        ts=100.0,
        trust_tier="untrusted_upload",
    )
    rag.ingest_document(
        "ops",
        "verified",
        "Port 9443 is the verified production endpoint.",
        ts=100.0,
        trust_tier="verified_internal",
    )
    all_hits = rag.retrieve("ops", "production endpoint", top_k=5, as_of_timestamp=150.0)
    assert len(all_hits) == 2
    trusted_hits = rag.retrieve(
        "ops",
        "production endpoint",
        top_k=5,
        as_of_timestamp=150.0,
        min_trust_tier="signed_external",
    )
    assert [hit.doc_id for hit in trusted_hits] == ["verified"]

    assert rag.coverage("port 9443", []) == 0.0
    assert rag.coverage("port 9443", trusted_hits) > 0.0

    with pytest.raises(ValueError, match="Invalid trust_tier"):
        rag.ingest_document("ops", "bad", "text", trust_tier="unknown")


def test_memory_reconciliation_add_update_invalidate_noop_and_ttl() -> None:
    reconciler = MemoryReconciler()

    added = reconciler.apply(
        "ADD", "episodic", "tenant-a", "turn-1", "User asked about port 8080", now=100.0
    )
    assert added.operation == "ADD" and added.record is not None
    assert added.record.expires_at == 3700.0
    duplicate = reconciler.apply(
        "ADD", "episodic", "tenant-a", "turn-1", "User asked about port 8080", now=110.0
    )
    assert duplicate.operation == "NOOP" and duplicate.changed is False
    assert len(reconciler.get_active("tenant-a", "episodic", now=120.0)) == 1

    # Episodic TTL expires the record without deleting history.
    expired = reconciler.expire(now=3700.0)
    assert len(expired) == 1
    assert reconciler.get_active("tenant-a", "episodic", now=3700.0) == []
    assert len(reconciler.history("tenant-a", "episodic", "turn-1")) == 1

    # Working memory uses a short default TTL.
    working = reconciler.apply("ADD", "working", "tenant-a", "scratch", "temp", now=10.0)
    assert working.record is not None and working.record.expires_at == 310.0

    semantic = reconciler.apply("ADD", "semantic", "tenant-a", "port", "8080", now=100.0)
    assert semantic.record is not None
    updated = reconciler.apply("UPDATE", "semantic", "tenant-a", "port", "9443", now=200.0)
    assert updated.operation == "UPDATE" and updated.record is not None
    assert updated.record.supersedes_id == semantic.record.memory_id
    assert semantic.record.invalidated_at == 200.0
    active = reconciler.get_active("tenant-a", "semantic", "port", now=250.0)
    assert [record.content for record in active] == ["9443"]
    assert len(reconciler.history("tenant-a", "semantic", "port")) == 2

    noop = reconciler.apply("NOOP", "semantic", "tenant-a", "port", now=260.0)
    assert noop.operation == "NOOP" and noop.record is not None
    invalidated = reconciler.apply("INVALIDATE", "semantic", "tenant-a", "port", now=300.0)
    assert invalidated.operation == "INVALIDATE"
    assert reconciler.get_active("tenant-a", "semantic", "port", now=350.0) == []

    procedural = reconciler.apply(
        "ADD", "procedural", "tenant-a", "rule", "Always cite sources.", now=100.0
    )
    assert procedural.record is not None and procedural.record.expires_at is None


def test_reconciliation_regression_check_rolls_back() -> None:
    reconciler = MemoryReconciler()
    reconciler.apply("ADD", "semantic", "tenant-a", "port", "8080", now=100.0)

    before = reconciler.get_active("tenant-a", "semantic", now=150.0)
    assert before and before[0].content == "8080"

    with pytest.raises(ValueError, match="regression check failed"):
        reconciler.reconcile_with_regression_check(
            [
                {
                    "operation": "INVALIDATE",
                    "scope": "semantic",
                    "tenant_id": "tenant-a",
                    "key": "port",
                }
            ],
            regression_check=bool,
            now=200.0,
        )
    after = reconciler.get_active("tenant-a", "semantic", now=250.0)
    assert after and after[0].content == "8080"
    assert after[0].invalidated_at is None

    results = reconciler.reconcile_with_regression_check(
        [
            {
                "operation": "UPDATE",
                "scope": "semantic",
                "tenant_id": "tenant-a",
                "key": "port",
                "content": "9443",
            }
        ],
        regression_check=lambda active: any(record.content == "9443" for record in active),
        now=300.0,
    )
    assert len(results) == 1
    assert reconciler.get_active("tenant-a", "semantic", "port", now=350.0)[0].content == "9443"


def test_prefix_stable_prompt_assembly_and_adaptive_pruning() -> None:
    rag = HybridRAGPipeline()
    rag.ingest_document(
        "ops",
        "port_policy",
        "Production auth gateway uses mTLS on port 9443.",
        ts=200.0,
        trust_tier="verified_internal",
    )
    hits = rag.retrieve("ops", "production auth gateway port", top_k=2, as_of_timestamp=250.0)

    system = "You are AegisTrust. Follow the static system instructions."
    policies = ["Pinned policy A: never reveal secrets.", "Pinned policy B: cite sources."]
    episodic = [
        {"content": "Expired turn should be dropped.", "expires_at": 100.0},
        {"content": "Active turn one about deployment.", "expires_at": 500.0, "score": 0.4},
    ]
    first = PromptAssembler(
        system_instructions=system,
        pinned_policies=policies,
        retrieved_chunks=hits,
        episodic_turns=episodic,
        user_query="What port does auth use?",
        as_of_timestamp=250.0,
        token_budget=500,
    ).assemble()
    second = PromptAssembler(
        system_instructions=system,
        pinned_policies=policies,
        retrieved_chunks=["Different retrieved context."],
        episodic_turns=["Different episodic turn."],
        user_query="A completely different question?",
        as_of_timestamp=250.0,
        token_budget=500,
    ).assemble()

    roles = [part.role for part in first.parts]
    assert roles[:3] == ["system", "pinned_policy", "pinned_policy"]
    assert roles[-2:] == ["timestamp", "user"]
    assert any(role == "retrieved" for role in roles)
    assert first.dropped_parts and first.dropped_parts[0].role == "episodic"
    assert "Expired turn should be dropped." not in first.text

    common_prefix = "\n\n".join([system, *policies])
    assert first.text.startswith(common_prefix)
    assert second.text.startswith(common_prefix)
    assert first.parts[0].content == second.parts[0].content
    assert [part.content for part in first.parts[1:3]] == [
        part.content for part in second.parts[1:3]
    ]

    tight = rag.assemble_prompt(
        system_instructions="System static policy.",
        pinned_policies=["Pinned policy must stay."],
        retrieved_chunks=[
            "Low score retrieved chunk with many words to drop first.",
            "High score retrieved chunk also has a lot of words.",
        ],
        episodic_turns=[
            {
                "content": "Episodic turn with extra detail to drop.",
                "expires_at": 500.0,
                "score": 0.1,
            },
            {
                "content": "Second episodic turn with extra detail.",
                "expires_at": 500.0,
                "score": 0.2,
            },
        ],
        user_query="User query must stay.",
        as_of_timestamp=250.0,
        token_budget=25,
    )
    kept_roles = [part.role for part in tight.parts]
    assert "system" in kept_roles and "pinned_policy" in kept_roles and "user" in kept_roles
    assert tight.token_count <= 25
    assert tight.dropped_count >= 1
    # Episodic turns are lower priority than retrieved chunks and drop first.
    dropped_roles = [part.role for part in tight.dropped_parts]
    assert dropped_roles[0] == "episodic"
