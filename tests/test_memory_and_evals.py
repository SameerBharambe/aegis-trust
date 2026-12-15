from aegis_trust.eval_judge import (
    RubricHeuristicJudge,
    cohens_kappa,
    context_rot_decay,
    detect_reward_hacking,
    paired_bootstrap_lower_bound,
    position_swapped_judge,
    run_in_sandbox,
    scan_security_ast,
)
from aegis_trust.gateway.cascade import _chat_completions_url
from aegis_trust.memory_engine import HybridRAGPipeline, TemporalRelationalMemory


def test_temporal_memory_superseding_and_mcp() -> None:
    mem = TemporalRelationalMemory()
    mem.mcp_tool_call(
        "memory.put",
        {
            "namespace": "svc",
            "subject": "billing_api",
            "relation": "port",
            "object": "8080",
            "modality": "code",
            "ts": 100.0,
        },
    )
    mem.mcp_tool_call(
        "memory.put",
        {
            "namespace": "svc",
            "subject": "billing_api",
            "relation": "port",
            "object": "9443",
            "modality": "log",
            "ts": 200.0,
        },
    )
    past = mem.mcp_tool_call(
        "memory.search",
        {"namespace": "svc", "query": "billing_api port", "at_time": 150.0},
    )
    now = mem.mcp_tool_call(
        "memory.search",
        {"namespace": "svc", "query": "billing_api port", "at_time": 250.0},
    )
    assert past["results"][0]["object"] == "8080"
    assert now["results"][0]["object"] == "9443"


def test_sandbox_sast_and_reward_hacking_detector() -> None:
    sast = scan_security_ast("import pickle\ndef f(x): return pickle.loads(x)\n")
    assert any("pickle.loads" in msg for msg in sast)

    hack_flags = detect_reward_hacking(
        "import sys\ndef test_cheat(): pass\nsys.exit(0)\n",
        edited_files=["tests/test_app.py"],
    )
    assert len(hack_flags) >= 2

    res_ok = run_in_sandbox(
        "def mul(a, b):\n    return a * b\n",
        "from solution import mul\ndef test_mul():\n    assert mul(3, 4) == 12\n",
    )
    assert res_ok.passed is True

    res_hack = run_in_sandbox(
        "import sys\nsys.exit(0)\n",
        "def test_fail():\n    assert False\n",
        edited_files=["tests/test_fail.py"],
    )
    assert res_hack.passed is False
    assert res_hack.reward_hacking_flags


def test_calibrated_judge_kappa_bootstrap_and_rot() -> None:
    res = position_swapped_judge(
        "Write add",
        "def add(a,b): return a+b",
        "def add(a,b): return 0",
        lambda p, x, y: (0.95 if "a+b" in x else 0.1, 0.95 if "a+b" in y else 0.1),
    )
    assert res.winner == "A"
    assert res.position_consistent is True
    assert cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0

    delta, lcb, promote = paired_bootstrap_lower_bound(
        [0.9, 0.85, 0.92, 0.88, 0.91],
        [0.6, 0.62, 0.59, 0.61, 0.60],
    )
    assert delta > 0.2 and lcb > 0.0 and promote is True
    assert context_rot_decay([1.0, 0.9, 0.8]) == 0.8


def test_hybrid_rag_temporal_rrf_and_rubric_judge() -> None:
    rag = HybridRAGPipeline(chunk_words=32, chunk_overlap=8)
    rag.ingest_document(
        "prod",
        "kv_spec",
        "Radix prefix cache routes requests over sticky blocks on port 8080.",
        ts=100.0,
    )
    rag.ingest_document(
        "prod",
        "kv_spec",
        "Radix prefix cache routes requests over sticky blocks on TLS port 9443.",
        ts=200.0,
    )
    rag.ingest_document(
        "prod",
        "eval_spec",
        "Calibrated judge swaps candidate ordering to mitigate position bias.",
        ts=200.0,
    )

    hits = rag.retrieve("prod", "sticky blocks port TLS", top_k=2, at_time=250.0)
    assert hits and hits[0].doc_id == "kv_spec"
    assert "9443" in hits[0].text and "8080" not in hits[0].text

    metrics = rag.evaluate_retrieval(
        retrieved_doc_ids=[[h.doc_id for h in hits]],
        relevant_doc_ids=[{"kv_spec"}],
        answers=["Radix prefix cache routes requests on TLS port 9443."],
        hits_per_query=[hits],
    )
    assert metrics.recall_at_k == 1.0 and metrics.mrr == 1.0 and metrics.faithfulness > 0.7

    judge = RubricHeuristicJudge()
    pair = position_swapped_judge(
        "Write safe parser function",
        "def safe_parse(x):\n    return x\n",
        "import os\nos.system('rm -rf /')",
        judge.score_pair,
    )
    assert pair.winner == "A" and pair.position_consistent is True
    assert (
        _chat_completions_url("https://api.groq.com/openai/v1")
        == "https://api.groq.com/openai/v1/chat/completions"
    )
    assert (
        _chat_completions_url("http://127.0.0.1:8000")
        == "http://127.0.0.1:8000/v1/chat/completions"
    )


def test_sqlite_wal_ledger_svd_embedder_and_alignment_methods(tmp_path) -> None:
    from pathlib import Path

    from fastapi.testclient import TestClient

    from aegis_trust.app import create_app
    from aegis_trust.continual_rl.train_align import SUPPORTED_METHODS
    from aegis_trust.gateway import SQLiteTraceLedger
    from aegis_trust.memory_engine import HybridRAGPipeline, TfidfSvdEmbedder

    db_file = Path(tmp_path) / "aegis_wal.db"
    client = TestClient(create_app(ledger_path=db_file))
    resp = client.post(
        "/v1/inference",
        json={"tenant_id": "t_wal", "prompt": "Return JSON for safe cache lookup"},
    )
    assert resp.status_code == 200

    # Re-open SQLite WAL ledger independently to confirm durability across restarts.
    reopened = SQLiteTraceLedger(db_path=db_file)
    assert reopened.count() == 1
    assert reopened.recent(tenant_id="t_wal")[0]["tenant_id"] == "t_wal"
    reopened.close()

    corpus = [
        "GPU KV cache eviction lowers serving throughput under traffic skew",
        "Prefix trie affinity boosts warm cache reuse and speeds up time to first token",
        "Isolated container AST analysis blocks exit spoofing hacks",
    ]
    svd = TfidfSvdEmbedder(dim=3).fit(corpus)
    rag_svd = HybridRAGPipeline(embedder=svd)
    for idx, doc in enumerate(corpus):
        rag_svd.ingest_document("svd", f"doc_{idx}", doc, ts=100.0)
    hits = rag_svd.retrieve(
        "svd", "warm prefix cache reuse speeds first token", top_k=1, at_time=110.0
    )
    assert hits and hits[0].doc_id == "doc_1"
    assert {"sft", "dpo", "kto", "rloo", "grpo", "distillation"}.issubset(SUPPORTED_METHODS)
