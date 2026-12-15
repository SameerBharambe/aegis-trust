from concurrent.futures import ThreadPoolExecutor

from aegis_trust.gateway import (
    IdempotencyOutbox,
    RadixPrefixRouter,
    SimulatedLocalBackend,
    SpeculativeCascadeExecutor,
    TelemetryCollector,
    TraceEvent,
    WorkerState,
)
from aegis_trust.memory_engine import TemporalRelationalMemory


def test_concurrent_gateway_and_memory_thread_safety() -> None:
    router = RadixPrefixRouter(block_size=4, max_affinity_per_node=2)
    router.register_worker(WorkerState("s1", "http://s1", tier="student", max_queue_depth=4))
    router.register_worker(WorkerState("s2", "http://s2", tier="student", max_queue_depth=4))
    router.register_worker(WorkerState("t1", "http://t1", tier="teacher", max_queue_depth=8))

    cascade = SpeculativeCascadeExecutor(router=router, backend=SimulatedLocalBackend())
    telemetry = TelemetryCollector()
    outbox = IdempotencyOutbox()
    memory = TemporalRelationalMemory()

    def worker_task(idx: int) -> bool:
        prompt = f"shared system prompt prefix block alpha beta task {idx}"
        payload, _ = outbox.execute_once(
            f"key-{idx % 32}",
            lambda: {"content": cascade.run(prompt).response.content},
        )
        memory.ingest_fact("svc", f"node_{idx % 8}", "status", f"ok_{idx}", ts=float(idx + 1))
        telemetry.record(
            TraceEvent(
                trace_id=f"conc-{idx}",
                tenant_id="load",
                tier="student",
                worker_id="s1",
                model="qwen2.5-coder-3b",
                cache_hit=True,
                escalated=False,
                schema_valid=True,
                ttft_ms=5.0,
                tpot_ms=1.0,
                total_ms=12.0,
                prompt_tokens=16,
                completion_tokens=16,
                estimated_cost_usd=0.00001,
                policy_allowed=True,
                provenance_hash="abc",
            )
        )
        return bool(payload["content"])

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(worker_task, range(64)))

    assert all(results)
    assert telemetry.summary()["count"] == 64
    stats = router.stats()
    assert stats["s1"]["active_requests"] == 0
    assert stats["s2"]["active_requests"] == 0
    assert stats["t1"]["active_requests"] == 0
