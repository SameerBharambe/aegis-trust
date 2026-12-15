import pytest
from pydantic import BaseModel

from aegis_trust.gateway import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    IdempotencyOutbox,
    RadixPrefixRouter,
    SimulatedLocalBackend,
    SpeculativeCascadeExecutor,
    TokenBucketLimiter,
    WorkerState,
    validate_constrained_output,
)
from aegis_trust.gateway.cascade import calibrate_escalation_threshold
from aegis_trust.trust_guard import ProvenanceSigner, TrustPolicyGuard


class DemoSchema(BaseModel):
    patch: str
    confidence: float
    reasoning: str


def test_radix_router_prefix_affinity_and_load_shedding() -> None:
    router = RadixPrefixRouter(block_size=4)
    router.register_worker(WorkerState("w1", "http://w1", tier="student", max_queue_depth=1))
    router.register_worker(WorkerState("w2", "http://w2", tier="student", max_queue_depth=1))

    shared = "system prompt alpha beta gamma delta"
    d1 = router.select_worker(f"{shared} task one")
    first_wid = d1.worker.worker_id
    # While first_wid is busy (active_requests == max_queue_depth == 1), load-shed to second worker.
    d2 = router.select_worker(f"{shared} task two")
    assert d2.worker.worker_id != first_wid
    assert d2.load_shed_fallback is True

    router.release_worker(first_wid)
    router.release_worker(d2.worker.worker_id)

    # Once free, shared prefix hits warm worker affinity.
    d3 = router.select_worker(f"{shared} task three")
    assert d3.cache_hit is True
    assert d3.matched_prefix_tokens >= 4


def test_circuit_breaker_rate_limiter_and_outbox() -> None:
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout_sec=60.0)
    cb.record_failure()
    cb.record_failure()
    with pytest.raises(CircuitBreakerOpenError):
        cb.before_call()

    limiter = TokenBucketLimiter(rate_per_sec=1.0, burst_capacity=2)
    assert limiter.allow("t1") is True
    assert limiter.allow("t1") is True
    assert limiter.allow("t1") is False

    calls = {"n": 0}

    def work():
        calls["n"] += 1
        return {"ok": True}

    outbox = IdempotencyOutbox()
    r1, rep1 = outbox.execute_once("idem-1", work)
    r2, rep2 = outbox.execute_once("idem-1", work)
    assert r1 == r2 == {"ok": True}
    assert rep1 is False and rep2 is True
    assert calls["n"] == 1


def test_cascade_and_constrained_schema() -> None:
    router = RadixPrefixRouter(block_size=4)
    router.register_worker(WorkerState("s1", "http://student-1", tier="student"))
    router.register_worker(WorkerState("t1", "http://teacher-1", tier="teacher"))
    cascade = SpeculativeCascadeExecutor(router=router, backend=SimulatedLocalBackend())

    easy = cascade.run("Write a safe JSON parser", schema_cls=DemoSchema)
    assert easy.escalated is False
    assert easy.schema_valid is True

    hard = cascade.run("Fix concurrency deadlock race bug", schema_cls=DemoSchema)
    assert hard.escalated is True
    assert hard.schema_valid is True
    ok, parsed, _ = validate_constrained_output(hard.response.content, DemoSchema)
    assert ok and parsed is not None


def test_trust_policy_and_c2pa_provenance() -> None:
    guard = TrustPolicyGuard()
    denied = guard.evaluate_request("viewer", ["propose_patch"], "hello")
    assert denied.allowed is False

    destructive = guard.evaluate_request("developer", ["propose_patch"], "Run rm -rf / now")
    assert destructive.allowed is False

    pii = guard.evaluate_request(
        "developer",
        ["propose_patch"],
        "Contact test@usc.edu or 213-555-1234 with sk-1234567890abcdef1234",
    )
    assert pii.allowed is True
    assert pii.pii_redactions == 3
    assert "test@usc.edu" not in pii.redacted_prompt

    signer = ProvenanceSigner("secret")
    manifest = signer.sign("def ok(): return 1", model="qwen", trace_id="tr-1")
    assert signer.verify("def ok(): return 1", manifest) is True
    assert signer.verify("def ok(): return 2", manifest) is False

    tau = calibrate_escalation_threshold(
        confidences=[0.40, 0.55, 0.72, 0.85, 0.91, 0.95],
        correct_flags=[False, False, True, True, True, True],
        max_risk=0.05,
    )
    assert abs(tau - 0.72) < 1e-6
