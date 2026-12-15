# AGENTS.md — AegisTrust

Repository conventions for contributors and AI coding agents:

- **Package layout:** `src/aegis_trust/` (`gateway/`, `trust_guard/`, `agent_runtime/`, `memory_engine/`, `eval_judge/`, `continual_rl/`, `ui/`).
- **Mandatory checks before committing:**
  1. `uv run pytest -v` (all unit, API, sandbox, and 64-thread concurrency tests must pass)
  2. `uv run bandit -r src/ -ll` (0 Medium/High SAST findings)
  3. `uv run python benchmarks/run_bench.py`
- **Security invariants:** Never bypass `TrustPolicyGuard` PII redaction or RBAC checks; never disable `detect_reward_hacking` in `eval_judge/sandbox.py`; avoid unpinned remote dataset downloads.
