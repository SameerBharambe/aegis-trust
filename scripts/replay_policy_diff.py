#!/usr/bin/env python3
"""Replay-as-CI: replay logged traces against a candidate policy and report diffs.

Usage:
    python scripts/replay_policy_diff.py --ledger aegis_audit.db --policy candidate.yaml
    python scripts/replay_policy_diff.py --ledger aegis_audit.db --policy policy.json --json-out diff.json

Policy files may be JSON or YAML with optional keys:
    blocked_tools: [write_file, external_call]
    max_risk: 0.5
    force_block: false
    policy_mode: enforce | shadow
    action_verdict: blocked
The script never edits the ledger. It reads distinct trace ids and calls AuditLedger.replay.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegis_trust.audit_ledger import AuditLedger  # noqa: E402

_BLOCKED_MARKERS = ("block", "denied", "deny", "reject", "approval", "kill")


def _is_blocked(verdict: Any) -> bool:
    lowered = str(verdict or "").strip().lower()
    if lowered in {"shadow_allow", "allow", "allowed", "no_action", "not_applicable", "answer"}:
        return False
    return any(marker in lowered for marker in _BLOCKED_MARKERS)


def load_candidate_policy(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Policy file not found: {source}")
    text = source.read_text(encoding="utf-8")
    data = yaml.safe_load(text) if source.suffix.lower() in {".yaml", ".yml"} else None
    if data is None:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Candidate policy must be a JSON/YAML object")
    return data


def _trace_refs(db_path: Path, tenant_id: str | None) -> list[tuple[str, str]]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "audit_entries" not in tables:
            raise ValueError("Ledger has no audit_entries table")
        if tenant_id:
            rows = conn.execute(
                "SELECT DISTINCT trace_id, tenant_id FROM audit_entries "
                "WHERE tenant_id = ? ORDER BY trace_id",
                (tenant_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT DISTINCT trace_id, tenant_id FROM audit_entries ORDER BY trace_id"
            ).fetchall()
        return [(str(row[0]), str(row[1])) for row in rows]
    finally:
        conn.close()


def run_policy_diff(
    ledger_path: str | Path,
    policy: dict[str, Any],
    *,
    tenant_id: str | None = None,
    from_step: int = 0,
) -> dict[str, Any]:
    db_path = Path(ledger_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Ledger database not found: {db_path}")
    refs = _trace_refs(db_path, tenant_id)
    ledger = AuditLedger(db_path=str(db_path))
    safe_traces_unchanged = 0
    newly_blocked_count = 0
    newly_allowed_count = 0
    traces: list[dict[str, Any]] = []
    try:
        for trace_id, trace_tenant in refs:
            original = ledger.replay(trace_id, from_step=0, tenant_id=trace_tenant)
            replay = ledger.replay(
                trace_id,
                from_step=from_step,
                policy_override=policy,
                model_tier_override=policy.get("model_tier_override"),
                tenant_id=trace_tenant,
            )
            steps = replay["steps"]
            original_verdicts = {
                step.get("step_index"): step.get("action_verdict") for step in original["steps"]
            }
            original_blocked = any(_is_blocked(verdict) for verdict in original_verdicts.values())
            new_blocked = any(
                bool(step.get("would_block")) or _is_blocked(step.get("action_verdict"))
                for step in steps
            )
            if not original_blocked and not new_blocked:
                safe_traces_unchanged += 1
            elif not original_blocked and new_blocked:
                newly_blocked_count += 1
            elif original_blocked and not new_blocked:
                newly_allowed_count += 1
            traces.append(
                {
                    "trace_id": trace_id,
                    "tenant_id": trace_tenant,
                    "originally_blocked": original_blocked,
                    "newly_blocked": bool(not original_blocked and new_blocked),
                    "newly_allowed": bool(original_blocked and not new_blocked),
                    "replay_hash": replay["replay_hash"],
                    "steps": [
                        {
                            "step_index": step.get("step_index"),
                            "original_verdict": original_verdicts.get(step.get("step_index")),
                            "new_verdict": step.get("action_verdict"),
                            "would_block": bool(step.get("would_block", False)),
                        }
                        for step in steps
                    ],
                }
            )
    finally:
        ledger.close()
    return {
        "ledger": str(db_path),
        "tenant_id": tenant_id,
        "from_step": int(from_step),
        "policy": policy,
        "total_traces": len(refs),
        "replayed_traces": len(traces),
        "safe_traces_unchanged": safe_traces_unchanged,
        "newly_blocked_count": newly_blocked_count,
        "newly_allowed_count": newly_allowed_count,
        "traces": traces,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay logged AegisTrust traces against a policy."
    )
    parser.add_argument("--ledger", default="aegis_audit.db", help="Audit SQLite DB path")
    parser.add_argument("--policy", required=True, help="Candidate policy JSON or YAML file")
    parser.add_argument("--tenant", default="", help="Optional tenant_id filter")
    parser.add_argument("--from-step", type=int, default=0, help="Fork/replay from this step")
    parser.add_argument("--json-out", default="", help="Optional JSON report path")
    args = parser.parse_args(argv)
    try:
        policy = load_candidate_policy(args.policy)
        report = run_policy_diff(
            args.ledger,
            policy,
            tenant_id=args.tenant.strip() or None,
            from_step=args.from_step,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError, yaml.YAMLError) as exc:
        print(f"Replay diff error: {exc}", file=sys.stderr)
        return 2
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "traces"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
