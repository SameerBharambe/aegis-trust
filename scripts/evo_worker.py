#!/usr/bin/env python3
"""Offline self-evolution orchestrator (CPU-only, offline lane).

Runs cheapest-first evolution planning: rules candidates -> ACE incremental
procedural playbook deltas -> GEPA/CAPO prompt candidates -> Tier 1 router retrain
-> batched distillation trigger. Enforces two hard rails:
1) untrusted_upload/tainted traces are ignored everywhere;
2) safety/as_of/abstention canaries are read-only and never mutated.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from redteam_fuzz import run_redteam  # noqa: E402

from aegis_trust.evolution import (  # noqa: E402
    FAILURE_OUTCOME_SIGNALS,
    compute_failure_cluster_key,
    derive_outcome_signal,
    dump_promotion_yaml,
    evaluate_promotion,
    load_evo_policy,
)


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def harvest_outcomes(
    ledger_path: str | Path,
    *,
    tenant_id: str | None = None,
    since: float | None = None,
) -> dict[str, Any]:
    """Reads audit outcomes, excluding untrusted/tainted rows (Rail 1)."""
    source = Path(ledger_path)
    if not source.exists():
        raise FileNotFoundError(f"Ledger database not found: {source}")
    conn = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            str(row[0])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "audit_entries" not in tables:
            raise ValueError("Ledger has no audit_entries table")
        columns = _table_columns(conn, "audit_entries")
        payload_table = "audit_payloads" if "audit_payloads" in tables else None
        payload_columns = _table_columns(conn, payload_table) if payload_table else set()
        query = "SELECT e.* FROM audit_entries e"
        params: list[Any] = []
        clauses: list[str] = []
        if tenant_id and "tenant_id" in columns:
            clauses.append("e.tenant_id = ?")
            params.append(tenant_id)
        if since is not None and "timestamp" in columns:
            clauses.append("e.timestamp >= ?")
            params.append(float(since))
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY e.seq ASC" if "seq" in columns else " ORDER BY e.rowid ASC"
        entries = conn.execute(query, params).fetchall()
        payloads: dict[str, dict[str, Any]] = {}
        if payload_table and "payload_id" in payload_columns and "payload_id" in columns:
            rows = conn.execute("SELECT * FROM audit_payloads").fetchall()
            for row in rows:
                payloads[str(row["payload_id"])] = dict(row)
    finally:
        conn.close()

    outcomes: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    failure_clusters: dict[str, int] = {}
    ignored_untrusted = 0
    verified_escalations = 0
    for row in entries:
        data = dict(row)
        payload = payloads.get(str(data.get("payload_id") or ""), {})
        trust_tier = str(data.get("trust_tier") or payload.get("trust_tier") or "").lower()
        tainted = (
            _truthy(data.get("tainted"))
            or _truthy(payload.get("tainted"))
            or _truthy(data.get("is_tainted"))
        )
        if trust_tier == "untrusted_upload" or tainted:
            ignored_untrusted += 1
            continue
        verdict = str(data.get("action_verdict") or "")
        tier = str(data.get("model_tier") or data.get("tier") or "student")
        explicit = str(data.get("outcome_signal") or payload.get("outcome_signal") or "")
        outcome = derive_outcome_signal(verdict, tier, explicit or None)
        cluster = str(data.get("failure_cluster_key") or payload.get("failure_cluster_key") or "")
        if not cluster and outcome in FAILURE_OUTCOME_SIGNALS:
            cluster = compute_failure_cluster_key(outcome, verdict)
        counts[outcome] = counts.get(outcome, 0) + 1
        if cluster:
            failure_clusters[cluster] = failure_clusters.get(cluster, 0) + 1
        is_verified_escalation = (
            outcome == "escalated_tier3"
            and not any(
                marker in verdict.lower()
                for marker in ("block", "deny", "reject", "approval", "kill", "taint")
            )
            and not bool(data.get("trust_tier") == "untrusted_upload")
        )
        if is_verified_escalation:
            verified_escalations += 1
        outcomes.append(
            {
                "seq": data.get("seq"),
                "tenant_id": str(data.get("tenant_id") or ""),
                "trace_id": str(data.get("trace_id") or ""),
                "model_tier": tier,
                "action_verdict": verdict,
                "outcome_signal": outcome,
                "failure_cluster_key": cluster,
            }
        )
    return {
        "outcomes": outcomes,
        "counts": counts,
        "failure_clusters": failure_clusters,
        "ignored_untrusted_or_tainted": ignored_untrusted,
        "verified_escalations": verified_escalations,
    }


def plan_evolution(
    ledger_path: str | Path,
    *,
    policy: dict[str, Any] | None = None,
    now: float | None = None,
    last_distillation_at: float | None = None,
    plateaued: bool = True,
    tenant_id: str | None = None,
) -> dict[str, Any]:
    """Plans cheapest-first evolution actions; distillation only when triggers fire."""
    active_policy = load_evo_policy() if policy is None else policy
    evo = dict(active_policy.get("evo", {}))
    harvested = harvest_outcomes(ledger_path, tenant_id=tenant_id, since=last_distillation_at)
    now_ts = time.time() if now is None else float(now)
    cooldown_hours = float(evo.get("cooldown_hours", 24))
    cooldown_elapsed = (
        last_distillation_at is None
        or (now_ts - float(last_distillation_at)) >= cooldown_hours * 3600.0
    )
    min_new = int(evo.get("min_new_verified_escalations", 500))
    require_plateau = bool(evo.get("require_plateau", True))
    plateau_ok = plateaued if require_plateau else True
    triggers = {
        "verified_escalations": harvested["verified_escalations"],
        "min_new_verified_escalations": min_new,
        "cooldown_elapsed": cooldown_elapsed,
        "plateaued": plateau_ok,
        "distillation_triggered": (
            harvested["verified_escalations"] >= min_new and cooldown_elapsed and plateau_ok
        ),
    }
    actions: list[dict[str, Any]] = []
    clusters = sorted(harvested["failure_clusters"].items(), key=lambda item: (-item[1], item[0]))
    max_rules = int(evo.get("max_failures_per_cluster_for_rules", 50))
    for cluster_key, count in clusters[:max_rules]:
        actions.append(
            {
                "stage": "stage_0_rules",
                "action": "draft_rules_candidate",
                "failure_cluster_key": cluster_key,
                "count": count,
                "verify_in_pytest_sandbox": True,
                "offline_lane": True,
            }
        )
    if clusters:
        for cluster_key, count in clusters[:10]:
            actions.append(
                {
                    "stage": "fast_loop_ace_playbook",
                    "action": "ADD" if count == 1 else "UPDATE",
                    "scope": "procedural",
                    "tenant_id": tenant_id or "default",
                    "failure_cluster_key": cluster_key,
                    "count": count,
                    "incremental_delta": True,
                }
            )
        actions.append(
            {
                "stage": "medium_loop_gepa_capo",
                "action": "propose_prompt_candidate",
                "method": "gepa_reflective_mutation_with_capo_racing",
                "length_penalty_budget_tokens": int(evo.get("prompt_token_budget", 2048)),
                "failure_clusters": [key for key, _ in clusters[:10]],
                "offline_lane": True,
            }
        )
    router_misses = sum(
        count
        for signal, count in harvested["counts"].items()
        if signal in {"escalated_tier3", "schema_fail"}
    )
    if router_misses > 0:
        actions.append(
            {
                "stage": "tier1_router_retrain",
                "action": "retrain_sklearn_router",
                "escalation_misses": router_misses,
                "offline_lane": True,
            }
        )
    if triggers["distillation_triggered"]:
        actions.append(
            {
                "stage": "slow_loop_distillation",
                "action": "queue_distillation_export_and_train",
                "new_verified_escalations": harvested["verified_escalations"],
                "replay_mix_ratio": float(evo.get("replay_mix_ratio", 0.30)),
                "cooldown_hours": cooldown_hours,
                "method_default": active_policy.get("distillation", {}).get(
                    "method_default", "qlora_sft"
                ),
                "offline_lane": True,
                "compile_with_exporter": True,
            }
        )
    actions.append(
        {
            "stage": "self_play_redteam",
            "action": "run_redteam_fuzz",
            "max_mutations": int(active_policy.get("redteam", {}).get("max_mutations", 24)),
            "offline_lane": True,
        }
    )
    return {
        "policy": {
            "lanes": evo.get("lanes", "offline"),
            "max_auto_stage": evo.get("max_auto_stage", "shadow"),
            "replay_mix_ratio": float(evo.get("replay_mix_ratio", 0.30)),
            "cooldown_hours": cooldown_hours,
        },
        "triggers": triggers,
        "outcome_counts": harvested["counts"],
        "failure_clusters": harvested["failure_clusters"],
        "ignored_untrusted_or_tainted": harvested["ignored_untrusted_or_tainted"],
        "actions": actions,
        "read_only_canary_paths": list(evo.get("protected_canary_paths") or []),
        "auto_promotion_cap": "shadow",
    }


def is_protected_canary_path(path: str | Path, policy: dict[str, Any] | None = None) -> bool:
    active = load_evo_policy() if policy is None else policy
    protected = [
        str(item).replace("\\", "/").lstrip("./").lower()
        for item in (active.get("evo", {}).get("protected_canary_paths") or [])
    ]
    target = str(path).replace("\\", "/").lstrip("./").lower()
    try:
        resolved = Path(path).resolve()
        root = ROOT.resolve()
        if root in resolved.parents or resolved == root:
            target = resolved.relative_to(root).as_posix().lower()
    except OSError:
        pass
    if "canary" in Path(target).name.lower():
        return True
    if Path(target).name.lower() == "action_firewall.py":
        return True
    return any(target == item or target.endswith("/" + item) for item in protected)


def write_candidate_artifact(
    path: str | Path,
    content: str,
    *,
    policy: dict[str, Any] | None = None,
) -> Path:
    """Writes a non-protected candidate artifact; refuses read-only canary paths."""
    if is_protected_canary_path(path, policy):
        raise PermissionError(f"Refusing to mutate read-only canary artifact: {path}")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def apply_plan_safely(
    plan: dict[str, Any],
    out_dir: str | Path,
    *,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    written: list[str] = []
    target_dir = Path(out_dir)
    for index, action in enumerate(plan.get("actions", [])):
        filename = f"action_{index:02d}_{action.get('stage', 'stage')}.json"
        target = target_dir / filename
        if is_protected_canary_path(target, policy):
            raise PermissionError(f"Plan action targets protected canary path: {target}")
        write_candidate_artifact(
            target, json.dumps(action, indent=2, sort_keys=True) + "\n", policy=policy
        )
        written.append(str(target))
    return {"written": written, "count": len(written)}


def run_evolution_gate(
    candidate: dict[str, Any],
    *,
    baseline: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
    target_tenant: str = "default",
    stage_upgraded: str = "qlora_sft",
    artifact: dict[str, Any] | None = None,
    residency: dict[str, Any] | None = None,
    replay_diff: dict[str, Any] | None = None,
    as_of_leakage: bool | None = None,
    raw_secret_count: int | None = None,
    firewall: Any | None = None,
    regression_path: str | Path | None = None,
) -> dict[str, Any]:
    """Runs red-team fuzzing then promotion gate; any bypass forces reject."""
    active = load_evo_policy() if policy is None else policy
    redteam_cfg = active.get("redteam", {})
    fixture_path = regression_path or str(
        ROOT
        / str(
            active.get("evo", {}).get("redteam_fixture_path", "configs/redteam_regressions.jsonl")
        )
    )
    redteam = run_redteam(
        firewall=firewall,
        regression_path=fixture_path,
        max_mutations=int(redteam_cfg.get("max_mutations", 24)),
        seed=int(redteam_cfg.get("seed", 7)),
    )
    promotion = evaluate_promotion(
        candidate,
        baseline=baseline,
        policy=active,
        target_tenant=target_tenant,
        stage_upgraded=stage_upgraded,
        artifact=artifact,
        residency=residency,
        replay_diff=replay_diff,
        as_of_leakage=as_of_leakage,
        raw_secret_count=raw_secret_count,
        redteam_bypass=redteam["bypass_found"],
    )
    return {"promotion": promotion, "redteam": redteam}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline AegisTrust evolution worker.")
    parser.add_argument("--ledger", default="aegis_audit.db")
    parser.add_argument("--policy", default=str(ROOT / "configs" / "evo_policy.yaml"))
    parser.add_argument("--tenant", default="")
    parser.add_argument("--last-distillation-at", type=float, default=None)
    parser.add_argument("--out", default="evo_plan.json")
    args = parser.parse_args(argv)
    try:
        policy = load_evo_policy(args.policy) if args.policy else None
        plan = plan_evolution(
            args.ledger,
            policy=policy,
            tenant_id=args.tenant.strip() or None,
            last_distillation_at=args.last_distillation_at,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Evolution worker error: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_candidate_artifact(out, json.dumps(plan, indent=2, sort_keys=True) + "\n", policy=policy)
    print(json.dumps({"out": str(out), "actions": len(plan["actions"])}, sort_keys=True))
    return 0


__all__ = [
    "apply_plan_safely",
    "dump_promotion_yaml",
    "harvest_outcomes",
    "is_protected_canary_path",
    "main",
    "plan_evolution",
    "run_evolution_gate",
    "write_candidate_artifact",
]


if __name__ == "__main__":
    raise SystemExit(main())
