#!/usr/bin/env python3
"""CPU-only release and promotion gatekeeper for AegisTrust V2 artifacts.

Evaluates every candidate (rule, prompt/playbook, classic router, distilled adapter,
or BYOM checkpoint) against 5 mandatory checks plus a Pareto economics lock, then
emits an inspectable Promotion YAML. Passing candidates default to ``shadow`` only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegis_trust.evolution import (  # noqa: E402
    advance_promotion,
    dump_promotion_yaml,
    evaluate_promotion,
    load_evo_policy,
    rollback_promotion,
)


def evaluate_candidate(
    candidate: dict[str, Any],
    *,
    baseline: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
    target_tenant: str = "default",
    stage_upgraded: str = "qlora_sft",
    artifact: dict[str, Any] | None = None,
    residency: dict[str, Any] | None = None,
    allowed_residency: dict[str, Any] | None = None,
    replay_diff: dict[str, Any] | None = None,
    as_of_leakage: bool | None = None,
    raw_secret_count: int | None = None,
    redteam_bypass: bool | None = None,
) -> dict[str, Any]:
    return evaluate_promotion(
        candidate,
        baseline=baseline,
        policy=policy,
        target_tenant=target_tenant,
        stage_upgraded=stage_upgraded,
        artifact=artifact,
        residency=residency,
        allowed_residency=allowed_residency,
        replay_diff=replay_diff,
        as_of_leakage=as_of_leakage,
        raw_secret_count=raw_secret_count,
        redteam_bypass=redteam_bypass,
    )


def _load_mapping(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    source = Path(path)
    stripped = str(path).strip()
    if stripped and stripped[0] in "{[\n":
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError:
            data = yaml.safe_load(stripped)
    else:
        try:
            exists = source.exists()
        except OSError as exc:
            raise FileNotFoundError(f"File not found: {source}") from exc
        if not exists:
            raise FileNotFoundError(f"File not found: {source}")
        text = source.read_text(encoding="utf-8")
        data = yaml.safe_load(text) if source.suffix.lower() in {".yaml", ".yml"} else None
        if data is None:
            data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {source}")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a V2 promotion candidate.")
    parser.add_argument("--candidate", required=True, help="Candidate metrics/provenance YAML/JSON")
    parser.add_argument("--baseline", default="", help="Optional baseline metrics YAML/JSON")
    parser.add_argument("--replay-diff", default="", help="Optional Replay-as-CI report JSON")
    parser.add_argument("--policy", default=str(ROOT / "configs" / "evo_policy.yaml"))
    parser.add_argument("--tenant", default="default")
    parser.add_argument("--stage", default="qlora_sft")
    parser.add_argument("--out", default="promotion.yaml")
    args = parser.parse_args(argv)
    try:
        candidate = _load_mapping(args.candidate) or {}
        baseline = _load_mapping(args.baseline or None)
        replay_diff = _load_mapping(args.replay_diff or None)
        policy = load_evo_policy(args.policy) if args.policy else None
        report = evaluate_candidate(
            candidate,
            baseline=baseline,
            policy=policy,
            target_tenant=args.tenant,
            stage_upgraded=args.stage,
            replay_diff=replay_diff,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError, yaml.YAMLError) as exc:
        print(f"Promotion gate error: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dump_promotion_yaml(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "decision": report["decision"],
                "check_summary": report["check_summary"],
                "out": str(out),
            },
            sort_keys=True,
        )
    )
    return 0


__all__ = [
    "advance_promotion",
    "dump_promotion_yaml",
    "evaluate_candidate",
    "evaluate_promotion",
    "load_evo_policy",
    "main",
    "rollback_promotion",
]


if __name__ == "__main__":
    raise SystemExit(main())
