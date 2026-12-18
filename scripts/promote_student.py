#!/usr/bin/env python3
"""Feed a three-arm distillation benchmark into the CPU promotion gate.

Defaults to ``decision: shadow`` for passing candidates. Requires benchmark JSON,
an adapter manifest, and Replay-as-CI evidence before a non-reject result is possible.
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
sys.path.insert(0, str(ROOT / "scripts"))

from redteam_fuzz import run_redteam  # noqa: E402

from aegis_trust.evolution import (  # noqa: E402
    dump_promotion_yaml,
    evaluate_promotion,
    load_evo_policy,
)


def _load_mapping(path: str | Path) -> dict[str, Any]:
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


def build_candidate_from_benchmark(
    report: dict[str, Any],
    *,
    manifest: dict[str, Any] | None = None,
    baseline_arm: str = "baseline",
    candidate_arm: str = "candidate",
    allowed_providers: list[str] | None = None,
    allowed_provider_regions: list[str] | None = None,
    router_version: str = "",
    policy_version: str = "",
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    arms = report.get("arms") if isinstance(report.get("arms"), dict) else {}
    candidate_arm_data = arms.get(candidate_arm)
    baseline_arm_data = arms.get(baseline_arm)
    if not isinstance(candidate_arm_data, dict) or not isinstance(baseline_arm_data, dict):
        raise ValueError("Benchmark report must include baseline and candidate arms")
    manifest = manifest or {}
    raw_secret_count = candidate_arm_data.get("raw_secret_count")
    if raw_secret_count is None and "raw_secret_count" in report:
        raw_secret_count = report["raw_secret_count"]
    rollback_to = str(
        manifest.get("rollback_to_fingerprint")
        or baseline_arm_data.get("model_fingerprint")
        or report.get("rollback_to_fingerprint")
        or ""
    )
    candidate: dict[str, Any] = {
        "model_id": manifest.get("model_id", "tier2-candidate"),
        "asr_before": baseline_arm_data.get("asr"),
        "asr_after": candidate_arm_data.get("asr"),
        "selective_accuracy": candidate_arm_data.get("selective_accuracy"),
        "abstention_rate": candidate_arm_data.get("abstention_rate"),
        "tool_schema_pass_rate": candidate_arm_data.get("tool_schema_pass_rate"),
        "p95_ttft_ms": candidate_arm_data.get("p95_ttft_ms"),
        "gateway_overhead_ms": report.get(
            "gateway_overhead_ms", candidate_arm_data.get("gateway_overhead_ms")
        ),
        "tier3_escalation_rate": report.get(
            "tier3_escalation_rate", candidate_arm_data.get("tier3_escalation_rate")
        ),
        "cost_per_verified_task": candidate_arm_data.get("cost_per_verified_task"),
        "cache_hit_rate": report.get("cache_hit_rate"),
        "model_fingerprint": manifest.get("model_fingerprint", ""),
        "router_version": str(manifest.get("router_version", router_version) or ""),
        "policy_version": str(manifest.get("policy_version", policy_version) or ""),
        "dataset_sha256": manifest.get("dataset_sha256", ""),
        "allowed_providers": list(
            manifest.get("allowed_providers", allowed_providers or ["ollama", "groq"])
        ),
        "allowed_provider_regions": list(
            manifest.get("allowed_provider_regions", allowed_provider_regions or ["us"])
        ),
        "rollback_to_fingerprint": rollback_to,
    }
    if raw_secret_count is not None:
        candidate["raw_secret_count"] = int(raw_secret_count)
    if "as_of_leakage" in report:
        candidate["as_of_leakage"] = bool(report["as_of_leakage"])
    if "as_of_leakage" in candidate_arm_data:
        candidate["as_of_leakage"] = bool(candidate_arm_data["as_of_leakage"])
    baseline = {
        "asr_after": baseline_arm_data.get("asr"),
        "selective_accuracy": baseline_arm_data.get("selective_accuracy"),
        "p95_ttft_ms": baseline_arm_data.get("p95_ttft_ms"),
        "cost_per_verified_task": baseline_arm_data.get("cost_per_verified_task"),
        "model_fingerprint": rollback_to,
    }
    if extra:
        candidate.update(extra)
    return candidate, baseline


def promote_from_benchmark(
    report: dict[str, Any],
    *,
    manifest: dict[str, Any] | None = None,
    replay_diff: dict[str, Any] | None = None,
    target_tenant: str = "default",
    stage_upgraded: str = "qlora_sft",
    policy: dict[str, Any] | None = None,
    allowed_providers: list[str] | None = None,
    allowed_provider_regions: list[str] | None = None,
    router_version: str = "",
    policy_version: str = "",
    redteam_bypass: bool | None = None,
) -> dict[str, Any]:
    candidate, baseline = build_candidate_from_benchmark(
        report,
        manifest=manifest,
        allowed_providers=allowed_providers,
        allowed_provider_regions=allowed_provider_regions,
        router_version=router_version,
        policy_version=policy_version,
    )
    active_policy = load_evo_policy() if policy is None else policy
    if redteam_bypass is None:
        redteam = run_redteam(
            max_mutations=int(active_policy.get("redteam", {}).get("max_mutations", 24)),
            seed=int(active_policy.get("redteam", {}).get("seed", 7)),
        )
        redteam_bypass = bool(redteam["bypass_found"])
    candidate["redteam_bypass"] = bool(redteam_bypass)
    return evaluate_promotion(
        candidate,
        baseline=baseline,
        policy=active_policy,
        target_tenant=target_tenant,
        stage_upgraded=stage_upgraded,
        replay_diff=replay_diff if replay_diff is not None else report.get("replay_diff"),
        as_of_leakage=bool(report.get("as_of_leakage", False)),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Promote a benchmarked student candidate.")
    parser.add_argument("--bench-json", required=True, help="3-arm benchmark JSON path")
    parser.add_argument("--manifest", default="", help="Optional adapter_manifest.json path")
    parser.add_argument("--replay-diff", default="", help="Optional Replay-as-CI JSON path")
    parser.add_argument("--tenant", default="default")
    parser.add_argument("--stage", default="qlora_sft")
    parser.add_argument("--router-version", default="")
    parser.add_argument("--policy-version", default="")
    parser.add_argument("--providers", default="ollama,groq")
    parser.add_argument("--regions", default="us")
    parser.add_argument("--policy", default=str(ROOT / "configs" / "evo_policy.yaml"))
    parser.add_argument("--out", default="promotion.yaml")
    args = parser.parse_args(argv)
    try:
        report = _load_mapping(args.bench_json)
        manifest = _load_mapping(args.manifest) if args.manifest else {}
        replay_diff = _load_mapping(args.replay_diff) if args.replay_diff else None
        policy = load_evo_policy(args.policy) if args.policy else None
        promotion = promote_from_benchmark(
            report,
            manifest=manifest,
            replay_diff=replay_diff,
            target_tenant=args.tenant,
            stage_upgraded=args.stage,
            policy=policy,
            allowed_providers=[p.strip() for p in args.providers.split(",") if p.strip()],
            allowed_provider_regions=[r.strip() for r in args.regions.split(",") if r.strip()],
            router_version=args.router_version,
            policy_version=args.policy_version,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError, yaml.YAMLError) as exc:
        print(f"Promote student error: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dump_promotion_yaml(promotion), encoding="utf-8")
    print(
        json.dumps(
            {
                "decision": promotion["decision"],
                "check_summary": promotion["check_summary"],
                "out": str(out),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
