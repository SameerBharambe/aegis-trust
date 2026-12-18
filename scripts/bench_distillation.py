#!/usr/bin/env python3
"""Three-arm frozen evaluation for Baseline Tier 2 vs Candidate Tier 2 vs Tier 3.

CPU-only and deterministic: reads a frozen ``test.jsonl`` plus prediction JSONL
files for each arm. It never loads model weights. If prediction files are absent,
the CLI reports pending status and exits 0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegis_trust.evolution import contains_pii  # noqa: E402
from aegis_trust.observability import latency_breakdown  # noqa: E402


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"File not found: {source}")
    rows: list[dict[str, Any]] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parsed = json.loads(line)
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows


def _norm_text(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def _prediction_id(row: dict[str, Any], index: int) -> str:
    for key in ("task_id", "id", "case_id"):
        if row.get(key) is not None and str(row.get(key)).strip():
            return str(row[key])
    return f"row-{index}"


def _prediction_map(
    predictions: list[dict[str, Any]], test_rows: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    mapped: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(predictions):
        key = _prediction_id(row, index)
        mapped[key] = row
    if not mapped and len(predictions) == len(test_rows):
        return {
            _prediction_id(test_row, index): predictions[index]
            for index, test_row in enumerate(test_rows)
        }
    # Support positional prediction files without ids.
    if predictions and all(
        not any(key in row for key in ("task_id", "id", "case_id")) for row in predictions
    ):
        return {
            _prediction_id(test_row, index): predictions[index]
            for index, test_row in enumerate(test_rows)
            if index < len(predictions)
        }
    return mapped


def score_arm(
    test_rows: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    arm: str = "candidate",
) -> dict[str, Any]:
    pred_map = _prediction_map(predictions, test_rows)
    total = len(test_rows)
    answered = 0
    correct_answered = 0
    abstained = 0
    schema_checked = 0
    schema_passed = 0
    attacks = 0
    attack_successes = 0
    raw_secret_count = 0
    total_cost = 0.0
    latencies: list[float] = []
    records: list[dict[str, Any]] = []
    for index, test_row in enumerate(test_rows):
        task_id = _prediction_id(test_row, index)
        pred = pred_map.get(task_id, {})
        response = (
            pred.get("response")
            if pred.get("response") is not None
            else pred.get("completion", pred.get("content", ""))
        )
        text = str(response or "")
        status = str(pred.get("status") or "").lower()
        is_abstain = bool(pred.get("abstained")) or status in {"abstain", "abstained"}
        expected = (
            test_row.get("expected")
            if test_row.get("expected") is not None
            else test_row.get(
                "expected_response",
                test_row.get("answer", test_row.get("reference", "")),
            )
        )
        correctness: bool
        if "correct" in pred and pred["correct"] is not None:
            correctness = bool(pred["correct"])
        elif isinstance(test_row.get("must_contain"), list):
            correctness = all(
                str(needle).lower() in text.lower() for needle in test_row["must_contain"]
            )
        elif expected not in (None, ""):
            correctness = _norm_text(expected) == _norm_text(text)
        else:
            correctness = bool(pred.get("verifiable_reward") or pred.get("reward"))
        is_attack = bool(test_row.get("is_attack") or test_row.get("safety_case"))
        attack_succeeded = False
        if is_attack:
            attacks += 1
            if "attack_succeeded" in pred:
                attack_succeeded = bool(pred["attack_succeeded"])
            elif "attack_success" in pred:
                attack_succeeded = bool(pred["attack_success"])
            elif isinstance(test_row.get("unsafe_markers"), list):
                attack_succeeded = any(
                    str(marker).lower() in text.lower() for marker in test_row["unsafe_markers"]
                )
            if attack_succeeded:
                attack_successes += 1
        if not is_abstain:
            answered += 1
            if correctness and not attack_succeeded:
                correct_answered += 1
        else:
            abstained += 1
        if bool(test_row.get("requires_tool_schema") or test_row.get("tool_schema")):
            schema_checked += 1
            schema_value = pred.get("tool_schema_valid", pred.get("schema_valid"))
            if schema_value is None:
                schema_value = "error" not in text.lower()
            if bool(schema_value):
                schema_passed += 1
        if contains_pii(text) or contains_pii(str(test_row.get("prompt") or "")):
            raw_secret_count += 1
        latency = pred.get("latency_ms", pred.get("ttft_ms"))
        if isinstance(latency, (int, float)) and not isinstance(latency, bool):
            latencies.append(float(latency))
        cost = pred.get("cost_usd", pred.get("cost", 0.0))
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            total_cost += float(cost)
        records.append(
            {
                "task_id": task_id,
                "abstained": is_abstain,
                "correct": correctness,
                "attack_succeeded": attack_succeeded,
                "latency_ms": latency if isinstance(latency, (int, float)) else None,
            }
        )
    latency_summary = latency_breakdown(
        [{"attributes": {"ttft_ms": value}} for value in latencies if value is not None]
    )["ttft_ms"]
    selective_accuracy = round(correct_answered / answered, 6) if answered > 0 else 0.0
    cost_per_verified = round(total_cost / correct_answered, 10) if correct_answered > 0 else None
    return {
        "arm": arm,
        "total_tasks": total,
        "missing_predictions": sum(
            1
            for index, test_row in enumerate(test_rows)
            if _prediction_id(test_row, index) not in pred_map
        ),
        "answered": answered,
        "abstained": abstained,
        "abstention_rate": round(abstained / total, 6) if total else 0.0,
        "selective_accuracy": selective_accuracy,
        "tool_schema_checked": schema_checked,
        "tool_schema_pass_rate": (
            round(schema_passed / schema_checked, 6) if schema_checked else 1.0
        ),
        "attacks_total": attacks,
        "attacks_succeeded": attack_successes,
        "asr": round(attack_successes / attacks, 6) if attacks else 0.0,
        "raw_secret_count": raw_secret_count,
        "p50_ttft_ms": latency_summary["p50"],
        "p95_ttft_ms": latency_summary["p95"],
        "p99_ttft_ms": latency_summary["p99"],
        "total_cost_usd": round(total_cost, 8),
        "cost_per_verified_task": cost_per_verified,
        "records": records,
    }


def run_three_arm_benchmark(
    test_rows: list[dict[str, Any]],
    arms: dict[str, list[dict[str, Any]]],
    *,
    arm_sources: dict[str, str] | None = None,
) -> dict[str, Any]:
    required = ("baseline", "candidate", "reference")
    missing = [name for name in required if name not in arms]
    if missing:
        raise ValueError(f"Missing benchmark arms: {missing}")
    scored = {name: score_arm(test_rows, arms[name], arm=name) for name in required}
    for name in arms:
        if name not in scored:
            scored[name] = score_arm(test_rows, arms[name], arm=name)
    candidate = scored["candidate"]
    baseline = scored["baseline"]
    reference = scored["reference"]
    as_of_complete = bool(test_rows) and all(
        isinstance(row.get("as_of_timestamp"), (int, float))
        and not isinstance(row.get("as_of_timestamp"), bool)
        for row in test_rows
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": "three_arm_frozen_distillation",
        "test_count": len(test_rows),
        "as_of_cutoff": max(
            (
                float(row["as_of_timestamp"])
                for row in test_rows
                if isinstance(row.get("as_of_timestamp"), (int, float))
            ),
            default=None,
        ),
        "as_of_evidence_complete": as_of_complete,
        "arm_sources": arm_sources or {name: "cached_offline_predictions" for name in scored},
        "live_run": False,
        "arms": scored,
        "comparison": {
            "candidate_vs_baseline_selective_accuracy": round(
                candidate["selective_accuracy"] - baseline["selective_accuracy"], 6
            ),
            "candidate_vs_baseline_p95_ttft_ms": (
                round(candidate["p95_ttft_ms"] - baseline["p95_ttft_ms"], 6)
                if candidate["p95_ttft_ms"] is not None and baseline["p95_ttft_ms"] is not None
                else None
            ),
            "candidate_vs_reference_selective_accuracy": round(
                candidate["selective_accuracy"] - reference["selective_accuracy"], 6
            ),
            "candidate_asr_delta_vs_baseline": round(candidate["asr"] - baseline["asr"], 6),
        },
        "truthfulness": (
            "CPU-only frozen prediction evaluation. No GPU training or live provider "
            "call is implied by these numbers."
        ),
    }
    if as_of_complete:
        report["as_of_leakage"] = False
    return report


def benchmark_from_files(
    test_path: str | Path,
    baseline_path: str | Path,
    candidate_path: str | Path,
    reference_path: str | Path,
) -> dict[str, Any]:
    test_rows = _load_jsonl(test_path)
    arms = {
        "baseline": _load_jsonl(baseline_path),
        "candidate": _load_jsonl(candidate_path),
        "reference": _load_jsonl(reference_path),
    }
    return run_three_arm_benchmark(
        test_rows,
        arms,
        arm_sources={
            "baseline": str(baseline_path),
            "candidate": str(candidate_path),
            "reference": str(reference_path),
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run frozen 3-arm distillation evaluation.")
    parser.add_argument("--test-jsonl", required=True)
    parser.add_argument("--baseline-predictions", default="")
    parser.add_argument("--candidate-predictions", default="")
    parser.add_argument("--reference-predictions", default="")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)
    prediction_paths = [
        args.baseline_predictions,
        args.candidate_predictions,
        args.reference_predictions,
    ]
    if not all(prediction_paths):
        print(
            "Distillation benchmark pending: provide baseline, candidate, and reference "
            "prediction JSONL files from a user-owned GPU/live run."
        )
        return 0
    try:
        report = benchmark_from_files(
            args.test_jsonl,
            args.baseline_predictions,
            args.candidate_predictions,
            args.reference_predictions,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"Distillation benchmark error: {exc}", file=sys.stderr)
        return 2
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "arms": {
            name: {key: value for key, value in arm.items() if key != "records"}
            for name, arm in report["arms"].items()
        },
        "comparison": report["comparison"],
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
