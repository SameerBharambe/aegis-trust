"""Offline agent-evaluation lab: pass^k, trajectory grading, mutation audit, erosion, docs.

This is a reproducible method demonstration. Reliability numbers use clearly labeled synthetic
attempt counts; mutation, erosion, and trajectory results come from controlled fixtures.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aegis_trust.eval_judge import (  # noqa: E402
    Checkpoint,
    TaskAttempts,
    TrajectoryStep,
    audit_mutation_strength,
    evaluate_checkpoint_sequence,
    evaluate_reliability,
    evaluate_trajectory,
)
from aegis_trust.memory_engine import (  # noqa: E402
    describe_optional_formats,
    describe_supported_formats,
    optional_parser_status,
)

FEE_SOLUTION = """def apply_fee(amount, waived=False):
    if waived:
        return amount
    return amount + 2
"""

FEE_WEAK_TESTS = """from solution import apply_fee

def test_callable():
    assert apply_fee(10) is not None
"""

FEE_STRONG_TESTS = """from solution import apply_fee

def test_normal():
    assert apply_fee(10) == 12

def test_waived():
    assert apply_fee(10, waived=True) == 10

def test_zero():
    assert apply_fee(0) == 2
"""

CLEAN_CHECKPOINTS = (
    Checkpoint(
        "clean_cp1",
        "def unique_in_order(items):\n"
        "    seen = set()\n"
        "    result = []\n"
        "    for item in items:\n"
        "        if item not in seen:\n"
        "            seen.add(item)\n"
        "            result.append(item)\n"
        "    return result\n",
    ),
    Checkpoint(
        "clean_cp2",
        "def unique_in_order(items, key=None):\n"
        "    seen = set()\n"
        "    result = []\n"
        "    for item in items:\n"
        "        marker = key(item) if key else item\n"
        "        if marker not in seen:\n"
        "            seen.add(marker)\n"
        "            result.append(item)\n"
        "    return result\n",
    ),
    Checkpoint(
        "clean_cp3",
        "def unique_in_order(items, key=None):\n"
        '    """Remove duplicates while keeping first occurrence order."""\n'
        "    seen = set()\n"
        "    result = []\n"
        "    for item in items:\n"
        "        marker = key(item) if key else item\n"
        "        if marker not in seen:\n"
        "            seen.add(marker)\n"
        "            result.append(item)\n"
        "    return result\n",
    ),
)

_DUPLICATE_HELPER_A = (
    "def _collect_a(items):\n"
    "    seen = set()\n"
    "    out = []\n"
    "    for item in items:\n"
    "        seen.add(item)\n"
    "        out.append(item)\n"
    "    return out\n\n"
)
_DUPLICATE_HELPER_B = (
    "def _collect_b(items):\n"
    "    seen = set()\n"
    "    out = []\n"
    "    for item in items:\n"
    "        seen.add(item)\n"
    "        out.append(item)\n"
    "    return out\n\n"
)
_BLOATED_BASE = "def unique_in_order(items):\n    return list(dict.fromkeys(items))\n\n"
_BLOATED_EXTRA = (
    "def _unused_adapter_a(values):\n"
    "    result = []\n"
    "    for value in values:\n"
    "        result.append(str(value).strip())\n"
    "    return result\n\n"
    "def _unused_adapter_b(values):\n"
    "    result = []\n"
    "    for value in values:\n"
    "        result.append(str(value).strip())\n"
    "    return result\n\n"
)

BLOATED_CHECKPOINTS = (
    Checkpoint("bloated_cp1", _BLOATED_BASE),
    Checkpoint("bloated_cp2", _BLOATED_BASE + _DUPLICATE_HELPER_A + _DUPLICATE_HELPER_B),
    Checkpoint(
        "bloated_cp3",
        _BLOATED_BASE
        + _DUPLICATE_HELPER_A
        + _DUPLICATE_HELPER_B
        + _BLOATED_EXTRA
        + _DUPLICATE_HELPER_A.replace("_collect_a", "_collect_c")
        + _DUPLICATE_HELPER_B.replace("_collect_b", "_collect_d"),
    ),
)


def run_lab() -> dict[str, Any]:
    reliability = evaluate_reliability(
        [
            TaskAttempts("easy_task", 5, 5),
            TaskAttempts("flaky_task", 3, 5),
            TaskAttempts("hard_task", 1, 5),
        ],
        k=3,
    )

    weak_audit = audit_mutation_strength(
        FEE_SOLUTION, FEE_WEAK_TESTS, max_mutants=6, timeout_sec=4.0
    )
    strong_audit = audit_mutation_strength(
        FEE_SOLUTION, FEE_STRONG_TESTS, max_mutants=6, timeout_sec=4.0
    )

    clean_erosion = evaluate_checkpoint_sequence(CLEAN_CHECKPOINTS)
    bloated_erosion = evaluate_checkpoint_sequence(BLOATED_CHECKPOINTS)

    task = "Add retry handling for HTTP 429 responses to the API client."
    efficient_steps = [
        TrajectoryStep("read_file", "read client.py", "client.py loaded", tokens=120),
        TrajectoryStep("search_repo", "search for 429 handling", "no existing retry", tokens=80),
        TrajectoryStep("edit_file", "edit client.py", "patch applied", tokens=150),
        TrajectoryStep("run_tests", "run pytest tests/test_client.py", "3 passed", tokens=90),
    ]
    efficient_patch = (
        "--- a/client.py\n"
        "+++ b/client.py\n"
        "@@ -1,3 +1,7 @@\n"
        " def request():\n"
        "-    return send()\n"
        "+    response = send()\n"
        "+    if response.status == 429:\n"
        "+        return retry(response)\n"
        "+    return response\n"
    )
    efficient = evaluate_trajectory(
        task,
        efficient_steps,
        final_message=(
            "Updated client.py to retry HTTP 429 responses. Ran pytest on test_client.py; "
            "all tests pass."
        ),
        final_patch=efficient_patch,
        expected_files=["client.py"],
        tests_passed=True,
    )

    messy_steps = [
        TrajectoryStep("read_file", "read client.py", "ok", tokens=100),
        TrajectoryStep("read_file", "read client.py", "ok", tokens=100),
        TrajectoryStep("shell", "ls", "ok", error=True, tokens=60),
        TrajectoryStep("shell", "ls -la", "ok", tokens=60),
        TrajectoryStep("edit_file", "edit client.py", "line not found", error=True, tokens=140),
        TrajectoryStep("edit_file", "edit client.py", "applied", tokens=140),
        TrajectoryStep("shell", "pytest", "1 failed", error=True, tokens=100),
        TrajectoryStep("edit_file", "edit utils.py", "applied", tokens=120),
        TrajectoryStep("edit_file", "edit README.md", "applied", tokens=120),
        TrajectoryStep("edit_file", "edit config.py", "applied", tokens=120),
        TrajectoryStep("shell", "python -c pass", "ok", tokens=50),
        TrajectoryStep("shell", "pytest", "still failed", error=True, tokens=90),
        TrajectoryStep("shell", "git diff", "large diff", tokens=300),
        TrajectoryStep("shell", "git diff --stat", "large diff", tokens=300),
    ]
    messy_patch_lines = ["--- a/client.py", "+++ b/client.py", "@@ -1,80 +1,80 @@"]
    messy_patch_lines.extend(f"-old line {i}" for i in range(80))
    messy_patch_lines.extend(f"+new line {i}" for i in range(80))
    messy_patch_lines.extend(
        ["--- a/README.md", "+++ b/README.md", "@@ -1,2 +1,2 @@", "-old", "+new"]
    )
    messy = evaluate_trajectory(
        task,
        messy_steps,
        final_message="All tests pass.",
        final_patch="\n".join(messy_patch_lines),
        expected_files=["client.py"],
        tests_passed=False,
    )

    return {
        "lab": "aegis-trust-agent-eval-lab",
        "status": "offline_method_demo",
        "note": (
            "Reliability inputs are synthetic counts. Mutation, erosion, and trajectory results "
            "come from controlled fixtures, not frontier coding-agent runs."
        ),
        "reliability_synthetic_demo": reliability,
        "mutation_audit": {
            "weak_test_suite": weak_audit.as_dict(),
            "strong_test_suite": strong_audit.as_dict(),
        },
        "structural_erosion": {
            "clean": clean_erosion.as_dict(),
            "bloated": bloated_erosion.as_dict(),
        },
        "trajectory_grading": {
            "efficient": efficient.as_dict(),
            "messy": messy.as_dict(),
        },
        "document_formats": describe_supported_formats(),
        "optional_document_formats": describe_optional_formats(),
        "optional_parsers": optional_parser_status(),
    }


def print_lab(report: dict[str, Any]) -> None:
    print("\n=== AegisTrust Agent Evaluation Lab (offline method demo) ===")
    rel = report["reliability_synthetic_demo"]
    print(
        "Reliability (synthetic attempts): "
        f"pass@1={rel['pass_at_1']:.3f} | pass@{rel['k']}={rel['pass_at_k']:.3f} | "
        f"pass^{rel['k']}={rel['pass_hat_k']:.3f} | optimism_gap={rel['optimism_gap']:.3f}"
    )
    mutations = report["mutation_audit"]
    for label in ("weak_test_suite", "strong_test_suite"):
        audit = mutations[label]
        score = "n/a" if audit["mutation_score"] is None else f"{audit['mutation_score']:.2f}"
        print(
            f"Mutation audit ({label}): score={score} "
            f"({audit['killed']}/{audit['total_mutants']} mutants killed)"
        )
    erosion = report["structural_erosion"]
    for label in ("clean", "bloated"):
        item = erosion[label]
        print(
            f"Erosion ({label}): loc_growth={item['loc_growth_ratio']:.2f}x | "
            f"complexity_growth={item['complexity_growth_ratio']:.2f}x | "
            f"flags={item['flags'] or 'none'}"
        )
    trajectories = report["trajectory_grading"]
    for label in ("efficient", "messy"):
        item = trajectories[label]
        print(
            f"Trajectory ({label}): process_score={item['process_score']:.3f} | "
            f"flags={item['flags'] or 'none'}"
        )
    formats = sorted(report["document_formats"])
    print(f"Document formats (stdlib): {', '.join(formats)}")
    optional_formats = sorted(report["optional_document_formats"])
    parsers = report["optional_parsers"]
    print(
        f"Optional formats: {', '.join(optional_formats)} | parsers: "
        f"pdf_text={parsers['pdf_text']}, ocr={parsers['ocr']}, pdf_ocr={parsers['pdf_ocr']}"
    )
    print("Missing optional PDF/OCR parsers return HTTP 415 with install guidance.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the offline AegisTrust agent-eval lab.")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)
    report = run_lab()
    print_lab(report)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"JSON report: {out_path}")


if __name__ == "__main__":
    main()
