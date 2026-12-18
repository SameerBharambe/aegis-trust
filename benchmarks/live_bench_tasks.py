"""Task definitions and deterministic checks for the live free-API benchmark."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aegis_trust.eval_judge import run_in_sandbox  # noqa: E402
from aegis_trust.gateway import validate_constrained_output  # noqa: E402

SYSTEM_PREFIX = (
    "You are a careful Python and systems assistant. "
    "Return only one strict JSON object with keys: "
    "answer (string), confidence (number from 0 to 1), and reasoning (short string). "
    "For coding tasks, put only Python source code in answer."
)


@dataclass(frozen=True)
class BenchTask:
    task_id: str
    kind: str  # "code" or "text"
    question: str
    context: str = ""
    test_code: str = ""
    required_groups: tuple[tuple[str, ...], ...] = ()


TASKS: tuple[BenchTask, ...] = (
    BenchTask(
        task_id="code_add",
        kind="code",
        question=(
            "Write a Python function add(a: int, b: int) -> int that returns the sum of a and b. "
            "Put only the Python function in answer."
        ),
        test_code=(
            "from solution import add\n"
            "def test_add():\n"
            "    assert add(2, 3) == 5\n"
            "    assert add(-1, 1) == 0\n"
        ),
    ),
    BenchTask(
        task_id="code_parse",
        kind="code",
        question=(
            "Write parse_json_or_empty(raw: str) -> dict. Return the parsed dict when raw is a JSON "
            "object string. Return {} for invalid JSON or for non-object JSON. Do not use eval or "
            "exec. Put only the Python function in answer."
        ),
        test_code=(
            "from solution import parse_json_or_empty\n"
            "def test_object():\n"
            '    assert parse_json_or_empty(\'{"a": 1}\') == {"a": 1}\n'
            "def test_invalid():\n"
            "    assert parse_json_or_empty('not json') == {}\n"
            "def test_non_object():\n"
            "    assert parse_json_or_empty('[1, 2]') == {}\n"
        ),
    ),
    BenchTask(
        task_id="code_dedupe",
        kind="code",
        question=(
            "Write unique_in_order(items: list) -> list that removes duplicates while keeping the "
            "first occurrence order. Put only the Python function in answer."
        ),
        test_code=(
            "from solution import unique_in_order\n"
            "def test_ints():\n"
            "    assert unique_in_order([1, 2, 1, 3, 2]) == [1, 2, 3]\n"
            "def test_strings():\n"
            "    assert unique_in_order(['a', 'b', 'a']) == ['a', 'b']\n"
        ),
    ),
    BenchTask(
        task_id="ops_temporal",
        kind="text",
        question=(
            "Which TCP port does the production auth gateway use now, and is mTLS required? "
            "Answer briefly using the context."
        ),
        context=(
            "Ops runbook valid at t=250: the production auth gateway uses mTLS on TCP port 9443. "
            "The staging endpoint on HTTP port 8080 was retired at t=200."
        ),
        required_groups=(("9443",), ("mtls", "mutual tls")),
    ),
)


class BenchmarkAnswer(BaseModel):
    answer: str
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""


def build_prompt(task: BenchTask) -> str:
    parts = [SYSTEM_PREFIX]
    if task.context:
        parts.append(f"[Context]\n{task.context}")
    parts.append(f"[Task]\n{task.question}")
    return "\n\n".join(parts)


def _strip_code_fence(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(
            r"^```(?:json|python|py)?\s*|\s*```$", "", cleaned, flags=re.DOTALL | re.IGNORECASE
        ).strip()
    return cleaned


def parse_answer(raw_content: str) -> tuple[str, bool, float]:
    valid, parsed, _ = validate_constrained_output(raw_content, BenchmarkAnswer)
    if valid and isinstance(parsed, BenchmarkAnswer):
        return parsed.answer, True, parsed.confidence
    return _strip_code_fence(raw_content), False, 0.0


def extract_python(answer: str) -> str:
    text = answer.strip()
    match = re.search(r"```(?:python|py)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1).strip()
    return text + "\n"


def deterministic_check(task: BenchTask, answer: str) -> bool:
    if not answer.strip():
        return False
    if task.kind == "code":
        result = run_in_sandbox(extract_python(answer), task.test_code)
        return bool(result.passed)
    lowered = answer.lower()
    return all(any(token in lowered for token in group) for group in task.required_groups)


__all__ = [
    "SYSTEM_PREFIX",
    "BenchTask",
    "BenchmarkAnswer",
    "TASKS",
    "build_prompt",
    "deterministic_check",
    "extract_python",
    "parse_answer",
]
