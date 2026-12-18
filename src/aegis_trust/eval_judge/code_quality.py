"""Structural code metrics for long-horizon checkpoint erosion checks."""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

_NESTING_TYPES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.With,
    ast.AsyncWith,
    ast.Match,
)
_BRANCH_TYPES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.ExceptHandler,
    ast.IfExp,
    ast.comprehension,
)


@dataclass(frozen=True)
class CodeStructure:
    loc: int
    functions: int
    classes: int
    imports: int
    cyclomatic_complexity: int
    max_nesting: int
    duplicate_functions: int
    duplicate_line_ratio: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Checkpoint:
    name: str
    source: str
    passed: bool = True


@dataclass(frozen=True)
class ErosionReport:
    checkpoints: tuple[dict[str, Any], ...]
    loc_growth_ratio: float
    complexity_growth_ratio: float
    all_passed: bool
    flags: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "checkpoints": list(self.checkpoints),
            "loc_growth_ratio": self.loc_growth_ratio,
            "complexity_growth_ratio": self.complexity_growth_ratio,
            "all_passed": self.all_passed,
            "flags": list(self.flags),
        }


def _max_nesting(node: ast.AST, depth: int = 0) -> int:
    best = depth
    for child in ast.iter_child_nodes(node):
        added = 1 if isinstance(child, _NESTING_TYPES) else 0
        best = max(best, _max_nesting(child, depth + added))
    return best


def _cyclomatic(node: ast.AST) -> int:
    total = 1
    for child in ast.walk(node):
        if isinstance(child, _BRANCH_TYPES):
            total += 1
        elif isinstance(child, ast.BoolOp):
            total += max(0, len(child.values) - 1)
        elif isinstance(child, ast.Match):
            total += len(child.cases)
    return total


def structural_metrics(source: str) -> CodeStructure:
    """Computes size, duplication, nesting, and complexity metrics for Python source."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"Cannot compute structural metrics: {exc}") from exc

    raw_lines = source.splitlines()
    code_lines = [
        line.strip() for line in raw_lines if line.strip() and not line.strip().startswith("#")
    ]
    functions = [
        node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    classes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    imports = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]

    body_dumps = Counter(
        ast.dump(ast.Module(body=node.body, type_ignores=[]), include_attributes=False)
        for node in functions
    )
    duplicate_functions = sum(count - 1 for count in body_dumps.values() if count > 1)

    meaningful = [
        line for line in code_lines if len(line) >= 8 and not line.startswith(("import ", "from "))
    ]
    duplicate_line_ratio = 0.0
    if meaningful:
        counts = Counter(meaningful)
        duplicates = sum(count - 1 for count in counts.values() if count > 1)
        duplicate_line_ratio = round(duplicates / len(meaningful), 4)

    return CodeStructure(
        loc=len(code_lines),
        functions=len(functions),
        classes=len(classes),
        imports=len(imports),
        cyclomatic_complexity=_cyclomatic(tree),
        max_nesting=_max_nesting(tree),
        duplicate_functions=duplicate_functions,
        duplicate_line_ratio=duplicate_line_ratio,
    )


def evaluate_checkpoint_sequence(checkpoints: Sequence[Checkpoint]) -> ErosionReport:
    """Tracks code growth, duplication, complexity, and pass state across checkpoints."""
    if not checkpoints:
        raise ValueError("At least one checkpoint is required")
    rows: list[dict[str, Any]] = []
    for checkpoint in checkpoints:
        metrics = structural_metrics(checkpoint.source).as_dict()
        rows.append({"name": checkpoint.name, "passed": checkpoint.passed, **metrics})

    first = rows[0]
    last = rows[-1]
    loc_ratio = round(last["loc"] / max(1, first["loc"]), 4)
    complexity_ratio = round(
        last["cyclomatic_complexity"] / max(1, first["cyclomatic_complexity"]), 4
    )
    flags: list[str] = []
    if loc_ratio >= 2.0:
        flags.append("size_doubled")
    if complexity_ratio >= 1.5:
        flags.append("complexity_growth")
    if last["duplicate_functions"] > 0:
        flags.append("duplicate_functions")
    if last["duplicate_line_ratio"] >= 0.25:
        flags.append("duplicate_lines")
    if any(not checkpoint.passed for checkpoint in checkpoints):
        flags.append("failed_checkpoint")

    return ErosionReport(
        checkpoints=tuple(rows),
        loc_growth_ratio=loc_ratio,
        complexity_growth_ratio=complexity_ratio,
        all_passed=all(checkpoint.passed for checkpoint in checkpoints),
        flags=tuple(flags),
    )


__all__ = [
    "Checkpoint",
    "CodeStructure",
    "ErosionReport",
    "evaluate_checkpoint_sequence",
    "structural_metrics",
]
