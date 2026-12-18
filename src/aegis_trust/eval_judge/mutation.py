"""Mutation-based test-suite auditing ("grading the grader").

Mutates the reference solution with small semantic changes and checks whether the tests catch
them. Surviving mutants expose weak tests that can let buggy agent patches pass.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import asdict, dataclass
from typing import Any

from .sandbox import run_in_sandbox

_OPERATOR_SWAPS: tuple[tuple[type[ast.AST], type[ast.AST], str], ...] = (
    (ast.Add, ast.Sub, "Add->Sub"),
    (ast.Sub, ast.Add, "Sub->Add"),
    (ast.Mult, ast.Div, "Mult->Div"),
    (ast.Lt, ast.LtE, "Lt->LtE"),
    (ast.Lt, ast.LtE, "Lt->Lt"),
    (ast.Gt, ast.GtE, "Gt->GtE"),
    (ast.GtE, ast.Gt, "GtE->Gt"),
    (ast.Eq, ast.NotEq, "Eq->NotEq"),
    (ast.NotEq, ast.Eq, "NotEq->Eq"),
    (ast.And, ast.Or, "And->Or"),
    (ast.Or, ast.And, "Or->And"),
)


@dataclass(frozen=True)
class Mutant:
    description: str
    source: str


@dataclass(frozen=True)
class MutantResult:
    description: str
    killed: bool
    exit_code: int


@dataclass(frozen=True)
class MutationAudit:
    base_passed: bool
    total_mutants: int
    killed: int
    survived: int
    mutation_score: float | None
    mutants: tuple[MutantResult, ...]
    note: str

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["mutants"] = [asdict(m) for m in self.mutants]
        return data


class _OperatorMutator(ast.NodeTransformer):
    def __init__(self, source_type: type[ast.AST], target_type: type[ast.AST], occurrence: int):
        self.source_type = source_type
        self.target_type = target_type
        self.occurrence = occurrence
        self.seen = 0
        self.changed = False
        self.lineno = 0

    def visit(self, node: ast.AST) -> Any:
        if type(node) is self.source_type:
            if self.seen == self.occurrence:
                self.changed = True
                self.lineno = int(getattr(node, "lineno", 0))
                return self.target_type()
            self.seen += 1
        return super().visit(node)


class _BoolMutator(ast.NodeTransformer):
    def __init__(self, occurrence: int):
        self.occurrence = occurrence
        self.seen = 0
        self.changed = False
        self.lineno = 0

    def visit_Constant(self, node: ast.Constant) -> Any:
        if isinstance(node.value, bool):
            if self.seen == self.occurrence:
                self.changed = True
                self.lineno = int(getattr(node, "lineno", 0))
                return ast.copy_location(ast.Constant(value=not node.value), node)
            self.seen += 1
        return node


def generate_mutants(source: str, max_mutants: int = 8) -> list[Mutant]:
    """Generates small, semantically different, syntactically valid versions of source."""
    if max_mutants <= 0:
        return []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    mutants: list[Mutant] = []
    seen_sources = {source}
    for source_type, target_type, label in _OPERATOR_SWAPS:
        occurrence = 0
        while len(mutants) < max_mutants:
            mutator = _OperatorMutator(source_type, target_type, occurrence)
            mutated = mutator.visit(copy.deepcopy(tree))
            if not mutator.changed:
                break
            ast.fix_missing_locations(mutated)
            try:
                new_source = ast.unparse(mutated)
            except Exception:
                break
            if new_source not in seen_sources:
                seen_sources.add(new_source)
                mutants.append(
                    Mutant(description=f"line {mutator.lineno}: {label}", source=new_source)
                )
            occurrence += 1

    bool_occurrence = 0
    while len(mutants) < max_mutants:
        mutator = _BoolMutator(bool_occurrence)
        mutated = mutator.visit(copy.deepcopy(tree))
        if not mutator.changed:
            break
        ast.fix_missing_locations(mutated)
        try:
            new_source = ast.unparse(mutated)
        except Exception:
            break
        if new_source not in seen_sources:
            seen_sources.add(new_source)
            mutants.append(
                Mutant(
                    description=f"line {mutator.lineno}: flip boolean constant", source=new_source
                )
            )
        bool_occurrence += 1
    return mutants


def audit_mutation_strength(
    solution_code: str,
    test_code: str,
    max_mutants: int = 8,
    timeout_sec: float = 5.0,
) -> MutationAudit:
    """Runs tests against mutated solutions and reports the mutation kill score."""
    base = run_in_sandbox(solution_code, test_code, timeout_sec=timeout_sec)
    if not base.passed:
        return MutationAudit(
            base_passed=False,
            total_mutants=0,
            killed=0,
            survived=0,
            mutation_score=None,
            mutants=(),
            note="Base tests did not pass; mutation audit skipped.",
        )
    mutants = generate_mutants(solution_code, max_mutants=max_mutants)
    if not mutants:
        return MutationAudit(
            base_passed=True,
            total_mutants=0,
            killed=0,
            survived=0,
            mutation_score=None,
            mutants=(),
            note="No mutable operators found in solution.",
        )
    results: list[MutantResult] = []
    for mutant in mutants:
        outcome = run_in_sandbox(mutant.source, test_code, timeout_sec=timeout_sec)
        results.append(
            MutantResult(
                description=mutant.description,
                killed=not outcome.passed,
                exit_code=outcome.exit_code,
            )
        )
    killed = sum(1 for result in results if result.killed)
    total = len(results)
    return MutationAudit(
        base_passed=True,
        total_mutants=total,
        killed=killed,
        survived=total - killed,
        mutation_score=round(killed / total, 4),
        mutants=tuple(results),
        note="Higher is better: surviving mutants are behaviors the test suite does not check.",
    )


__all__ = [
    "Mutant",
    "MutantResult",
    "MutationAudit",
    "audit_mutation_strength",
    "generate_mutants",
]
