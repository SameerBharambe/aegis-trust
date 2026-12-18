"""Repeated-attempt reliability metrics: pass@k (optimistic) and pass^k (consistent)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TaskAttempts:
    """Outcome counts for one task run multiple times."""

    task_id: str
    successes: int
    attempts: int

    def validate(self) -> None:
        if not self.task_id.strip():
            raise ValueError("task_id must be non-empty")
        if self.attempts < 1:
            raise ValueError(f"attempts must be >= 1 for task {self.task_id!r}")
        if not 0 <= self.successes <= self.attempts:
            raise ValueError(f"successes must be between 0 and attempts for task {self.task_id!r}")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Probability that at least one of k attempts succeeds (unbiased estimator)."""
    if n < 1 or k < 1 or not 0 <= c <= n:
        raise ValueError("Require n >= 1, k >= 1, and 0 <= c <= n")
    if k > n:
        raise ValueError("k cannot exceed the number of attempts n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Probability that all k attempts succeed (unbiased estimator)."""
    if n < 1 or k < 1 or not 0 <= c <= n:
        raise ValueError("Require n >= 1, k >= 1, and 0 <= c <= n")
    if k > n:
        raise ValueError("k cannot exceed the number of attempts n")
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def evaluate_reliability(tasks: Sequence[TaskAttempts], k: int = 1) -> dict[str, Any]:
    """Aggregates pass@k and pass^k across tasks with per-task details."""
    if not tasks:
        raise ValueError("At least one task is required")
    if k < 1:
        raise ValueError("k must be >= 1")

    per_task: list[dict[str, Any]] = []
    pass_at_k_values: list[float] = []
    pass_hat_k_values: list[float] = []
    pass_at_1_values: list[float] = []
    for task in tasks:
        task.validate()
        if k > task.attempts:
            raise ValueError(f"k={k} exceeds attempts={task.attempts} for task {task.task_id!r}")
        at_k = pass_at_k(task.attempts, task.successes, k)
        hat_k = pass_hat_k(task.attempts, task.successes, k)
        at_1 = task.successes / task.attempts
        pass_at_k_values.append(at_k)
        pass_hat_k_values.append(hat_k)
        pass_at_1_values.append(at_1)
        per_task.append(
            {
                "task_id": task.task_id,
                "successes": task.successes,
                "attempts": task.attempts,
                "pass_at_1": round(at_1, 4),
                "pass_at_k": round(at_k, 4),
                "pass_hat_k": round(hat_k, 4),
            }
        )

    n_tasks = len(tasks)
    mean_at_k = round(sum(pass_at_k_values) / n_tasks, 4)
    mean_hat_k = round(sum(pass_hat_k_values) / n_tasks, 4)
    return {
        "k": k,
        "task_count": n_tasks,
        "pass_at_1": round(sum(pass_at_1_values) / n_tasks, 4),
        "pass_at_k": mean_at_k,
        "pass_hat_k": mean_hat_k,
        "optimism_gap": round(mean_at_k - mean_hat_k, 4),
        "per_task": per_task,
        "interpretation": (
            "pass_at_k = at least one success in k attempts (best-case capability); "
            "pass_hat_k = all k attempts succeed (reliability). Report both with n."
        ),
    }


__all__ = ["TaskAttempts", "evaluate_reliability", "pass_at_k", "pass_hat_k"]
