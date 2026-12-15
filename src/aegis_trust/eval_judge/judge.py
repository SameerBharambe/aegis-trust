"""Calibrated Position-Swapped LLM-as-a-Judge, Bootstrap CI, Cohen's Kappa & Context-Rot."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class PairwiseJudgeResult:
    winner: str  # "A", "B", or "tie"
    score_a: float
    score_b: float
    position_consistent: bool
    length_penalty_applied: float


def position_swapped_judge(
    prompt: str,
    candidate_a: str,
    candidate_b: str,
    scorer_fn: Callable[[str, str, str], Tuple[float, float]],
    length_penalty_alpha: float = 0.0005,
) -> PairwiseJudgeResult:
    """Runs A-vs-B and B-vs-A ordering to neutralize positional bias + applies length regularization."""
    a1, b1 = scorer_fn(prompt, candidate_a, candidate_b)
    b2, a2 = scorer_fn(prompt, candidate_b, candidate_a)

    raw_a = 0.5 * (a1 + a2)
    raw_b = 0.5 * (b1 + b2)

    len_diff = abs(len(candidate_a) - len(candidate_b))
    penalty = round(length_penalty_alpha * len_diff, 4)
    if len(candidate_a) > len(candidate_b):
        raw_a -= penalty
    elif len(candidate_b) > len(candidate_a):
        raw_b -= penalty

    order1 = "A" if a1 > b1 else ("B" if b1 > a1 else "tie")
    order2 = "A" if a2 > b2 else ("B" if b2 > a2 else "tie")
    consistent = order1 == order2

    if abs(raw_a - raw_b) < 1e-4:
        winner = "tie"
    elif raw_a > raw_b:
        winner = "A"
    else:
        winner = "B"

    return PairwiseJudgeResult(
        winner=winner,
        score_a=round(raw_a, 4),
        score_b=round(raw_b, 4),
        position_consistent=consistent,
        length_penalty_applied=penalty,
    )


def cohens_kappa(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    """Computes binary/multiclass Cohen's kappa between judge and ground-truth labels."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("Label sequences must be non-empty and equal length")
    n = len(labels_a)
    classes = sorted(set(labels_a) | set(labels_b))
    po = sum(1 for x, y in zip(labels_a, labels_b) if x == y) / n
    pe = sum(
        (sum(1 for x in labels_a if x == c) / n)
        * (sum(1 for y in labels_b if y == c) / n)
        for c in classes
    )
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def paired_bootstrap_lower_bound(
    candidate_scores: Sequence[float],
    baseline_scores: Sequence[float],
    confidence: float = 0.90,
    n_resamples: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, bool]:
    """Returns (mean_delta, one_sided_lcb, promote_allowed) via paired bootstrap."""
    if len(candidate_scores) != len(baseline_scores) or not candidate_scores:
        raise ValueError("Score arrays must be non-empty and equal length")
    diffs = np.asarray(candidate_scores, dtype=float) - np.asarray(
        baseline_scores, dtype=float
    )
    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot_means = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = float(np.mean(diffs[idx]))

    alpha_pct = (1.0 - confidence) * 100.0
    lcb = float(np.percentile(boot_means, alpha_pct))
    mean_delta = float(np.mean(diffs))
    return round(mean_delta, 4), round(lcb, 4), lcb > 0.0


def context_rot_decay(turn_pass_rates: Sequence[float]) -> float:
    """Computes relative pass-rate retention between Turn 1 and final turn (1.0 = no rot)."""
    if not turn_pass_rates or turn_pass_rates[0] <= 0:
        return 0.0
    return round(float(turn_pass_rates[-1]) / float(turn_pass_rates[0]), 4)
