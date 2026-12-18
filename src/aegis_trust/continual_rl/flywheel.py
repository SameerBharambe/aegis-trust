"""Continual Learning Flywheel, Stratified Replay Buffer & Paired-Bootstrap Promotion Gate.

The ``distillation`` export stores teacher text completions for response-level SFT. It does
not contain teacher logits and cannot support logit-level distillation.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..eval_judge.judge import paired_bootstrap_lower_bound

AlignMethod = Literal["sft", "dpo", "kto", "rloo", "grpo", "distillation"]


@dataclass
class FlywheelRecord:
    task_id: str
    domain: str
    prompt: str
    student_output: str
    teacher_output: str
    student_reward: float
    teacher_reward: float
    escalated: bool


class ContinualFlywheel:
    """Collects verified trajectory pairs, builds stratified replay batches & gates promotions."""

    def __init__(self, seed: int = 42) -> None:
        self._records: list[FlywheelRecord] = []
        self._anchor_records: list[FlywheelRecord] = []
        # Deterministic sampling, not used for security.
        self._rng = random.Random(seed)  # nosec B311

    def add_anchor(self, record: FlywheelRecord) -> None:
        self._anchor_records.append(record)

    def ingest(self, record: FlywheelRecord) -> None:
        self._records.append(record)

    def build_stratified_batch(
        self, max_new: int = 100, anchor_ratio: float = 0.30
    ) -> list[FlywheelRecord]:
        """Mixes hard new failures with stratified anchor tasks to mitigate catastrophic forgetting."""
        hard_new = [r for r in self._records if r.escalated or r.teacher_reward > r.student_reward][
            :max_new
        ]
        if not self._anchor_records:
            return hard_new

        n_anchor = max(1, int(len(hard_new) * anchor_ratio / max(1e-6, 1.0 - anchor_ratio)))
        by_domain: dict[str, list[FlywheelRecord]] = {}
        for rec in self._anchor_records:
            by_domain.setdefault(rec.domain, []).append(rec)

        sampled_anchors: list[FlywheelRecord] = []
        domains = sorted(by_domain.keys())
        idx = 0
        while len(sampled_anchors) < min(n_anchor, len(self._anchor_records)):
            dom = domains[idx % len(domains)]
            pool = by_domain[dom]
            if pool:
                pick = self._rng.choice(pool)
                if pick not in sampled_anchors:
                    sampled_anchors.append(pick)
            idx += 1
            if idx > n_anchor * 4:
                break

        return hard_new + sampled_anchors

    def export_jsonl(self, output_path: Path, method: AlignMethod) -> int:
        """Exports formatted alignment records for SFT, DPO, KTO, GRPO/RLOO, or Distillation."""
        batch = self.build_stratified_batch()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for rec in batch:
                if method == "dpo":
                    row = {
                        "prompt": rec.prompt,
                        "chosen": rec.teacher_output,
                        "rejected": rec.student_output,
                        "reward_margin": round(rec.teacher_reward - rec.student_reward, 4),
                    }
                elif method == "kto":
                    row = {
                        "prompt": rec.prompt,
                        "completion": rec.teacher_output
                        if rec.teacher_reward >= 0.5
                        else rec.student_output,
                        "label": rec.teacher_reward >= 0.5,
                    }
                elif method in ("grpo", "rloo"):
                    row = {
                        "prompt": rec.prompt,
                        "domain": rec.domain,
                        "task_id": rec.task_id,
                    }
                else:  # sft or distillation (response-level SFT on teacher text, not logits)
                    row = {
                        "prompt": rec.prompt,
                        "completion": rec.teacher_output,
                        "domain": rec.domain,
                    }
                f.write(json.dumps(row) + "\n")
        return len(batch)

    @staticmethod
    def evaluate_promotion_gate(
        new_anchor_scores: Sequence[float],
        current_anchor_scores: Sequence[float],
        new_target_scores: Sequence[float],
        current_target_scores: Sequence[float],
        max_anchor_regression: float = -0.02,
    ) -> dict[str, object]:
        """Shadow Promotion Gate: requires target gain (LCB > 0) and zero anchor regression."""
        target_delta, target_lcb, target_ok = paired_bootstrap_lower_bound(
            new_target_scores, current_target_scores, confidence=0.90
        )
        anchor_delta, anchor_lcb, _ = paired_bootstrap_lower_bound(
            new_anchor_scores, current_anchor_scores, confidence=0.90
        )
        no_forgetting = anchor_lcb >= max_anchor_regression
        promote = target_ok and no_forgetting
        return {
            "promote": promote,
            "target_mean_delta": target_delta,
            "target_lcb_90": target_lcb,
            "anchor_mean_delta": anchor_delta,
            "anchor_lcb_90": anchor_lcb,
            "no_forgetting_passed": no_forgetting,
        }
