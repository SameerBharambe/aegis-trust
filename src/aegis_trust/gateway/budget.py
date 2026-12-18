"""Per-task budget envelopes, loop breakers, and unit-economics accounting."""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class BudgetEnvelope:
    """Limits for one task/trajectory."""

    max_tokens: int = 8192
    max_usd: float = 0.05
    max_tool_calls: int = 8
    max_retries: int = 2

    @classmethod
    def from_dict(cls, data: dict[str, Any] | BudgetEnvelope | None) -> BudgetEnvelope:
        if isinstance(data, cls):
            return data
        raw = dict(data or {})
        return cls(
            max_tokens=max(0, int(raw.get("max_tokens", 8192))),
            max_usd=max(0.0, float(raw.get("max_usd", 0.05))),
            max_tool_calls=max(0, int(raw.get("max_tool_calls", 8))),
            max_retries=max(0, int(raw.get("max_retries", 2))),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BudgetGuard:
    """Tracks one task's token, money, tool-call, and retry usage."""

    def __init__(self, envelope: BudgetEnvelope | dict[str, Any] | None = None) -> None:
        self.envelope = BudgetEnvelope.from_dict(envelope)
        self.used: dict[str, Any] = {
            "tokens": 0,
            "usd": 0.0,
            "tool_calls": 0,
            "retries": 0,
            "calls": 0,
        }

    def consume(
        self,
        *,
        tokens: int = 0,
        usd: float = 0.0,
        tool_calls: int = 0,
        retries: int = 0,
        calls: int = 0,
    ) -> None:
        self.used["tokens"] = int(self.used["tokens"]) + max(0, int(tokens))
        self.used["usd"] = round(float(self.used["usd"]) + max(0.0, float(usd)), 10)
        self.used["tool_calls"] = int(self.used["tool_calls"]) + max(0, int(tool_calls))
        self.used["retries"] = int(self.used["retries"]) + max(0, int(retries))
        self.used["calls"] = int(self.used["calls"]) + max(0, int(calls))

    def can_start_call(self, *, extra_retries: int = 0, extra_tokens: int = 0) -> bool:
        if self.envelope.max_tokens <= 0 or self.envelope.max_usd <= 0:
            return False
        if int(self.used["tokens"]) + max(0, extra_tokens) > self.envelope.max_tokens:
            return False
        if float(self.used["usd"]) > self.envelope.max_usd + 1e-12:
            return False
        if int(self.used["retries"]) + max(0, extra_retries) > self.envelope.max_retries:
            return False
        return int(self.used["tool_calls"]) <= self.envelope.max_tool_calls

    def exceeded(self) -> bool:
        if int(self.used["tokens"]) > self.envelope.max_tokens:
            return True
        if float(self.used["usd"]) > self.envelope.max_usd + 1e-12:
            return True
        if int(self.used["tool_calls"]) > self.envelope.max_tool_calls:
            return True
        return int(self.used["retries"]) > self.envelope.max_retries

    def remaining(self) -> dict[str, Any]:
        return {
            "tokens": max(0, self.envelope.max_tokens - int(self.used["tokens"])),
            "usd": round(max(0.0, self.envelope.max_usd - float(self.used["usd"])), 10),
            "tool_calls": max(0, self.envelope.max_tool_calls - int(self.used["tool_calls"])),
            "retries": max(0, self.envelope.max_retries - int(self.used["retries"])),
        }


class LoopDetector:
    """Detects repeated identical or near-identical tool calls / retries."""

    def __init__(self, max_repeats: int = 2, similarity_threshold: float = 0.9) -> None:
        self.max_repeats = max(0, int(max_repeats))
        self.similarity_threshold = min(1.0, max(0.0, float(similarity_threshold)))
        self._history: list[tuple[str, set[str]]] = []
        self._repeat_count = 0
        self.flagged = False

    @staticmethod
    def _normalize(call: Any) -> str:
        if isinstance(call, (dict, list, tuple)):
            raw = json.dumps(call, sort_keys=True, separators=(",", ":"), default=str)
        else:
            raw = str(call)
        tokens = re.findall(r"[a-z0-9_./:-]+", raw.lower())
        return " ".join(tokens)

    @classmethod
    def _tokens(cls, call: Any) -> set[str]:
        return set(re.findall(r"[a-z0-9_./:-]+", str(call).lower()))

    def _is_similar(self, normalized: str, tokens: set[str]) -> bool:
        if not normalized:
            return False
        for previous, prev_tokens in self._history[-8:]:
            if normalized == previous:
                return True
            if tokens and prev_tokens:
                jaccard = len(tokens & prev_tokens) / max(1, len(tokens | prev_tokens))
                if jaccard >= self.similarity_threshold:
                    return True
            if (
                difflib.SequenceMatcher(None, normalized, previous).ratio()
                >= self.similarity_threshold
            ):
                return True
        return False

    def record(self, call: Any) -> bool:
        normalized = self._normalize(call)
        tokens = self._tokens(normalized)
        if self._is_similar(normalized, tokens):
            self._repeat_count += 1
        else:
            self._repeat_count = 0
        self._history.append((normalized, tokens))
        self.flagged = self._repeat_count >= self.max_repeats
        return self.flagged

    def reset(self) -> None:
        self._history.clear()
        self._repeat_count = 0
        self.flagged = False


@dataclass
class TaskCostRecord:
    task_id: str
    cost_usd: float
    verified: bool
    accepted: bool | None = None
    retries: int = 0
    model: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.accepted is None:
            self.accepted = self.verified
        self.cost_usd = max(0.0, float(self.cost_usd))
        self.retries = max(0, int(self.retries))


def cost_per_verified_task(total_cost_usd: float, verified_tasks: int) -> float | None:
    """Returns total cost divided by verified tasks, or None when no task verified."""
    if verified_tasks <= 0:
        return None
    return round(max(0.0, float(total_cost_usd)) / verified_tasks, 10)


class CostAccountant:
    """Measures cost per verified/accepted task, not just cost per token."""

    def __init__(self) -> None:
        self._records: list[TaskCostRecord] = []

    def record(
        self,
        task_id: str,
        cost_usd: float,
        verified: bool,
        *,
        accepted: bool | None = None,
        retries: int = 0,
        model: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> TaskCostRecord:
        rec = TaskCostRecord(
            task_id=task_id,
            cost_usd=cost_usd,
            verified=bool(verified),
            accepted=accepted,
            retries=retries,
            model=model,
            metadata=dict(metadata or {}),
        )
        self._records.append(rec)
        return rec

    def reset(self) -> None:
        self._records.clear()

    def records(self) -> list[TaskCostRecord]:
        return list(self._records)

    def summary(self) -> dict[str, Any]:
        total_cost = round(sum(r.cost_usd for r in self._records), 10)
        verified = [r for r in self._records if r.verified]
        accepted = [r for r in self._records if r.accepted]
        retry_heavy = [r.task_id for r in self._records if r.retries >= 2]
        return {
            "total_tasks": len(self._records),
            "verified_tasks": len(verified),
            "accepted_tasks": len(accepted),
            "total_cost_usd": total_cost,
            "cost_per_verified_task": cost_per_verified_task(total_cost, len(verified)),
            "cost_per_accepted_task": cost_per_verified_task(total_cost, len(accepted)),
            "retry_heavy_tasks": retry_heavy,
        }


__all__ = [
    "BudgetEnvelope",
    "BudgetGuard",
    "CostAccountant",
    "LoopDetector",
    "TaskCostRecord",
    "cost_per_verified_task",
]
