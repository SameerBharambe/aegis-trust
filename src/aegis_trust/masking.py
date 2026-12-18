"""Reversible inline PII/secret masking for external model calls.

Raw values never leave this module in masked or storage-redacted text. Session mappings are
kept in memory only and are never written to logs or the audit ledger.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from re import Pattern

_PATTERN_SPECS: list[tuple[str, re.Pattern[str]]] = [
    (
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "SSN",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ),
    (
        "PHONE",
        re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    ),
    (
        "SECRET",
        re.compile(r"\b(?:sk-|gsk_)[A-Za-z0-9_-]{12,}\b"),
    ),
    (
        "SECRET",
        re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    ),
    (
        "SECRET",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    ),
    (
        "SECRET",
        re.compile(r"(?i)\b(?:api[_-]?key|password|secret)\s*[:=]\s*['\"]?[^'\"\s,;]+"),
    ),
]


@dataclass(frozen=True)
class MaskResult:
    masked_text: str
    mapping: dict[str, str] = field(default_factory=dict)
    count: int = 0


@dataclass
class _Session:
    forward: dict[str, str] = field(default_factory=dict)
    reverse: dict[str, str] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=dict)


def _normalize_patterns(
    patterns: Iterable[str | Pattern[str] | tuple[str, str | Pattern[str]]] | None,
) -> list[tuple[str, re.Pattern[str]]]:
    specs: list[tuple[str, re.Pattern[str]]] = list(_PATTERN_SPECS)
    for index, item in enumerate(patterns or (), start=1):
        if isinstance(item, tuple) and len(item) == 2:
            name = str(item[0]).strip().upper() or f"CUSTOM{index}"
            raw = item[1]
        else:
            name = f"CUSTOM{index}"
            raw = item
        compiled = re.compile(raw) if isinstance(raw, str) else raw
        specs.append((name, compiled))
    return specs


class ReversibleMasker:
    """Masks PII/secrets with consistent placeholders and restores them on demand."""

    def __init__(
        self,
        patterns: Iterable[str | Pattern[str] | tuple[str, str | Pattern[str]]] | None = None,
        max_mapping: int = 1000,
    ) -> None:
        self._specs = _normalize_patterns(patterns)
        self.max_mapping = max(1, int(max_mapping))
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _next_placeholder(
        session: _Session, kind: str, original: str, max_mapping: int
    ) -> str | None:
        if original in session.forward:
            return session.forward[original]
        if len(session.forward) >= max_mapping:
            return None
        next_num = session.counters.get(kind, 0) + 1
        placeholder = f"[AEGIS_{kind}_{next_num}]"
        while placeholder in session.reverse:
            next_num += 1
            placeholder = f"[AEGIS_{kind}_{next_num}]"
        session.counters[kind] = next_num
        session.forward[original] = placeholder
        session.reverse[placeholder] = original
        return placeholder

    def mask(self, text: str, session_id: str | None = None) -> MaskResult:
        """Masks text and records reversible placeholders for the optional session."""
        if not text:
            return MaskResult(text, {}, 0)
        with self._lock:
            session = (
                self._sessions.setdefault(session_id, _Session()) if session_id else _Session()
            )
            local_reverse: dict[str, str] = {}
            count = 0

            def replace(kind: str, match: re.Match[str]) -> str:
                nonlocal count
                original = match.group(0)
                placeholder = self._next_placeholder(session, kind, original, self.max_mapping)
                if placeholder is None:
                    placeholder = f"[AEGIS_{kind}_LIMIT]"
                else:
                    local_reverse[placeholder] = original
                count += 1
                return placeholder

            masked = text
            for kind, pattern in self._specs:
                masked = pattern.sub(lambda match, kind=kind: replace(kind, match), masked)
            return MaskResult(masked, dict(local_reverse), count)

    def unmask(self, text: str, session_id: str | None = None, authorized: bool = True) -> str:
        """Restores values only for an authorized caller with a live session mapping."""
        if not authorized or not session_id or not text:
            return text
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return text
            restored = text
            for placeholder in sorted(session.reverse, key=len, reverse=True):
                restored = restored.replace(placeholder, session.reverse[placeholder])
            return restored

    def redact_for_storage(self, text: str) -> str:
        """Returns an irreversible redacted form suitable for logs and payload tables."""
        if not text:
            return text

        def replace(kind: str, match: re.Match[str]) -> str:
            return f"[AEGIS_REDACTED_{kind}]"

        redacted = text
        for kind, pattern in self._specs:
            redacted = pattern.sub(lambda match, kind=kind: replace(kind, match), redacted)
        return redacted

    def clear_session(self, session_id: str | None = None) -> None:
        with self._lock:
            if session_id is None:
                self._sessions.clear()
            else:
                self._sessions.pop(session_id, None)

    @property
    def mapping_size(self) -> int:
        with self._lock:
            return sum(len(session.forward) for session in self._sessions.values())

    def mapping_size_for_session(self, session_id: str) -> int:
        with self._lock:
            session = self._sessions.get(session_id)
            return len(session.forward) if session else 0


__all__ = ["MaskResult", "ReversibleMasker"]
