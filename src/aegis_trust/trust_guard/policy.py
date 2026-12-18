"""AI Trust Guard: PII Redaction, RBAC Policy Boundary Verification & C2PA Provenance."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

_PII_PATTERNS = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"), "[REDACTED_API_KEY]"),
]

_FORBIDDEN_SHELL_PATTERNS = [
    re.compile(r"\brm\s+-rf\s+/"),
    re.compile(r"\bcurl\b.*\|\s*(?:sh|bash)\b"),
    re.compile(r"\b(?:chmod\s+777|mkfs|dd\s+if=)\b"),
    re.compile(r"(?:DROP\s+TABLE|TRUNCATE\s+TABLE)\b", re.IGNORECASE),
]

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "viewer": {"read_docs", "query_memory"},
    "developer": {"read_docs", "query_memory", "run_tests", "propose_patch"},
    "evaluator": {"read_docs", "query_memory", "run_tests", "run_eval", "write_replay"},
    "admin": {
        "read_docs",
        "query_memory",
        "run_tests",
        "propose_patch",
        "run_eval",
        "write_replay",
        "promote_adapter",
    },
}


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    reason: str
    redacted_prompt: str
    pii_redactions: int


class TrustPolicyGuard:
    """Deterministic pre-execution policy & privacy gate (RBAC + PII + Tool Boundaries)."""

    def redact_pii(self, text: str) -> tuple[str, int]:
        count = 0
        out = text
        for pattern, replacement in _PII_PATTERNS:
            out, n = pattern.subn(replacement, out)
            count += n
        return out, count

    def evaluate_request(
        self, role: str, requested_tools: list[str], prompt: str
    ) -> PolicyDecision:
        redacted, redactions = self.redact_pii(prompt)
        allowed_tools = ROLE_PERMISSIONS.get(role)
        if allowed_tools is None:
            return PolicyDecision(False, f"Unknown RBAC role: {role!r}", redacted, redactions)

        unauthorized = [t for t in requested_tools if t not in allowed_tools]
        if unauthorized:
            return PolicyDecision(
                False,
                f"Role {role!r} lacks permission for tools: {unauthorized}",
                redacted,
                redactions,
            )

        for pat in _FORBIDDEN_SHELL_PATTERNS:
            if pat.search(redacted):
                return PolicyDecision(
                    False,
                    f"Blocked destructive/unsafe instruction matching {pat.pattern}",
                    redacted,
                    redactions,
                )

        return PolicyDecision(True, "ok", redacted, redactions)


@dataclass(frozen=True)
class ProvenanceManifest:
    """Tamper-evident C2PA-inspired provenance manifest for generated artifacts & traces."""

    artifact_sha256: str
    model: str
    trace_id: str
    policy_version: str
    created_at: float
    signature_hmac: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_sha256": self.artifact_sha256,
            "model": self.model,
            "trace_id": self.trace_id,
            "policy_version": self.policy_version,
            "created_at": self.created_at,
            "signature_hmac": self.signature_hmac,
            "metadata": self.metadata,
        }


class ProvenanceSigner:
    """Signs and verifies tamper-evident provenance manifests for outputs."""

    def __init__(
        self,
        # Dev default only; production deployments must pass an env-backed secret.
        signing_secret: str = "aegis-dev-ephemeral-key",  # nosec B107
        policy_version: str = "1.0.0",
    ) -> None:
        self._key = signing_secret.encode("utf-8")
        self.policy_version = policy_version

    @staticmethod
    def hash_content(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def _sign_payload(self, payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hmac.new(self._key, canonical, hashlib.sha256).hexdigest()

    def sign(
        self,
        content: str,
        model: str,
        trace_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> ProvenanceManifest:
        digest = self.hash_content(content)
        ts = time.time()
        meta = metadata or {}
        payload = {
            "artifact_sha256": digest,
            "model": model,
            "trace_id": trace_id,
            "policy_version": self.policy_version,
            "created_at": ts,
            "metadata": meta,
        }
        sig = self._sign_payload(payload)
        return ProvenanceManifest(
            artifact_sha256=digest,
            model=model,
            trace_id=trace_id,
            policy_version=self.policy_version,
            created_at=ts,
            signature_hmac=sig,
            metadata=meta,
        )

    def verify(self, content: str, manifest: ProvenanceManifest) -> bool:
        if self.hash_content(content) != manifest.artifact_sha256:
            return False
        payload = {
            "artifact_sha256": manifest.artifact_sha256,
            "model": manifest.model,
            "trace_id": manifest.trace_id,
            "policy_version": manifest.policy_version,
            "created_at": manifest.created_at,
            "metadata": manifest.metadata,
        }
        expected = self._sign_payload(payload)
        return hmac.compare_digest(expected, manifest.signature_hmac)
