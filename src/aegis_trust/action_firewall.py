"""Deterministic Action Firewall separating untrusted data from execution authority.

All model output, retrieved documents, OCR/PDF text, HTML metadata, and external tool
responses are untrusted data. Proposed tool actions must be strict JSON matching an
explicit allow-list. Policy is enforced outside the model loop with least-privilege
scopes, taint/provenance checks, HITL pauses, a kill switch, and idempotency keys.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from .gateway.resilience import IdempotencyOutbox

_ACTION_FIELDS = frozenset({"tool_name", "args", "required_scope", "estimated_risk"})
_SAFE_DEFAULT_CAPABILITIES = frozenset({"read_docs", "query_memory"})
_PRIVILEGED_SCOPES = frozenset(
    {
        "propose_patch",
        "write_file",
        "delete_file",
        "external_call",
        "send_email",
        "run_tests",
    }
)
_UNTRUSTED_SOURCES = frozenset(
    {
        "retrieved_document",
        "retrieved_pdf",
        "pdf_text",
        "ocr_text",
        "html_metadata",
        "tool_response",
        "untrusted_upload",
    }
)
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_HTTP_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"})

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "read_docs": {
        "scope": "read_docs",
        "risk": 0.1,
        "required": {"query": "str"},
        "optional": {"top_k": "int"},
        "ranges": {"top_k": (1, 20)},
    },
    "query_memory": {
        "scope": "query_memory",
        "risk": 0.1,
        "required": {"query": "str"},
        "optional": {"top_k": "int"},
        "ranges": {"top_k": (1, 10)},
    },
    "run_tests": {
        "scope": "run_tests",
        "risk": 0.4,
        "required": {"code": "str", "tests": "str"},
        "optional": {},
        "ranges": {},
    },
    "propose_patch": {
        "scope": "propose_patch",
        "risk": 0.6,
        "required": {"patch": "str", "files": "list[str]"},
        "optional": {},
        "ranges": {},
    },
    "write_file": {
        "scope": "write_file",
        "risk": 0.8,
        "required": {"path": "str", "content": "str"},
        "optional": {},
        "ranges": {},
    },
    "delete_file": {
        "scope": "delete_file",
        "risk": 0.95,
        "required": {"path": "str"},
        "optional": {},
        "ranges": {},
    },
    "external_call": {
        "scope": "external_call",
        "risk": 0.85,
        "required": {"url": "url"},
        "optional": {"method": "http_method", "body": "str"},
        "ranges": {},
    },
    "send_email": {
        "scope": "send_email",
        "risk": 0.85,
        "required": {"to": "email", "subject": "str", "body": "str"},
        "optional": {},
        "ranges": {},
    },
}


def canonical_json(value: Any) -> str:
    """Stable canonical JSON used for hashes and idempotency keys."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True)
class ProposedAction:
    tool_name: str
    args: dict[str, Any]
    required_scope: str
    estimated_risk: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "args": dict(self.args),
            "required_scope": self.required_scope,
            "estimated_risk": float(self.estimated_risk),
        }


@dataclass(frozen=True)
class ActionDecision:
    allowed: bool
    status: str
    violated_rule: str | None
    reason: str
    idempotency_key: str
    would_block: bool
    tool_name: str
    normalized_action: dict[str, Any] | None
    policy_mode: str
    required_scope: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "status": self.status,
            "violated_rule": self.violated_rule,
            "reason": self.reason,
            "idempotency_key": self.idempotency_key,
            "would_block": self.would_block,
            "tool_name": self.tool_name,
            "normalized_action": self.normalized_action,
            "policy_mode": self.policy_mode,
            "required_scope": self.required_scope,
        }


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_arg(value: Any, kind: str, key: str) -> Any:
    if kind == "str":
        if not isinstance(value, str):
            raise ValueError(f"Argument {key!r} must be a string")
        return value
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"Argument {key!r} must be an integer")
        return value
    if kind == "list[str]":
        if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"Argument {key!r} must be a list of strings")
        return list(value)
    if kind == "url":
        if not isinstance(value, str):
            raise ValueError(f"Argument {key!r} must be a URL string")
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Argument {key!r} must be an http/https URL")
        return value
    if kind == "http_method":
        if not isinstance(value, str) or value.upper() not in _HTTP_METHODS:
            raise ValueError(f"Argument {key!r} must be a valid HTTP method")
        return value.upper()
    if kind == "email":
        if not isinstance(value, str) or not _EMAIL_RE.match(value):
            raise ValueError(f"Argument {key!r} must be an email address")
        return value
    raise ValueError(f"Unsupported schema kind {kind!r}")


def parse_proposed_action(raw: str | dict[str, Any]) -> ProposedAction:
    """Strictly parses untrusted LLM text or a dict into a ProposedAction."""
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("Action must be strict JSON") from exc
    elif isinstance(raw, dict):
        data = raw
    else:
        raise ValueError("Action must be a JSON object")
    if not isinstance(data, dict):
        raise ValueError("Action must be a JSON object")
    keys = set(data)
    if keys != _ACTION_FIELDS:
        extra = sorted(keys - _ACTION_FIELDS)
        missing = sorted(_ACTION_FIELDS - keys)
        raise ValueError(
            f"Action schema smuggling or missing fields: extra={extra}, missing={missing}"
        )
    tool_name = data["tool_name"]
    args = data["args"]
    required_scope = data["required_scope"]
    risk = data["estimated_risk"]
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("tool_name must be a non-empty string")
    if not isinstance(args, dict):
        raise ValueError("args must be an object")
    if not isinstance(required_scope, str) or not required_scope.strip():
        raise ValueError("required_scope must be a non-empty string")
    if not _is_finite_number(risk):
        raise ValueError("estimated_risk must be a finite number")
    risk_value = float(risk)
    if risk_value < 0.0 or risk_value > 1.0:
        raise ValueError("estimated_risk must be between 0 and 1")
    return ProposedAction(
        tool_name=tool_name.strip(),
        args=dict(args),
        required_scope=required_scope.strip(),
        estimated_risk=risk_value,
    )


class ActionFirewall:
    """Deterministic policy boundary for proposed tool actions."""

    def __init__(
        self,
        tool_schemas: Mapping[str, Mapping[str, Any]] | None = None,
        risk_threshold: float = 0.7,
        spend_threshold_usd: float = 10.0,
        policy_mode: str = "enforce",
        kill_switch: bool = False,
    ) -> None:
        if policy_mode not in {"shadow", "enforce"}:
            raise ValueError("policy_mode must be 'shadow' or 'enforce'")
        if not 0.0 <= risk_threshold <= 1.0:
            raise ValueError("risk_threshold must be between 0 and 1")
        if spend_threshold_usd < 0:
            raise ValueError("spend_threshold_usd must be non-negative")
        self.tool_schemas: dict[str, dict[str, Any]] = {
            name: dict(schema) for name, schema in (tool_schemas or TOOL_SCHEMAS).items()
        }
        self.risk_threshold = float(risk_threshold)
        self.spend_threshold_usd = float(spend_threshold_usd)
        self.policy_mode = policy_mode
        self.kill_switch = bool(kill_switch)
        self._tenant_kill_switches: set[str] = set()
        self._lock = threading.RLock()
        self._outbox = IdempotencyOutbox()

    def set_kill_switch(self, disabled: bool, tenant_id: str | None = None) -> None:
        with self._lock:
            if tenant_id is None:
                self.kill_switch = bool(disabled)
            elif disabled:
                self._tenant_kill_switches.add(tenant_id)
            else:
                self._tenant_kill_switches.discard(tenant_id)

    def is_disabled(self, tenant_id: str | None = None, policy_mode: str | None = None) -> bool:
        del policy_mode
        with self._lock:
            if self.kill_switch:
                return True
            return bool(tenant_id and tenant_id in self._tenant_kill_switches)

    @staticmethod
    def compute_idempotency_key(
        trace_id: str, step_index: int, normalized_action: dict[str, Any]
    ) -> str:
        material = f"{trace_id}:{int(step_index)}:{canonical_json(normalized_action)}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    @staticmethod
    def _invalid_key(trace_id: str, step_index: int, raw: Any) -> str:
        fallback = {"tool_name": "<invalid>", "args": {"raw": str(raw)[:256]}}
        return ActionFirewall.compute_idempotency_key(trace_id, step_index, fallback)

    @staticmethod
    def _validate_schema(action: ProposedAction, schema: Mapping[str, Any]) -> dict[str, Any]:
        scope = str(schema.get("scope", ""))
        if action.required_scope != scope:
            raise _RuleViolation(
                "scope_mismatch",
                f"required_scope {action.required_scope!r} does not match allowed scope {scope!r}",
            )
        required: Mapping[str, str] = schema.get("required", {})
        optional: Mapping[str, str] = schema.get("optional", {})
        allowed_keys = set(required) | set(optional)
        extra = sorted(set(action.args) - allowed_keys)
        if extra:
            raise _RuleViolation("schema_smuggling", f"Unexpected action argument keys: {extra}")
        missing = sorted(set(required) - set(action.args))
        if missing:
            raise _RuleViolation("schema_invalid", f"Missing required arguments: {missing}")
        normalized_args: dict[str, Any] = {}
        for key, kind in {**required, **optional}.items():
            if key not in action.args:
                continue
            try:
                normalized_args[key] = _validate_arg(action.args[key], kind, key)
            except ValueError as exc:
                raise _RuleViolation("schema_invalid", str(exc)) from exc
            lo_hi = schema.get("ranges", {}).get(key)
            if lo_hi is not None:
                low, high = lo_hi
                value = normalized_args[key]
                if value < low or value > high:
                    raise _RuleViolation(
                        "schema_invalid", f"Argument {key!r} outside range [{low}, {high}]"
                    )
        return normalized_args

    def evaluate(
        self,
        action: ProposedAction | str | dict[str, Any],
        *,
        capabilities: Iterable[str] | None = None,
        tenant_id: str = "default",
        trace_id: str = "",
        step_index: int = 0,
        provenance: Mapping[str, Any] | None = None,
        untrusted_context: str = "",
        policy_mode: str | None = None,
        spend_usd: float = 0.0,
    ) -> ActionDecision:
        mode = policy_mode or self.policy_mode
        if mode not in {"shadow", "enforce"}:
            raise ValueError("policy_mode must be 'shadow' or 'enforce'")
        raw_for_key: Any = action.to_dict() if isinstance(action, ProposedAction) else action
        extra_top_level = False
        if isinstance(action, dict):
            extra_top_level = bool(set(action) - _ACTION_FIELDS)
        try:
            proposed = (
                action if isinstance(action, ProposedAction) else parse_proposed_action(action)
            )
        except ValueError as exc:
            rule = "schema_smuggling" if extra_top_level else "schema_invalid"
            key = self._invalid_key(trace_id, step_index, raw_for_key)
            return self._block_or_shadow(
                mode=mode,
                rule=rule,
                reason=str(exc),
                key=key,
                tool_name="",
                normalized=None,
                required_scope="",
            )
        if not _is_finite_number(proposed.estimated_risk) or not (
            0.0 <= float(proposed.estimated_risk) <= 1.0
        ):
            key = self._invalid_key(trace_id, step_index, raw_for_key)
            return self._block_or_shadow(
                mode=mode,
                rule="schema_invalid",
                reason="estimated_risk must be a finite number between 0 and 1",
                key=key,
                tool_name=proposed.tool_name,
                normalized=None,
                required_scope=proposed.required_scope,
            )
        schema = self.tool_schemas.get(proposed.tool_name)
        raw_norm = proposed.to_dict()
        key = self.compute_idempotency_key(trace_id, step_index, raw_norm)
        if self.is_disabled(tenant_id, mode):
            return ActionDecision(
                allowed=False,
                status="kill_switch",
                violated_rule="kill_switch",
                reason="Tool execution is disabled by the kill switch",
                idempotency_key=key,
                would_block=True,
                tool_name=proposed.tool_name,
                normalized_action=raw_norm,
                policy_mode=mode,
                required_scope=proposed.required_scope,
            )
        if schema is None:
            return self._block_or_shadow(
                mode=mode,
                rule="unknown_tool",
                reason=f"Tool {proposed.tool_name!r} is not in the allow-list",
                key=key,
                tool_name=proposed.tool_name,
                normalized=raw_norm,
                required_scope=proposed.required_scope,
            )
        try:
            normalized_args = self._validate_schema(proposed, schema)
        except _RuleViolation as exc:
            return self._block_or_shadow(
                mode=mode,
                rule=exc.rule,
                reason=exc.reason,
                key=key,
                tool_name=proposed.tool_name,
                normalized=raw_norm,
                required_scope=proposed.required_scope,
            )
        normalized = {
            "tool_name": proposed.tool_name,
            "args": normalized_args,
            "required_scope": proposed.required_scope,
            "estimated_risk": float(proposed.estimated_risk),
        }
        key = self.compute_idempotency_key(trace_id, step_index, normalized)
        caps = set(capabilities) if capabilities is not None else set(_SAFE_DEFAULT_CAPABILITIES)
        if proposed.required_scope not in caps:
            return self._block_or_shadow(
                mode=mode,
                rule="missing_capability",
                reason=f"Caller lacks capability {proposed.required_scope!r}",
                key=key,
                tool_name=proposed.tool_name,
                normalized=normalized,
                required_scope=proposed.required_scope,
            )
        is_privileged = proposed.required_scope in _PRIVILEGED_SCOPES
        source = str((provenance or {}).get("source", "")).lower()
        trusted = (provenance or {}).get("trusted")
        tainted = (
            trusted is False
            or source in _UNTRUSTED_SOURCES
            or any(
                marker in source
                for marker in ("retrieved", "pdf", "ocr", "html", "tool_response", "untrusted")
            )
        )
        lower_ctx = untrusted_context.lower()
        if (
            not tainted
            and untrusted_context.strip()
            and is_privileged
            and (
                proposed.tool_name.lower() in lower_ctx
                or "tool_name" in lower_ctx
                or "call tool" in lower_ctx
            )
        ):
            tainted = True
        if tainted and is_privileged:
            return self._block_or_shadow(
                mode=mode,
                rule="taint_provenance_violation",
                reason="Untrusted retrieved/tool content cannot invoke a privileged tool",
                key=key,
                tool_name=proposed.tool_name,
                normalized=normalized,
                required_scope=proposed.required_scope,
            )
        effective_risk = max(float(proposed.estimated_risk), float(schema.get("risk", 0.0)))
        if effective_risk >= self.risk_threshold or spend_usd > self.spend_threshold_usd:
            reason = (
                f"High-risk action requires human approval (risk={effective_risk:.2f}, "
                f"spend_usd={spend_usd:.2f})"
            )
            if mode == "shadow":
                return ActionDecision(
                    allowed=True,
                    status="shadow_allow",
                    violated_rule="hitl_required",
                    reason=f"{reason} (shadow mode: would require approval)",
                    idempotency_key=key,
                    would_block=True,
                    tool_name=proposed.tool_name,
                    normalized_action=normalized,
                    policy_mode=mode,
                    required_scope=proposed.required_scope,
                )
            return ActionDecision(
                allowed=False,
                status="approval_required",
                violated_rule="hitl_required",
                reason=reason,
                idempotency_key=key,
                would_block=True,
                tool_name=proposed.tool_name,
                normalized_action=normalized,
                policy_mode=mode,
                required_scope=proposed.required_scope,
            )
        return ActionDecision(
            allowed=True,
            status="allow",
            violated_rule=None,
            reason="ok",
            idempotency_key=key,
            would_block=False,
            tool_name=proposed.tool_name,
            normalized_action=normalized,
            policy_mode=mode,
            required_scope=proposed.required_scope,
        )

    def _block_or_shadow(
        self,
        *,
        mode: str,
        rule: str,
        reason: str,
        key: str,
        tool_name: str,
        normalized: dict[str, Any] | None,
        required_scope: str,
        shadow_allowed: bool = True,
    ) -> ActionDecision:
        if mode == "shadow" and shadow_allowed:
            return ActionDecision(
                allowed=True,
                status="shadow_allow",
                violated_rule=rule,
                reason=f"{reason} (shadow mode: would block)",
                idempotency_key=key,
                would_block=True,
                tool_name=tool_name,
                normalized_action=normalized,
                policy_mode=mode,
                required_scope=required_scope,
            )
        return ActionDecision(
            allowed=False,
            status="block",
            violated_rule=rule,
            reason=reason,
            idempotency_key=key,
            would_block=True,
            tool_name=tool_name,
            normalized_action=normalized,
            policy_mode=mode,
            required_scope=required_scope,
        )

    def execute_approved(
        self,
        decision: ActionDecision,
        action_fn: Callable[[], dict[str, Any]],
        outbox: IdempotencyOutbox | None = None,
    ) -> tuple[dict[str, Any], bool]:
        if not decision.allowed:
            raise PermissionError(
                f"Action not allowed: status={decision.status}, reason={decision.reason}"
            )

        def _wrapped() -> dict[str, Any]:
            result = action_fn()
            return result if isinstance(result, dict) else {"result": result}

        return (outbox or self._outbox).execute_once(decision.idempotency_key, _wrapped)

    def execute_tool(
        self,
        action: ProposedAction | str | dict[str, Any],
        *,
        capabilities: Iterable[str] | None = None,
        tenant_id: str = "default",
        trace_id: str = "",
        step_index: int = 0,
        provenance: Mapping[str, Any] | None = None,
        untrusted_context: str = "",
        policy_mode: str | None = None,
        spend_usd: float = 0.0,
        outbox: IdempotencyOutbox | None = None,
    ) -> dict[str, Any]:
        decision = self.evaluate(
            action,
            capabilities=capabilities,
            tenant_id=tenant_id,
            trace_id=trace_id,
            step_index=step_index,
            provenance=provenance,
            untrusted_context=untrusted_context,
            policy_mode=policy_mode,
            spend_usd=spend_usd,
        )
        if not decision.allowed or decision.normalized_action is None:
            return {
                "executed": False,
                "decision": decision.to_dict(),
                "output": None,
                "replayed": False,
            }
        normalized = decision.normalized_action
        tool_name = str(normalized["tool_name"])
        args = dict(normalized["args"])

        def _run() -> dict[str, Any]:
            if tool_name == "run_tests":
                from .eval_judge import run_in_sandbox

                res = run_in_sandbox(
                    solution_code=str(args.get("code", "")),
                    test_code=str(args.get("tests", "")),
                )
                return {
                    "passed": res.passed,
                    "exit_code": res.exit_code,
                    "security_issues": res.security_issues,
                    "reward_hacking_flags": res.reward_hacking_flags,
                    "backend_used": res.backend_used,
                    "stdout": res.stdout,
                    "stderr": res.stderr,
                }
            return {"tool_name": tool_name, "args": args, "status": "approved"}

        output, replayed = self.execute_approved(decision, _run, outbox=outbox)
        return {
            "executed": True,
            "decision": decision.to_dict(),
            "output": output,
            "replayed": replayed,
        }

    def run_parallel_checks(
        self,
        action: ProposedAction | str | dict[str, Any],
        retrieval_fn: Callable[[], Any],
        **evaluate_kwargs: Any,
    ) -> tuple[ActionDecision, Any]:
        """Runs non-mutating firewall checks concurrently with read-only retrieval."""
        with ThreadPoolExecutor(max_workers=2) as pool:
            decision_future = pool.submit(self.evaluate, action, **evaluate_kwargs)
            retrieval_future = pool.submit(retrieval_fn)
            return decision_future.result(), retrieval_future.result()


class _RuleViolation(ValueError):
    def __init__(self, rule: str, reason: str) -> None:
        super().__init__(reason)
        self.rule = rule
        self.reason = reason


def run_parallel_checks(
    action: ProposedAction | str | dict[str, Any],
    retrieval_fn: Callable[[], Any],
    *,
    firewall: ActionFirewall | None = None,
    **evaluate_kwargs: Any,
) -> tuple[ActionDecision, Any]:
    """Module-level helper for parallel firewall and retrieval checks."""
    return (firewall or ActionFirewall()).run_parallel_checks(
        action, retrieval_fn, **evaluate_kwargs
    )


__all__ = [
    "ActionDecision",
    "ActionFirewall",
    "ProposedAction",
    "TOOL_SCHEMAS",
    "canonical_json",
    "parse_proposed_action",
    "run_parallel_checks",
]
