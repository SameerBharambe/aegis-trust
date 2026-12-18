"""Per-org and per-team routing, budget, and residency profiles.

Profiles can be loaded from JSON or YAML. Unknown keys are kept in ``extra`` so
callers can carry policy metadata without breaking older profile files.
"""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

DEFAULT_BUDGET: dict[str, Any] = {
    "max_tokens": 8192,
    "max_usd": 0.05,
    "max_tool_calls": 8,
    "max_retries": 2,
}

VALID_ROUTER_TYPES = {"heuristic", "sklearn_logreg"}
VALID_POLICY_MODES = {"enforce", "shadow"}


def _as_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value.strip() else ()
    if isinstance(value, (list, tuple, set)):
        return tuple(str(item).strip() for item in value if str(item).strip())
    return (str(value),)


def _budget_from_mapping(data: dict[str, Any]) -> dict[str, Any]:
    merged = dict(DEFAULT_BUDGET)
    raw_budget = data.get("budget_envelope")
    if isinstance(raw_budget, dict):
        merged.update(raw_budget)
    for key in ("max_tokens", "max_usd", "max_tool_calls", "max_retries"):
        if key in data and key not in (raw_budget or {}):
            merged[key] = data[key]
    merged["max_tokens"] = max(0, int(merged["max_tokens"]))
    merged["max_usd"] = max(0.0, float(merged["max_usd"]))
    merged["max_tool_calls"] = max(0, int(merged["max_tool_calls"]))
    merged["max_retries"] = max(0, int(merged["max_retries"]))
    return merged


@dataclass(frozen=True)
class OrgProfile:
    tenant_id: str = "default"
    name: str = "default"
    router_type: str = "heuristic"
    student_model: str = "qwen2.5-coder-3b"
    teacher_model: str = "qwen2.5-coder-32b"
    confidence_cutoff: float = 0.72
    abstention_floor: float = 0.35
    min_retrieval_coverage: float = 0.25
    policy_mode: str = "enforce"
    budget_envelope: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_BUDGET))
    allowed_providers: tuple[str, ...] = ()
    allowed_provider_regions: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        router_type = str(self.router_type).strip().lower()
        if router_type not in VALID_ROUTER_TYPES:
            raise ValueError(
                f"Unsupported router_type {self.router_type!r}; expected {sorted(VALID_ROUTER_TYPES)}"
            )
        policy_mode = str(self.policy_mode).strip().lower()
        if policy_mode not in VALID_POLICY_MODES:
            raise ValueError(
                f"Unsupported policy_mode {self.policy_mode!r}; expected {sorted(VALID_POLICY_MODES)}"
            )
        object.__setattr__(self, "router_type", router_type)
        object.__setattr__(self, "policy_mode", policy_mode)
        object.__setattr__(self, "allowed_providers", _as_tuple(self.allowed_providers))
        object.__setattr__(
            self, "allowed_provider_regions", _as_tuple(self.allowed_provider_regions)
        )
        object.__setattr__(
            self,
            "confidence_cutoff",
            min(1.0, max(0.0, float(self.confidence_cutoff))),
        )
        object.__setattr__(
            self, "abstention_floor", min(1.0, max(0.0, float(self.abstention_floor)))
        )
        object.__setattr__(
            self,
            "min_retrieval_coverage",
            min(1.0, max(0.0, float(self.min_retrieval_coverage))),
        )
        object.__setattr__(
            self,
            "budget_envelope",
            _budget_from_mapping({"budget_envelope": self.budget_envelope}),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any], tenant_id: str | None = None) -> OrgProfile:
        known = {
            "tenant_id",
            "name",
            "router_type",
            "student_model",
            "teacher_model",
            "confidence_cutoff",
            "abstention_floor",
            "min_retrieval_coverage",
            "policy_mode",
            "budget_envelope",
            "allowed_providers",
            "allowed_provider_regions",
        }
        extra = {k: v for k, v in data.items() if k not in known and k != "extra"}
        extra.update(data.get("extra") or {})
        resolved_tenant = tenant_id or str(data.get("tenant_id") or "default")
        return cls(
            tenant_id=resolved_tenant,
            name=str(data.get("name") or resolved_tenant),
            router_type=data.get("router_type", "heuristic"),
            student_model=str(data.get("student_model") or "qwen2.5-coder-3b"),
            teacher_model=str(data.get("teacher_model") or "qwen2.5-coder-32b"),
            confidence_cutoff=data.get("confidence_cutoff", 0.72),
            abstention_floor=data.get("abstention_floor", 0.35),
            min_retrieval_coverage=data.get("min_retrieval_coverage", 0.25),
            policy_mode=data.get("policy_mode", "enforce"),
            budget_envelope=_budget_from_mapping(dict(data)),
            allowed_providers=_as_tuple(data.get("allowed_providers")),
            allowed_provider_regions=_as_tuple(data.get("allowed_provider_regions")),
            extra=extra,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "name": self.name,
            "router_type": self.router_type,
            "student_model": self.student_model,
            "teacher_model": self.teacher_model,
            "confidence_cutoff": self.confidence_cutoff,
            "abstention_floor": self.abstention_floor,
            "min_retrieval_coverage": self.min_retrieval_coverage,
            "policy_mode": self.policy_mode,
            "budget_envelope": dict(self.budget_envelope),
            "allowed_providers": list(self.allowed_providers),
            "allowed_provider_regions": list(self.allowed_provider_regions),
            "extra": dict(self.extra),
        }


def _read_mapping(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return json.loads(text)


def load_profile(source: str | Path | dict[str, Any], tenant_id: str | None = None) -> OrgProfile:
    """Loads one profile from a mapping or a YAML/JSON path."""
    if isinstance(source, dict):
        return OrgProfile.from_dict(source, tenant_id=tenant_id)
    path = Path(source)
    data = _read_mapping(path)
    if not isinstance(data, (dict, list)):
        raise ValueError(f"Profile file {path} must contain a mapping or list")
    if isinstance(data, list):
        if not data or not isinstance(data[0], dict):
            raise ValueError(f"Profile file {path} has no profile mapping")
        return OrgProfile.from_dict(data[0], tenant_id=tenant_id)
    if "profiles" in data and isinstance(data["profiles"], (list, dict)):
        nested = data["profiles"]
        if isinstance(nested, list) and nested and isinstance(nested[0], dict):
            return OrgProfile.from_dict(nested[0], tenant_id=tenant_id)
        if isinstance(nested, dict) and nested:
            first_key = next(iter(nested))
            first_value = nested[first_key]
            if isinstance(first_value, dict):
                return OrgProfile.from_dict(first_value, tenant_id=tenant_id or first_key)
    if "tenant_id" not in data and len(data) == 1:
        only_key = next(iter(data))
        only_value = data[only_key]
        if isinstance(only_value, dict):
            return OrgProfile.from_dict(only_value, tenant_id=tenant_id or only_key)
    return OrgProfile.from_dict(data, tenant_id=tenant_id)


def load_profiles(path: str | Path) -> dict[str, OrgProfile]:
    """Loads a tenant_id -> OrgProfile mapping from a YAML/JSON file."""
    file_path = Path(path)
    data = _read_mapping(file_path)
    profiles: dict[str, OrgProfile] = {}
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                profile = OrgProfile.from_dict(item)
                profiles[profile.tenant_id] = profile
        return profiles
    if not isinstance(data, dict):
        return profiles
    if isinstance(data.get("profiles"), list):
        for item in data["profiles"]:
            if isinstance(item, dict):
                profile = OrgProfile.from_dict(item)
                profiles[profile.tenant_id] = profile
        return profiles
    if isinstance(data.get("profiles"), dict):
        for tenant_id, item in data["profiles"].items():
            if isinstance(item, dict):
                profiles[str(tenant_id)] = OrgProfile.from_dict(item, tenant_id=str(tenant_id))
        return profiles
    for tenant_id, item in data.items():
        if isinstance(item, dict):
            profiles[str(tenant_id)] = OrgProfile.from_dict(item, tenant_id=str(tenant_id))
    return profiles


class ProfileRegistry:
    """Resolves per-tenant profiles with a safe default."""

    def __init__(
        self,
        profiles: dict[str, OrgProfile] | None = None,
        default: OrgProfile | None = None,
    ) -> None:
        self.default_profile = default or OrgProfile()
        self._profiles = dict(profiles or {})

    def register(self, profile: OrgProfile) -> None:
        self._profiles[profile.tenant_id] = profile

    def get(self, tenant_id: str = "default") -> OrgProfile:
        profile = self._profiles.get(tenant_id)
        if profile is not None:
            return profile
        if tenant_id == self.default_profile.tenant_id:
            return self.default_profile
        return replace(self.default_profile, tenant_id=tenant_id, name=tenant_id)

    def all(self) -> dict[str, OrgProfile]:
        return dict(self._profiles)

    @classmethod
    def from_env(cls) -> ProfileRegistry:
        path = os.environ.get("AEGIS_ORG_PROFILES", "").strip()
        registry = cls()
        if path and Path(path).exists():
            for profile in load_profiles(path).values():
                registry.register(profile)
        raw_default = os.environ.get("AEGIS_DEFAULT_PROFILE", "").strip()
        if raw_default:
            with contextlib.suppress(json.JSONDecodeError, TypeError, ValueError):
                registry.default_profile = OrgProfile.from_dict(json.loads(raw_default))
        return registry


__all__ = [
    "DEFAULT_BUDGET",
    "VALID_POLICY_MODES",
    "VALID_ROUTER_TYPES",
    "OrgProfile",
    "ProfileRegistry",
    "load_profile",
    "load_profiles",
]
