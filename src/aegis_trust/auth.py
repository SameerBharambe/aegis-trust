"""Scoped API-key authentication with mandatory tenant binding.

Keys can be provided directly (tests/embedding) or through a JSON environment variable:
``{"key": {"tenant_id": "acme", "scopes": ["read", "query"]}}`` or
``{"key": "acme:read,query"}``. When no keys are configured, the store runs in
explicit development mode and binds requests to the requested tenant (or ``default``).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AuthContext:
    tenant_id: str
    scopes: frozenset[str]
    key_id: str
    authenticated: bool


def redact_key(key: str | None) -> str:
    """Returns a stable, non-reversible label for logs; never returns the raw key."""
    if not key:
        return "<missing>"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]
    return f"key#{digest}"


def _key_id(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def _parse_scopes(value: Any) -> frozenset[str]:
    if value is None:
        return frozenset()
    if isinstance(value, str):
        parts = [part.strip() for part in value.replace("|", ",").split(",")]
        return frozenset(part for part in parts if part)
    if isinstance(value, (list, tuple, set, frozenset)):
        return frozenset(str(part).strip() for part in value if str(part).strip())
    raise ValueError("scopes must be a string or a list of strings")


def _parse_key_value(key: str, value: Any) -> AuthContext:
    if isinstance(value, AuthContext):
        if value.key_id:
            return value
        return AuthContext(
            tenant_id=value.tenant_id,
            scopes=value.scopes,
            key_id=_key_id(key),
            authenticated=value.authenticated,
        )
    if isinstance(value, dict):
        tenant = str(value.get("tenant_id") or "").strip()
        if not tenant:
            raise ValueError("scoped API key mapping requires tenant_id")
        scopes = _parse_scopes(value.get("scopes"))
        return AuthContext(
            tenant_id=tenant,
            scopes=scopes,
            key_id=str(value.get("key_id") or _key_id(key)),
            authenticated=True,
        )
    if isinstance(value, str):
        tenant, sep, raw_scopes = value.partition(":")
        tenant = tenant.strip()
        if not tenant:
            raise ValueError("scoped API key string requires tenant")
        scopes = _parse_scopes(raw_scopes) if sep else frozenset({"*"})
        return AuthContext(
            tenant_id=tenant,
            scopes=scopes,
            key_id=_key_id(key),
            authenticated=True,
        )
    raise ValueError("unsupported scoped API key entry")


def _extract_key(authorization: str | None, x_api_key: str | None) -> str | None:
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    header = (authorization or "").strip()
    if not header:
        return None
    if header.lower().startswith("bearer "):
        token = header[7:].strip()
        return token or None
    return header


class ScopedKeyStore:
    """Maps API keys to tenant identifiers and least-privilege scopes."""

    def __init__(
        self,
        keys: dict[str, dict[str, Any] | AuthContext | str] | None = None,
        env_var: str = "AEGIS_API_KEYS",
    ) -> None:
        self.env_var = env_var
        raw_keys = keys if keys is not None else self._load_env(env_var)
        self._keys: dict[str, AuthContext] = {
            str(key): _parse_key_value(str(key), value) for key, value in raw_keys.items()
        }

    @staticmethod
    def _load_env(env_var: str) -> dict[str, Any]:
        raw = os.environ.get(env_var, "").strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{env_var} must contain valid JSON") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"{env_var} must contain a JSON object")
        return parsed

    @property
    def configured(self) -> bool:
        return bool(self._keys)

    def authenticate(self, authorization: str | None, x_api_key: str | None) -> AuthContext | None:
        """Returns the key context, or None when missing or invalid."""
        context, _ = self.authenticate_detailed(authorization, x_api_key)
        return context

    def authenticate_detailed(
        self, authorization: str | None, x_api_key: str | None
    ) -> tuple[AuthContext | None, str | None]:
        """Returns ``(context, error_code)`` and separates missing from invalid keys."""
        key = _extract_key(authorization, x_api_key)
        if key is None:
            return None, "missing_api_key"
        context = self._keys.get(key)
        if context is None:
            return None, "invalid_api_key"
        return context, None

    def authorize(
        self,
        requested_tenant: str | None,
        required_scope: str | None,
        auth: AuthContext | None,
        *,
        auth_error: str | None = None,
    ) -> tuple[AuthContext | None, str | None]:
        """Enforces authentication, tenant binding, and a required least-privilege scope."""
        tenant = (requested_tenant or "").strip()
        if not self.configured:
            return (
                AuthContext(
                    tenant_id=tenant or "default",
                    scopes=frozenset({"*"}),
                    key_id="dev-unconfigured",
                    authenticated=False,
                ),
                None,
            )
        if auth is None:
            return None, auth_error or "missing_api_key"
        if not auth.authenticated:
            return None, "invalid_api_key"
        if tenant and tenant != auth.tenant_id:
            return None, "tenant_mismatch"
        if required_scope:
            has_scope = (
                "*" in auth.scopes
                or "admin" in auth.scopes
                or "global_admin" in auth.scopes
                or required_scope in auth.scopes
            )
            if not has_scope:
                return None, "insufficient_scope"
        return auth, None


__all__ = ["AuthContext", "ScopedKeyStore", "redact_key"]
