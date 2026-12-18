"""OpenAI-compatible chat completion schemas and response helpers.

The proxy stays thin: request parsing, safe action extraction, and OpenAI-shaped payload
builders live here so the FastAPI app can compose masking, RAG, cascade, firewall, and
audit logging without vendor-specific code.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

_ACTION_FIELDS = {"tool_name", "args", "required_scope", "estimated_risk"}


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool", "developer"]
    content: str = Field(default="", max_length=200_000)
    name: str | None = Field(default=None, max_length=128)
    tool_call_id: str | None = Field(default=None, max_length=128)


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible request with optional AegisTrust governance fields."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(default="aegis-auto", max_length=128)
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=100)
    stream: bool = False
    user: str | None = Field(default=None, max_length=256)
    tenant_id: str | None = Field(default=None, max_length=128)
    rag_namespace: str | None = Field(default=None, max_length=128)
    as_of_timestamp: float | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    max_tokens: int | None = Field(default=None, ge=1, le=100_000)
    lane: Literal["online", "offline"] = "online"
    include_receipt: bool = False
    proposed_action: dict[str, Any] | str | None = None
    untrusted_context: str = Field(default="", max_length=50_000)
    session_id: str | None = Field(default=None, max_length=128)


def build_prompt_from_messages(messages: list[ChatMessage]) -> str:
    """Serializes chat messages into one deterministic prompt for the cascade."""
    return "\n".join(f"{message.role}: {message.content}" for message in messages).strip()


def latest_user_text(messages: list[ChatMessage]) -> str:
    """Returns the most recent user/tool text, falling back to the last message."""
    for message in reversed(messages):
        if message.role in {"user", "tool"} and message.content.strip():
            return message.content.strip()
    for message in reversed(messages):
        if message.content.strip():
            return message.content.strip()
    return ""


def _loads_candidate(raw: str) -> Any:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


def extract_proposed_action(content: str) -> dict[str, Any] | None:
    """Extracts a proposed action JSON object from untrusted model output.

    Any object containing ``tool_name`` is returned unchanged so the firewall can reject
    extra fields (schema smuggling) instead of silently ignoring them.
    """
    if not content or not content.strip():
        return None
    candidates: list[Any] = []
    parsed = _loads_candidate(content)
    if parsed is not None:
        candidates.append(parsed)
    decoder = json.JSONDecoder()
    for index, char in enumerate(content):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(content[index:])
        except json.JSONDecodeError:
            continue
        candidates.append(obj)
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        action = candidate.get("action")
        if isinstance(action, dict) and "tool_name" in action:
            return action
        if "tool_name" in candidate:
            return candidate
    return None


def completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex}"


def openai_completion_payload(
    *,
    completion: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    aegis: dict[str, Any],
    created: int | None = None,
) -> dict[str, Any]:
    return {
        "id": completion_id(),
        "object": "chat.completion",
        "created": int(time.time()) if created is None else int(created),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": completion},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens) + int(completion_tokens),
        },
        "aegis": aegis,
    }


def split_content_for_stream(content: str, max_chars: int = 120) -> Iterator[str]:
    """Splits content into word-preserving chunks so placeholders stay intact."""
    if not content:
        return iter(())
    tokens = content.split(" ")
    chunks: list[str] = []
    current = ""
    for index, token in enumerate(tokens):
        piece = token if index == 0 else f" {token}"
        if current and len(current) + len(piece) > max_chars:
            chunks.append(current)
            current = piece
        else:
            current += piece
    if current:
        chunks.append(current)
    return iter(chunks)


def openai_stream_chunk(
    *,
    chunk_id: str,
    model: str,
    created: int,
    delta: dict[str, Any],
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
    aegis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    chunk: dict[str, Any] = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        chunk["usage"] = usage
    if aegis is not None:
        chunk["aegis"] = aegis
    return chunk


__all__ = [
    "ChatCompletionRequest",
    "ChatMessage",
    "build_prompt_from_messages",
    "completion_id",
    "extract_proposed_action",
    "latest_user_text",
    "openai_completion_payload",
    "openai_stream_chunk",
    "split_content_for_stream",
]
