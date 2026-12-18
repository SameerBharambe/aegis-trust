"""Thin modality envelopes for text, images, PDFs, audio, and video frames.

This module is CPU-only and has no heavy parser dependencies. It gives every
multimodal payload a stable content hash plus metadata for audit and promotion.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

Modality = Literal["text", "image", "pdf", "audio", "video_frame"]
VALID_MODALITIES: frozenset[str] = frozenset({"text", "image", "pdf", "audio", "video_frame"})

_EXTENSION_MODALITIES: dict[str, str] = {
    ".txt": "text",
    ".md": "text",
    ".markdown": "text",
    ".csv": "text",
    ".tsv": "text",
    ".json": "text",
    ".html": "text",
    ".htm": "text",
    ".docx": "text",
    ".xlsx": "text",
    ".pptx": "text",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".tif": "image",
    ".tiff": "image",
    ".bmp": "image",
    ".webp": "image",
    ".pdf": "pdf",
    ".wav": "audio",
    ".mp3": "audio",
    ".flac": "audio",
    ".ogg": "audio",
    ".mp4": "video_frame",
    ".mov": "video_frame",
    ".mkv": "video_frame",
    ".webm": "video_frame",
}


def _canonical_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    return dict(metadata or {})


def detect_modality_from_filename(filename: str) -> Modality:
    """Best-effort modality detection from a filename extension."""
    lowered = str(filename).strip().lower()
    suffix = "." + lowered.rsplit(".", 1)[-1] if "." in lowered else ""
    modality = _EXTENSION_MODALITIES.get(suffix, "text")
    return modality  # type: ignore[return-value]


@dataclass(frozen=True)
class ModalityEnvelope:
    """Normalized envelope binding a payload modality to its SHA-256 digest."""

    modality: Modality
    content_sha256: str
    size_bytes: int = 0
    mime_type: str = "application/octet-stream"
    source_uri: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        modality = str(self.modality).strip().lower()
        if modality not in VALID_MODALITIES:
            raise ValueError(
                f"Unsupported modality {self.modality!r}; expected {sorted(VALID_MODALITIES)}"
            )
        object.__setattr__(self, "modality", modality)
        digest = str(self.content_sha256).strip().lower()
        if digest.startswith("sha256:"):
            digest = digest[7:]
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError("content_sha256 must be a 64-character SHA-256 hex digest")
        object.__setattr__(self, "content_sha256", digest)
        object.__setattr__(self, "size_bytes", max(0, int(self.size_bytes)))
        object.__setattr__(self, "metadata", _canonical_metadata(self.metadata))

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        modality: str = "text",
        *,
        mime_type: str = "application/octet-stream",
        source_uri: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> ModalityEnvelope:
        """Builds an envelope and computes the content hash from raw bytes."""
        payload = bytes(data)
        return cls(
            modality=modality,  # type: ignore[arg-type]
            content_sha256=hashlib.sha256(payload).hexdigest(),
            size_bytes=len(payload),
            mime_type=mime_type,
            source_uri=source_uri,
            metadata=metadata or {},
        )

    @classmethod
    def from_text(cls, text: str, **kwargs: Any) -> ModalityEnvelope:
        """Builds a text envelope from UTF-8 text."""
        return cls.from_bytes(text.encode("utf-8"), modality="text", **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "modality": self.modality,
            "content_sha256": self.content_sha256,
            "size_bytes": self.size_bytes,
            "mime_type": self.mime_type,
            "source_uri": self.source_uri,
            "metadata": dict(self.metadata),
        }

    def as_audit_metadata(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


__all__ = [
    "VALID_MODALITIES",
    "Modality",
    "ModalityEnvelope",
    "detect_modality_from_filename",
]
