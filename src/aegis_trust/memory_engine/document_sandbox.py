"""Killable, resource-bounded subprocess isolation for PDF and OCR extraction.

Uses the same POSIX RLIMIT pattern as eval_judge/sandbox.py: RLIMIT_CPU bounds CPU time and
RLIMIT_AS bounds address space. A wall-clock timeout kills the worker even when it is blocked
in native code. Stdlib document formats stay in-process because they are pure Python and
already bounded by ZIP/member limits.
"""

from __future__ import annotations

import base64
import json
import math
import os
import subprocess  # nosec B404
import sys
from pathlib import Path

from .document_worker import RESULT_MARKER
from .documents import (
    DocumentTimeoutError,
    DocumentTooLargeError,
    ExtractedDocument,
    UnsupportedDocumentError,
    _extract_document_inprocess,
    env_float,
    env_int,
    max_image_bytes,
    max_pdf_bytes,
)

_ISOLATED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
_DOCUMENT_ENV_ALLOWLIST = (
    "AEGIS_MAX_PDF_BYTES",
    "AEGIS_MAX_IMAGE_BYTES",
    "AEGIS_MAX_OCR_PIXELS",
    "AEGIS_MAX_UPLOAD_BYTES",
    "AEGIS_DOC_WORKER_TIMEOUT_SEC",
    "AEGIS_DOC_WORKER_MEMORY_MB",
)


def worker_timeout_sec() -> float:
    """Returns the wall-clock timeout for one isolated PDF/OCR worker."""
    return env_float("AEGIS_DOC_WORKER_TIMEOUT_SEC", 30.0, minimum=0.1, maximum=120.0)


def worker_memory_mb() -> int:
    """Returns the address-space limit for one isolated PDF/OCR worker."""
    return env_int("AEGIS_DOC_WORKER_MEMORY_MB", 512, minimum=64, maximum=4096)


def max_concurrent_uploads() -> int:
    """Returns the maximum number of concurrent file-ingest requests."""
    return env_int("AEGIS_MAX_CONCURRENT_UPLOADS", 2, minimum=1, maximum=32)


def _worker_command() -> list[str]:
    return [sys.executable, "-m", "aegis_trust.memory_engine.document_worker"]


def _worker_env() -> dict[str, str]:
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONIOENCODING": "utf-8",
    }
    for key in (
        "SYSTEMROOT",
        "WINDIR",
        "TEMP",
        "TMP",
        "COMSPEC",
        "PATHEXT",
        "TESSDATA_PREFIX",
    ):
        if key in os.environ:
            env[key] = os.environ[key]
    for key in _DOCUMENT_ENV_ALLOWLIST:
        value = os.environ.get(key)
        if value is not None:
            env[key] = value
    src_dir = Path(__file__).resolve().parents[2]
    pythonpath = [str(src_dir)]
    if os.environ.get("PYTHONPATH"):
        pythonpath.append(os.environ["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    return env


def _posix_limits(timeout_sec: float, memory_mb: int):
    if sys.platform == "win32":
        return None

    def _apply() -> None:
        import resource

        cpu_cap = max(1, int(math.ceil(timeout_sec)))
        mem_bytes = memory_mb * 1024 * 1024
        try:
            cpu_hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
            if cpu_hard != resource.RLIM_INFINITY:
                cpu_cap = min(cpu_cap, max(1, int(cpu_hard)))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_cap, cpu_cap))
        except (OSError, ValueError):
            pass
        try:
            mem_hard = resource.getrlimit(resource.RLIMIT_AS)[1]
            if mem_hard != resource.RLIM_INFINITY:
                mem_bytes = min(mem_bytes, max(1, int(mem_hard)))
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except (OSError, ValueError):
            pass

    return _apply


def run_isolated_extraction(
    filename: str,
    data: bytes,
    *,
    timeout_sec: float | None = None,
    memory_mb: int | None = None,
) -> ExtractedDocument:
    """Extracts a document; PDF and image OCR run in a killable subprocess."""
    suffix = Path(filename).suffix.lower()
    if suffix not in _ISOLATED_SUFFIXES:
        return _extract_document_inprocess(filename, data)
    if not data:
        raise ValueError("Document is empty")
    if suffix == ".pdf":
        limit = max_pdf_bytes()
        if len(data) > limit:
            raise DocumentTooLargeError(f"PDF exceeds size limit ({limit} bytes)")
    else:
        limit = max_image_bytes()
        if len(data) > limit:
            raise DocumentTooLargeError(f"Image exceeds size limit ({limit} bytes)")

    payload = json.dumps({"filename": filename, "data_b64": base64.b64encode(data).decode("ascii")})
    timeout = timeout_sec if timeout_sec is not None else worker_timeout_sec()
    mem_mb = memory_mb if memory_mb is not None else worker_memory_mb()
    try:
        # Fixed worker argv, shell=False, bounded by POSIX RLIMIT and wall timeout.
        proc = subprocess.run(  # nosec B603
            _worker_command(),
            input=payload,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=_worker_env(),
            preexec_fn=_posix_limits(timeout, mem_mb),
        )
    except subprocess.TimeoutExpired as exc:
        raise DocumentTimeoutError(f"Document parsing exceeded {timeout:.1f}s timeout") from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Document parsing failed") from exc

    if proc.returncode != 0:
        if proc.returncode in (-9, 137):
            raise DocumentTooLargeError("Document parsing exceeded memory limit")
        if proc.returncode in (-24, -25):
            raise DocumentTimeoutError("Document parsing exceeded CPU limit")
        raise ValueError("Document parsing failed")

    output = proc.stdout or ""
    marker_index = output.rfind(RESULT_MARKER)
    if marker_index >= 0:
        output = output[marker_index + len(RESULT_MARKER) :]
    try:
        response = json.loads(output)
    except (TypeError, ValueError) as exc:
        raise ValueError("Document parsing failed") from exc
    if not isinstance(response, dict):
        raise ValueError("Document parsing failed")
    if response.get("ok") is True:
        text = response.get("text")
        fmt = response.get("format")
        metadata = response.get("metadata")
        pages = response.get("pages")
        if not isinstance(text, str) or not isinstance(fmt, str):
            raise ValueError("Document parsing failed")
        if not isinstance(metadata, dict):
            metadata = {}
        if not isinstance(pages, list):
            pages = []
        return ExtractedDocument(
            text=text,
            format=fmt,
            metadata={str(k): str(v) for k, v in metadata.items()},
            pages=tuple(str(page) for page in pages),
        )

    message = str(response.get("message") or "Document parsing failed")
    error_type = response.get("error_type")
    if error_type == "unsupported":
        raise UnsupportedDocumentError(message)
    if error_type == "too_large":
        raise DocumentTooLargeError(message)
    if error_type == "value_error":
        raise ValueError(message)
    raise ValueError("Document parsing failed")


def extract_document_isolated(
    filename: str,
    data: bytes,
    *,
    timeout_sec: float | None = None,
    memory_mb: int | None = None,
) -> ExtractedDocument:
    """Public alias for isolated extraction used by the RAG API path."""
    return run_isolated_extraction(
        filename,
        data,
        timeout_sec=timeout_sec,
        memory_mb=memory_mb,
    )


__all__ = [
    "extract_document_isolated",
    "max_concurrent_uploads",
    "run_isolated_extraction",
    "worker_memory_mb",
    "worker_timeout_sec",
]
