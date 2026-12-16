"""Root ASGI entrypoint for Render / Vercel / Uvicorn deployments."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from aegis_trust.app import app  # noqa: E402

__all__ = ["app"]
