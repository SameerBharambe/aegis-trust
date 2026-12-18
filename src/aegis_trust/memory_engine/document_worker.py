"""Subprocess worker for isolated PDF/OCR document extraction.

The parent process sends one JSON request on stdin and reads one JSON response from stdout.
This module must not import FastAPI or any web dependency.
"""

from __future__ import annotations

import base64
import json
import sys

from .documents import (
    DocumentTooLargeError,
    UnsupportedDocumentError,
    _extract_document_inprocess,
)

RESULT_MARKER = "__AEGIS_DOCUMENT_RESULT__"


def main() -> int:
    try:
        payload = json.loads(sys.stdin.read())
        filename = str(payload["filename"])
        data = base64.b64decode(str(payload["data_b64"]), validate=True)
        doc = _extract_document_inprocess(filename, data)
        response: dict[str, object] = {
            "ok": True,
            "text": doc.text,
            "format": doc.format,
            "metadata": doc.metadata,
            "pages": list(doc.pages),
        }
    except UnsupportedDocumentError as exc:
        response = {"ok": False, "error_type": "unsupported", "message": str(exc)}
    except DocumentTooLargeError as exc:
        response = {"ok": False, "error_type": "too_large", "message": str(exc)}
    except ValueError as exc:
        response = {"ok": False, "error_type": "value_error", "message": str(exc)}
    except Exception:
        response = {
            "ok": False,
            "error_type": "internal",
            "message": "Document parsing failed",
        }
    sys.stdout.write(RESULT_MARKER + json.dumps(response))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
