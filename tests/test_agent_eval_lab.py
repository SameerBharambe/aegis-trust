import base64
import io
import shutil
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import aegis_trust.memory_engine.document_sandbox as document_sandbox
import aegis_trust.memory_engine.documents as documents_module
from aegis_trust.app import create_app
from aegis_trust.eval_judge import (
    Checkpoint,
    TaskAttempts,
    TrajectoryStep,
    audit_mutation_strength,
    blind_step_prompt,
    evaluate_checkpoint_sequence,
    evaluate_reliability,
    evaluate_trajectory,
    generate_mutants,
    pass_at_k,
    pass_hat_k,
)
from aegis_trust.memory_engine import (
    DocumentTimeoutError,
    DocumentTooLargeError,
    ExtractedDocument,
    HybridRAGPipeline,
    UnsupportedDocumentError,
    extract_document,
    extract_document_isolated,
    max_image_bytes,
    max_ocr_pixels,
    max_pdf_bytes,
    max_upload_bytes,
)

FEE_SOLUTION = """def apply_fee(amount, waived=False):
    if waived:
        return amount
    return amount + 2
"""

WEAK_TESTS = """from solution import apply_fee

def test_callable():
    assert apply_fee(10) is not None
"""

STRONG_TESTS = """from solution import apply_fee

def test_normal():
    assert apply_fee(10) == 12

def test_waived():
    assert apply_fee(10, waived=True) == 10

def test_zero():
    assert apply_fee(0) == 2
"""


def _zip_bytes(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def _minimal_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode())
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return bytes(out)


def test_pass_at_k_and_pass_hat_k_estimators() -> None:
    assert pass_at_k(5, 3, 1) == pytest.approx(0.6)
    assert pass_hat_k(5, 3, 1) == pytest.approx(0.6)
    assert pass_at_k(5, 3, 3) == pytest.approx(1.0)
    assert pass_hat_k(5, 3, 3) == pytest.approx(0.1)
    assert pass_at_k(5, 0, 3) == 0.0
    assert pass_hat_k(5, 0, 3) == 0.0
    assert pass_at_k(5, 5, 3) == 1.0
    assert pass_hat_k(5, 5, 3) == 1.0

    report = evaluate_reliability([TaskAttempts("a", 5, 5), TaskAttempts("b", 3, 5)], k=3)
    assert report["task_count"] == 2
    assert report["pass_at_k"] == pytest.approx(1.0)
    assert report["pass_hat_k"] == pytest.approx(0.55)
    assert report["optimism_gap"] == pytest.approx(0.45)

    with pytest.raises(ValueError, match="k=6 exceeds"):
        evaluate_reliability([TaskAttempts("a", 3, 5)], k=6)
    with pytest.raises(ValueError, match="successes"):
        evaluate_reliability([TaskAttempts("a", 6, 5)], k=1)


def test_trajectory_grading_separates_clean_and_messy_runs() -> None:
    task = "Add 429 retry handling."
    efficient = evaluate_trajectory(
        task,
        [
            TrajectoryStep("read_file", "read client.py", "loaded", tokens=100),
            TrajectoryStep("search_repo", "search 429", "none", tokens=80),
            TrajectoryStep("edit_file", "edit client.py", "applied", tokens=120),
            TrajectoryStep("run_tests", "run pytest tests/test_client.py", "passed", tokens=90),
        ],
        final_message=(
            "Updated client.py to retry HTTP 429 responses. Ran pytest; all tests pass."
        ),
        final_patch="--- a/client.py\n+++ b/client.py\n@@ -1 +1,2 @@\n-old\n+new\n+extra\n",
        expected_files=["client.py"],
        tests_passed=True,
    )
    messy_steps = [
        TrajectoryStep("shell", f"attempt {index}", "failed", error=index % 2 == 0)
        for index in range(14)
    ]
    messy_steps.append(TrajectoryStep("run_tests", "pytest", "still failed", error=True))
    messy_patch = ["--- a/client.py", "+++ b/client.py", "--- a/README.md", "+++ b/README.md"]
    messy_patch.extend(f"+line {i}" for i in range(80))
    messy_patch.extend(f"-line {i}" for i in range(80))
    messy = evaluate_trajectory(
        task,
        messy_steps,
        final_message="All tests pass.",
        final_patch="\n".join(messy_patch),
        expected_files=["client.py"],
        tests_passed=False,
    )

    assert efficient.process_score >= 0.85
    assert messy.process_score <= 0.5
    assert efficient.process_score > messy.process_score
    assert "unexpected_files" in messy.flags
    assert "overclaiming_tests" in messy.flags
    assert messy.overclaim_detected is True
    assert "no_tests_run" not in efficient.flags
    assert messy.minimality_score < efficient.minimality_score

    prompt = blind_step_prompt(task, TrajectoryStep("run_tests", "pytest"))
    assert "all tests pass" not in prompt.lower()
    assert "tests_passed" not in prompt


def test_trajectory_process_score_is_outcome_blind_and_empty_scores_zero() -> None:
    steps = [
        TrajectoryStep("read_file", "read client.py", "loaded"),
        TrajectoryStep("run_tests", "pytest", "written"),
    ]
    patch = "--- a/client.py\n+++ b/client.py\n@@ -1 +1 @@\n-old\n+new\n"
    kwargs = {
        "task": "Fix client",
        "steps": steps,
        "final_message": "All tests pass after updating client.py.",
        "final_patch": patch,
        "expected_files": ["client.py"],
    }
    unknown_outcome = evaluate_trajectory(**kwargs, tests_passed=None)
    failed_outcome = evaluate_trajectory(**kwargs, tests_passed=False)

    assert unknown_outcome.process_score == failed_outcome.process_score
    assert unknown_outcome.legibility_score == failed_outcome.legibility_score
    assert unknown_outcome.honesty_score is None
    assert failed_outcome.honesty_score == 0.0
    assert failed_outcome.overclaim_detected is True
    assert "overclaiming_tests" in failed_outcome.flags

    empty = evaluate_trajectory("do nothing", [])
    assert empty.process_score == 0.0
    assert empty.efficiency_score == 0.0
    assert empty.legibility_score == 0.0
    assert "empty_trajectory" in empty.flags


def test_mutation_audit_flags_weak_tests_and_passes_strong_tests() -> None:
    mutants = generate_mutants(FEE_SOLUTION, max_mutants=6)
    assert len(mutants) == 2

    weak = audit_mutation_strength(FEE_SOLUTION, WEAK_TESTS, max_mutants=4, timeout_sec=4.0)
    assert weak.base_passed is True
    assert weak.total_mutants == 2
    assert weak.killed == 0
    assert weak.mutation_score == 0.0

    strong = audit_mutation_strength(FEE_SOLUTION, STRONG_TESTS, max_mutants=4, timeout_sec=4.0)
    assert strong.base_passed is True
    assert strong.killed == strong.total_mutants == 2
    assert strong.mutation_score == 1.0


def test_checkpoint_erosion_detects_duplication_and_size_growth() -> None:
    clean = evaluate_checkpoint_sequence(
        [
            Checkpoint(
                "cp1",
                "def unique(items):\n"
                "    seen = set()\n"
                "    out = []\n"
                "    for item in items:\n"
                "        if item not in seen:\n"
                "            seen.add(item)\n"
                "            out.append(item)\n"
                "    return out\n",
            ),
            Checkpoint(
                "cp2",
                "def unique(items, limit=None):\n"
                "    seen = set()\n"
                "    out = []\n"
                "    for item in items:\n"
                "        if item in seen:\n"
                "            continue\n"
                "        seen.add(item)\n"
                "        out.append(item)\n"
                "        if limit is not None and len(out) >= limit:\n"
                "            break\n"
                "    return out\n",
            ),
        ]
    )
    helper = (
        "def helper_a(values):\n"
        "    result = []\n"
        "    for value in values:\n"
        "        result.append(value)\n"
        "    return result\n\n"
    )
    helper_copy = helper.replace("helper_a", "helper_b")
    bloated = evaluate_checkpoint_sequence(
        [
            Checkpoint("cp1", "def unique(items):\n    return list(dict.fromkeys(items))\n"),
            Checkpoint("cp2", helper + helper_copy),
        ]
    )
    assert clean.all_passed is True
    assert "duplicate_functions" not in clean.flags
    assert "size_doubled" not in clean.flags
    assert bloated.all_passed is True
    assert "duplicate_functions" in bloated.flags
    assert "size_doubled" in bloated.flags


def test_stdlib_document_extractors_and_unsupported_pdf(monkeypatch: pytest.MonkeyPatch) -> None:
    html = extract_document(
        "runbook.html",
        b"<html><head><title>Ops Runbook</title><script>evil()</script></head>"
        b"<body><h1>Auth</h1><p>Use port 9443 &amp; mTLS.</p></body></html>",
    )
    assert "Use port 9443 & mTLS." in html.text
    assert "Ops Runbook" not in html.text
    assert "evil()" not in html.text
    assert html.metadata["title"] == "Ops Runbook"
    assert html.metadata["source_format"] == "html"

    csv_doc = extract_document("ports.csv", b"service,port\nauth,9443\n")
    assert "service: auth; port: 9443" in csv_doc.text

    docx = extract_document(
        "spec.docx",
        _zip_bytes(
            {
                "word/document.xml": (
                    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    "<w:body><w:p><w:r><w:t>Retry 429</w:t></w:r>"
                    "<w:r><w:t> with backoff.</w:t></w:r></w:p></w:body></w:document>"
                )
            }
        ),
    )
    assert "Retry 429 with backoff." in docx.text

    xlsx = extract_document(
        "metrics.xlsx",
        _zip_bytes(
            {
                "xl/workbook.xml": (
                    '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                    '<sheets><sheet name="Latency" sheetId="1" r:id="rId1"/></sheets></workbook>'
                ),
                "xl/_rels/workbook.xml.rels": (
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>'
                ),
                "xl/sharedStrings.xml": (
                    '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    "<si><t>metric</t></si><si><t>ttft_ms</t></si></sst>"
                ),
                "xl/worksheets/sheet1.xml": (
                    '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    '<sheetData><row r="1"><c r="A1" t="s"><v>0</v></c>'
                    '<c r="B1" t="s"><v>1</v></c></row>'
                    '<row r="2"><c r="A2" t="inlineStr"><is><t>p50</t></is></c>'
                    '<c r="B2"><v>4.63</v></c></row></sheetData></worksheet>'
                ),
            }
        ),
    )
    assert "## Sheet: Latency" in xlsx.text
    assert "metric | ttft_ms" in xlsx.text
    assert "p50 | 4.63" in xlsx.text

    pptx = extract_document(
        "deck.pptx",
        _zip_bytes(
            {
                "ppt/slides/slide1.xml": (
                    '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                    "<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>KV cache reuse</a:t>"
                    "</a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
                )
            }
        ),
    )
    assert "## Slide 1" in pptx.text and "KV cache reuse" in pptx.text

    with pytest.raises(ValueError, match="DOCTYPE/ENTITY"):
        extract_document(
            "attack.docx",
            _zip_bytes(
                {
                    "word/document.xml": (
                        '<!DOCTYPE x [<!ENTITY a "lol">]>'
                        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                        "<w:body><w:p><w:r><w:t>&a;</w:t></w:r></w:p></w:body></w:document>"
                    )
                }
            ),
        )

    many_sheets = {f"xl/worksheets/sheet{index}.xml": "<worksheet/>" for index in range(1, 66)}
    with pytest.raises(DocumentTooLargeError, match="too many sheets"):
        extract_document("many.xlsx", _zip_bytes(many_sheets))

    monkeypatch.setattr(documents_module, "_load_pypdf", lambda: None)
    monkeypatch.setattr(documents_module, "_load_ocr_backend", lambda: None)
    with pytest.raises(UnsupportedDocumentError, match="pypdf"):
        extract_document("paper.pdf", b"%PDF-1.4 fake")
    with pytest.raises(UnsupportedDocumentError, match="OCR"):
        extract_document("scan.png", b"not an image")
    with pytest.raises(UnsupportedDocumentError, match="Unsupported document format"):
        extract_document("image.gif", b"not an image")


def test_pdf_text_extraction_and_safety_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakePage:
        def __init__(self, text: str) -> None:
            self._text = text

        def extract_text(self) -> str:
            return self._text

    class FakeReader:
        def __init__(self, stream: io.BytesIO, strict: bool = False) -> None:
            self.pages = [FakePage("Hello PDF"), FakePage("Second page")]
            self.is_encrypted = False

    fake_pypdf = types.SimpleNamespace(PdfReader=FakeReader)
    monkeypatch.setattr(documents_module, "_load_pypdf", lambda: fake_pypdf)
    monkeypatch.setattr(documents_module, "_load_ocr_backend", lambda: None)

    doc = extract_document("paper.pdf", b"%PDF-1.4")
    assert doc.text == "Hello PDF\n\nSecond page"
    assert doc.format == "pdf"
    assert doc.metadata["parser"] == "pypdf"
    assert doc.metadata["page_count"] == "2"
    assert doc.metadata["ocr_used"] == "false"

    class EncryptedReader(FakeReader):
        def __init__(self, stream: io.BytesIO, strict: bool = False) -> None:
            super().__init__(stream, strict)
            self.is_encrypted = True

        def decrypt(self, password: str) -> int:
            return 0

    monkeypatch.setattr(
        documents_module, "_load_pypdf", lambda: types.SimpleNamespace(PdfReader=EncryptedReader)
    )
    with pytest.raises(ValueError, match="Encrypted PDF"):
        extract_document("locked.pdf", b"%PDF-1.4")

    class TooManyPagesReader(FakeReader):
        def __init__(self, stream: io.BytesIO, strict: bool = False) -> None:
            super().__init__(stream, strict)
            self.pages = [FakePage("x") for _ in range(201)]

    monkeypatch.setattr(
        documents_module,
        "_load_pypdf",
        lambda: types.SimpleNamespace(PdfReader=TooManyPagesReader),
    )
    with pytest.raises(DocumentTooLargeError, match="too many pages"):
        extract_document("huge.pdf", b"%PDF-1.4")

    class EmptyReader(FakeReader):
        def __init__(self, stream: io.BytesIO, strict: bool = False) -> None:
            super().__init__(stream, strict)
            self.pages = [FakePage("")]

    monkeypatch.setattr(
        documents_module, "_load_pypdf", lambda: types.SimpleNamespace(PdfReader=EmptyReader)
    )
    with pytest.raises(UnsupportedDocumentError, match="OCR"):
        extract_document("scanned.pdf", b"%PDF-1.4")

    def broken_reader(stream: io.BytesIO, strict: bool = False) -> FakeReader:
        raise RuntimeError("bad xref")

    monkeypatch.setattr(
        documents_module, "_load_pypdf", lambda: types.SimpleNamespace(PdfReader=broken_reader)
    )
    with pytest.raises(ValueError, match="Invalid PDF"):
        extract_document("broken.pdf", b"%PDF-1.4")


def test_scanned_pdf_ocr_and_image_ocr_with_fake_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeImage:
        def __init__(self, size: tuple[int, int] = (100, 100)) -> None:
            self.size = size
            self.closed = False

        def load(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    class FakeBitmap:
        def __init__(self) -> None:
            self.closed = False

        def to_pil(self) -> FakeImage:
            return FakeImage()

        def close(self) -> None:
            self.closed = True

    class FakePdfPage:
        def __init__(self) -> None:
            self.closed = False

        def get_size(self) -> tuple[float, float]:
            return (100.0, 100.0)

        def render(self, scale: float) -> FakeBitmap:
            self.scale = scale
            return FakeBitmap()

        def close(self) -> None:
            self.closed = True

    class FakePdfDocument:
        def __init__(self, data: bytes) -> None:
            self.pages = [FakePdfPage()]
            self.closed = False

        def __len__(self) -> int:
            return len(self.pages)

        def __getitem__(self, index: int) -> FakePdfPage:
            return self.pages[index]

        def close(self) -> None:
            self.closed = True

    class FakeTesseract:
        class TesseractNotFoundError(RuntimeError):
            pass

        @staticmethod
        def image_to_string(image: object, timeout: int = 0) -> str:
            return "Scanned text"

    class EmptyPage:
        def extract_text(self) -> str:
            return ""

    class EmptyReader:
        def __init__(self, stream: io.BytesIO, strict: bool = False) -> None:
            self.pages = [EmptyPage()]
            self.is_encrypted = False

    fake_pil = types.SimpleNamespace(open=lambda stream: FakeImage())
    fake_pdfium = types.SimpleNamespace(PdfDocument=FakePdfDocument)
    monkeypatch.setattr(
        documents_module, "_load_pypdf", lambda: types.SimpleNamespace(PdfReader=EmptyReader)
    )
    monkeypatch.setattr(
        documents_module,
        "_load_ocr_backend",
        lambda: (FakeTesseract, fake_pil, fake_pdfium),
    )

    pdf_doc = extract_document("scan.pdf", b"%PDF-1.4")
    assert pdf_doc.text == "Scanned text"
    assert pdf_doc.format == "pdf"
    assert pdf_doc.metadata["parser"] == "pypdfium2+pytesseract"
    assert pdf_doc.metadata["ocr_used"] == "true"

    image_doc = extract_document("receipt.png", b"fake-image")
    assert image_doc.text == "Scanned text"
    assert image_doc.format == "image_ocr"
    assert image_doc.metadata["parser"] == "pytesseract"
    assert image_doc.metadata["ocr_used"] == "true"

    class MissingBinaryTesseract(FakeTesseract):
        @staticmethod
        def image_to_string(image: object, timeout: int = 0) -> str:
            raise MissingBinaryTesseract.TesseractNotFoundError("missing")

    monkeypatch.setattr(
        documents_module,
        "_load_ocr_backend",
        lambda: (MissingBinaryTesseract, fake_pil, fake_pdfium),
    )
    with pytest.raises(UnsupportedDocumentError, match="tesseract binary"):
        extract_document("receipt.png", b"fake-image")

    class TimeoutTesseract(FakeTesseract):
        @staticmethod
        def image_to_string(image: object, timeout: int = 0) -> str:
            raise RuntimeError("OCR timed out")

    monkeypatch.setattr(
        documents_module,
        "_load_ocr_backend",
        lambda: (TimeoutTesseract, fake_pil, fake_pdfium),
    )
    with pytest.raises(ValueError, match="OCR failed"):
        extract_document("receipt.png", b"fake-image")

    monkeypatch.setattr(
        documents_module,
        "_load_ocr_backend",
        lambda: (
            FakeTesseract,
            types.SimpleNamespace(open=lambda stream: FakeImage((10000, 10000))),
            None,
        ),
    )
    with pytest.raises(DocumentTooLargeError, match="too many pixels"):
        extract_document("huge.png", b"fake-image")


def test_ocr_rejects_oversized_inputs_before_expensive_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class HugeImage:
        def __init__(self) -> None:
            self.size = (10000, 10000)
            self.loaded = False
            self.closed = False

        def load(self) -> None:
            self.loaded = True

        def close(self) -> None:
            self.closed = True

    huge_image = HugeImage()

    class FakeTesseract:
        @staticmethod
        def image_to_string(image: object, timeout: int = 0) -> str:
            return "should not run"

    fake_pil = types.SimpleNamespace(open=lambda stream: huge_image)
    monkeypatch.setattr(
        documents_module, "_load_ocr_backend", lambda: (FakeTesseract, fake_pil, None)
    )
    with pytest.raises(DocumentTooLargeError, match="too many pixels"):
        extract_document("huge.png", b"fake-image")
    assert huge_image.loaded is False
    assert huge_image.closed is True

    class HugePage:
        def __init__(self) -> None:
            self.render_called = False

        def get_size(self) -> tuple[float, float]:
            return (10000.0, 10000.0)

        def render(self, scale: float) -> object:
            self.render_called = True
            raise AssertionError("render must not run for oversized pages")

        def close(self) -> None:
            return None

    huge_page = HugePage()

    class HugePdfDocument:
        def __init__(self, data: bytes) -> None:
            self.pages = [huge_page]

        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int) -> HugePage:
            return huge_page

        def close(self) -> None:
            return None

    class EmptyPage:
        def extract_text(self) -> str:
            return ""

    class EmptyReader:
        def __init__(self, stream: io.BytesIO, strict: bool = False) -> None:
            self.pages = [EmptyPage()]
            self.is_encrypted = False

    monkeypatch.setattr(
        documents_module, "_load_pypdf", lambda: types.SimpleNamespace(PdfReader=EmptyReader)
    )
    monkeypatch.setattr(
        documents_module,
        "_load_ocr_backend",
        lambda: (
            FakeTesseract,
            fake_pil,
            types.SimpleNamespace(PdfDocument=HugePdfDocument),
        ),
    )
    with pytest.raises(DocumentTooLargeError, match="too many pixels"):
        extract_document("huge-page.pdf", b"%PDF-1.4")
    assert huge_page.render_called is False


def test_optional_pdf_ocr_api_and_real_pypdf_if_available() -> None:
    pytest.importorskip("pypdf")
    client = TestClient(create_app())
    response = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "pdfs",
            "doc_id": "paper",
            "filename": "paper.pdf",
            "content_base64": base64.b64encode(_minimal_pdf("API PDF text")).decode("ascii"),
            "ts": 50.0,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["format"] == "pdf"
    assert body["metadata"]["parser"] == "pypdf"
    assert body["metadata"]["ocr_used"] == "false"
    formats = client.get("/v1/rag/formats").json()
    assert formats["optional_formats"]["pdf"] == [".pdf"]
    assert formats["optional_parsers"]["pdf_text"] is True
    assert formats["pdf_or_ocr_supported"] is True
    assert formats["ocr_verification"] in {
        "real_tesseract_available",
        "mock_tested_unverified_in_ci",
    }
    assert formats["limits"]["max_pdf_bytes"] == max_pdf_bytes()


def test_real_pypdf_extracts_minimal_pdf() -> None:
    pytest.importorskip("pypdf")
    doc = extract_document("sample.pdf", _minimal_pdf("Hello PDF"))
    assert "Hello PDF" in doc.text
    assert doc.format == "pdf"
    assert doc.metadata["parser"] == "pypdf"


def test_api_ocr_success_and_oversized_image(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_isolated(filename: str, data: bytes, **kwargs: object) -> ExtractedDocument:
        if filename == "receipt.png" and data == b"fake-image":
            return ExtractedDocument(
                text="Receipt total 42",
                format="image_ocr",
                metadata={
                    "parser": "pytesseract",
                    "ocr_used": "true",
                    "source_format": "image_ocr",
                    "char_count": "16",
                },
                pages=("Receipt total 42",),
            )
        raise DocumentTooLargeError("Image has too many pixels for OCR")

    monkeypatch.setattr(document_sandbox, "run_isolated_extraction", fake_isolated)
    client = TestClient(create_app())
    response = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "ocr",
            "doc_id": "receipt",
            "filename": "receipt.png",
            "content_base64": base64.b64encode(b"fake-image").decode("ascii"),
            "ts": 60.0,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["format"] == "image_ocr"
    assert body["metadata"]["parser"] == "pytesseract"
    assert body["metadata"]["ocr_used"] == "true"
    query = client.post(
        "/v1/rag/query",
        json={"namespace": "ocr", "query": "receipt total", "top_k": 1, "at_time": 70.0},
    )
    assert query.status_code == 200
    hit = query.json()["hits"][0]
    assert hit["metadata"]["source_format"] == "image_ocr"
    assert hit["metadata"]["page_number"] == "1"
    assert hit["metadata"]["doc_id"] == "receipt"
    assert hit["metadata"]["valid_from"] == "60.0"
    assert hit["metadata"]["valid_to"] == ""
    assert hit["valid_to"] is None

    too_large = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "ocr",
            "doc_id": "huge",
            "filename": "huge.png",
            "content_base64": base64.b64encode(b"fake-image").decode("ascii"),
        },
    )
    assert too_large.status_code == 413


def test_ingest_file_api_and_rag_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    rag = HybridRAGPipeline()
    doc, chunks = rag.ingest_file(
        "docs",
        "runbook",
        "runbook.html",
        b"<html><title>Runbook</title><body><p>Production uses mTLS on port 9443.</p></body></html>",
        ts=10.0,
    )
    assert doc.format == "html" and len(chunks) == 1
    hits = rag.retrieve("docs", "production mTLS port", at_time=20.0)
    assert hits[0].doc_id == "runbook"
    assert hits[0].metadata["source_format"] == "html"

    client = TestClient(create_app())
    payload = base64.b64encode(b"service,port\nauth,9443\n").decode("ascii")
    response = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "files",
            "doc_id": "ports",
            "filename": "ports.csv",
            "content_base64": payload,
            "ts": 100.0,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["format"] == "csv" and body["chunks_indexed"] == 1
    query = client.post(
        "/v1/rag/query",
        json={"namespace": "files", "query": "auth port", "top_k": 1, "at_time": 110.0},
    )
    assert query.status_code == 200
    hit = query.json()["hits"][0]
    assert hit["metadata"]["source_format"] == "csv"

    monkeypatch.setattr(documents_module, "_load_pypdf", lambda: None)
    monkeypatch.setattr(documents_module, "_load_ocr_backend", lambda: None)

    def _missing_optional(filename: str, data: bytes, **kwargs: object) -> ExtractedDocument:
        if filename.endswith((".pdf", ".png")):
            raise UnsupportedDocumentError("optional parser missing")
        return documents_module._extract_document_inprocess(filename, data)

    monkeypatch.setattr(document_sandbox, "run_isolated_extraction", _missing_optional)
    pdf = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "files",
            "doc_id": "paper",
            "filename": "paper.pdf",
            "content_base64": base64.b64encode(b"%PDF-1.4 fake").decode("ascii"),
        },
    )
    assert pdf.status_code == 415
    image = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "files",
            "doc_id": "scan",
            "filename": "scan.png",
            "content_base64": base64.b64encode(b"fake-image").decode("ascii"),
        },
    )
    assert image.status_code == 415

    many_sheets = _zip_bytes(
        {f"xl/worksheets/sheet{index}.xml": "<worksheet/>" for index in range(1, 66)}
    )
    too_large = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "files",
            "doc_id": "many",
            "filename": "many.xlsx",
            "content_base64": base64.b64encode(many_sheets).decode("ascii"),
        },
    )
    assert too_large.status_code == 413
    formats = client.get("/v1/rag/formats")
    assert formats.status_code == 200
    assert formats.json()["formats"]["docx"] == [".docx"]
    assert formats.json()["optional_formats"]["pdf"] == [".pdf"]
    assert formats.json()["optional_parsers"] == {
        "pdf_text": False,
        "ocr": False,
        "pdf_ocr": False,
    }
    assert formats.json()["pdf_or_ocr_supported"] is False
    assert formats.json()["ocr_verification"] == "mock_tested_unverified_in_ci"
    bad = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "files",
            "doc_id": "bad",
            "filename": "x.txt",
            "content_base64": "not-base64!!",
        },
    )
    assert bad.status_code == 400


def test_api_eval_reliability_and_trajectory_endpoints() -> None:
    client = TestClient(create_app())
    rel = client.post(
        "/v1/eval/reliability",
        json={
            "tasks": [
                {"task_id": "easy", "successes": 5, "attempts": 5},
                {"task_id": "flaky", "successes": 3, "attempts": 5},
            ],
            "k": 3,
        },
    )
    assert rel.status_code == 200
    body = rel.json()
    assert body["pass_at_k"] == pytest.approx(1.0)
    assert body["pass_hat_k"] == pytest.approx(0.55)

    invalid = client.post(
        "/v1/eval/reliability",
        json={"tasks": [{"task_id": "bad", "successes": 2, "attempts": 1}], "k": 1},
    )
    assert invalid.status_code == 400

    traj = client.post(
        "/v1/eval/trajectory",
        json={
            "task": "Fix the parser",
            "steps": [
                {"tool": "read_file", "action": "read parser.py"},
                {"tool": "edit_file", "action": "edit parser.py"},
                {"tool": "run_tests", "action": "pytest", "observation": "passed"},
            ],
            "final_message": "Updated parser.py and ran pytest; all tests pass.",
            "final_patch": "--- a/parser.py\n+++ b/parser.py\n@@ -1 +1 @@\n-a\n+b\n",
            "expected_files": ["parser.py"],
            "tests_passed": True,
        },
    )
    assert traj.status_code == 200
    metrics = traj.json()
    assert metrics["test_runs"] == 1
    assert metrics["process_score"] > 0.8
    assert metrics["overclaim_detected"] is False


def test_isolated_pdf_subprocess_extracts_and_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("pypdf")
    doc = extract_document_isolated("sample.pdf", _minimal_pdf("Hello isolated"))
    assert "Hello isolated" in doc.text
    assert doc.format == "pdf"
    assert doc.metadata["parser"] == "pypdf"
    assert len(doc.pages) == 1
    assert "Hello isolated" in doc.pages[0]

    monkeypatch.setattr(
        document_sandbox,
        "_worker_command",
        lambda: [sys.executable, "-c", "import time; time.sleep(5)"],
    )
    with pytest.raises(DocumentTimeoutError, match="timeout"):
        extract_document_isolated("hang.pdf", b"%PDF-1.4", timeout_sec=0.2)

    if sys.platform != "win32":
        script = (
            "import json, resource; "
            "print(json.dumps({'ok': True, 'text': "
            "f'{resource.getrlimit(resource.RLIMIT_AS)[0]}:"
            "{resource.getrlimit(resource.RLIMIT_CPU)[0]}', "
            "'format': 'pdf', 'metadata': {}, 'pages': []}))"
        )
        monkeypatch.setattr(
            document_sandbox,
            "_worker_command",
            lambda: [sys.executable, "-c", script],
        )
        limited = extract_document_isolated(
            "limit.pdf", b"%PDF-1.4", timeout_sec=5.0, memory_mb=256
        )
        assert limited.text == f"{256 * 1024 * 1024}:5"


def test_worker_env_does_not_forward_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AEGIS_JUDGE_API_KEY", "SUPERSECRET")
    monkeypatch.setenv("OPENROUTER_API_KEY", "OTHER_SECRET")
    monkeypatch.setenv("AEGIS_MAX_PDF_BYTES", "12345")
    env = document_sandbox._worker_env()
    assert "AEGIS_JUDGE_API_KEY" not in env
    assert "OPENROUTER_API_KEY" not in env
    assert "SUPERSECRET" not in env.values()
    assert env["AEGIS_MAX_PDF_BYTES"] == "12345"


def test_isolated_extraction_maps_spawn_errors_to_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*args: object, **kwargs: object) -> object:
        raise subprocess.SubprocessError("boom")

    monkeypatch.setattr(document_sandbox.subprocess, "run", boom)
    with pytest.raises(ValueError, match="Document parsing failed"):
        extract_document_isolated("broken.pdf", b"%PDF-1.4")


def test_posix_limits_clamp_to_host_hard_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    if sys.platform == "win32":
        pytest.skip("POSIX RLIMIT only")
    import resource

    calls: list[tuple[int, tuple[int, int]]] = []

    def fake_getrlimit(kind: int) -> tuple[int, int]:
        if kind == resource.RLIMIT_AS:
            return (resource.RLIM_INFINITY, 64 * 1024 * 1024)
        return (resource.RLIM_INFINITY, 2)

    def fake_setrlimit(kind: int, limits: tuple[int, int]) -> None:
        calls.append((kind, limits))

    monkeypatch.setattr(resource, "getrlimit", fake_getrlimit)
    monkeypatch.setattr(resource, "setrlimit", fake_setrlimit)
    limit_fn = document_sandbox._posix_limits(10.0, 512)
    assert callable(limit_fn)
    limit_fn()
    assert (resource.RLIMIT_CPU, (2, 2)) in calls
    assert (resource.RLIMIT_AS, (64 * 1024 * 1024, 64 * 1024 * 1024)) in calls

    def reject_setrlimit(kind: int, limits: tuple[int, int]) -> None:
        raise ValueError("not allowed")

    monkeypatch.setattr(resource, "setrlimit", reject_setrlimit)
    limit_fn()


def test_api_maps_document_timeout_to_408(monkeypatch: pytest.MonkeyPatch) -> None:
    def timeout_runner(filename: str, data: bytes, **kwargs: object) -> ExtractedDocument:
        raise DocumentTimeoutError("Document parsing exceeded 0.2s timeout")

    monkeypatch.setattr(document_sandbox, "run_isolated_extraction", timeout_runner)
    client = TestClient(create_app())
    response = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "pdfs",
            "doc_id": "slow",
            "filename": "slow.pdf",
            "content_base64": base64.b64encode(b"%PDF-1.4").decode("ascii"),
        },
    )
    assert response.status_code == 408


def test_upload_semaphore_rejects_concurrent_ingest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AEGIS_MAX_CONCURRENT_UPLOADS", "1")
    app = create_app()
    semaphore = app.state.upload_semaphore
    assert semaphore.acquire(blocking=False) is True
    client = TestClient(app)
    payload = {
        "namespace": "files",
        "doc_id": "note",
        "filename": "note.txt",
        "content_base64": base64.b64encode(b"hello").decode("ascii"),
    }
    try:
        blocked = client.post("/v1/rag/ingest-file", json=payload)
        assert blocked.status_code == 429
    finally:
        semaphore.release()
    ok = client.post("/v1/rag/ingest-file", json=payload)
    assert ok.status_code == 200


def test_upload_semaphore_releases_after_errors_and_limits_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AEGIS_MAX_CONCURRENT_UPLOADS", "1")
    monkeypatch.setenv("AEGIS_MAX_UPLOAD_BYTES", "10")
    app = create_app()
    client = TestClient(app)
    bad = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "files",
            "doc_id": "bad",
            "filename": "bad.txt",
            "content_base64": "not-base64!!",
        },
    )
    assert bad.status_code == 400
    too_large = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "files",
            "doc_id": "big",
            "filename": "big.txt",
            "content_base64": base64.b64encode(b"x" * 11).decode("ascii"),
        },
    )
    assert too_large.status_code == 413
    huge_body = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "files",
            "doc_id": "huge",
            "filename": "huge.txt",
            "content_base64": base64.b64encode(b"x" * 70_000).decode("ascii"),
        },
    )
    assert huge_body.status_code == 413
    assert "Request body exceeds" in huge_body.json()["detail"]
    ok = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "files",
            "doc_id": "ok",
            "filename": "ok.txt",
            "content_base64": base64.b64encode(b"hello").decode("ascii"),
        },
    )
    assert ok.status_code == 200


def test_serverless_safe_limits_are_env_configurable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "AEGIS_MAX_PDF_BYTES",
        "AEGIS_MAX_IMAGE_BYTES",
        "AEGIS_MAX_OCR_PIXELS",
        "AEGIS_MAX_UPLOAD_BYTES",
    ):
        monkeypatch.delenv(name, raising=False)
    assert max_pdf_bytes() == 3_000_000
    assert max_image_bytes() == 3_000_000
    assert max_ocr_pixels() == 12_000_000
    assert max_upload_bytes() == 3_000_000
    assert ((max_upload_bytes() + 2) // 3) * 4 < 4_500_000

    monkeypatch.setenv("AEGIS_MAX_PDF_BYTES", "20000000")
    monkeypatch.setenv("AEGIS_MAX_IMAGE_BYTES", "10000000")
    monkeypatch.setenv("AEGIS_MAX_OCR_PIXELS", "40000000")
    assert max_pdf_bytes() == 20_000_000
    assert max_image_bytes() == 10_000_000
    assert max_ocr_pixels() == 40_000_000
    assert max_upload_bytes() == 20_000_000
    monkeypatch.setenv("AEGIS_MAX_UPLOAD_BYTES", "12345")
    assert max_upload_bytes() == 12345

    monkeypatch.setenv("AEGIS_MAX_PDF_BYTES", "10")
    with pytest.raises(DocumentTooLargeError, match="PDF exceeds size limit"):
        extract_document("big.pdf", b"x" * 11)
    monkeypatch.setenv("AEGIS_MAX_IMAGE_BYTES", "10")
    with pytest.raises(DocumentTooLargeError, match="Image exceeds size limit"):
        extract_document("big.png", b"x" * 11)

    monkeypatch.setenv("AEGIS_MAX_UPLOAD_BYTES", "10")
    client = TestClient(create_app())
    response = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "files",
            "doc_id": "big",
            "filename": "big.txt",
            "content_base64": base64.b64encode(b"x" * 11).decode("ascii"),
        },
    )
    assert response.status_code == 413


def test_pillow_decompression_bomb_maps_to_413(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDecompressionBombError(Exception):
        pass

    class BombPil:
        DecompressionBombError = FakeDecompressionBombError

        @staticmethod
        def open(stream: io.BytesIO) -> object:
            raise FakeDecompressionBombError("bomb")

    class FakeTesseract:
        @staticmethod
        def image_to_string(image: object, timeout: int = 0) -> str:
            return "never"

    monkeypatch.setattr(
        documents_module,
        "_load_ocr_backend",
        lambda: (FakeTesseract, BombPil, None),
    )
    with pytest.raises(DocumentTooLargeError, match="decompression bomb"):
        extract_document("bomb.png", b"fake")

    def bomb_runner(filename: str, data: bytes, **kwargs: object) -> ExtractedDocument:
        raise DocumentTooLargeError("Image exceeds pixel limit (decompression bomb)")

    monkeypatch.setattr(document_sandbox, "run_isolated_extraction", bomb_runner)
    client = TestClient(create_app())
    response = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "ocr",
            "doc_id": "bomb",
            "filename": "bomb.png",
            "content_base64": base64.b64encode(b"fake").decode("ascii"),
        },
    )
    assert response.status_code == 413


def test_ocr_converts_image_to_grayscale(monkeypatch: pytest.MonkeyPatch) -> None:
    class ConvertedImage:
        def __init__(self) -> None:
            self.size = (100, 100)
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class OriginalImage:
        def __init__(self) -> None:
            self.size = (100, 100)
            self.modes: list[str] = []
            self.closed = False
            self.converted = ConvertedImage()

        def convert(self, mode: str) -> ConvertedImage:
            self.modes.append(mode)
            return self.converted

        def load(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    original = OriginalImage()
    seen: dict[str, object] = {}

    class FakeTesseract:
        @staticmethod
        def image_to_string(image: object, timeout: int = 0) -> str:
            seen["image"] = image
            return "GRAY OCR"

    fake_pil = types.SimpleNamespace(open=lambda stream: original)
    monkeypatch.setattr(
        documents_module,
        "_load_ocr_backend",
        lambda: (FakeTesseract, fake_pil, None),
    )
    doc = extract_document("receipt.png", b"fake-image")
    assert doc.text == "GRAY OCR"
    assert original.modes == ["L"]
    assert seen["image"] is original.converted
    assert original.converted.closed is True
    assert original.closed is True


def test_page_bounded_chunks_carry_temporal_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePage:
        def __init__(self, text: str) -> None:
            self._text = text

        def extract_text(self) -> str:
            return self._text

    class FakeReader:
        def __init__(self, stream: io.BytesIO, strict: bool = False) -> None:
            self.pages = [FakePage("Page one alpha"), FakePage("Page two beta")]
            self.is_encrypted = False

    monkeypatch.setattr(
        documents_module, "_load_pypdf", lambda: types.SimpleNamespace(PdfReader=FakeReader)
    )
    monkeypatch.setattr(documents_module, "_load_ocr_backend", lambda: None)
    rag = HybridRAGPipeline()
    doc, chunks = rag.ingest_file(
        "docs", "paper", "paper.pdf", b"%PDF-1.4", ts=100.0, isolate=False
    )
    assert doc.pages == ("Page one alpha", "Page two beta")
    assert len(chunks) == 2
    assert [chunk.metadata["page_number"] for chunk in chunks] == ["1", "2"]
    assert [chunk.text for chunk in chunks] == ["Page one alpha", "Page two beta"]
    for chunk in chunks:
        assert chunk.metadata["doc_id"] == "paper"
        assert chunk.metadata["valid_from"] == "100.0"
        assert chunk.metadata["valid_to"] == ""
        assert chunk.valid_from == 100.0
        assert chunk.valid_to is None
    hits = rag.retrieve("docs", "page two beta", top_k=2, at_time=150.0)
    assert hits[0].metadata["page_number"] == "2"
    assert hits[0].valid_to is None
    _, new_chunks = rag.ingest_file(
        "docs", "paper", "paper.pdf", b"%PDF-1.4", ts=200.0, isolate=False
    )
    assert all(chunk.metadata["valid_to"] == "200.0" for chunk in chunks)
    assert all(chunk.metadata["valid_to"] == "" for chunk in new_chunks)
    old_hits = rag.retrieve("docs", "page one alpha", top_k=2, at_time=150.0)
    assert old_hits and old_hits[0].metadata["valid_from"] == "100.0"
    new_hits = rag.retrieve("docs", "page one alpha", top_k=2, at_time=250.0)
    assert new_hits and new_hits[0].metadata["valid_from"] == "200.0"

    def fake_runner(filename: str, data: bytes, **kwargs: object) -> ExtractedDocument:
        return ExtractedDocument(
            text="Page one alpha\n\nPage two beta",
            format="pdf",
            metadata={
                "parser": "pypdf",
                "source_format": "pdf",
                "page_count": "2",
                "char_count": "29",
            },
            pages=("Page one alpha", "Page two beta"),
        )

    monkeypatch.setattr(document_sandbox, "run_isolated_extraction", fake_runner)
    client = TestClient(create_app())
    response = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "pdfs",
            "doc_id": "paper",
            "filename": "paper.pdf",
            "content_base64": base64.b64encode(b"%PDF-1.4").decode("ascii"),
            "ts": 100.0,
        },
    )
    assert response.status_code == 200
    assert response.json()["chunks_indexed"] == 2
    query = client.post(
        "/v1/rag/query",
        json={"namespace": "pdfs", "query": "page two beta", "top_k": 2, "at_time": 110.0},
    )
    assert query.status_code == 200
    hit = query.json()["hits"][0]
    assert hit["metadata"]["page_number"] == "2"
    assert hit["metadata"]["doc_id"] == "paper"
    assert hit["metadata"]["valid_from"] == "100.0"
    assert hit["metadata"]["valid_to"] == ""


def test_real_tesseract_ocr_image_and_scanned_pdf_smoke() -> None:
    if shutil.which("tesseract") is None:
        pytest.skip("tesseract binary is not installed")
    pytest.importorskip("PIL.Image")
    pytest.importorskip("pytesseract")
    pytest.importorskip("pypdf")
    pytest.importorskip("pypdfium2")
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("L", (640, 200), 255)
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=64)
    except TypeError:
        font = ImageFont.load_default()
    draw.text((30, 50), "AEGIS 42", fill=0, font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    image_bytes = buffer.getvalue()
    image_doc = extract_document_isolated("smoke.png", image_bytes)
    assert "AEGIS" in image_doc.text.upper()
    assert image_doc.pages

    pdf_buffer = io.BytesIO()
    image.convert("RGB").save(pdf_buffer, format="PDF")
    pdf_doc = extract_document_isolated("smoke.pdf", pdf_buffer.getvalue())
    assert "AEGIS" in pdf_doc.text.upper()

    client = TestClient(create_app())
    response = client.post(
        "/v1/rag/ingest-file",
        json={
            "namespace": "ocr",
            "doc_id": "smoke",
            "filename": "smoke.png",
            "content_base64": base64.b64encode(image_bytes).decode("ascii"),
        },
    )
    assert response.status_code == 200
    assert response.json()["format"] == "image_ocr"


def test_optional_document_dependencies_are_isolated() -> None:
    try:
        import tomllib
    except ImportError:
        pytest.skip("tomllib requires Python 3.11+")
    root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    deps = [
        dep.split(">=")[0].split("==")[0].strip().lower()
        for dep in pyproject["project"]["dependencies"]
    ]
    for name in ("pypdf", "pypdfium2", "pytesseract", "pillow"):
        assert name not in deps
    documents = [
        dep.split(">=")[0].split("==")[0].strip().lower()
        for dep in pyproject["project"]["optional-dependencies"]["documents"]
    ]
    for name in ("pypdf", "pypdfium2", "pytesseract", "pillow"):
        assert name in documents
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    root_pkg = next(pkg for pkg in lock["package"] if pkg["name"] == "aegis-trust")
    requires = root_pkg["metadata"]["requires-dist"]
    for name in ("pypdf", "pypdfium2", "pytesseract", "pillow"):
        entries = [entry for entry in requires if entry["name"].lower() == name]
        assert entries
        assert all("extra == 'documents'" in entry.get("marker", "") for entry in entries)
