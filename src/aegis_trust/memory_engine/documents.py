"""Document extraction for stdlib formats plus optional safe PDF and OCR parsers.

Stdlib formats: plain text, Markdown, HTML, CSV/TSV, DOCX, XLSX, and PPTX.
Optional formats: PDF text via pypdf; image OCR via pytesseract + Pillow; scanned-PDF OCR via
pypdfium2 + pytesseract + Pillow. Missing optional parsers raise UnsupportedDocumentError
(HTTP 415) with install guidance. PDF and OCR inputs have byte, page, pixel, text, and timeout
limits. The API runs PDF/OCR extraction in a killable, resource-bounded subprocess
(document_sandbox.py) so crafted inputs cannot hang the API worker.
"""

from __future__ import annotations

import csv
import importlib
import io
import json
import os
import re
import shutil
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET  # nosec B405

_TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".rst",
    ".log",
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".css",
    ".sql",
    ".xml",
}
_MAX_ZIP_MEMBER_BYTES = 20_000_000
_MAX_ZIP_TOTAL_BYTES = 50_000_000
_MAX_ZIP_MEMBERS = 2000
_MAX_XLSX_SHEETS = 64
_MAX_PPTX_SLIDES = 200
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
_MAX_PDF_BYTES = 3_000_000
_MAX_IMAGE_BYTES = 3_000_000
_MAX_PDF_PAGES = 200
_MAX_OCR_PAGES = 20
_MAX_PDF_TEXT_CHARS = 2_000_000
_MAX_OCR_TEXT_CHARS = 500_000
_MAX_OCR_PIXELS = 12_000_000
_OCR_TIMEOUT_SEC = 30
_OCR_PDF_SCALE = 2.0


def env_int(name: str, default: int, *, minimum: int = 1, maximum: int | None = None) -> int:
    """Reads an integer environment variable, falling back to a safe default."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    if value < minimum:
        return default
    if maximum is not None:
        return min(value, maximum)
    return value


def env_float(
    name: str, default: float, *, minimum: float = 0.1, maximum: float | None = None
) -> float:
    """Reads a float environment variable, falling back to a safe default."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if value < minimum:
        return default
    if maximum is not None:
        return min(value, maximum)
    return value


def max_pdf_bytes() -> int:
    """Returns the configured PDF byte limit (3 MB serverless-safe default)."""
    return env_int("AEGIS_MAX_PDF_BYTES", _MAX_PDF_BYTES)


def max_image_bytes() -> int:
    """Returns the configured image byte limit (3 MB serverless-safe default)."""
    return env_int("AEGIS_MAX_IMAGE_BYTES", _MAX_IMAGE_BYTES)


def max_ocr_pixels() -> int:
    """Returns the configured OCR pixel limit (12M default for API uploads)."""
    return env_int("AEGIS_MAX_OCR_PIXELS", _MAX_OCR_PIXELS)


def max_upload_bytes() -> int:
    """Returns the decoded upload limit; defaults to the largest format limit."""
    explicit = os.environ.get("AEGIS_MAX_UPLOAD_BYTES")
    if explicit is not None and explicit.strip():
        return env_int("AEGIS_MAX_UPLOAD_BYTES", max(max_pdf_bytes(), max_image_bytes()))
    return max(max_pdf_bytes(), max_image_bytes())


SUPPORTED_FORMATS: dict[str, tuple[str, ...]] = {
    "text": tuple(sorted(_TEXT_EXTENSIONS)),
    "html": (".html", ".htm"),
    "csv": (".csv",),
    "tsv": (".tsv",),
    "docx": (".docx",),
    "xlsx": (".xlsx",),
    "pptx": (".pptx",),
}
OPTIONAL_FORMATS: dict[str, tuple[str, ...]] = {
    "pdf": (".pdf",),
    "image_ocr": tuple(sorted(_IMAGE_EXTENSIONS)),
}


class UnsupportedDocumentError(ValueError):
    """Raised when a format needs an optional parser that is not installed."""


class DocumentTooLargeError(ValueError):
    """Raised when a compressed document exceeds member, size, or item-count limits."""


class DocumentTimeoutError(ValueError):
    """Raised when isolated document parsing exceeds its wall-clock timeout."""


@dataclass(frozen=True)
class ExtractedDocument:
    text: str
    format: str
    metadata: dict[str, str] = field(default_factory=dict)
    pages: tuple[str, ...] = ()


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _decode_text(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            pass
    return data.decode("utf-8-sig", errors="replace")


class _HTMLTextParser(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "template"}
    _BLOCK = {
        "p",
        "div",
        "br",
        "li",
        "tr",
        "td",
        "th",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "section",
        "article",
        "table",
        "ul",
        "ol",
        "pre",
        "blockquote",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self._SKIP:
            self._skip_depth += 1
            return
        if tag == "title":
            self._in_title = True
        if tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIP:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if tag == "title":
            self._in_title = False
        if tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        text = " ".join(data.split())
        if not text:
            return
        if self._in_title:
            self.title_parts.append(text)
            return
        self.parts.append(text + " ")

    def clean_text(self) -> str:
        lines = [" ".join(line.split()) for line in "".join(self.parts).splitlines()]
        return "\n".join(line for line in lines if line)

    def title(self) -> str:
        return " ".join(" ".join(self.title_parts).split())


def _parse_html(data: bytes) -> tuple[str, dict[str, str]]:
    parser = _HTMLTextParser()
    parser.feed(_decode_text(data))
    parser.close()
    metadata = {"parser": "stdlib-html"}
    title = parser.title()
    if title:
        metadata["title"] = title
    return parser.clean_text(), metadata


def _parse_csv(data: bytes, delimiter: str) -> str:
    reader = csv.reader(io.StringIO(_decode_text(data)), delimiter=delimiter)
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        return ""
    headers = [cell.strip() for cell in rows[0]]
    if len(rows) == 1:
        return " | ".join(cell for cell in headers if cell)
    lines: list[str] = []
    for row in rows[1:]:
        pairs: list[str] = []
        for index, cell in enumerate(row):
            value = cell.strip()
            if not value:
                continue
            key = headers[index] if index < len(headers) and headers[index] else f"col{index + 1}"
            pairs.append(f"{key}: {value}")
        if pairs:
            lines.append("; ".join(pairs))
    return "\n".join(lines)


def _decode_json_text(text: str) -> str:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text
    return json.dumps(parsed, indent=2, ensure_ascii=False)


def _open_zip(data: bytes, fmt: str) -> zipfile.ZipFile:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid {fmt} file: not a valid ZIP container") from exc
    infos = archive.infolist()
    if len(infos) > _MAX_ZIP_MEMBERS:
        archive.close()
        raise DocumentTooLargeError(
            f"{fmt} archive has too many members ({len(infos)} > {_MAX_ZIP_MEMBERS})"
        )
    total_uncompressed = sum(info.file_size for info in infos)
    if total_uncompressed > _MAX_ZIP_TOTAL_BYTES:
        archive.close()
        raise DocumentTooLargeError(f"{fmt} archive exceeds total uncompressed size limit")
    return archive


def _read_zip_member(archive: zipfile.ZipFile, name: str, fmt: str) -> bytes:
    try:
        info = archive.getinfo(name)
    except KeyError as exc:
        raise ValueError(f"Invalid {fmt} file: missing {name}") from exc
    if info.file_size > _MAX_ZIP_MEMBER_BYTES:
        raise DocumentTooLargeError(f"{fmt} member {name} exceeds size limit")
    with archive.open(info) as handle:
        data = handle.read(_MAX_ZIP_MEMBER_BYTES + 1)
    if len(data) > _MAX_ZIP_MEMBER_BYTES:
        raise DocumentTooLargeError(f"{fmt} member {name} exceeds size limit")
    return data


def _parse_xml(data: bytes, fmt: str) -> ET.Element:
    lowered = data.lower()
    if b"<!doctype" in lowered or b"<!entity" in lowered:
        raise ValueError(f"Invalid {fmt} XML: DOCTYPE/ENTITY declarations are not allowed")
    try:
        # Bandit B314: member size is capped and DOCTYPE/ENTITY are rejected above.
        return ET.fromstring(data)  # nosec B314
    except ET.ParseError as exc:
        raise ValueError(f"Invalid {fmt} XML: {exc}") from exc


def _parse_docx(data: bytes) -> tuple[str, dict[str, str]]:
    with _open_zip(data, "docx") as archive:
        root = _parse_xml(_read_zip_member(archive, "word/document.xml", "docx"), "docx")
    paragraphs: list[str] = []
    for paragraph in root.iter():
        if _local(paragraph.tag) != "p":
            continue
        text = "".join(
            node.text or "" for node in paragraph.iter() if _local(node.tag) == "t"
        ).strip()
        if text:
            paragraphs.append(text)
    return "\n".join(paragraphs), {"parser": "stdlib-docx-xml"}


def _xlsx_sheet_names(archive: zipfile.ZipFile) -> dict[str, str]:
    try:
        workbook = _parse_xml(_read_zip_member(archive, "xl/workbook.xml", "xlsx"), "xlsx")
        rels = _parse_xml(_read_zip_member(archive, "xl/_rels/workbook.xml.rels", "xlsx"), "xlsx")
    except ValueError:
        return {}
    rel_map: dict[str, str] = {}
    for rel in rels.iter():
        if _local(rel.tag) == "Relationship":
            rel_id = rel.attrib.get("Id", "")
            target = rel.attrib.get("Target", "").lstrip("/")
            if rel_id and target:
                rel_map[rel_id] = target if target.startswith("xl/") else f"xl/{target}"
    names: dict[str, str] = {}
    for sheet in workbook.iter():
        if _local(sheet.tag) != "sheet":
            continue
        rel_id = next((value for key, value in sheet.attrib.items() if _local(key) == "id"), "")
        target = rel_map.get(rel_id)
        if target:
            names[target] = sheet.attrib.get("name", "")
    return names


def _parse_xlsx(data: bytes) -> tuple[str, dict[str, str]]:
    with _open_zip(data, "xlsx") as archive:
        names_in_zip = set(archive.namelist())
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names_in_zip:
            shared_root = _parse_xml(
                _read_zip_member(archive, "xl/sharedStrings.xml", "xlsx"), "xlsx"
            )
            for item in shared_root.iter():
                if _local(item.tag) == "si":
                    shared_strings.append(
                        "".join(node.text or "" for node in item.iter() if _local(node.tag) == "t")
                    )
        sheet_paths = sorted(
            (name for name in names_in_zip if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)),
            key=lambda name: int(re.search(r"(\d+)\.xml$", name).group(1)),  # type: ignore[union-attr]
        )
        if len(sheet_paths) > _MAX_XLSX_SHEETS:
            raise DocumentTooLargeError(
                f"xlsx workbook has too many sheets ({len(sheet_paths)} > {_MAX_XLSX_SHEETS})"
            )
        sheet_names = _xlsx_sheet_names(archive)
        sections: list[str] = []
        for index, path in enumerate(sheet_paths, start=1):
            root = _parse_xml(_read_zip_member(archive, path, "xlsx"), "xlsx")
            lines: list[str] = []
            for row in root.iter():
                if _local(row.tag) != "row":
                    continue
                cells: list[str] = []
                for cell in row:
                    if _local(cell.tag) != "c":
                        continue
                    cell_type = cell.attrib.get("t", "")
                    value = ""
                    if cell_type == "inlineStr":
                        value = "".join(
                            node.text or "" for node in cell.iter() if _local(node.tag) == "t"
                        )
                    else:
                        value_node = next(
                            (child for child in cell if _local(child.tag) == "v"), None
                        )
                        if value_node is not None and value_node.text is not None:
                            raw = value_node.text
                            if cell_type == "s":
                                try:
                                    value = shared_strings[int(raw)]
                                except (ValueError, IndexError):
                                    value = raw
                            else:
                                value = raw
                    value = value.strip()
                    if value:
                        cells.append(value)
                if cells:
                    lines.append(" | ".join(cells))
            title = sheet_names.get(path, f"Sheet {index}") or f"Sheet {index}"
            sections.append(f"## Sheet: {title}\n" + "\n".join(lines))
    return "\n\n".join(sections), {
        "parser": "stdlib-xlsx-xml",
        "sheet_count": str(len(sections)),
    }


def _parse_pptx(data: bytes) -> tuple[str, dict[str, str]]:
    with _open_zip(data, "pptx") as archive:
        names = set(archive.namelist())
        slide_paths = sorted(
            (name for name in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)),
            key=lambda name: int(re.search(r"(\d+)\.xml$", name).group(1)),  # type: ignore[union-attr]
        )
        if len(slide_paths) > _MAX_PPTX_SLIDES:
            raise DocumentTooLargeError(
                f"pptx deck has too many slides ({len(slide_paths)} > {_MAX_PPTX_SLIDES})"
            )
        slides: list[str] = []
        for index, path in enumerate(slide_paths, start=1):
            root = _parse_xml(_read_zip_member(archive, path, "pptx"), "pptx")
            paragraphs: list[str] = []
            for paragraph in root.iter():
                if _local(paragraph.tag) != "p":
                    continue
                text = "".join(
                    node.text or "" for node in paragraph.iter() if _local(node.tag) == "t"
                ).strip()
                if text:
                    paragraphs.append(text)
            slides.append(f"## Slide {index}\n" + "\n".join(paragraphs))
    return "\n\n".join(slides), {"parser": "stdlib-pptx-xml", "slide_count": str(len(slides))}


def _optional_import(module_name: str) -> object | None:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _load_pypdf() -> object | None:
    return _optional_import("pypdf")


def _load_ocr_backend() -> tuple[object, object, object | None] | None:
    pytesseract = _optional_import("pytesseract")
    pil_image = _optional_import("PIL.Image")
    if pytesseract is None or pil_image is None:
        return None
    pdfium = _optional_import("pypdfium2")
    return pytesseract, pil_image, pdfium


def optional_parser_status() -> dict[str, bool]:
    """Reports optional PDF/OCR parser availability for capability checks."""
    pypdf_available = _load_pypdf() is not None
    ocr_backend = _load_ocr_backend()
    tesseract_binary = shutil.which("tesseract") is not None
    ocr_available = ocr_backend is not None and tesseract_binary
    pdf_ocr_available = bool(
        ocr_available and ocr_backend is not None and ocr_backend[2] is not None
    )
    return {
        "pdf_text": pypdf_available,
        "ocr": ocr_available,
        "pdf_ocr": pdf_ocr_available,
    }


def ocr_verification_status() -> str:
    """Labels whether real tesseract OCR is available or only mock-tested."""
    if optional_parser_status()["ocr"]:
        return "real_tesseract_available"
    return "mock_tested_unverified_in_ci"


def _check_ocr_pixels(width: float, height: float) -> None:
    if width <= 0 or height <= 0:
        raise ValueError("Image has invalid dimensions")
    limit = max_ocr_pixels()
    if width * height > limit:
        raise DocumentTooLargeError(
            f"Image has too many pixels for OCR ({int(width)}x{int(height)} > {limit})"
        )


def _ocr_image(image: object, pytesseract: object) -> str:
    size = getattr(image, "size", None)
    if isinstance(size, tuple) and len(size) == 2:
        _check_ocr_pixels(float(size[0]), float(size[1]))
    ocr_image = image
    converted = None
    convert = getattr(image, "convert", None)
    if callable(convert):
        try:
            converted = convert("L")
        except Exception as exc:
            raise ValueError(f"OCR image conversion failed: {exc}") from exc
        if converted is not None:
            ocr_image = converted
            converted_size = getattr(converted, "size", None)
            if isinstance(converted_size, tuple) and len(converted_size) == 2:
                _check_ocr_pixels(float(converted_size[0]), float(converted_size[1]))
    not_found = getattr(pytesseract, "TesseractNotFoundError", None)
    try:
        text = pytesseract.image_to_string(ocr_image, timeout=_OCR_TIMEOUT_SEC)  # type: ignore[attr-defined]
    except Exception as exc:
        if not_found is not None and isinstance(exc, not_found):
            raise UnsupportedDocumentError(
                "OCR needs the tesseract binary. Install tesseract and the optional "
                "'documents' dependencies."
            ) from exc
        if type(exc).__name__ == "DecompressionBombError":
            raise DocumentTooLargeError("Image exceeds pixel limit (decompression bomb)") from exc
        raise ValueError(f"OCR failed: {exc}") from exc
    finally:
        if converted is not None and converted is not image:
            close = getattr(converted, "close", None)
            if callable(close):
                close()
    if not isinstance(text, str):
        raise ValueError("OCR returned non-text output")
    return text.strip()


def _parse_image_ocr(data: bytes, suffix: str) -> tuple[str, dict[str, str], tuple[str, ...]]:
    limit = max_image_bytes()
    if len(data) > limit:
        raise DocumentTooLargeError(f"Image exceeds size limit ({limit} bytes)")
    backend = _load_ocr_backend()
    if backend is None:
        raise UnsupportedDocumentError(
            "Image OCR needs optional 'pytesseract' and 'Pillow' plus the tesseract binary. "
            "Install with: pip install -e '.[documents]'"
        )
    pytesseract, pil_image, _ = backend
    decompression_error = getattr(pil_image, "DecompressionBombError", None)
    image = None
    try:
        image = pil_image.open(io.BytesIO(data))  # type: ignore[attr-defined]
        size = getattr(image, "size", None)
        if isinstance(size, tuple) and len(size) == 2:
            _check_ocr_pixels(float(size[0]), float(size[1]))
        image.load()  # type: ignore[attr-defined]
    except Exception as exc:
        if image is not None:
            close = getattr(image, "close", None)
            if callable(close):
                close()
        if isinstance(exc, DocumentTooLargeError):
            raise
        if decompression_error is not None and isinstance(exc, decompression_error):
            raise DocumentTooLargeError("Image exceeds pixel limit (decompression bomb)") from exc
        if type(exc).__name__ == "DecompressionBombError":
            raise DocumentTooLargeError("Image exceeds pixel limit (decompression bomb)") from exc
        raise ValueError(f"Invalid image file: {exc}") from exc
    try:
        text = _ocr_image(image, pytesseract)
    finally:
        close = getattr(image, "close", None)
        if callable(close):
            close()
    if not text:
        raise ValueError("No extractable text found in document")
    return (
        text,
        {
            "parser": "pytesseract",
            "ocr_used": "true",
            "image_format": suffix.lstrip("."),
        },
        (text,),
    )


def _ocr_pdf(
    data: bytes,
    page_count: int,
    backend: tuple[object, object, object | None],
) -> tuple[str, dict[str, str], tuple[str, ...]]:
    pytesseract, pil_image, pdfium = backend
    if pdfium is None:
        raise UnsupportedDocumentError(
            "Scanned PDF OCR needs optional 'pypdfium2' in addition to 'pytesseract' and "
            "'Pillow'. Install with: pip install -e '.[documents]'"
        )
    if page_count > _MAX_OCR_PAGES:
        raise DocumentTooLargeError(
            f"Scanned PDF has too many pages for OCR ({page_count} > {_MAX_OCR_PAGES})"
        )
    decompression_error = getattr(pil_image, "DecompressionBombError", None)
    try:
        document = pdfium.PdfDocument(data)  # type: ignore[attr-defined]
    except Exception as exc:
        raise ValueError(f"Invalid PDF: {exc}") from exc
    actual_pages = page_count
    page_texts: list[str] = []
    try:
        actual_pages = len(document)  # type: ignore[arg-type]
        if actual_pages > _MAX_OCR_PAGES:
            raise DocumentTooLargeError(
                f"Scanned PDF has too many pages for OCR ({actual_pages} > {_MAX_OCR_PAGES})"
            )
        for index in range(actual_pages):
            page = None
            bitmap = None
            try:
                page = document[index]  # type: ignore[index]
                get_size = getattr(page, "get_size", None)
                if callable(get_size):
                    width, height = get_size()
                    _check_ocr_pixels(float(width) * _OCR_PDF_SCALE, float(height) * _OCR_PDF_SCALE)
                bitmap = page.render(scale=_OCR_PDF_SCALE)
                image = bitmap.to_pil()
                page_texts.append(_ocr_image(image, pytesseract))
            except (DocumentTooLargeError, UnsupportedDocumentError):
                raise
            except Exception as exc:
                if decompression_error is not None and isinstance(exc, decompression_error):
                    raise DocumentTooLargeError(
                        "Image exceeds pixel limit (decompression bomb)"
                    ) from exc
                if type(exc).__name__ == "DecompressionBombError":
                    raise DocumentTooLargeError(
                        "Image exceeds pixel limit (decompression bomb)"
                    ) from exc
                raise ValueError(f"OCR failed on PDF page {index + 1}: {exc}") from exc
            finally:
                if bitmap is not None:
                    close_bitmap = getattr(bitmap, "close", None)
                    if callable(close_bitmap):
                        close_bitmap()
                if page is not None:
                    close_page = getattr(page, "close", None)
                    if callable(close_page):
                        close_page()
    finally:
        close_document = getattr(document, "close", None)
        if callable(close_document):
            close_document()
    text = "\n\n".join(part for part in page_texts if part).strip()
    if len(text) > _MAX_OCR_TEXT_CHARS:
        raise DocumentTooLargeError("OCR text exceeds size limit")
    if not text:
        raise ValueError("No extractable text found in document")
    return (
        text,
        {
            "parser": "pypdfium2+pytesseract",
            "page_count": str(actual_pages),
            "ocr_used": "true",
        },
        tuple(page_texts),
    )


def _parse_pdf(data: bytes) -> tuple[str, dict[str, str], tuple[str, ...]]:
    limit = max_pdf_bytes()
    if len(data) > limit:
        raise DocumentTooLargeError(f"PDF exceeds size limit ({limit} bytes)")
    pypdf = _load_pypdf()
    if pypdf is None:
        raise UnsupportedDocumentError(
            "PDF extraction needs the optional 'pypdf' package. "
            "Install with: pip install -e '.[documents]'"
        )
    try:
        reader = pypdf.PdfReader(io.BytesIO(data), strict=False)  # type: ignore[attr-defined]
    except Exception as exc:
        raise ValueError(f"Invalid PDF: {exc}") from exc
    if getattr(reader, "is_encrypted", False):
        try:
            decrypted = reader.decrypt("")
        except Exception:
            decrypted = 0
        if not decrypted:
            raise ValueError("Encrypted PDF is not supported")
    try:
        page_count = len(reader.pages)
    except Exception as exc:
        raise ValueError(f"Invalid PDF: {exc}") from exc
    if page_count > _MAX_PDF_PAGES:
        raise DocumentTooLargeError(f"PDF has too many pages ({page_count} > {_MAX_PDF_PAGES})")
    try:
        pages = list(reader.pages)
    except Exception as exc:
        raise ValueError(f"Invalid PDF: {exc}") from exc
    page_texts: list[str] = []
    for index, page in enumerate(pages):
        try:
            page_texts.append((page.extract_text() or "").strip())
        except Exception as exc:
            raise ValueError(f"Invalid PDF page {index + 1}: {exc}") from exc
    text = "\n\n".join(part for part in page_texts if part).strip()
    if len(text) > _MAX_PDF_TEXT_CHARS:
        raise DocumentTooLargeError("PDF text exceeds size limit")
    if text:
        return (
            text,
            {
                "parser": "pypdf",
                "page_count": str(page_count),
                "ocr_used": "false",
            },
            tuple(page_texts),
        )
    backend = _load_ocr_backend()
    if backend is None:
        raise UnsupportedDocumentError(
            "PDF has no extractable text. OCR needs optional 'pytesseract', 'Pillow', and "
            "'pypdfium2' plus the tesseract binary. Install with: pip install -e '.[documents]'"
        )
    return _ocr_pdf(data, page_count, backend)


def _extract_document_inprocess(filename: str, data: bytes) -> ExtractedDocument:
    suffix = Path(filename).suffix.lower()
    if not data:
        raise ValueError("Document is empty")
    pages: tuple[str, ...] = ()
    if suffix in _TEXT_EXTENSIONS:
        text = _decode_text(data)
        if suffix == ".json":
            text = _decode_json_text(text)
        fmt = "markdown" if suffix in {".md", ".markdown"} else "text"
        metadata = {"parser": "stdlib-text"}
    elif suffix in {".html", ".htm"}:
        text, metadata = _parse_html(data)
        fmt = "html"
    elif suffix in {".csv", ".tsv"}:
        text = _parse_csv(data, "," if suffix == ".csv" else "\t")
        fmt = suffix.lstrip(".")
        metadata = {"parser": f"stdlib-{fmt}"}
    elif suffix == ".docx":
        text, metadata = _parse_docx(data)
        fmt = "docx"
    elif suffix == ".xlsx":
        text, metadata = _parse_xlsx(data)
        fmt = "xlsx"
    elif suffix == ".pptx":
        text, metadata = _parse_pptx(data)
        fmt = "pptx"
    elif suffix == ".pdf":
        text, metadata, pages = _parse_pdf(data)
        fmt = "pdf"
    elif suffix in _IMAGE_EXTENSIONS:
        text, metadata, pages = _parse_image_ocr(data, suffix)
        fmt = "image_ocr"
    else:
        supported = sorted(
            ext
            for exts in (*SUPPORTED_FORMATS.values(), *OPTIONAL_FORMATS.values())
            for ext in exts
        )
        raise UnsupportedDocumentError(
            f"Unsupported document format {suffix or '(none)'}. Supported: " + ", ".join(supported)
        )

    cleaned = text.strip()
    if not cleaned:
        raise ValueError("No extractable text found in document")
    metadata.update(
        {
            "source_format": fmt,
            "char_count": str(len(cleaned)),
        }
    )
    return ExtractedDocument(text=cleaned, format=fmt, metadata=metadata, pages=tuple(pages))


def extract_document(filename: str, data: bytes) -> ExtractedDocument:
    """Extracts text in-process. The API uses extract_document_isolated for PDF/OCR."""
    return _extract_document_inprocess(filename, data)


def describe_supported_formats() -> dict[str, list[str]]:
    """Returns a JSON-friendly map of stdlib format family -> supported extensions."""
    return {name: list(exts) for name, exts in SUPPORTED_FORMATS.items()}


def describe_optional_formats() -> dict[str, list[str]]:
    """Returns a JSON-friendly map of optional format family -> extensions."""
    return {name: list(exts) for name, exts in OPTIONAL_FORMATS.items()}


__all__ = [
    "OPTIONAL_FORMATS",
    "SUPPORTED_FORMATS",
    "DocumentTimeoutError",
    "DocumentTooLargeError",
    "ExtractedDocument",
    "UnsupportedDocumentError",
    "describe_optional_formats",
    "describe_supported_formats",
    "extract_document",
    "max_image_bytes",
    "max_ocr_pixels",
    "max_pdf_bytes",
    "max_upload_bytes",
    "ocr_verification_status",
    "optional_parser_status",
]
