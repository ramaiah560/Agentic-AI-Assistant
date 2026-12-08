"""Document loading and text extraction across TXT, MD, PDF, DOCX, HTML, CSV, and JSON."""

from __future__ import annotations

import hashlib
import html
import io
import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from pydantic import BaseModel, Field
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = frozenset(
    {".txt", ".md", ".markdown", ".pdf", ".docx", ".html", ".htm", ".csv", ".json"}
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


class LoadedDocument(BaseModel):
    """Normalized document extracted from disk or upload bytes."""

    doc_id: str
    source: str
    content: str
    sha256: str
    file_type: str
    page_count: int = Field(default=1, ge=1)


def compute_sha256(data: bytes) -> str:
    """Return hex SHA-256 digest for content deduplication."""
    return hashlib.sha256(data).hexdigest()


def _extract_pdf(data: bytes) -> tuple[str, int]:
    reader = PdfReader(io.BytesIO(data))
    pages: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"[Page {idx}]\n{text}")
    return "\n\n".join(pages), max(1, len(reader.pages))


def _extract_docx(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if "word/document.xml" not in archive.namelist():
            return ""
        xml_bytes = archive.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for p_elem in root.iter():
        if p_elem.tag.endswith("}p"):
            texts = [t.text for t in p_elem.iter() if t.tag.endswith("}t") and t.text]
            joined = "".join(texts).strip()
            if joined:
                paragraphs.append(joined)
    return "\n\n".join(paragraphs)


def _extract_html(text: str) -> str:
    no_scripts = _SCRIPT_STYLE_RE.sub(" ", text)
    stripped = _HTML_TAG_RE.sub("\n", no_scripts)
    unescaped = html.unescape(stripped)
    lines = [line.strip() for line in unescaped.splitlines() if line.strip()]
    return "\n".join(lines)


def _extract_json(text: str) -> str:
    try:
        parsed = json.loads(text)
        return json.dumps(parsed, indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        return text


def load_document_bytes(filename: str, data: bytes) -> LoadedDocument:
    """Extract normalized text and metadata from uploaded bytes."""
    clean_name = Path(filename).name
    suffix = Path(clean_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    sha = compute_sha256(data)
    doc_id = hashlib.sha1(clean_name.encode("utf-8")).hexdigest()[:12]
    page_count = 1

    if suffix == ".pdf":
        text, page_count = _extract_pdf(data)
    elif suffix == ".docx":
        text = _extract_docx(data)
    else:
        decoded = data.decode("utf-8", errors="replace")
        if suffix in {".html", ".htm"}:
            text = _extract_html(decoded)
        elif suffix == ".json":
            text = _extract_json(decoded)
        else:
            text = decoded

    normalized = _MULTI_NEWLINE_RE.sub("\n\n", text.replace("\r\n", "\n")).strip()
    if not normalized:
        raise ValueError(f"No readable text extracted from '{clean_name}'.")

    return LoadedDocument(
        doc_id=doc_id,
        source=clean_name,
        content=normalized,
        sha256=sha,
        file_type=suffix.lstrip("."),
        page_count=page_count,
    )


def load_document_file(path: Path) -> LoadedDocument:
    """Read and extract a document from a local filesystem path."""
    return load_document_bytes(path.name, path.read_bytes())
