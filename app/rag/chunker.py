"""Heading- and paragraph-aware text chunking for RAG retrieval."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from app.rag.loader import LoadedDocument

_HEADING_RE = re.compile(r"^(#{1,4}\s+.+|\[Page\s+\d+\])$", re.MULTILINE)


class DocumentChunk(BaseModel):
    """Single searchable text chunk with source and position metadata."""

    chunk_id: str
    doc_id: str
    source: str
    chunk_index: int
    heading: str = ""
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split text into `(heading, body)` sections when Markdown or Page headers appear."""
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [("", text)]

    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(("", preamble))

    for i, m in enumerate(matches):
        heading = m.group(0).lstrip("#").strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((heading, body))
    return sections


def _window_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            step = max(1, chunk_size - chunk_overlap)
            for idx in range(0, len(para), step):
                piece = para[idx : idx + chunk_size].strip()
                if piece:
                    chunks.append(piece)
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
                overlap_tail = current[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
                current = f"{overlap_tail}\n\n{para}".strip() if overlap_tail else para
                if len(current) > chunk_size:
                    current = para
            else:
                current = para

    if current:
        chunks.append(current)
    return chunks


def chunk_document(
    doc: LoadedDocument,
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Split a LoadedDocument into overlapping chunks preserving section headings."""
    sections = _split_sections(doc.content)
    chunks: list[DocumentChunk] = []
    idx = 0

    for heading, body in sections:
        pieces = _window_text(body, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for piece in pieces:
            prefix = f"{heading}\n" if heading and not piece.startswith(heading) else ""
            full_text = f"{prefix}{piece}".strip()
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.doc_id}:{idx}",
                    doc_id=doc.doc_id,
                    source=doc.source,
                    chunk_index=idx,
                    heading=heading,
                    content=full_text,
                    metadata={
                        "doc_id": doc.doc_id,
                        "source": doc.source,
                        "chunk_index": idx,
                        "heading": heading,
                        "file_type": doc.file_type,
                        "sha256": doc.sha256,
                    },
                )
            )
            idx += 1

    return chunks
