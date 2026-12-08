"""Unit tests for document loading, chunking, hybrid RRF search, and RAGService."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config.settings import Settings
from app.rag import (
    LocalHashEmbedder,
    LocalHybridVectorStore,
    RAGService,
    chunk_document,
    load_document_bytes,
)


def test_loader_and_heading_chunker() -> None:
    md_bytes = (
        b"# Deployment Policy\n"
        b"All production deployments require automated test passes and health checks.\n\n"
        b"# Support SLA\n"
        b"Critical production incidents have a 4-hour SLA response target.\n"
    )
    doc = load_document_bytes("policy.md", md_bytes)
    assert doc.file_type == "md"
    assert "Deployment Policy" in doc.content

    chunks = chunk_document(doc, chunk_size=120, chunk_overlap=20)
    assert len(chunks) >= 2
    assert any(c.heading == "Support SLA" for c in chunks)


@pytest.mark.asyncio
async def test_rag_service_incremental_ingest_search_and_delete(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        embedding_provider="local",
        vector_store="local",
        data_dir=str(tmp_path),
        knowledge_dir=str(tmp_path / "knowledge"),
        sqlite_db_path=":memory:",
    )
    embedder = LocalHashEmbedder(dimension=128)
    store = LocalHybridVectorStore(persist_path=str(tmp_path / "vec.json"))
    rag = RAGService(settings=settings, embedder=embedder, vector_store=store)

    r1 = await rag.ingest_text(
        "refund_policy.md",
        "# Refund Policy\nCustomers may request a full refund within 30 days of purchase.",
    )
    assert r1["status"] == "indexed"
    assert r1["chunks"] >= 1

    # Re-ingesting identical content skips redundant embedding.
    r2 = await rag.ingest_text(
        "refund_policy.md",
        "# Refund Policy\nCustomers may request a full refund within 30 days of purchase.",
    )
    assert r2["status"] == "unchanged"

    await rag.ingest_text(
        "shipping.md",
        "# Shipping Guide\nExpress shipping takes 2 business days across all regions.",
    )

    hits = await rag.retrieve("What is the refund window in days?", top_k=2)
    assert len(hits) >= 1
    assert hits[0]["source"] == "refund_policy.md"
    assert "30 days" in hits[0]["content"]

    docs = rag.list_documents()
    assert len(docs) == 2

    removed = rag.delete_document(r1["doc_id"])
    assert removed >= 1
    assert len(rag.list_documents()) == 1
