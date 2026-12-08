"""High-level RAG service handling incremental document ingestion and hybrid retrieval."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from app.config.settings import Settings
from app.observability.logger import get_logger
from app.rag.chunker import chunk_document
from app.rag.embeddings import BaseEmbedder, create_embedder
from app.rag.loader import (
    SUPPORTED_EXTENSIONS,
    LoadedDocument,
    load_document_bytes,
    load_document_file,
)
from app.rag.vector_store import BaseVectorStore, create_vector_store

logger = get_logger(__name__)


class RAGService:
    """Orchestrates document parsing, chunking, embedding, indexing, and retrieval."""

    def __init__(
        self,
        settings: Settings,
        embedder: BaseEmbedder | None = None,
        vector_store: BaseVectorStore | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder or create_embedder(settings)
        self.vector_store = vector_store or create_vector_store(settings)

    async def _index_document(self, doc: LoadedDocument, force: bool = False) -> dict[str, Any]:
        existing = {d["doc_id"]: d for d in self.vector_store.list_documents()}
        prev = existing.get(doc.doc_id)
        if prev and not force and prev.get("sha256") == doc.sha256:
            return {
                "doc_id": doc.doc_id,
                "source": doc.source,
                "status": "unchanged",
                "chunks": prev.get("chunk_count", 0),
            }

        if prev:
            self.vector_store.delete_document(doc.doc_id)

        chunks = chunk_document(
            doc,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        vectors = await self.embedder.embed_texts([c.content for c in chunks])
        await asyncio.to_thread(self.vector_store.upsert, chunks, vectors)
        return {
            "doc_id": doc.doc_id,
            "source": doc.source,
            "status": "indexed",
            "chunks": len(chunks),
            "pages": doc.page_count,
        }

    async def ingest_bytes(
        self, filename: str, data: bytes, *, save_to_knowledge_dir: bool = True
    ) -> dict[str, Any]:
        """Parse and index an uploaded document from raw bytes."""
        doc = load_document_bytes(filename, data)
        if save_to_knowledge_dir:
            kdir = Path(self.settings.knowledge_dir)
            kdir.mkdir(parents=True, exist_ok=True)
            (kdir / Path(filename).name).write_bytes(data)
        return await self._index_document(doc)

    async def ingest_text(self, title: str, content: str) -> dict[str, Any]:
        """Ingest raw text or markdown notes directly into the knowledge base."""
        safe_name = Path(title).name or "note.md"
        if Path(safe_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            safe_name = f"{safe_name}.md"
        return await self.ingest_bytes(safe_name, content.encode("utf-8"))

    async def ingest_file(self, path: Path, force: bool = False) -> dict[str, Any]:
        """Parse and index a single file from disk."""
        doc = load_document_file(path)
        return await self._index_document(doc, force=force)

    async def ingest_directory(
        self, directory: Path | None = None, force: bool = False
    ) -> dict[str, Any]:
        """Incrementally ingest all supported documents inside a directory."""
        target = directory or Path(self.settings.knowledge_dir)
        if not target.exists():
            return {"indexed": 0, "unchanged": 0, "documents": []}

        results: list[dict[str, Any]] = []
        for path in sorted(target.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                try:
                    res = await self.ingest_file(path, force=force)
                    results.append(res)
                except Exception as exc:
                    logger.warning("Skipping %s during ingestion: %s", path.name, exc)
                    results.append(
                        {"source": path.name, "status": "error", "error": str(exc)}
                    )

        return {
            "indexed": sum(1 for r in results if r.get("status") == "indexed"),
            "unchanged": sum(1 for r in results if r.get("status") == "unchanged"),
            "errors": sum(1 for r in results if r.get("status") == "error"),
            "documents": results,
        }

    async def retrieve(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Retrieve the top-k relevant document chunks using hybrid dense + BM25 search."""
        cleaned = query.strip()
        if not cleaned or self.vector_store.count_chunks() == 0:
            return []
        k = top_k or self.settings.rag_top_k
        q_vec = await self.embedder.embed_query(cleaned)
        return await asyncio.to_thread(self.vector_store.search, cleaned, q_vec, k)

    def list_documents(self) -> list[dict[str, Any]]:
        return self.vector_store.list_documents()

    def delete_document(self, doc_id: str) -> int:
        return self.vector_store.delete_document(doc_id)

    def stats(self) -> dict[str, Any]:
        docs = self.vector_store.list_documents()
        return {
            "vector_store": self.vector_store.backend_name,
            "embedder": self.embedder.provider_name,
            "document_count": len(docs),
            "chunk_count": self.vector_store.count_chunks(),
        }
