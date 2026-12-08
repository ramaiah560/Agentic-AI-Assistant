"""Multi-document RAG module (loading, chunking, embeddings, hybrid vector retrieval)."""

from app.rag.chunker import DocumentChunk, chunk_document
from app.rag.embeddings import BaseEmbedder, GeminiEmbedder, LocalHashEmbedder, create_embedder
from app.rag.loader import SUPPORTED_EXTENSIONS, LoadedDocument, load_document_bytes, load_document_file
from app.rag.service import RAGService
from app.rag.vector_store import (
    BaseVectorStore,
    LocalHybridVectorStore,
    PineconeHybridVectorStore,
    create_vector_store,
)

__all__ = [
    "BaseEmbedder",
    "BaseVectorStore",
    "DocumentChunk",
    "GeminiEmbedder",
    "LoadedDocument",
    "LocalHashEmbedder",
    "LocalHybridVectorStore",
    "PineconeHybridVectorStore",
    "RAGService",
    "SUPPORTED_EXTENSIONS",
    "chunk_document",
    "create_embedder",
    "create_vector_store",
    "load_document_bytes",
    "load_document_file",
]
