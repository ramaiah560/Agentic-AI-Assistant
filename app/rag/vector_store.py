"""Hybrid vector stores (Local Persistent Dense+BM25 RRF and optional Pinecone)."""

from __future__ import annotations

import json
import math
import re
import threading
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from app.config.settings import Settings
from app.observability.logger import get_logger
from app.rag.chunker import DocumentChunk

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _rrf_fuse(
    dense_ranked: list[tuple[str, float]],
    bm25_ranked: list[tuple[str, float]],
    top_k: int,
    k_rrf: int = 60,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion combining dense cosine and sparse BM25 rankings."""
    scores: dict[str, float] = {}
    dense_map = dict(dense_ranked)
    bm25_map = dict(bm25_ranked)
    for rank, (cid, _) in enumerate(dense_ranked, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k_rrf + rank)
    for rank, (cid, _) in enumerate(bm25_ranked, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.15 / (k_rrf + rank)
    ordered = sorted(
        scores.items(),
        key=lambda item: (
            round(item[1], 8),
            bm25_map.get(item[0], 0.0),
            dense_map.get(item[0], 0.0),
        ),
        reverse=True,
    )
    return ordered[:top_k]


class BaseVectorStore(ABC):
    """Abstract interface for hybrid document chunk storage and retrieval."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Name of the vector store backend."""

    @abstractmethod
    def upsert(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> int:
        """Insert or replace chunks with their dense embeddings."""

    @abstractmethod
    def delete_document(self, doc_id: str) -> int:
        """Delete all chunks belonging to `doc_id` and return removed count."""

    @abstractmethod
    def search(
        self, query: str, query_vector: list[float], top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Perform hybrid dense + lexical retrieval and return scored chunk dicts."""

    @abstractmethod
    def list_documents(self) -> list[dict[str, Any]]:
        """Return summary metadata for every indexed document."""

    @abstractmethod
    def count_chunks(self) -> int:
        """Return total indexed chunk count."""


class LocalHybridVectorStore(BaseVectorStore):
    """Persistent JSON + NumPy hybrid vector store combining cosine similarity and BM25."""

    def __init__(self, persist_path: str = "data/vector_store.json") -> None:
        self._persist_path = persist_path
        self._is_memory = persist_path == ":memory:"
        self._lock = threading.RLock()
        self._records: dict[str, dict[str, Any]] = {}
        self._load()

    @property
    def backend_name(self) -> str:
        return "local"

    def _load(self) -> None:
        if self._is_memory:
            return
        path = Path(self._persist_path)
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._records = data
        except Exception as exc:
            logger.warning("Failed to load vector store from %s (%s).", path, exc)

    def _save(self) -> None:
        if self._is_memory:
            return
        path = Path(self._persist_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._records, ensure_ascii=False), encoding="utf-8")

    def upsert(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> int:
        with self._lock:
            for chunk, vec in zip(chunks, vectors, strict=True):
                self._records[chunk.chunk_id] = {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "source": chunk.source,
                    "chunk_index": chunk.chunk_index,
                    "heading": chunk.heading,
                    "content": chunk.content,
                    "metadata": chunk.metadata,
                    "vector": vec,
                }
            self._save()
        return len(chunks)

    def delete_document(self, doc_id: str) -> int:
        with self._lock:
            to_delete = [
                cid for cid, rec in self._records.items() if rec.get("doc_id") == doc_id
            ]
            for cid in to_delete:
                del self._records[cid]
            if to_delete:
                self._save()
            return len(to_delete)

    def _bm25_scores(self, query: str, records: list[dict[str, Any]]) -> list[tuple[str, float]]:
        q_tokens = _tokenize(query)
        if not q_tokens or not records:
            return []

        doc_tokens = [_tokenize(r["content"]) for r in records]
        n_docs = len(doc_tokens)
        avgdl = sum(len(t) for t in doc_tokens) / max(1, n_docs)

        df: Counter[str] = Counter()
        tfs: list[Counter[str]] = []
        for toks in doc_tokens:
            c = Counter(toks)
            tfs.append(c)
            for term in c.keys():
                df[term] += 1

        k1 = 1.5
        b = 0.75
        scored: list[tuple[str, float]] = []
        for rec, toks, tf in zip(records, doc_tokens, tfs):
            dl = len(toks)
            score = 0.0
            for qt in q_tokens:
                freq = tf.get(qt, 0)
                if freq == 0:
                    continue
                idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
                denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
                score += idf * ((freq * (k1 + 1.0)) / max(1e-9, denom))
            if score > 0.0:
                scored.append((rec["chunk_id"], score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def search(
        self, query: str, query_vector: list[float], top_k: int = 5
    ) -> list[dict[str, Any]]:
        with self._lock:
            if not self._records:
                return []
            records = list(self._records.values())

        q_arr = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm > 0.0:
            q_arr = q_arr / q_norm

        dense_ranked: list[tuple[str, float]] = []
        for rec in records:
            vec = rec.get("vector") or []
            if len(vec) != len(q_arr) or q_norm == 0.0:
                continue
            v_arr = np.asarray(vec, dtype=np.float32)
            v_norm = float(np.linalg.norm(v_arr))
            if v_norm > 0.0:
                sim = float(np.dot(q_arr, v_arr / v_norm))
                dense_ranked.append((rec["chunk_id"], sim))
        dense_ranked.sort(key=lambda item: item[1], reverse=True)

        bm25_ranked = self._bm25_scores(query, records)
        fused = _rrf_fuse(
            dense_ranked[: max(top_k * 4, 20)],
            bm25_ranked[: max(top_k * 4, 20)],
            top_k=top_k,
        )

        by_id = {r["chunk_id"]: r for r in records}
        dense_map = dict(dense_ranked)
        bm25_map = dict(bm25_ranked)
        hits: list[dict[str, Any]] = []
        for cid, rrf_score in fused:
            rec = by_id.get(cid)
            if rec is None:
                continue
            hits.append(
                {
                    "chunk_id": rec["chunk_id"],
                    "doc_id": rec["doc_id"],
                    "source": rec["source"],
                    "chunk_index": rec["chunk_index"],
                    "heading": rec.get("heading", ""),
                    "content": rec["content"],
                    "metadata": rec.get("metadata", {}),
                    "score": round(rrf_score, 5),
                    "dense_score": round(dense_map.get(cid, 0.0), 4),
                    "bm25_score": round(bm25_map.get(cid, 0.0), 4),
                }
            )
        return hits

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            grouped: dict[str, dict[str, Any]] = {}
            for rec in self._records.values():
                doc_id = rec["doc_id"]
                meta = rec.get("metadata") or {}
                entry = grouped.setdefault(
                    doc_id,
                    {
                        "doc_id": doc_id,
                        "source": rec["source"],
                        "file_type": meta.get("file_type", "txt"),
                        "sha256": meta.get("sha256", ""),
                        "chunk_count": 0,
                    },
                )
                entry["chunk_count"] += 1
            return sorted(grouped.values(), key=lambda d: d["source"].lower())

    def count_chunks(self) -> int:
        with self._lock:
            return len(self._records)


class PineconeHybridVectorStore(BaseVectorStore):
    """Pinecone cloud vector store backed by a local metadata/BM25 mirror for hybrid RRF."""

    def __init__(self, settings: Settings) -> None:
        from pinecone import Pinecone

        if not settings.is_pinecone_configured or settings.pinecone_api_key is None:
            raise ValueError("PINECONE_API_KEY is required for Pinecone vector store.")

        self._settings = settings
        self._pc = Pinecone(api_key=settings.pinecone_api_key.get_secret_value())
        self._index_name = settings.pinecone_index
        self._namespace = settings.pinecone_namespace
        self._local_mirror = LocalHybridVectorStore(
            persist_path=str(Path(settings.data_dir) / "pinecone_mirror.json")
        )
        self._index = self._pc.Index(self._index_name)

    @property
    def backend_name(self) -> str:
        return "pinecone"

    def upsert(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> int:
        payload = [
            {
                "id": chunk.chunk_id,
                "values": vec,
                "metadata": {
                    **chunk.metadata,
                    "content": chunk.content[:3000],
                },
            }
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]
        if payload:
            self._index.upsert(vectors=payload, namespace=self._namespace)
        return self._local_mirror.upsert(chunks, vectors)

    def delete_document(self, doc_id: str) -> int:
        try:
            self._index.delete(filter={"doc_id": {"$eq": doc_id}}, namespace=self._namespace)
        except Exception as exc:
            logger.warning("Pinecone delete warning for %s: %s", doc_id, exc)
        return self._local_mirror.delete_document(doc_id)

    def search(
        self, query: str, query_vector: list[float], top_k: int = 5
    ) -> list[dict[str, Any]]:
        try:
            res = self._index.query(
                vector=query_vector,
                top_k=max(top_k * 2, 10),
                include_metadata=True,
                namespace=self._namespace,
            )
            dense_hits: list[dict[str, Any]] = []
            for match in getattr(res, "matches", None) or []:
                meta = dict(getattr(match, "metadata", None) or {})
                dense_hits.append(
                    {
                        "chunk_id": match.id,
                        "doc_id": meta.get("doc_id", ""),
                        "source": meta.get("source", "pinecone"),
                        "chunk_index": int(meta.get("chunk_index", 0)),
                        "heading": meta.get("heading", ""),
                        "content": meta.get("content", ""),
                        "metadata": meta,
                        "score": round(float(getattr(match, "score", 0.0)), 4),
                    }
                )
            if dense_hits:
                return dense_hits[:top_k]
        except Exception as exc:
            logger.warning("Pinecone query failed (%s); falling back to local mirror.", exc)
        return self._local_mirror.search(query=query, query_vector=query_vector, top_k=top_k)

    def list_documents(self) -> list[dict[str, Any]]:
        return self._local_mirror.list_documents()

    def count_chunks(self) -> int:
        return self._local_mirror.count_chunks()


def create_vector_store(settings: Settings) -> BaseVectorStore:
    """Create the configured vector store backend, defaulting to local hybrid storage."""
    if settings.vector_store == "pinecone" and settings.is_pinecone_configured:
        try:
            return PineconeHybridVectorStore(settings=settings)
        except Exception as exc:
            logger.warning("Unable to initialize Pinecone (%s); using local vector store.", exc)
    persist_path = str(Path(settings.data_dir) / "vector_store.json")
    return LocalHybridVectorStore(persist_path=persist_path)
