"""Embeddings abstraction with Gemini free-tier embeddings and offline local fallback."""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

import numpy as np
from google import genai
from google.genai import types as genai_types

from app.config.settings import Settings
from app.observability.logger import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


class BaseEmbedder(ABC):
    """Contract implemented by text embedding providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier for the active embedding backend."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimensionality produced by this embedder."""

    @abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document passages."""

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        vectors = await self.embed_texts([query])
        return vectors[0] if vectors else [0.0] * self.dimension


class LocalHashEmbedder(BaseEmbedder):
    """Zero-API-key deterministic feature-hashing dense embedder (signed n-gram projection)."""

    def __init__(self, dimension: int = 384) -> None:
        self._dimension = dimension

    @property
    def provider_name(self) -> str:
        return "local-hash"

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self._dimension, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec.tolist()

        features: list[tuple[str, float]] = [(tok, 2.0) for tok in tokens]
        for i in range(len(tokens) - 1):
            features.append((f"{tokens[i]}_{tokens[i + 1]}", 1.0))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]


class GeminiEmbedder(BaseEmbedder):
    """Gemini `gemini-embedding-001` embedder with automatic fallback to local hashing."""

    def __init__(
        self,
        settings: Settings,
        fallback: BaseEmbedder | None = None,
        client: genai.Client | None = None,
    ) -> None:
        self._settings = settings
        self._dimension = settings.embedding_dimension
        self._fallback = fallback or LocalHashEmbedder(dimension=self._dimension)
        self._client = client
        if self._client is None and settings.resolved_gemini_api_key is not None:
            self._client = genai.Client(
                api_key=settings.resolved_gemini_api_key.get_secret_value(),
                http_options=genai_types.HttpOptions(
                    timeout=max(1, int(settings.llm_timeout_seconds * 1000))
                ),
            )

    @property
    def provider_name(self) -> str:
        return "gemini" if self._client is not None else self._fallback.provider_name

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._client is None:
            return await self._fallback.embed_texts(texts)

        try:
            vectors: list[list[float]] = []
            # Batch in groups of 32 to respect free-tier payload limits.
            for start in range(0, len(texts), 32):
                batch = texts[start : start + 32]
                response = await self._client.aio.models.embed_content(
                    model=self._settings.gemini_embedding_model,
                    contents=batch,
                    config=genai_types.EmbedContentConfig(
                        output_dimensionality=self._dimension
                    ),
                )
                for emb in response.embeddings or []:
                    arr = np.asarray(emb.values or [], dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    if norm > 0.0:
                        arr /= norm
                    vectors.append(arr.tolist())
            if len(vectors) == len(texts):
                return vectors
        except Exception as exc:
            logger.warning(
                "Gemini embed_content failed (%s); falling back to local embeddings.",
                type(exc).__name__,
            )
        return await self._fallback.embed_texts(texts)


def create_embedder(settings: Settings) -> BaseEmbedder:
    """Create the configured text embedder (defaulting to Gemini + local fallback)."""
    local = LocalHashEmbedder(dimension=settings.embedding_dimension)
    mode = settings.embedding_provider
    if mode == "local":
        return local
    if mode in {"auto", "gemini"} and settings.is_gemini_configured:
        return GeminiEmbedder(settings=settings, fallback=local)
    return local
