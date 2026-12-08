"""Groq open-weights LLM client built on the OpenAI-compatible AsyncOpenAI SDK."""

from __future__ import annotations

import time

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    RateLimitError,
)

from app.config.settings import Settings
from app.llm.base import LLMConfigurationError, LLMHealthStatus
from app.llm.openai_client import OpenAIClient
from app.observability.logger import get_logger

logger = get_logger(__name__)


class GroqClient(OpenAIClient):
    """Client for Groq-hosted open-source models (GPT-OSS, Qwen, Llama)."""

    @staticmethod
    def _build_client(settings: Settings) -> AsyncOpenAI | None:
        if not settings.is_groq_configured or settings.groq_api_key is None:
            return None
        return AsyncOpenAI(
            api_key=settings.groq_api_key.get_secret_value(),
            base_url=settings.groq_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    @property
    def provider_name(self) -> str:
        return "groq"

    @property
    def default_model(self) -> str:
        return self._settings.groq_default_model

    @property
    def fast_model(self) -> str:
        return self._settings.groq_fast_model

    @property
    def is_configured(self) -> bool:
        return self._injected_client is not None or self._settings.is_groq_configured

    def get_sdk_client(self) -> AsyncOpenAI:
        if self._client is None:
            raise LLMConfigurationError(
                "Groq API key is not configured. Set GROQ_API_KEY in your environment."
            )
        return self._client

    async def health_check(self, verify_remote: bool = False) -> LLMHealthStatus:
        """Check local Groq config and optionally list models to verify connectivity."""
        if not self.is_configured or self._client is None:
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=False,
                status="not_configured",
                default_model=self.default_model,
                reachable=None,
                detail="GROQ_API_KEY is not configured.",
            )

        if not verify_remote:
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=True,
                status="healthy",
                default_model=self.default_model,
                reachable=None,
                detail="Groq client configured (open-weights models); remote probe skipped.",
            )

        started = time.perf_counter()
        try:
            # Groq model IDs contain '/' (e.g. openai/gpt-oss-120b), so list() avoids 404 on retrieve().
            models = await self._client.models.list()
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            available_ids = {m.id for m in (models.data or [])}
            if available_ids and self.default_model not in available_ids:
                return LLMHealthStatus(
                    provider=self.provider_name,
                    configured=True,
                    status="unhealthy",
                    default_model=self.default_model,
                    reachable=True,
                    latency_ms=elapsed_ms,
                    detail=f"Groq reachable, but configured model '{self.default_model}' was not listed.",
                )
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=True,
                status="healthy",
                default_model=self.default_model,
                reachable=True,
                latency_ms=elapsed_ms,
                detail="Groq API reachable and open-weights model verified.",
            )
        except AuthenticationError:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=True,
                status="unhealthy",
                default_model=self.default_model,
                reachable=False,
                latency_ms=elapsed_ms,
                detail="Groq authentication failed; verify GROQ_API_KEY.",
            )
        except (APITimeoutError, APIConnectionError, RateLimitError, APIStatusError) as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning("Groq readiness check failed (%s).", type(exc).__name__)
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=True,
                status="unhealthy",
                default_model=self.default_model,
                reachable=False,
                latency_ms=elapsed_ms,
                detail=f"Groq readiness probe failed ({type(exc).__name__}).",
            )
