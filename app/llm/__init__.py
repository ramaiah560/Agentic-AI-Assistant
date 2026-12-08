"""LLM abstraction layer, provider clients, and provider factory."""

from app.config.settings import Settings
from app.llm.base import (
    BaseLLMClient,
    LLMConfigurationError,
    LLMError,
    LLMHealthStatus,
    LLMProviderError,
    LLMResponse,
    LLMUsage,
    ToolCall,
)
from app.llm.fallback_client import FallbackLLMClient
from app.llm.gemini_client import GeminiClient
from app.llm.groq_client import GroqClient
from app.llm.openai_client import OpenAIClient


def _build_provider_client(provider: str, settings: Settings) -> BaseLLMClient:
    if provider == "groq":
        return GroqClient(settings=settings)
    if provider == "gemini":
        return GeminiClient(settings=settings)
    if provider == "openai":
        return OpenAIClient(settings=settings)
    raise LLMConfigurationError(f"Unsupported LLM provider: {provider}")


def create_llm_client(settings: Settings, with_fallback: bool = False) -> BaseLLMClient:
    """Instantiate the configured LLM provider client (with optional automatic fallback)."""
    primary_name = settings.resolved_llm_provider
    primary = _build_provider_client(primary_name, settings)

    if not with_fallback or not settings.llm_fallback_enabled:
        return primary

    fallback_name = settings.llm_fallback_provider
    if fallback_name == primary_name:
        if primary_name == "groq" and settings.is_gemini_configured:
            fallback_name = "gemini"
        elif primary_name == "gemini" and settings.is_groq_configured:
            fallback_name = "groq"
        else:
            return primary

    fallback = _build_provider_client(fallback_name, settings)
    if not fallback.is_configured:
        return primary
    return FallbackLLMClient(primary=primary, fallback=fallback)


def create_resilient_llm_client(settings: Settings) -> BaseLLMClient:
    """Instantiate the primary LLM client wrapped with configured fallback."""
    return create_llm_client(settings=settings, with_fallback=True)


__all__ = [
    "BaseLLMClient",
    "FallbackLLMClient",
    "GeminiClient",
    "GroqClient",
    "LLMConfigurationError",
    "LLMError",
    "LLMHealthStatus",
    "LLMProviderError",
    "LLMResponse",
    "LLMUsage",
    "OpenAIClient",
    "ToolCall",
    "create_llm_client",
    "create_resilient_llm_client",
]
