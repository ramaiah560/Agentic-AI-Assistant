"""Abstract LLM client interface, shared response schemas, and provider exceptions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any, Literal

from pydantic import BaseModel, Field


class LLMError(Exception):
    """Base exception raised for LLM integration failures."""


class LLMConfigurationError(LLMError):
    """Raised when required LLM credentials or settings are missing or invalid."""


class LLMProviderError(LLMError):
    """Raised when an upstream LLM provider call fails."""


class LLMHealthStatus(BaseModel):
    """Structured health report for a configured LLM provider."""

    provider: str = Field(description="Logical provider identifier, e.g. 'groq' or 'gemini'.")
    configured: bool = Field(description="Whether non-empty credentials are present.")
    status: Literal["healthy", "not_configured", "unhealthy"]
    default_model: str = Field(description="Configured default model identifier.")
    reachable: bool | None = Field(
        default=None,
        description="Remote API reachability when live verification is requested.",
    )
    latency_ms: float | None = Field(
        default=None,
        ge=0.0,
        description="Round-trip latency in milliseconds for live connectivity checks.",
    )
    detail: str = Field(description="Human-readable non-secret diagnostic message.")


class ToolCall(BaseModel):
    """Normalized tool invocation emitted by any LLM provider."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMUsage(BaseModel):
    """Normalized token usage counters returned by an LLM call."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class LLMResponse(BaseModel):
    """Normalized response from any chat-completion or tool-calling LLM provider."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str | None = None
    model: str = ""
    provider: str = ""
    usage: LLMUsage = Field(default_factory=LLMUsage)
    fallback_used: bool = False
    raw_content: Any = Field(default=None, exclude=True)


class BaseLLMClient(ABC):
    """Contract implemented by all LLM provider wrappers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the provider identifier."""

    @property
    @abstractmethod
    def default_model(self) -> str:
        """Return the configured default model name."""

    @property
    def fast_model(self) -> str:
        """Return the lightweight model name used for routing/grading."""
        return self.default_model

    @property
    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if the provider client has valid local credentials."""

    @abstractmethod
    async def health_check(self, verify_remote: bool = False) -> LLMHealthStatus:
        """Report local configuration state and optionally verify live API connectivity."""

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Execute a chat completion (with optional tool calling) and return an LLMResponse."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement complete()."
        )

    async def stream_complete(
        self,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Stream incremental text chunks; defaults to yielding complete() output."""
        response = await self.complete(
            messages,
            system_prompt=system_prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if response.text:
            yield response.text

    @abstractmethod
    async def close(self) -> None:
        """Release underlying HTTP pools or SDK resources on shutdown."""
