"""OpenAI / OpenAI-compatible API client wrapper with lifecycle management."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    OpenAIError,
    RateLimitError,
)

from app.config.settings import Settings
from app.llm.base import (
    BaseLLMClient,
    LLMConfigurationError,
    LLMHealthStatus,
    LLMProviderError,
    LLMResponse,
    LLMUsage,
    ToolCall,
)
from app.observability.logger import get_logger

logger = get_logger(__name__)


def _parse_tool_arguments(raw: Any) -> dict[str, Any]:
    """Parse JSON tool arguments safely into a dictionary."""
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"_raw": raw}
    return {}


def _to_openai_messages(
    messages: list[dict[str, Any]],
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Convert canonical chat/tool messages into OpenAI chat completions format."""
    converted: list[dict[str, Any]] = []
    if system_prompt:
        converted.append({"role": "system", "content": system_prompt})

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        tool_calls = msg.get("tool_calls") or []

        if role == "assistant" and tool_calls:
            oai_calls = [
                {
                    "id": tc.get("id") or f"call_{idx}",
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc.get("arguments") or {}, ensure_ascii=False),
                    },
                }
                for idx, tc in enumerate(tool_calls)
            ]
            converted.append(
                {
                    "role": "assistant",
                    "content": content if content else None,
                    "tool_calls": oai_calls,
                }
            )
        elif role == "tool":
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.get("tool_call_id", ""),
                    "content": str(content),
                }
            )
        else:
            converted.append({"role": role, "content": str(content)})
    return converted


def _to_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert canonical tool specs into OpenAI function-calling schema."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("parameters") or {"type": "object", "properties": {}},
            },
        }
        for tool in tools
    ]


class OpenAIClient(BaseLLMClient):
    """Production wrapper around `openai.AsyncOpenAI` driven by `Settings`."""

    def __init__(
        self,
        settings: Settings,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._settings = settings
        self._injected_client = client
        self._client: AsyncOpenAI | None = client or self._build_client(settings)

    @staticmethod
    def _build_client(settings: Settings) -> AsyncOpenAI | None:
        if settings.is_openai_configured and settings.openai_api_key is not None:
            api_key = settings.openai_api_key.get_secret_value()
        elif settings.openai_base_url:
            # Local OpenAI-compatible runtimes (Ollama, vLLM) do not require a real key.
            api_key = "not-required"
        else:
            return None

        return AsyncOpenAI(
            api_key=api_key,
            base_url=settings.openai_base_url,
            organization=settings.openai_organization,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def default_model(self) -> str:
        return self._settings.openai_default_model

    @property
    def is_configured(self) -> bool:
        return (
            self._injected_client is not None
            or self._settings.is_openai_configured
            or bool(self._settings.openai_base_url)
        )

    def get_sdk_client(self) -> AsyncOpenAI:
        """Return the active `AsyncOpenAI` instance or fail clearly if unconfigured."""
        if self._client is None:
            raise LLMConfigurationError(
                "OpenAI API key is not configured. Set OPENAI_API_KEY in your environment."
            )
        return self._client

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
        client = self.get_sdk_client()
        resolved_model = model or self.default_model
        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "messages": _to_openai_messages(messages, system_prompt=system_prompt),
            "temperature": self._settings.llm_temperature if temperature is None else temperature,
            "max_tokens": self._settings.llm_max_tokens if max_tokens is None else max_tokens,
        }
        if tools:
            kwargs["tools"] = _to_openai_tools(tools)
            if isinstance(tool_choice, str) and tool_choice in {"auto", "none", "required"}:
                kwargs["tool_choice"] = tool_choice
            elif isinstance(tool_choice, dict) and tool_choice.get("name"):
                kwargs["tool_choice"] = {
                    "type": "function",
                    "function": {"name": tool_choice["name"]},
                }
            else:
                kwargs["tool_choice"] = "auto"
        elif json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            resp = await client.chat.completions.create(**kwargs)
        except OpenAIError as exc:
            raise LLMProviderError(f"{self.provider_name} completion failed: {exc}") from exc

        choice = resp.choices[0]
        message = choice.message
        parsed_calls = [
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=_parse_tool_arguments(tc.function.arguments),
            )
            for tc in (getattr(message, "tool_calls", None) or [])
        ]
        usage_obj = getattr(resp, "usage", None)
        usage = LLMUsage(
            prompt_tokens=getattr(usage_obj, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage_obj, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage_obj, "total_tokens", 0) or 0,
        )
        return LLMResponse(
            text=(getattr(message, "content", None) or "").strip(),
            tool_calls=parsed_calls,
            finish_reason=getattr(choice, "finish_reason", None),
            model=getattr(resp, "model", None) or resolved_model,
            provider=self.provider_name,
            usage=usage,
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
        client = self.get_sdk_client()
        resolved_model = model or self.default_model
        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "messages": _to_openai_messages(messages, system_prompt=system_prompt),
            "temperature": self._settings.llm_temperature if temperature is None else temperature,
            "max_tokens": self._settings.llm_max_tokens if max_tokens is None else max_tokens,
            "stream": True,
        }
        try:
            stream = await client.chat.completions.create(**kwargs)
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = getattr(chunk.choices[0], "delta", None)
                text_piece = getattr(delta, "content", None) if delta else None
                if text_piece:
                    yield text_piece
        except OpenAIError as exc:
            raise LLMProviderError(f"{self.provider_name} streaming failed: {exc}") from exc

    async def health_check(self, verify_remote: bool = False) -> LLMHealthStatus:
        """Check local OpenAI configuration and optionally probe `models.retrieve`."""
        if not self.is_configured or self._client is None:
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=False,
                status="not_configured",
                default_model=self.default_model,
                reachable=None,
                detail="OPENAI_API_KEY is not configured.",
            )

        if not verify_remote:
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=True,
                status="healthy",
                default_model=self.default_model,
                reachable=None,
                detail="OpenAI client configured; remote probe skipped.",
            )

        started = time.perf_counter()
        try:
            await self._client.models.retrieve(self.default_model)
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=True,
                status="healthy",
                default_model=self.default_model,
                reachable=True,
                latency_ms=elapsed_ms,
                detail="OpenAI API reachable and default model verified.",
            )
        except AuthenticationError:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning("OpenAI readiness check failed authentication.")
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=True,
                status="unhealthy",
                default_model=self.default_model,
                reachable=False,
                latency_ms=elapsed_ms,
                detail="OpenAI authentication failed; verify OPENAI_API_KEY.",
            )
        except APITimeoutError:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning("OpenAI readiness check timed out after %.2f ms.", elapsed_ms)
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=True,
                status="unhealthy",
                default_model=self.default_model,
                reachable=False,
                latency_ms=elapsed_ms,
                detail="OpenAI API request timed out.",
            )
        except APIConnectionError:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning("OpenAI readiness check could not connect to API endpoint.")
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=True,
                status="unhealthy",
                default_model=self.default_model,
                reachable=False,
                latency_ms=elapsed_ms,
                detail="Unable to connect to OpenAI API endpoint.",
            )
        except RateLimitError:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning("OpenAI readiness check hit rate limit.")
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=True,
                status="unhealthy",
                default_model=self.default_model,
                reachable=False,
                latency_ms=elapsed_ms,
                detail="OpenAI API rate limit reached during readiness check.",
            )
        except APIStatusError as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning(
                "OpenAI readiness check returned API status %s.", exc.status_code
            )
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=True,
                status="unhealthy",
                default_model=self.default_model,
                reachable=False,
                latency_ms=elapsed_ms,
                detail=f"OpenAI API returned HTTP {exc.status_code}.",
            )

    async def close(self) -> None:
        """Close the underlying async HTTP client when owned by this wrapper."""
        if self._client is not None and self._injected_client is None:
            await self._client.close()
            logger.info("%s client resources closed.", self.provider_name)
