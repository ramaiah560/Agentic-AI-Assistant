"""Resilient LLM wrapper that transparently falls back to a secondary provider."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from app.llm.base import BaseLLMClient, LLMHealthStatus, LLMResponse
from app.observability.logger import get_logger

logger = get_logger(__name__)


class FallbackLLMClient(BaseLLMClient):
    """Wraps a primary LLM client with automatic fallback to a secondary client."""

    def __init__(self, primary: BaseLLMClient, fallback: BaseLLMClient | None = None) -> None:
        self.primary = primary
        self.fallback = fallback

    @property
    def provider_name(self) -> str:
        return self.primary.provider_name

    @property
    def default_model(self) -> str:
        return self.primary.default_model

    @property
    def fast_model(self) -> str:
        return self.primary.fast_model

    @property
    def is_configured(self) -> bool:
        return self.primary.is_configured or (
            self.fallback is not None and self.fallback.is_configured
        )

    def _map_fallback_model(self, requested_model: str | None, use_fast: bool = False) -> str | None:
        if self.fallback is None:
            return None
        if requested_model and requested_model == self.primary.fast_model:
            return self.fallback.fast_model
        if use_fast:
            return self.fallback.fast_model
        return self.fallback.default_model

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
        if self.primary.is_configured:
            try:
                return await self.primary.complete(
                    messages,
                    system_prompt=system_prompt,
                    tools=tools,
                    tool_choice=tool_choice,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                )
            except Exception as exc:
                if self.fallback is None or not self.fallback.is_configured:
                    raise
                logger.warning(
                    "Primary LLM (%s) failed (%s: %s); falling back to %s.",
                    self.primary.provider_name,
                    type(exc).__name__,
                    exc,
                    self.fallback.provider_name,
                )

        if self.fallback is not None and self.fallback.is_configured:
            fb_model = self._map_fallback_model(model)
            response = await self.fallback.complete(
                messages,
                system_prompt=system_prompt,
                tools=tools,
                tool_choice=tool_choice,
                model=fb_model,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )
            response.fallback_used = True
            return response

        return await self.primary.complete(
            messages,
            system_prompt=system_prompt,
            tools=tools,
            tool_choice=tool_choice,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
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
        if self.primary.is_configured:
            emitted = False
            try:
                async for chunk in self.primary.stream_complete(
                    messages,
                    system_prompt=system_prompt,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                ):
                    emitted = True
                    yield chunk
                return
            except Exception as exc:
                if emitted or self.fallback is None or not self.fallback.is_configured:
                    raise
                logger.warning(
                    "Primary LLM stream (%s) failed (%s); falling back to %s.",
                    self.primary.provider_name,
                    type(exc).__name__,
                    self.fallback.provider_name,
                )

        if self.fallback is not None and self.fallback.is_configured:
            fb_model = self._map_fallback_model(model)
            async for chunk in self.fallback.stream_complete(
                messages,
                system_prompt=system_prompt,
                model=fb_model,
                temperature=temperature,
                max_tokens=max_tokens,
            ):
                yield chunk
            return

        async for chunk in self.primary.stream_complete(
            messages,
            system_prompt=system_prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            yield chunk

    async def health_check(self, verify_remote: bool = False) -> LLMHealthStatus:
        status = await self.primary.health_check(verify_remote=verify_remote)
        if status.status == "healthy":
            if self.fallback is not None and self.fallback.is_configured:
                status.detail = (
                    f"{status.detail} (fallback ready: {self.fallback.provider_name})"
                )
            return status

        if self.fallback is not None and self.fallback.is_configured:
            fb_status = await self.fallback.health_check(verify_remote=verify_remote)
            if fb_status.status == "healthy":
                fb_status.detail = (
                    f"Primary '{self.primary.provider_name}' unavailable; "
                    f"using fallback '{self.fallback.provider_name}'."
                )
                return fb_status
        return status

    async def close(self) -> None:
        await self.primary.close()
        if self.fallback is not None:
            await self.fallback.close()
