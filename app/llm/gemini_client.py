"""Google Gemini & Open-Weights Gemma API client wrapper via `google-genai`."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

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


def _to_gemini_contents(
    messages: list[dict[str, Any]],
    inline_system_prompt: str | None = None,
) -> list[genai_types.Content]:
    """Convert canonical messages into `google.genai.types.Content` objects."""
    contents: list[genai_types.Content] = []
    call_name_by_id: dict[str, str] = {}
    system_prepended = False

    for msg in messages:
        role = msg.get("role", "user")
        content_val = msg.get("content", "")
        tool_calls = msg.get("tool_calls") or []

        if role == "assistant":
            raw_content = msg.get("raw_content")
            if isinstance(raw_content, genai_types.Content):
                for tc in tool_calls:
                    if tc.get("id") and tc.get("name"):
                        call_name_by_id[tc["id"]] = tc["name"]
                contents.append(raw_content)
                continue

            parts: list[genai_types.Part] = []
            if content_val:
                parts.append(genai_types.Part.from_text(text=str(content_val)))
            for tc in tool_calls:
                name = tc.get("name", "")
                if tc.get("id") and name:
                    call_name_by_id[tc["id"]] = name
                parts.append(
                    genai_types.Part.from_function_call(
                        name=name,
                        args=tc.get("arguments") or {},
                    )
                )
            if parts:
                contents.append(genai_types.Content(role="model", parts=parts))
        elif role == "tool":
            call_id = msg.get("tool_call_id", "")
            tool_name = msg.get("name") or call_name_by_id.get(call_id, "tool")
            part = genai_types.Part.from_function_response(
                name=tool_name,
                response={"result": str(content_val)},
            )
            if contents and contents[-1].role == "tool":
                assert contents[-1].parts is not None
                contents[-1].parts.append(part)
            else:
                contents.append(genai_types.Content(role="tool", parts=[part]))
        else:
            text = str(content_val)
            if inline_system_prompt and not system_prepended:
                text = f"{inline_system_prompt}\n\n{text}"
                system_prepended = True
            contents.append(
                genai_types.Content(
                    role="user",
                    parts=[genai_types.Part.from_text(text=text)],
                )
            )

    if inline_system_prompt and not system_prepended:
        contents.insert(
            0,
            genai_types.Content(
                role="user",
                parts=[genai_types.Part.from_text(text=inline_system_prompt)],
            ),
        )
    return contents


def _to_gemini_tools(tools: list[dict[str, Any]]) -> list[genai_types.Tool]:
    """Convert canonical tool specs into Gemini FunctionDeclaration tools."""
    declarations = [
        genai_types.FunctionDeclaration(
            name=tool["name"],
            description=tool.get("description", ""),
            parameters_json_schema=tool.get("parameters") or {"type": "object", "properties": {}},
        )
        for tool in tools
    ]
    return [genai_types.Tool(function_declarations=declarations)]


class GeminiClient(BaseLLMClient):
    """Production wrapper around `google.genai.Client` driven by `Settings`."""

    def __init__(
        self,
        settings: Settings,
        client: genai.Client | None = None,
    ) -> None:
        self._settings = settings
        self._injected_client = client
        self._client: genai.Client | None = client or self._build_client(settings)

    @staticmethod
    def _build_client(settings: Settings) -> genai.Client | None:
        api_key = settings.resolved_gemini_api_key
        if api_key is None:
            return None

        timeout_ms = max(1, int(settings.llm_timeout_seconds * 1000))
        http_options = genai_types.HttpOptions(
            timeout=timeout_ms,
            api_version=settings.gemini_api_version,
        )
        return genai.Client(
            api_key=api_key.get_secret_value(),
            http_options=http_options,
        )

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def default_model(self) -> str:
        return self._settings.gemini_default_model

    @property
    def fast_model(self) -> str:
        return self._settings.gemini_fast_model

    @property
    def is_configured(self) -> bool:
        return self._injected_client is not None or self._settings.is_gemini_configured

    def get_sdk_client(self) -> genai.Client:
        """Return the active `google.genai.Client` or fail clearly if unconfigured."""
        if self._client is None:
            raise LLMConfigurationError(
                "Gemini API key is not configured. Set GEMINI_API_KEY or GOOGLE_API_KEY."
            )
        return self._client

    def _build_config(
        self,
        *,
        system_prompt: str | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        temperature: float | None,
        max_tokens: int | None,
        json_mode: bool,
        use_system_instruction: bool = True,
    ) -> genai_types.GenerateContentConfig:
        cfg_kwargs: dict[str, Any] = {
            "temperature": self._settings.llm_temperature if temperature is None else temperature,
            "max_output_tokens": self._settings.llm_max_tokens if max_tokens is None else max_tokens,
        }
        if system_prompt and use_system_instruction:
            cfg_kwargs["system_instruction"] = system_prompt
        if json_mode and not tools:
            cfg_kwargs["response_mime_type"] = "application/json"
        if tools:
            cfg_kwargs["tools"] = _to_gemini_tools(tools)
            cfg_kwargs["automatic_function_calling"] = genai_types.AutomaticFunctionCallingConfig(
                disable=True
            )
            if isinstance(tool_choice, str):
                mode_map = {
                    "auto": genai_types.FunctionCallingConfigMode.AUTO,
                    "none": genai_types.FunctionCallingConfigMode.NONE,
                    "required": genai_types.FunctionCallingConfigMode.ANY,
                    "any": genai_types.FunctionCallingConfigMode.ANY,
                }
                if tool_choice in mode_map:
                    cfg_kwargs["tool_config"] = genai_types.ToolConfig(
                        function_calling_config=genai_types.FunctionCallingConfig(
                            mode=mode_map[tool_choice]
                        )
                    )
            elif isinstance(tool_choice, dict) and tool_choice.get("name"):
                cfg_kwargs["tool_config"] = genai_types.ToolConfig(
                    function_calling_config=genai_types.FunctionCallingConfig(
                        mode=genai_types.FunctionCallingConfigMode.ANY,
                        allowed_function_names=[tool_choice["name"]],
                    )
                )
        return genai_types.GenerateContentConfig(**cfg_kwargs)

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
        # Open-weights Gemma endpoints can reject developer/system instructions; inline safely when needed.
        prefer_inline_sys = resolved_model.startswith("gemma-")
        contents = _to_gemini_contents(
            messages,
            inline_system_prompt=system_prompt if prefer_inline_sys else None,
        )
        config = self._build_config(
            system_prompt=system_prompt,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            use_system_instruction=not prefer_inline_sys,
        )

        try:
            response = await client.aio.models.generate_content(
                model=resolved_model,
                contents=contents,  # type: ignore[arg-type]
                config=config,
            )
        except genai_errors.APIError as exc:
            raise LLMProviderError(
                f"Gemini completion failed ({exc.code} {exc.status}): {exc.message}"
            ) from exc
        except Exception as exc:
            raise LLMProviderError(f"Gemini completion failed: {exc}") from exc

        tool_calls: list[ToolCall] = []
        for idx, fc in enumerate(getattr(response, "function_calls", None) or []):
            tool_calls.append(
                ToolCall(
                    id=getattr(fc, "id", None) or f"gemini_call_{idx}",
                    name=fc.name or "",
                    arguments=dict(fc.args or {}),
                )
            )

        usage_meta = getattr(response, "usage_metadata", None)
        usage = LLMUsage(
            prompt_tokens=getattr(usage_meta, "prompt_token_count", 0) or 0,
            completion_tokens=getattr(usage_meta, "candidates_token_count", 0) or 0,
            total_tokens=getattr(usage_meta, "total_token_count", 0) or 0,
        )
        candidates = getattr(response, "candidates", None) or []
        raw_content = candidates[0].content if candidates else None
        finish_reason = (
            str(candidates[0].finish_reason)
            if candidates and getattr(candidates[0], "finish_reason", None) is not None
            else None
        )

        text_out = ""
        try:
            text_out = (response.text or "").strip()
        except Exception:
            text_out = ""

        return LLMResponse(
            text=text_out,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            model=resolved_model,
            provider=self.provider_name,
            usage=usage,
            raw_content=raw_content,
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
        prefer_inline_sys = resolved_model.startswith("gemma-")
        contents = _to_gemini_contents(
            messages,
            inline_system_prompt=system_prompt if prefer_inline_sys else None,
        )
        config = self._build_config(
            system_prompt=system_prompt,
            tools=None,
            tool_choice=None,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=False,
            use_system_instruction=not prefer_inline_sys,
        )
        try:
            stream = await client.aio.models.generate_content_stream(
                model=resolved_model,
                contents=contents,  # type: ignore[arg-type]
                config=config,
            )
            async for chunk in stream:
                piece = getattr(chunk, "text", None)
                if piece:
                    yield piece
        except genai_errors.APIError as exc:
            raise LLMProviderError(
                f"Gemini streaming failed ({exc.code} {exc.status}): {exc.message}"
            ) from exc
        except Exception as exc:
            raise LLMProviderError(f"Gemini streaming failed: {exc}") from exc

    async def health_check(self, verify_remote: bool = False) -> LLMHealthStatus:
        """Check local Gemini configuration and optionally verify model availability."""
        if not self.is_configured or self._client is None:
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=False,
                status="not_configured",
                default_model=self.default_model,
                reachable=None,
                detail="GEMINI_API_KEY / GOOGLE_API_KEY is not configured.",
            )

        if not verify_remote:
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=True,
                status="healthy",
                default_model=self.default_model,
                reachable=None,
                detail="Gemini client configured; remote probe skipped.",
            )

        started = time.perf_counter()
        try:
            await self._client.aio.models.get(model=self.default_model)
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=True,
                status="healthy",
                default_model=self.default_model,
                reachable=True,
                latency_ms=elapsed_ms,
                detail="Gemini API reachable and default model verified.",
            )
        except genai_errors.APIError as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning(
                "Gemini readiness check failed with API status %s (%s).",
                exc.code,
                exc.status,
            )
            detail = (
                "Gemini authentication or permission check failed; verify API key."
                if exc.code in (401, 403)
                else f"Gemini API returned HTTP {exc.code} ({exc.status or 'error'})."
            )
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=True,
                status="unhealthy",
                default_model=self.default_model,
                reachable=False,
                latency_ms=elapsed_ms,
                detail=detail,
            )
        except (TimeoutError, OSError) as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning(
                "Gemini readiness check failed due to network error (%s).",
                type(exc).__name__,
            )
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=True,
                status="unhealthy",
                default_model=self.default_model,
                reachable=False,
                latency_ms=elapsed_ms,
                detail="Unable to reach Gemini API endpoint.",
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.warning(
                "Gemini readiness check failed unexpectedly (%s).",
                type(exc).__name__,
            )
            return LLMHealthStatus(
                provider=self.provider_name,
                configured=True,
                status="unhealthy",
                default_model=self.default_model,
                reachable=False,
                latency_ms=elapsed_ms,
                detail=f"Gemini readiness probe failed ({type(exc).__name__}).",
            )

    async def close(self) -> None:
        """Close underlying async and sync SDK clients when owned by this wrapper."""
        if self._client is not None and self._injected_client is None:
            await self._client.aio.aclose()
            self._client.close()
            logger.info("Gemini client resources closed.")
