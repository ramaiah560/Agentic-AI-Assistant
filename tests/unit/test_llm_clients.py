"""Unit tests for LLM client wrappers and provider factory."""

from __future__ import annotations

from types import SimpleNamespace

import httpx2
import pytest
from google.genai import errors as genai_errors
from openai import APIConnectionError, APITimeoutError, AuthenticationError

from app.config.settings import Settings
from app.llm import (
    GeminiClient,
    LLMConfigurationError,
    OpenAIClient,
    create_llm_client,
)


def test_factory_selects_configured_provider(base_settings: Settings) -> None:
    gemini_client = create_llm_client(base_settings)
    assert isinstance(gemini_client, GeminiClient)

    openai_settings = Settings(
        _env_file=None,
        log_level="WARNING",
        llm_provider="openai",
        openai_api_key=None,
    )
    openai_client = create_llm_client(openai_settings)
    assert isinstance(openai_client, OpenAIClient)


def test_unconfigured_clients_raise_configuration_error(
    base_settings: Settings,
) -> None:
    gemini_client = GeminiClient(settings=base_settings)
    assert gemini_client.is_configured is False
    with pytest.raises(LLMConfigurationError):
        gemini_client.get_sdk_client()

    openai_client = OpenAIClient(settings=base_settings)
    assert openai_client.is_configured is False
    with pytest.raises(LLMConfigurationError):
        openai_client.get_sdk_client()


@pytest.mark.asyncio
async def test_gemini_health_check_remote_success(base_settings: Settings) -> None:
    async def fake_get(*, model: str) -> SimpleNamespace:
        return SimpleNamespace(name=f"models/{model}")

    fake_sdk = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(get=fake_get))
    )
    client = GeminiClient(settings=base_settings, client=fake_sdk)  # type: ignore[arg-type]

    status = await client.health_check(verify_remote=True)
    assert status.provider == "gemini"
    assert status.status == "healthy"
    assert status.reachable is True
    assert status.latency_ms is not None and status.latency_ms >= 0.0


@pytest.mark.asyncio
async def test_gemini_health_check_handles_auth_error(base_settings: Settings) -> None:
    async def failing_get(*, model: str) -> None:
        raise genai_errors.ClientError(
            403,
            {"error": {"code": 403, "message": "Permission denied", "status": "PERMISSION_DENIED"}},
        )

    fake_sdk = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(get=failing_get))
    )
    client = GeminiClient(settings=base_settings, client=fake_sdk)  # type: ignore[arg-type]

    status = await client.health_check(verify_remote=True)
    assert status.status == "unhealthy"
    assert status.reachable is False
    assert "authentication or permission" in status.detail.lower()


@pytest.mark.asyncio
async def test_openai_health_check_remote_success_and_errors(
    base_settings: Settings,
) -> None:
    async def fake_retrieve(model: str) -> SimpleNamespace:
        return SimpleNamespace(id=model)

    fake_sdk = SimpleNamespace(models=SimpleNamespace(retrieve=fake_retrieve))
    client = OpenAIClient(settings=base_settings, client=fake_sdk)  # type: ignore[arg-type]

    ok_status = await client.health_check(verify_remote=True)
    assert ok_status.status == "healthy"
    assert ok_status.reachable is True

    req = httpx2.Request("GET", "https://api.openai.com/v1/models/gpt-4o-mini")

    async def auth_fail(model: str) -> None:
        raise AuthenticationError(
            "Invalid key",
            response=httpx2.Response(401, request=req),
            body=None,
        )

    client_auth = OpenAIClient(
        settings=base_settings,
        client=SimpleNamespace(models=SimpleNamespace(retrieve=auth_fail)),  # type: ignore[arg-type]
    )
    assert (await client_auth.health_check(verify_remote=True)).status == "unhealthy"

    async def timeout_fail(model: str) -> None:
        raise APITimeoutError(request=req)

    client_timeout = OpenAIClient(
        settings=base_settings,
        client=SimpleNamespace(models=SimpleNamespace(retrieve=timeout_fail)),  # type: ignore[arg-type]
    )
    assert (await client_timeout.health_check(verify_remote=True)).reachable is False

    async def conn_fail(model: str) -> None:
        raise APIConnectionError(request=req)

    client_conn = OpenAIClient(
        settings=base_settings,
        client=SimpleNamespace(models=SimpleNamespace(retrieve=conn_fail)),  # type: ignore[arg-type]
    )
    assert (await client_conn.health_check(verify_remote=True)).reachable is False
