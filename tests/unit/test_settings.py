"""Unit tests for Pydantic environment configuration (`app/config/settings.py`)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config.settings import Settings


def test_settings_defaults_without_env_file(base_settings: Settings) -> None:
    assert base_settings.app_name == "Production Agentic AI Assistant"
    assert base_settings.environment == "development"
    assert base_settings.llm_provider == "gemini"
    assert base_settings.gemini_default_model == "gemini-3.5-flash"
    assert base_settings.openai_default_model == "gpt-4o-mini"
    assert base_settings.is_gemini_configured is False
    assert base_settings.is_openai_configured is False
    assert base_settings.is_llm_configured is False
    assert base_settings.cors_origins == [
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ]


def test_blank_api_keys_treated_as_unconfigured() -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key="   ",
        google_api_key="",
        openai_api_key="   ",
    )
    assert settings.gemini_api_key is None
    assert settings.google_api_key is None
    assert settings.openai_api_key is None
    assert settings.is_gemini_configured is False
    assert settings.is_openai_configured is False


def test_google_api_key_fallback_and_secret_masking() -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key=None,
        google_api_key="AQ.test-google-secret-value",
    )
    assert settings.is_gemini_configured is True
    assert settings.is_llm_configured is True
    assert settings.resolved_gemini_api_key is not None
    assert "AQ.test-google-secret-value" not in repr(settings)
    assert "AQ.test-google-secret-value" not in str(settings.google_api_key)


def test_secret_str_masks_openai_api_key() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="openai",
        openai_api_key="sk-test-secret-value-1234",
    )
    assert settings.is_openai_configured is True
    assert settings.is_llm_configured is True
    assert "sk-test-secret-value-1234" not in repr(settings)
    assert "sk-test-secret-value-1234" not in str(settings.openai_api_key)


def test_cors_origins_parses_comma_separated_string() -> None:
    settings = Settings(
        _env_file=None,
        cors_origins="https://app.example.com, http://localhost:3000 ,",
    )
    assert settings.cors_origins == [
        "https://app.example.com",
        "http://localhost:3000",
    ]


def test_log_level_and_provider_normalization() -> None:
    settings = Settings(_env_file=None, log_level="debug", llm_provider="OpenAI")
    assert settings.log_level == "DEBUG"
    assert settings.llm_provider == "openai"


def test_invalid_port_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, port=70000)


def test_invalid_timeout_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_timeout_seconds=0.0)
