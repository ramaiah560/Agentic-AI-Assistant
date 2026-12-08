"""Shared pytest configuration and fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from app.config.settings import Settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def base_settings() -> Settings:
    """Return isolated Settings without reading a developer's local `.env` file."""
    return Settings(
        _env_file=None,
        environment="development",
        log_level="WARNING",
        llm_provider="gemini",
        gemini_api_key=None,
        google_api_key=None,
        openai_api_key=None,
    )
