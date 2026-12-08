"""Unit tests for FastAPI root and health endpoints (`app/api/routes/health.py`)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config.settings import Settings
from app.main import create_app


def test_root_endpoint_returns_service_metadata(base_settings: Settings) -> None:
    application = create_app(settings=base_settings)
    with TestClient(application) as client:
        response = client.get("/")

    assert response.status_code == 200
    body = response.json()
    assert body["app"] == base_settings.app_name
    assert body["version"] == base_settings.app_version
    assert body["status"] == "running"
    assert body["health"] == "/health"


def test_liveness_health_endpoint_without_gemini_key(base_settings: Settings) -> None:
    application = create_app(settings=base_settings)
    with TestClient(application) as client:
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["app_name"] == base_settings.app_name
    assert body["environment"] == "development"
    assert body["uptime_seconds"] >= 0.0
    assert body["llm"]["provider"] == "gemini"
    assert body["llm"]["default_model"] == "gemini-3.5-flash"
    assert body["llm"]["configured"] is False
    assert body["llm"]["status"] == "not_configured"


def test_readiness_returns_503_when_llm_not_configured(
    base_settings: Settings,
) -> None:
    application = create_app(settings=base_settings)
    with TestClient(application) as client:
        response = client.get("/health/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["gemini"]["status"] == "not_configured"


def test_readiness_returns_200_when_gemini_configured_without_remote_probe() -> None:
    configured_settings = Settings(
        _env_file=None,
        log_level="WARNING",
        llm_provider="gemini",
        gemini_api_key="AQ.test-key-for-unit-test",
    )
    application = create_app(settings=configured_settings)
    with TestClient(application) as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"]["gemini"]["configured"] is True
    assert body["checks"]["gemini"]["status"] == "healthy"
    assert body["checks"]["gemini"]["reachable"] is None


def test_readiness_returns_200_when_openai_configured_without_remote_probe() -> None:
    configured_settings = Settings(
        _env_file=None,
        log_level="WARNING",
        llm_provider="openai",
        openai_api_key="sk-test-key-for-unit-test",
    )
    application = create_app(settings=configured_settings)
    with TestClient(application) as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"]["openai"]["configured"] is True
    assert body["checks"]["openai"]["status"] == "healthy"
