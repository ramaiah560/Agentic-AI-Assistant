"""Health and readiness probe endpoints."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Query, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.config.settings import Settings
from app.llm.base import BaseLLMClient, LLMHealthStatus

router = APIRouter(prefix="/health", tags=["Health"])


class HealthResponse(BaseModel):
    """Liveness response schema returned by `GET /health`."""

    status: Literal["ok"]
    app_name: str
    version: str
    environment: str
    timestamp: datetime
    uptime_seconds: float = Field(ge=0.0)
    llm: LLMHealthStatus


class ReadinessResponse(BaseModel):
    """Readiness response schema returned by `GET /health/ready`."""

    status: Literal["ready", "not_ready"]
    timestamp: datetime
    checks: dict[str, LLMHealthStatus]


@router.get(
    "",
    response_model=HealthResponse,
    summary="Liveness check",
    description="Confirms the FastAPI service is running and reports local LLM configuration state.",
)
async def liveness_check(request: Request) -> HealthResponse:
    """Return service liveness metadata without making outbound network calls."""
    settings: Settings = request.app.state.settings
    llm_client: BaseLLMClient = request.app.state.llm_client
    started_at: float = request.app.state.started_at

    llm_status = await llm_client.health_check(verify_remote=False)
    uptime_seconds = round(max(0.0, time.monotonic() - started_at), 3)

    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        timestamp=datetime.now(timezone.utc),
        uptime_seconds=uptime_seconds,
        llm=llm_status,
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Readiness check",
    description=(
        "Checks whether the active LLM provider is configured and optionally verifies "
        "live API connectivity when `verify_llm=true`."
    ),
)
async def readiness_check(
    request: Request,
    verify_llm: bool = Query(
        default=False,
        description="When true, sends a lightweight model metadata probe to the active LLM API.",
    ),
) -> JSONResponse | ReadinessResponse:
    """Return HTTP 200 when ready to handle AI requests, or HTTP 503 otherwise."""
    llm_client: BaseLLMClient = request.app.state.llm_client
    llm_status = await llm_client.health_check(verify_remote=verify_llm)
    is_ready = llm_status.status == "healthy"

    payload = ReadinessResponse(
        status="ready" if is_ready else "not_ready",
        timestamp=datetime.now(timezone.utc),
        checks={llm_client.provider_name: llm_status},
    )

    if not is_ready:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(mode="json"),
        )
    return payload
