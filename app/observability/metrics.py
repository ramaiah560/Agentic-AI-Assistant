"""Execution tracing, token/latency metrics, and optional LangSmith activation."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from app.config.settings import Settings
from app.observability.logger import get_logger

logger = get_logger(__name__)


class TraceRecord(BaseModel):
    """Structured execution record for a single assistant turn."""

    trace_id: str
    session_id: str
    user_id: str
    route: str = "direct"
    provider: str = ""
    model: str = ""
    fallback_used: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    tool_calls_count: int = Field(default=0, ge=0)
    citations_count: int = Field(default=0, ge=0)
    status: str = "ok"
    error: str | None = None
    path: list[str] = Field(default_factory=list)
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


def configure_langsmith(settings: Settings) -> bool:
    """Export LangSmith environment variables when tracing and key are configured."""
    key = settings.resolved_langsmith_api_key
    if not settings.langsmith_tracing or key is None:
        return False

    secret = key.get_secret_value().strip()
    if not secret:
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGSMITH_API_KEY"] = secret
    os.environ["LANGCHAIN_API_KEY"] = secret
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    logger.info("LangSmith tracing enabled (project=%s).", settings.langsmith_project)
    return True


def summarize_traces(traces: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate operational metrics across stored execution traces."""
    total = len(traces)
    if total == 0:
        return {
            "total_requests": 0,
            "error_count": 0,
            "error_rate": 0.0,
            "fallback_count": 0,
            "avg_latency_ms": 0.0,
            "total_tokens": 0,
            "routes": {},
            "providers": {},
        }

    errors = sum(1 for t in traces if t.get("status") != "ok")
    fallbacks = sum(1 for t in traces if t.get("fallback_used"))
    avg_latency = round(sum(float(t.get("latency_ms", 0.0)) for t in traces) / total, 2)
    total_tokens = sum(int(t.get("total_tokens", 0)) for t in traces)

    routes: dict[str, int] = {}
    providers: dict[str, int] = {}
    for t in traces:
        route = t.get("route") or "unknown"
        routes[route] = routes.get(route, 0) + 1
        prov = t.get("provider") or "none"
        providers[prov] = providers.get(prov, 0) + 1

    return {
        "total_requests": total,
        "error_count": errors,
        "error_rate": round(errors / total, 4),
        "fallback_count": fallbacks,
        "avg_latency_ms": avg_latency,
        "total_tokens": total_tokens,
        "routes": routes,
        "providers": providers,
    }
