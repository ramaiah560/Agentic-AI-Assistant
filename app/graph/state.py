"""LangGraph state definition for supervisor-routed multi-agent orchestration."""

from __future__ import annotations

from typing import Any, TypedDict


class AssistantGraphState(TypedDict, total=False):
    """State passed across LangGraph nodes during a single assistant turn."""

    trace_id: str
    session_id: str
    user_id: str
    message: str
    force_mode: str | None

    # Security & recall
    sanitized_message: str
    guardrail_allowed: bool
    guardrail_reason: str | None
    guardrail_flags: list[str]
    history: list[dict[str, Any]]
    session_summary: str
    recalled_memories: list[dict[str, Any]]

    # Routing & specialist output
    route: str
    route_reason: str
    answer: str
    sources: list[dict[str, Any]]
    path: list[str]

    # Telemetry
    provider: str
    model: str
    fallback_used: bool
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    tool_calls_count: int
