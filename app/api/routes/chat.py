"""Conversational AI & multi-agent orchestration routes (REST + SSE streaming)."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.graph.workflow import AssistantOrchestrator
from app.memory.store import MemoryStore
from app.security.guardrails import require_api_key
from app.tools.registry import ToolRegistry

router = APIRouter(
    prefix="/api/v1",
    tags=["Agent & Chat"],
    dependencies=[Depends(require_api_key)],
)


class ChatRequest(BaseModel):
    """Input payload for `/api/v1/chat` and `/api/v1/chat/stream`."""

    message: str = Field(..., min_length=1, max_length=12000)
    session_id: str = Field(default="default", min_length=1, max_length=128)
    user_id: str = Field(default="default-user", min_length=1, max_length=128)
    mode: Literal["auto", "rag", "tools", "direct"] = Field(default="auto")


class ChatResponse(BaseModel):
    """Structured turn output from the supervisor multi-agent graph."""

    trace_id: str
    session_id: str
    user_id: str
    route: str
    route_reason: str
    answer: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    path: list[str] = Field(default_factory=list)
    provider: str = ""
    model: str = ""
    fallback_used: bool = False
    latency_ms: float = 0.0
    usage: dict[str, int] = Field(default_factory=dict)
    tool_calls_count: int = 0
    guardrail_blocked: bool = False


def _get_orchestrator(request: Request) -> AssistantOrchestrator:
    orch = getattr(request.app.state, "orchestrator", None)
    if orch is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Assistant orchestrator is not initialized.",
        )
    return orch


def _get_memory(request: Request) -> MemoryStore:
    mem = getattr(request.app.state, "memory_store", None)
    if mem is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory store is not initialized.",
        )
    return mem


@router.post("/chat", response_model=ChatResponse, summary="Run multi-agent turn")
async def chat(
    body: ChatRequest,
    orchestrator: Annotated[AssistantOrchestrator, Depends(_get_orchestrator)],
) -> ChatResponse:
    force_mode = None if body.mode == "auto" else body.mode
    result = await orchestrator.run_turn(
        message=body.message,
        session_id=body.session_id,
        user_id=body.user_id,
        force_mode=force_mode,
    )
    return ChatResponse(**result)


@router.post("/chat/stream", summary="Stream multi-agent execution events via SSE")
async def chat_stream(
    body: ChatRequest,
    orchestrator: Annotated[AssistantOrchestrator, Depends(_get_orchestrator)],
) -> StreamingResponse:
    force_mode = None if body.mode == "auto" else body.mode

    async def event_stream():
        async for event in orchestrator.stream_turn(
            message=body.message,
            session_id=body.session_id,
            user_id=body.user_id,
            force_mode=force_mode,
        ):
            payload = json.dumps(event.data, ensure_ascii=False, default=str)
            yield f"event: {event.type}\ndata: {payload}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/sessions", summary="List active conversation sessions")
async def list_sessions(
    memory_store: Annotated[MemoryStore, Depends(_get_memory)],
    user_id: str | None = None,
) -> dict[str, Any]:
    return {"sessions": memory_store.list_sessions(user_id=user_id)}


@router.get("/sessions/{session_id}", summary="Get messages and summary for a session")
async def get_session(
    session_id: str,
    memory_store: Annotated[MemoryStore, Depends(_get_memory)],
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "summary": memory_store.get_session_summary(session_id),
        "messages": memory_store.get_session_messages(session_id),
    }


@router.delete("/sessions/{session_id}", summary="Clear a conversation session")
async def delete_session(
    session_id: str,
    memory_store: Annotated[MemoryStore, Depends(_get_memory)],
) -> dict[str, Any]:
    deleted = memory_store.clear_session(session_id)
    return {"session_id": session_id, "cleared": deleted}


@router.get("/tools", summary="List registered agent tools")
async def list_tools(request: Request) -> dict[str, Any]:
    registry: ToolRegistry | None = getattr(request.app.state, "tool_registry", None)
    return {"tools": registry.list_metadata() if registry else []}
