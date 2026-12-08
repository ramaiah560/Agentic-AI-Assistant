"""Long-term user memory and LLMOps observability endpoints."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.memory.store import MemoryStore
from app.security.guardrails import require_api_key

router = APIRouter(
    prefix="/api/v1",
    tags=["Memory & Observability"],
    dependencies=[Depends(require_api_key)],
)


class MemoryUpsertRequest(BaseModel):
    """Create or update a durable user memory entry."""

    key: str = Field(..., min_length=1, max_length=100)
    content: str = Field(..., min_length=1, max_length=2000)
    category: str = Field(default="general", min_length=1, max_length=50)


def _get_memory(request: Request) -> MemoryStore:
    mem = getattr(request.app.state, "memory_store", None)
    if mem is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory store is not initialized.",
        )
    return mem


@router.get("/memories/{user_id}", summary="List long-term memories for a user")
async def list_memories(
    user_id: str,
    memory_store: Annotated[MemoryStore, Depends(_get_memory)],
) -> dict[str, Any]:
    return {"user_id": user_id, "memories": memory_store.list_memories(user_id)}


@router.post("/memories/{user_id}", summary="Save or update a user memory")
async def upsert_memory(
    user_id: str,
    body: MemoryUpsertRequest,
    memory_store: Annotated[MemoryStore, Depends(_get_memory)],
) -> dict[str, Any]:
    saved = memory_store.save_memory(
        user_id=user_id,
        key=body.key,
        content=body.content,
        category=body.category,
    )
    return {"memory": saved}


@router.delete("/memories/{user_id}/{memory_id}", summary="Delete a user memory")
async def delete_memory(
    user_id: str,
    memory_id: str,
    memory_store: Annotated[MemoryStore, Depends(_get_memory)],
) -> dict[str, Any]:
    deleted = memory_store.delete_memory(user_id=user_id, memory_id=memory_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
    return {"deleted": memory_id}


@router.get("/observability/metrics", summary="Get aggregate latency, token, and route metrics")
async def get_metrics(
    memory_store: Annotated[MemoryStore, Depends(_get_memory)],
) -> dict[str, Any]:
    return memory_store.get_metrics_summary()


@router.get("/observability/traces", summary="Get recent agent execution traces")
async def get_traces(
    memory_store: Annotated[MemoryStore, Depends(_get_memory)],
    limit: int = 30,
) -> dict[str, Any]:
    return {"traces": memory_store.list_traces(limit=max(1, min(limit, 200)))}
