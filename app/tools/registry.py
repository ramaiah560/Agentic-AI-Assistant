"""Tool registry, execution context, and timeout-guarded execution."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from app.observability.logger import get_logger

if TYPE_CHECKING:
    from app.memory.store import MemoryStore
    from app.rag.service import RAGService

logger = get_logger(__name__)


@dataclass
class ToolContext:
    """Execution context passed to tools requiring user/session/service access."""

    user_id: str = "default-user"
    session_id: str = "default-session"
    rag_service: RAGService | None = None
    memory_store: MemoryStore | None = None


ToolHandler = Callable[..., str | dict[str, Any] | Awaitable[str | dict[str, Any]]]


class ToolDefinition(BaseModel):
    """Metadata and JSON schema describing an executable assistant tool."""

    name: str
    description: str
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class ToolRegistry:
    """Registry of typed tools exposed to tool-calling agents."""

    def __init__(self, default_timeout_seconds: float = 20.0) -> None:
        self._default_timeout = default_timeout_seconds
        self._definitions: dict[str, ToolDefinition] = {}
        self._handlers: dict[str, ToolHandler] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: ToolHandler,
    ) -> None:
        self._definitions[name] = ToolDefinition(
            name=name,
            description=description,
            parameters=parameters,
        )
        self._handlers[name] = handler

    def names(self) -> list[str]:
        return list(self._definitions.keys())

    def list_metadata(self) -> list[dict[str, Any]]:
        return [d.model_dump() for d in self._definitions.values()]

    def specs(self, allowed_names: set[str] | None = None) -> list[dict[str, Any]]:
        return [
            d.model_dump()
            for name, d in self._definitions.items()
            if allowed_names is None or name in allowed_names
        ]

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None,
        context: ToolContext | None = None,
        timeout_seconds: float | None = None,
    ) -> tuple[str, bool]:
        """Execute a registered tool safely and return `(output_text, is_error)`."""
        handler = self._handlers.get(name)
        if handler is None:
            return f"Error: unknown tool '{name}'. Available: {self.names()}", True

        kwargs = dict(arguments or {})
        sig = inspect.signature(handler)
        if "context" in sig.parameters:
            kwargs["context"] = context or ToolContext()

        timeout = timeout_seconds or self._default_timeout
        try:
            if inspect.iscoroutinefunction(handler):
                result = await asyncio.wait_for(handler(**kwargs), timeout=timeout)
            else:
                result = await asyncio.wait_for(
                    asyncio.to_thread(handler, **kwargs),
                    timeout=timeout,
                )
        except asyncio.TimeoutError:
            logger.warning("Tool '%s' timed out after %.1fs.", name, timeout)
            return f"Error: tool '{name}' timed out after {timeout:.1f}s.", True
        except TypeError as exc:
            return f"Error: invalid arguments for tool '{name}': {exc}", True
        except Exception as exc:
            logger.warning("Tool '%s' raised %s: %s", name, type(exc).__name__, exc)
            return f"Error running tool '{name}': {exc}", True

        if isinstance(result, str):
            return result, False
        return json.dumps(result, ensure_ascii=False, default=str), False
