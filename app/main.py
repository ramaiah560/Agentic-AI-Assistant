"""FastAPI application entrypoint and lifecycle management."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.api.routes import (
    chat_router,
    documents_router,
    health_router,
    memory_router,
)
from app.config.settings import Settings, get_settings
from app.graph.workflow import AssistantOrchestrator
from app.llm import BaseLLMClient, create_resilient_llm_client
from app.memory.store import MemoryStore
from app.observability import configure_langsmith, configure_logging, get_logger
from app.rag.service import RAGService
from app.tools.builtin import build_default_registry

logger = get_logger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    settings: Settings | None = None,
    *,
    llm_client: BaseLLMClient | None = None,
    memory_store: MemoryStore | None = None,
    rag_service: RAGService | None = None,
    auto_ingest: bool | None = None,
) -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    should_auto_ingest = (settings is None) if auto_ingest is None else auto_ingest

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        configure_logging(
            log_level=resolved_settings.log_level,
            environment=resolved_settings.environment,
        )
        configure_langsmith(resolved_settings)

        owns_memory = memory_store is None
        resolved_memory = memory_store or MemoryStore(
            db_path=resolved_settings.sqlite_db_path,
            short_term_limit=resolved_settings.short_term_history_limit,
        )
        resolved_llm = llm_client or create_resilient_llm_client(resolved_settings)
        resolved_rag = rag_service or RAGService(settings=resolved_settings)
        resolved_tools = build_default_registry(
            default_timeout_seconds=resolved_settings.agent_tool_timeout_seconds
        )
        orchestrator = AssistantOrchestrator(
            settings=resolved_settings,
            llm_client=resolved_llm,
            rag_service=resolved_rag,
            memory_store=resolved_memory,
            tool_registry=resolved_tools,
        )

        if should_auto_ingest:
            resolved_settings.ensure_data_dirs()
            try:
                summary = await resolved_rag.ingest_directory()
                logger.info(
                    "Startup knowledge ingestion: indexed=%s, unchanged=%s",
                    summary.get("indexed", 0),
                    summary.get("unchanged", 0),
                )
            except Exception as exc:
                logger.warning("Startup knowledge ingestion skipped: %s", exc)

        application.state.settings = resolved_settings
        application.state.llm_client = resolved_llm
        application.state.memory_store = resolved_memory
        application.state.rag_service = resolved_rag
        application.state.tool_registry = resolved_tools
        application.state.orchestrator = orchestrator
        application.state.started_at = time.monotonic()

        logger.info(
            "Starting %s v%s (env=%s, provider=%s, model=%s, llm_configured=%s, docs=%d)",
            resolved_settings.app_name,
            resolved_settings.app_version,
            resolved_settings.environment,
            resolved_llm.provider_name,
            resolved_llm.default_model,
            resolved_llm.is_configured,
            len(resolved_rag.list_documents()),
        )
        try:
            yield
        finally:
            if llm_client is None:
                await resolved_llm.close()
            if owns_memory:
                resolved_memory.close()
            logger.info("Shutdown complete for %s.", resolved_settings.app_name)

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        description=(
            "Production-grade Agentic AI Assistant supporting conversational AI, "
            "multi-document RAG, supervisor-routed multi-agent workflows, tools, and memory."
        ),
        lifespan=lifespan,
    )

    if resolved_settings.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=resolved_settings.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled error processing %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error."},
        )

    application.include_router(health_router)
    application.include_router(chat_router)
    application.include_router(documents_router)
    application.include_router(memory_router)

    @application.get("/", tags=["Root"], summary="Service metadata")
    async def root() -> dict[str, str]:
        return {
            "app": resolved_settings.app_name,
            "version": resolved_settings.app_version,
            "status": "running",
            "docs": "/docs",
            "health": "/health",
            "ui": "/ui",
        }

    @application.get("/ui", include_in_schema=False)
    async def web_ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return application


app = create_app()
