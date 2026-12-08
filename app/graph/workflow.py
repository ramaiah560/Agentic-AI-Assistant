"""LangGraph supervisor workflow and streaming orchestrator."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents.specialists import (
    AgentEvent,
    ChatAgent,
    EmitFn,
    RAGAgent,
    SupervisorRouter,
    ToolReActAgent,
)
from app.config.settings import Settings
from app.graph.state import AssistantGraphState
from app.llm.base import BaseLLMClient
from app.memory.store import MemoryStore
from app.observability.logger import get_logger
from app.observability.metrics import TraceRecord
from app.rag.service import RAGService
from app.security.guardrails import evaluate_input_guardrails, sanitize_output_text
from app.tools.registry import ToolContext, ToolRegistry

logger = get_logger(__name__)


class AssistantOrchestrator:
    """Compiles and runs the LangGraph supervisor workflow with streaming and tracing."""

    def __init__(
        self,
        *,
        settings: Settings,
        llm_client: BaseLLMClient,
        rag_service: RAGService,
        memory_store: MemoryStore,
        tool_registry: ToolRegistry,
    ) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self.rag_service = rag_service
        self.memory_store = memory_store
        self.tool_registry = tool_registry

        self.router = SupervisorRouter(llm=llm_client, rag_service=rag_service)
        self.rag_agent = RAGAgent(
            llm=llm_client,
            rag_service=rag_service,
            top_k=settings.rag_top_k,
            max_rewrites=settings.rag_max_rewrites,
        )
        self.tool_agent = ToolReActAgent(
            llm=llm_client,
            tools=tool_registry,
            max_steps=settings.agent_max_steps,
        )
        self.chat_agent = ChatAgent(llm=llm_client)

        self._checkpointer = MemorySaver()
        self._graph = self._build_graph()

    def _build_graph(self, emit: EmitFn | None = None):
        workflow = StateGraph(AssistantGraphState)

        async def guard_and_recall(state: AssistantGraphState) -> dict[str, Any]:
            raw_msg = state["message"]
            guard = evaluate_input_guardrails(
                raw_msg,
                enabled=self.settings.guardrails_enabled,
                redact_user_pii=self.settings.pii_redaction_enabled,
            )
            if emit:
                await emit(
                    AgentEvent(
                        "guardrail",
                        {
                            "allowed": guard.allowed,
                            "flags": guard.flags,
                            "redactions": guard.redactions,
                        },
                    )
                )

            if not guard.allowed:
                return {
                    "sanitized_message": guard.sanitized_text,
                    "guardrail_allowed": False,
                    "guardrail_reason": guard.reason or "Blocked by guardrails.",
                    "guardrail_flags": guard.flags,
                    "answer": guard.reason or "Request blocked by security guardrails.",
                    "route": "blocked",
                    "route_reason": "Input failed security guardrail validation.",
                    "sources": [],
                    "path": ["guard_and_recall"],
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "tool_calls_count": 0,
                }

            session_id = state["session_id"]
            user_id = state["user_id"]
            history = self.memory_store.get_history(
                session_id, limit=self.settings.short_term_history_limit
            )
            summary = self.memory_store.get_session_summary(session_id)
            memories = self.memory_store.recall_memories(
                user_id, guard.sanitized_text, k=self.settings.memory_recall_k
            )
            return {
                "sanitized_message": guard.sanitized_text,
                "guardrail_allowed": True,
                "guardrail_flags": guard.flags,
                "history": history,
                "session_summary": summary,
                "recalled_memories": memories,
                "path": ["guard_and_recall"],
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "tool_calls_count": 0,
            }

        async def supervisor_node(state: AssistantGraphState) -> dict[str, Any]:
            route, reason, usage = await self.router.route(
                state["sanitized_message"],
                force_mode=state.get("force_mode"),
            )
            if emit:
                await emit(AgentEvent("route", {"route": route, "reason": reason}))
            path = list(state.get("path", [])) + ["supervisor"]
            return {
                "route": route,
                "route_reason": reason,
                "path": path,
                "prompt_tokens": state.get("prompt_tokens", 0) + usage.prompt_tokens,
                "completion_tokens": state.get("completion_tokens", 0) + usage.completion_tokens,
                "total_tokens": state.get("total_tokens", 0) + usage.total_tokens,
            }

        async def rag_node(state: AssistantGraphState) -> dict[str, Any]:
            res = await self.rag_agent.run(
                state["sanitized_message"],
                history=state.get("history", []),
                memories=state.get("recalled_memories", []),
                session_summary=state.get("session_summary", ""),
                emit=emit,
            )
            u = res["usage"]
            return {
                "answer": res["answer"],
                "sources": res["sources"],
                "provider": res["provider"],
                "model": res["model"],
                "fallback_used": res["fallback_used"],
                "path": list(state.get("path", [])) + ["rag_agent"],
                "prompt_tokens": state.get("prompt_tokens", 0) + u.prompt_tokens,
                "completion_tokens": state.get("completion_tokens", 0) + u.completion_tokens,
                "total_tokens": state.get("total_tokens", 0) + u.total_tokens,
            }

        async def tools_node(state: AssistantGraphState) -> dict[str, Any]:
            ctx = ToolContext(
                user_id=state["user_id"],
                session_id=state["session_id"],
                rag_service=self.rag_service,
                memory_store=self.memory_store,
            )
            res = await self.tool_agent.run(
                state["sanitized_message"],
                history=state.get("history", []),
                memories=state.get("recalled_memories", []),
                session_summary=state.get("session_summary", ""),
                tool_context=ctx,
                emit=emit,
            )
            u = res["usage"]
            return {
                "answer": res["answer"],
                "sources": res["sources"],
                "provider": res["provider"],
                "model": res["model"],
                "fallback_used": res["fallback_used"],
                "tool_calls_count": res.get("tool_calls_count", 0),
                "path": list(state.get("path", [])) + ["tool_agent"],
                "prompt_tokens": state.get("prompt_tokens", 0) + u.prompt_tokens,
                "completion_tokens": state.get("completion_tokens", 0) + u.completion_tokens,
                "total_tokens": state.get("total_tokens", 0) + u.total_tokens,
            }

        async def chat_node(state: AssistantGraphState) -> dict[str, Any]:
            res = await self.chat_agent.run(
                state["sanitized_message"],
                history=state.get("history", []),
                memories=state.get("recalled_memories", []),
                session_summary=state.get("session_summary", ""),
                emit=emit,
            )
            u = res["usage"]
            return {
                "answer": res["answer"],
                "sources": [],
                "provider": res["provider"],
                "model": res["model"],
                "fallback_used": res["fallback_used"],
                "path": list(state.get("path", [])) + ["chat_agent"],
                "prompt_tokens": state.get("prompt_tokens", 0) + u.prompt_tokens,
                "completion_tokens": state.get("completion_tokens", 0) + u.completion_tokens,
                "total_tokens": state.get("total_tokens", 0) + u.total_tokens,
            }

        async def finalize_node(state: AssistantGraphState) -> dict[str, Any]:
            clean_answer = sanitize_output_text(
                state.get("answer", ""),
                redact_user_pii=self.settings.pii_redaction_enabled,
            )
            path = list(state.get("path", [])) + ["finalize"]

            if state.get("guardrail_allowed", False):
                self.memory_store.append_turn(
                    session_id=state["session_id"],
                    user_id=state["user_id"],
                    user_message=state["sanitized_message"],
                    assistant_message=clean_answer,
                    metadata={
                        "route": state.get("route", "direct"),
                        "sources": state.get("sources", []),
                    },
                )
                await self._maybe_summarize_session(
                    state["session_id"], state["user_id"]
                )

            return {"answer": clean_answer, "path": path}

        def after_guard(state: AssistantGraphState) -> str:
            return "supervisor" if state.get("guardrail_allowed", False) else "finalize"

        def after_supervisor(state: AssistantGraphState) -> str:
            route = state.get("route", "direct")
            if route == "rag":
                return "rag_agent"
            if route == "tools":
                return "tool_agent"
            return "chat_agent"

        workflow.add_node("guard_and_recall", guard_and_recall)
        workflow.add_node("supervisor", supervisor_node)
        workflow.add_node("rag_agent", rag_node)
        workflow.add_node("tool_agent", tools_node)
        workflow.add_node("chat_agent", chat_node)
        workflow.add_node("finalize", finalize_node)

        workflow.add_edge(START, "guard_and_recall")
        workflow.add_conditional_edges(
            "guard_and_recall",
            after_guard,
            {"supervisor": "supervisor", "finalize": "finalize"},
        )
        workflow.add_conditional_edges(
            "supervisor",
            after_supervisor,
            {"rag_agent": "rag_agent", "tool_agent": "tool_agent", "chat_agent": "chat_agent"},
        )
        workflow.add_edge("rag_agent", "finalize")
        workflow.add_edge("tool_agent", "finalize")
        workflow.add_edge("chat_agent", "finalize")
        workflow.add_edge("finalize", END)

        return workflow.compile(checkpointer=self._checkpointer)

    async def _maybe_summarize_session(self, session_id: str, user_id: str) -> None:
        total = self.memory_store.count_session_messages(session_id)
        if total < self.settings.summarize_after_messages or total % 6 != 0:
            return
        try:
            recent = self.memory_store.get_history(session_id, limit=14)
            transcript = "\n".join(f"{m['role'].upper()}: {m['content'][:400]}" for m in recent)
            resp = await self.llm_client.complete(
                [
                    {
                        "role": "user",
                        "content": f"Summarize key facts, goals, and decisions in 3-4 concise bullet points:\n\n{transcript}",
                    }
                ],
                model=self.llm_client.fast_model,
                temperature=0.0,
                max_tokens=220,
            )
            if resp.text:
                self.memory_store.update_session_summary(session_id, user_id, resp.text)
        except Exception as exc:
            logger.debug("Session summarization skipped (%s): %s", type(exc).__name__, exc)

    def _finalize_trace_and_payload(
        self,
        *,
        trace_id: str,
        session_id: str,
        user_id: str,
        out: dict[str, Any],
        latency_ms: float,
    ) -> dict[str, Any]:
        usage = {
            "prompt_tokens": int(out.get("prompt_tokens", 0)),
            "completion_tokens": int(out.get("completion_tokens", 0)),
            "total_tokens": int(out.get("total_tokens", 0)),
        }
        guardrail_blocked = not out.get("guardrail_allowed", True)
        trace = TraceRecord(
            trace_id=trace_id,
            session_id=session_id,
            user_id=user_id,
            route=out.get("route", "direct"),
            provider=out.get("provider", ""),
            model=out.get("model", ""),
            fallback_used=bool(out.get("fallback_used", False)),
            latency_ms=latency_ms,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            total_tokens=usage["total_tokens"],
            tool_calls_count=int(out.get("tool_calls_count", 0)),
            citations_count=len(out.get("sources", [])),
            status="blocked" if guardrail_blocked else "ok",
            path=out.get("path", []),
        )
        self.memory_store.record_trace(trace)
        return {
            "trace_id": trace_id,
            "session_id": session_id,
            "user_id": user_id,
            "route": out.get("route", "direct"),
            "route_reason": out.get("route_reason", ""),
            "answer": out.get("answer", ""),
            "sources": out.get("sources", []),
            "path": out.get("path", []),
            "provider": out.get("provider", ""),
            "model": out.get("model", ""),
            "fallback_used": bool(out.get("fallback_used", False)),
            "latency_ms": latency_ms,
            "usage": usage,
            "tool_calls_count": int(out.get("tool_calls_count", 0)),
            "guardrail_blocked": guardrail_blocked,
        }

    def _record_error_trace(
        self, trace_id: str, session_id: str, user_id: str, latency_ms: float, exc: Exception
    ) -> None:
        self.memory_store.record_trace(
            TraceRecord(
                trace_id=trace_id,
                session_id=session_id,
                user_id=user_id,
                route="error",
                latency_ms=latency_ms,
                status="error",
                error=str(exc),
            )
        )

    async def run_turn(
        self,
        *,
        message: str,
        session_id: str = "default",
        user_id: str = "default-user",
        force_mode: str | None = None,
    ) -> dict[str, Any]:
        """Execute a complete multi-agent LangGraph turn and persist trace telemetry."""
        trace_id = str(uuid.uuid4())[:12]
        started = time.perf_counter()
        config = {"configurable": {"thread_id": f"{session_id}:{trace_id}"}}
        initial: AssistantGraphState = {
            "trace_id": trace_id,
            "session_id": session_id,
            "user_id": user_id,
            "message": message,
            "force_mode": force_mode,
        }

        try:
            out = await self._graph.ainvoke(initial, config=config)
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return self._finalize_trace_and_payload(
                trace_id=trace_id,
                session_id=session_id,
                user_id=user_id,
                out=out,
                latency_ms=latency_ms,
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.exception("Agent graph turn failed (trace_id=%s)", trace_id)
            self._record_error_trace(trace_id, session_id, user_id, latency_ms, exc)
            raise

    async def stream_turn(
        self,
        *,
        message: str,
        session_id: str = "default",
        user_id: str = "default-user",
        force_mode: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Run a graph turn while streaming live AgentEvents over an async queue."""
        queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()

        async def emit(event: AgentEvent) -> None:
            await queue.put(event)

        graph = self._build_graph(emit=emit)
        trace_id = str(uuid.uuid4())[:12]
        started = time.perf_counter()
        config = {"configurable": {"thread_id": f"{session_id}:{trace_id}"}}
        initial: AssistantGraphState = {
            "trace_id": trace_id,
            "session_id": session_id,
            "user_id": user_id,
            "message": message,
            "force_mode": force_mode,
        }

        async def _runner() -> None:
            try:
                out = await graph.ainvoke(initial, config=config)
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                payload = self._finalize_trace_and_payload(
                    trace_id=trace_id,
                    session_id=session_id,
                    user_id=user_id,
                    out=out,
                    latency_ms=latency_ms,
                )
                await queue.put(AgentEvent("final", payload))
            except Exception as exc:
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                logger.exception("Streaming graph turn failed (trace_id=%s)", trace_id)
                self._record_error_trace(trace_id, session_id, user_id, latency_ms, exc)
                await queue.put(
                    AgentEvent("error", {"trace_id": trace_id, "message": str(exc)})
                )
            finally:
                await queue.put(None)

        task = asyncio.create_task(_runner())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            await task
