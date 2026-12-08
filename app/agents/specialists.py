"""Specialist agents: SupervisorRouter, self-correcting RAGAgent, ToolReActAgent, ChatAgent."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from app.agents.prompts import (
    CHAT_AGENT_SYSTEM_PROMPT,
    RAG_ANSWER_SYSTEM_PROMPT,
    RAG_GRADER_SYSTEM_PROMPT,
    SUPERVISOR_SYSTEM_PROMPT,
    TOOL_AGENT_SYSTEM_PROMPT,
    build_context_addendum,
)
from app.llm.base import BaseLLMClient, LLMUsage
from app.observability.logger import get_logger
from app.rag.service import RAGService
from app.tools.registry import ToolContext, ToolRegistry

logger = get_logger(__name__)

RouteName = Literal["rag", "tools", "direct"]
EmitFn = Callable[["AgentEvent"], Awaitable[None]]

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_MEMORY_INTENT_RE = re.compile(
    r"\b(remember\s+that|save\s+(this\s+)?(to\s+)?memory|my\s+preference|don't\s+forget|forget\s+my)\b",
    re.IGNORECASE,
)
_TIME_INTENT_RE = re.compile(
    r"\b(what\s+time|current\s+time|today's\s+date|current\s+date|time\s+in\s+[A-Z])\b",
    re.IGNORECASE,
)
_CALC_INTENT_RE = re.compile(
    r"(\d+\s*[\+\-\*\/\^%]\s*\d+|\b(sqrt|percent|percentage\s+of|calculate|compute)\b)",
    re.IGNORECASE,
)


@dataclass
class AgentEvent:
    """Real-time event emitted during agent orchestration (streamed over SSE)."""

    type: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_json_dict(raw: str) -> dict[str, Any] | None:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = _JSON_BLOCK_RE.search(cleaned)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def _accumulate_usage(acc: LLMUsage, delta: LLMUsage) -> None:
    acc.prompt_tokens += delta.prompt_tokens
    acc.completion_tokens += delta.completion_tokens
    acc.total_tokens += delta.total_tokens


class SupervisorRouter:
    """Supervisor that routes incoming queries to `rag`, `tools`, or `direct`."""

    def __init__(self, llm: BaseLLMClient, rag_service: RAGService) -> None:
        self.llm = llm
        self.rag_service = rag_service

    async def route(
        self,
        message: str,
        *,
        force_mode: str | None = None,
    ) -> tuple[RouteName, str, LLMUsage]:
        usage = LLMUsage()
        if force_mode in {"rag", "tools", "direct"}:
            return force_mode, f"Explicit mode selected: {force_mode}.", usage  # type: ignore[return-value]

        if _MEMORY_INTENT_RE.search(message) or _TIME_INTENT_RE.search(message) or _CALC_INTENT_RE.search(message):
            return "tools", "Detected tool-oriented intent (calculation, time, or memory).", usage

        has_docs = self.rag_service.vector_store.count_chunks() > 0
        doc_names = [d["source"] for d in self.rag_service.list_documents()[:12]]
        router_prompt = (
            f"Knowledge base indexed documents ({len(doc_names)}): {doc_names or 'none'}\n"
            f"User message: {message}"
        )

        try:
            resp = await self.llm.complete(
                [{"role": "user", "content": router_prompt}],
                system_prompt=SUPERVISOR_SYSTEM_PROMPT,
                model=self.llm.fast_model,
                temperature=0.0,
                max_tokens=200,
                json_mode=True,
            )
            _accumulate_usage(usage, resp.usage)
            parsed = _extract_json_dict(resp.text)
            if parsed:
                route_val = str(parsed.get("route", "direct")).strip().lower()
                reason = str(parsed.get("reason", "Routed by supervisor.")).strip()
                if route_val == "rag" and not has_docs:
                    return "tools", "Knowledge base empty; routing to tools/reference.", usage
                if route_val in {"rag", "tools", "direct"}:
                    return route_val, reason, usage  # type: ignore[return-value]
        except Exception as exc:
            logger.warning("Supervisor LLM routing fallback (%s): %s", type(exc).__name__, exc)

        if has_docs and any(
            kw in message.lower()
            for kw in ("document", "file", "pdf", "policy", "guide", "according to", "architecture", "report")
        ):
            return "rag", "Heuristic route to knowledge base.", usage
        return "direct", "Default conversational route.", usage


class RAGAgent:
    """Self-correcting RAG specialist with retrieval grading and query rewriting."""

    def __init__(
        self,
        llm: BaseLLMClient,
        rag_service: RAGService,
        *,
        top_k: int = 5,
        max_rewrites: int = 2,
    ) -> None:
        self.llm = llm
        self.rag_service = rag_service
        self.top_k = top_k
        self.max_rewrites = max_rewrites

    async def _grade_hits(
        self, query: str, hits: list[dict[str, Any]], usage: LLMUsage
    ) -> tuple[bool, str]:
        if not hits:
            return False, query
        snippets = "\n".join(
            f"[{idx + 1}] ({h['source']}): {h['content'][:350]}"
            for idx, h in enumerate(hits[:4])
        )
        prompt = f"Question: {query}\n\nRetrieved chunks:\n{snippets}"
        try:
            resp = await self.llm.complete(
                [{"role": "user", "content": prompt}],
                system_prompt=RAG_GRADER_SYSTEM_PROMPT,
                model=self.llm.fast_model,
                temperature=0.0,
                max_tokens=200,
                json_mode=True,
            )
            _accumulate_usage(usage, resp.usage)
            parsed = _extract_json_dict(resp.text)
            if parsed is not None:
                relevant = bool(parsed.get("relevant", True))
                rewritten = str(parsed.get("rewritten_query", "")).strip()
                return relevant, rewritten or query
        except Exception as exc:
            logger.warning("RAG grader fallback (%s): %s", type(exc).__name__, exc)
        return True, query

    async def run(
        self,
        message: str,
        *,
        history: list[dict[str, Any]],
        memories: list[dict[str, Any]],
        session_summary: str,
        emit: EmitFn | None = None,
    ) -> dict[str, Any]:
        usage = LLMUsage()
        current_query = message
        seen_ids: set[str] = set()
        merged_hits: list[dict[str, Any]] = []
        rewrites_done = 0

        for attempt in range(self.max_rewrites + 1):
            hits = await self.rag_service.retrieve(current_query, top_k=self.top_k)
            for h in hits:
                if h["chunk_id"] not in seen_ids:
                    seen_ids.add(h["chunk_id"])
                    merged_hits.append(h)

            if emit:
                await emit(
                    AgentEvent(
                        "retrieval",
                        {
                            "attempt": attempt + 1,
                            "query": current_query,
                            "hits": len(hits),
                            "sources": [h["source"] for h in hits[:self.top_k]],
                        },
                    )
                )

            if attempt >= self.max_rewrites:
                break

            relevant, rewritten = await self._grade_hits(message, hits, usage)
            if relevant or not rewritten or rewritten == current_query:
                break
            rewrites_done += 1
            current_query = rewritten
            if emit:
                await emit(
                    AgentEvent(
                        "thought",
                        {"agent": "rag_agent", "text": f"Rewriting search query to: {current_query}"},
                    )
                )

        top_hits = merged_hits[: self.top_k]
        sources = [
            {
                "citation_id": f"S{idx + 1}",
                "chunk_id": h["chunk_id"],
                "source": h["source"],
                "heading": h.get("heading", ""),
                "score": h.get("score", 0.0),
                "excerpt": h["content"][:280],
            }
            for idx, h in enumerate(top_hits)
        ]

        if not top_hits:
            return {
                "answer": (
                    "I could not find any matching documents in the knowledge base. "
                    "Upload a document or add notes first, or ask me a general question."
                ),
                "sources": [],
                "usage": usage,
                "model": self.llm.default_model,
                "provider": self.llm.provider_name,
                "fallback_used": False,
                "rewrites": rewrites_done,
            }

        context_blocks = "\n\n".join(
            f"[S{idx + 1}] Source: {h['source']}"
            + (f" ({h['heading']})" if h.get("heading") else "")
            + f"\n{h['content']}"
            for idx, h in enumerate(top_hits)
        )
        addendum = build_context_addendum(memories=memories, session_summary=session_summary)
        system_prompt = RAG_ANSWER_SYSTEM_PROMPT
        if addendum:
            system_prompt = f"{system_prompt}\n\n{addendum}"

        messages = list(history[-6:]) + [
            {
                "role": "user",
                "content": f"Retrieved context:\n{context_blocks}\n\nUser question: {message}",
            }
        ]
        resp = await self.llm.complete(messages, system_prompt=system_prompt)
        _accumulate_usage(usage, resp.usage)
        if emit and resp.text:
            await emit(AgentEvent("token", {"text": resp.text}))

        return {
            "answer": resp.text or "No response generated from retrieved context.",
            "sources": sources,
            "usage": usage,
            "model": resp.model,
            "provider": resp.provider,
            "fallback_used": resp.fallback_used,
            "rewrites": rewrites_done,
        }


class ToolReActAgent:
    """Multi-step ReAct specialist executing registered tools concurrently."""

    def __init__(
        self,
        llm: BaseLLMClient,
        tools: ToolRegistry,
        *,
        max_steps: int = 8,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps

    async def run(
        self,
        message: str,
        *,
        history: list[dict[str, Any]],
        memories: list[dict[str, Any]],
        session_summary: str,
        tool_context: ToolContext,
        emit: EmitFn | None = None,
    ) -> dict[str, Any]:
        usage = LLMUsage()
        addendum = build_context_addendum(memories=memories, session_summary=session_summary)
        system_prompt = TOOL_AGENT_SYSTEM_PROMPT
        if addendum:
            system_prompt = f"{system_prompt}\n\n{addendum}"

        messages: list[dict[str, Any]] = list(history) + [{"role": "user", "content": message}]
        tool_specs = self.tools.specs()
        tool_calls_count = 0
        sources: list[dict[str, Any]] = []
        last_model = self.llm.default_model
        last_provider = self.llm.provider_name
        fallback_used = False

        for step in range(1, self.max_steps + 1):
            resp = await self.llm.complete(
                messages,
                system_prompt=system_prompt,
                tools=tool_specs,
            )
            _accumulate_usage(usage, resp.usage)
            last_model = resp.model or last_model
            last_provider = resp.provider or last_provider
            fallback_used = fallback_used or resp.fallback_used

            if not resp.tool_calls:
                answer = resp.text or "Completed."
                if emit:
                    await emit(AgentEvent("token", {"text": answer}))
                return {
                    "answer": answer,
                    "sources": sources,
                    "usage": usage,
                    "model": last_model,
                    "provider": last_provider,
                    "fallback_used": fallback_used,
                    "tool_calls_count": tool_calls_count,
                }

            if resp.text and emit:
                await emit(AgentEvent("thought", {"agent": "tool_agent", "step": step, "text": resp.text}))

            messages.append(
                {
                    "role": "assistant",
                    "content": resp.text,
                    "tool_calls": [tc.model_dump() for tc in resp.tool_calls],
                    "raw_content": resp.raw_content,
                }
            )

            for tc in resp.tool_calls:
                tool_calls_count += 1
                if emit:
                    await emit(
                        AgentEvent(
                            "tool_call",
                            {"id": tc.id, "name": tc.name, "arguments": tc.arguments, "step": step},
                        )
                    )

            results = await asyncio.gather(
                *(
                    self.tools.execute(tc.name, tc.arguments, context=tool_context)
                    for tc in resp.tool_calls
                )
            )

            for tc, (output, is_err) in zip(resp.tool_calls, results):
                if tc.name == "search_knowledge_base" and not is_err:
                    try:
                        parsed = json.loads(output)
                        for h in parsed.get("hits", []):
                            sources.append(
                                {
                                    "citation_id": h.get("citation_id", "S1"),
                                    "source": h.get("source", "kb"),
                                    "score": h.get("score", 0.0),
                                    "excerpt": str(h.get("content", ""))[:280],
                                }
                            )
                    except json.JSONDecodeError:
                        pass

                if emit:
                    await emit(
                        AgentEvent(
                            "tool_result",
                            {
                                "id": tc.id,
                                "name": tc.name,
                                "output": output[:1200],
                                "is_error": is_err,
                                "step": step,
                            },
                        )
                    )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": output,
                    }
                )

        # Step budget reached: force a final synthesis without tools.
        messages.append(
            {
                "role": "user",
                "content": "Tool step limit reached. Summarize the best final answer from the tool outputs above.",
            }
        )
        final_resp = await self.llm.complete(
            messages,
            system_prompt=system_prompt,
            tools=tool_specs,
            tool_choice="none",
        )
        _accumulate_usage(usage, final_resp.usage)
        answer = final_resp.text or "Step limit reached without a final answer."
        if emit:
            await emit(AgentEvent("token", {"text": answer}))
        return {
            "answer": answer,
            "sources": sources,
            "usage": usage,
            "model": final_resp.model or last_model,
            "provider": final_resp.provider or last_provider,
            "fallback_used": fallback_used or final_resp.fallback_used,
            "tool_calls_count": tool_calls_count,
        }


class ChatAgent:
    """Direct conversational specialist honoring history and recalled user memories."""

    def __init__(self, llm: BaseLLMClient) -> None:
        self.llm = llm

    async def run(
        self,
        message: str,
        *,
        history: list[dict[str, Any]],
        memories: list[dict[str, Any]],
        session_summary: str,
        emit: EmitFn | None = None,
    ) -> dict[str, Any]:
        addendum = build_context_addendum(memories=memories, session_summary=session_summary)
        system_prompt = CHAT_AGENT_SYSTEM_PROMPT
        if addendum:
            system_prompt = f"{system_prompt}\n\n{addendum}"

        messages = list(history) + [{"role": "user", "content": message}]
        resp = await self.llm.complete(messages, system_prompt=system_prompt)
        answer = resp.text or "I could not generate a response."
        if emit:
            await emit(AgentEvent("token", {"text": answer}))
        return {
            "answer": answer,
            "sources": [],
            "usage": resp.usage,
            "model": resp.model,
            "provider": resp.provider,
            "fallback_used": resp.fallback_used,
        }
