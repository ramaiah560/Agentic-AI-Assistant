"""Streamlit frontend for Production Agentic AI Assistant."""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

import httpx
import pandas as pd
import streamlit as st

from dotenv import dotenv_values

_env_port = dotenv_values(".env").get("PORT", "8003")
API_URL = os.getenv("ASSISTANT_API_URL", f"http://127.0.0.1:{_env_port}").rstrip("/")

SUGGESTIONS = {
    ":material/description: Explain assistant architecture": (
        "What is this assistant architecture and which open-source models does it support?"
    ),
    ":material/calculate: Math and timezone check": (
        "Calculate (17.5 / 100 * 2340) + sqrt(144) and check the current time in Asia/Kolkata."
    ),
    ":material/bookmark: Save a user preference": (
        "Remember that I prefer concise bullet-point answers."
    ),
    ":material/psychology: Explain Reciprocal Rank Fusion": (
        "Explain how Reciprocal Rank Fusion works in 3 concise bullet points."
    ),
}

st.set_page_config(
    page_title="Production Agentic AI Assistant",
    page_icon=":material/smart_toy:",
    layout="wide",
)


def _api_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(f"{API_URL}{path}", params=params)
        resp.raise_for_status()
        return resp.json()


def _api_post_json(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(f"{API_URL}{path}", json=payload)
        resp.raise_for_status()
        return resp.json()


def _api_delete(path: str) -> None:
    with httpx.Client(timeout=15.0) as client:
        resp = client.delete(f"{API_URL}{path}")
        resp.raise_for_status()


def _stream_chat(
    *,
    message: str,
    session_id: str,
    user_id: str,
    mode: str,
):
    payload = {
        "message": message,
        "session_id": session_id,
        "user_id": user_id,
        "mode": mode,
    }
    with httpx.Client(timeout=90.0) as client:
        with client.stream("POST", f"{API_URL}/api/v1/chat/stream", json=payload) as resp:
            resp.raise_for_status()
            event_type = "message"
            for line in resp.iter_lines():
                if not line:
                    continue
                if line.startswith("event:"):
                    event_type = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    raw_data = line.split(":", 1)[1].strip()
                    if raw_data:
                        yield event_type, json.loads(raw_data)


# Initialize session state cleanly in one place
st.session_state.setdefault("chats", {})
st.session_state.setdefault("active_session_id", f"sess-{uuid.uuid4().hex[:6]}")
st.session_state.setdefault("user_id", "default-user")
st.session_state.setdefault("agent_mode", "auto")

active_id: str = st.session_state["active_session_id"]
chats: dict[str, list[dict[str, Any]]] = st.session_state["chats"]
messages: list[dict[str, Any]] = chats.setdefault(active_id, [])


def _new_chat() -> None:
    if chats.get(st.session_state["active_session_id"]):
        st.session_state["active_session_id"] = f"sess-{uuid.uuid4().hex[:6]}"


def _open_chat(cid: str) -> None:
    st.session_state["active_session_id"] = cid


with st.sidebar:
    st.subheader("Workspace controls")
    st.text_input("User ID", key="user_id")
    st.segmented_control(
        "Agent routing mode",
        options=["auto", "rag", "tools", "direct"],
        format_func=lambda v: {"auto": "Auto", "rag": "RAG", "tools": "Tools", "direct": "Direct"}[v],
        key="agent_mode",
    )
    st.button(
        "New conversation",
        icon=":material/edit_square:",
        width="stretch",
        on_click=_new_chat,
    )

    if any(chats.values()):
        st.caption("Recent conversations")
        with st.container(gap=None):
            for cid, hist in reversed(list(chats.items())):
                if not hist:
                    continue
                preview = hist[0]["content"][:40]
                label = f"**{preview}**" if cid == active_id else preview
                st.button(
                    label,
                    type="tertiary",
                    key=f"chat_btn_{cid}",
                    on_click=_open_chat,
                    args=(cid,),
                )

    st.divider()
    try:
        health = _api_get("/health")
        llm_info = health.get("llm", {})
        st.success(
            f"{llm_info.get('provider', 'llm')} · {llm_info.get('default_model', '')}",
            icon=":material/check_circle:",
        )
    except Exception as exc:
        st.error(f"Backend unreachable at {API_URL}: {exc}", title="API offline")

chat_tab, docs_tab, memory_tab, metrics_tab = st.tabs(
    ["Assistant chat", "Knowledge base", "Long-term memory", "Observability"],
    on_change="rerun",
)

with chat_tab:
    st.title("Production agentic AI assistant")
    st.caption(
        "Multi-agent supervisor with self-correcting hybrid RAG, tool execution, memory, and open-source LLM fallback."
    )

    for msg in messages:
        with st.chat_message(msg["role"]):
            if steps := msg.get("steps"):
                label = f"Agent execution ({len(steps)} step{'s' if len(steps) != 1 else ''})"
                with st.status(label, type="compact", state="complete"):
                    for step in steps:
                        with st.status(step["label"], type="step", state="complete"):
                            st.markdown(step["detail"])
            st.markdown(msg["content"])
            if sources := msg.get("sources"):
                with st.expander("Sources"):
                    for src in sources:
                        st.markdown(f"- **[{src.get('citation_id')}] {src.get('source')}**: {src.get('excerpt', '')}")
            if meta := msg.get("meta"):
                st.caption(meta)

    suggestions_slot = st.empty()
    prompt = st.chat_input(
        "Ask about documents, run calculations, save preferences, or chat directly",
        submit_mode="disable",
    )

    if not messages:
        selected = suggestions_slot.pills(
            "Suggested prompts",
            list(SUGGESTIONS.keys()),
            label_visibility="collapsed",
        )
        if selected:
            prompt = SUGGESTIONS[selected]
        if prompt:
            suggestions_slot.empty()

    if prompt:
        messages.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        recorded_steps: list[dict[str, str]] = []
        final_payload: dict[str, Any] = {}
        stream_error: str | None = None

        with st.chat_message("assistant"):
            thinking = st.status(":shimmer[Running multi-agent workflow]", type="compact")
            try:
                for ev_type, ev_data in _stream_chat(
                    message=prompt,
                    session_id=active_id,
                    user_id=st.session_state["user_id"],
                    mode=st.session_state["agent_mode"],
                ):
                    if ev_type == "route":
                        lbl = f"Supervisor route: {ev_data.get('route')}"
                        det = ev_data.get("reason", "")
                        recorded_steps.append({"label": lbl, "detail": det})
                        s = thinking.status(lbl, type="step", state="complete")
                        s.markdown(det)
                    elif ev_type == "retrieval":
                        lbl = f"Hybrid RAG retrieval #{ev_data.get('attempt', 1)}"
                        det = f"Query: `{ev_data.get('query', '')}` · Hits: {ev_data.get('hits', 0)}"
                        recorded_steps.append({"label": lbl, "detail": det})
                        s = thinking.status(lbl, type="step", state="complete")
                        s.markdown(det)
                    elif ev_type == "tool_call":
                        lbl = f"Tool call: {ev_data.get('name')}"
                        det = f"```json\n{json.dumps(ev_data.get('arguments', {}), indent=2)}\n```"
                        recorded_steps.append({"label": lbl, "detail": det})
                        s = thinking.status(lbl, type="step", state="complete")
                        s.markdown(det)
                    elif ev_type == "tool_result":
                        lbl = f"Tool output: {ev_data.get('name')}"
                        det = str(ev_data.get("output", ""))[:600]
                        recorded_steps.append({"label": lbl, "detail": det})
                        s = thinking.status(lbl, type="step", state="complete")
                        s.markdown(det)
                    elif ev_type == "final":
                        final_payload = ev_data
                    elif ev_type == "error":
                        stream_error = ev_data.get("message", "Unknown streaming error.")
                thinking.update(
                    label=f"Completed via {final_payload.get('route', 'agent')} in {final_payload.get('latency_ms', 0)} ms",
                    state="error" if stream_error else "complete",
                )
            except Exception as exc:
                stream_error = str(exc)
                thinking.update(label="Agent request failed", state="error")

            if stream_error:
                st.error(stream_error, title="Request error")
                answer_text = f"Error: {stream_error}"
            else:
                answer_text = final_payload.get("answer", "")
                st.markdown(answer_text)

            sources = final_payload.get("sources", [])
            if sources:
                with st.expander("Sources"):
                    for src in sources:
                        st.markdown(f"- **[{src.get('citation_id')}] {src.get('source')}**: {src.get('excerpt', '')}")

            usage = final_payload.get("usage", {})
            meta_line = (
                f"Route: {final_payload.get('route', 'n/a')} · "
                f"Model: {final_payload.get('model', 'n/a')} · "
                f"Tokens: {usage.get('total_tokens', 0)} · "
                f"Latency: {final_payload.get('latency_ms', 0)} ms"
            )
            st.caption(meta_line)

        messages.append(
            {
                "id": uuid.uuid4().hex,
                "role": "assistant",
                "content": answer_text,
                "steps": recorded_steps,
                "sources": sources,
                "meta": meta_line,
            }
        )
        chats[active_id] = chats.pop(active_id)
        st.rerun()

if docs_tab.open:
    with docs_tab:
        st.subheader("Document ingestion and vector store")
        uploaded = st.file_uploader(
            "Upload documents to index",
            type=["txt", "md", "pdf", "docx", "html", "csv", "json"],
            accept_multiple_files=True,
        )
        if st.button("Upload and index files", icon=":material/upload_file:", disabled=not uploaded):
            files_payload = [
                ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
                for f in uploaded
            ]
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(f"{API_URL}/api/v1/documents/upload", files=files_payload)
                resp.raise_for_status()
            st.success("Documents indexed into the hybrid vector store.")

        try:
            doc_data = _api_get("/api/v1/documents")
            stats = doc_data.get("stats", {})
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Documents", stats.get("document_count", 0), border=True, height="stretch")
            c2.metric("Chunks", stats.get("chunk_count", 0), border=True, height="stretch")
            c3.metric("Vector store", stats.get("vector_store", "local"), border=True, height="stretch")
            c4.metric("Embedder", stats.get("embedder", "local"), border=True, height="stretch")

            docs = doc_data.get("documents", [])
            if docs:
                st.dataframe(
                    pd.DataFrame(docs),
                    alt="Indexed knowledge base documents and chunk counts",
                    hide_index=True,
                )
        except Exception as exc:
            st.error(f"Could not load documents: {exc}")

if memory_tab.open:
    with memory_tab:
        st.subheader("Persistent user memories")
        try:
            mem_data = _api_get(f"/api/v1/memories/{st.session_state['user_id']}")
            mems = mem_data.get("memories", [])
            if mems:
                st.dataframe(
                    pd.DataFrame(mems)[["id", "key", "category", "content", "updated_at"]],
                    alt="Saved long-term user memories and preferences",
                    hide_index=True,
                )
            else:
                st.info("No long-term memories saved for this user yet.")
        except Exception as exc:
            st.error(f"Could not load memories: {exc}")

if metrics_tab.open:
    with metrics_tab:
        st.subheader("LLMOps metrics and traces")
        try:
            m = _api_get("/api/v1/observability/metrics")
            traces = _api_get("/api/v1/observability/traces", params={"limit": 25}).get("traces", [])
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total requests", m.get("total_requests", 0), border=True, height="stretch")
            k2.metric("Avg latency (ms)", m.get("avg_latency_ms", 0.0), border=True, height="stretch")
            k3.metric("Total tokens", m.get("total_tokens", 0), border=True, height="stretch")
            k4.metric("Fallback runs", m.get("fallback_count", 0), border=True, height="stretch")

            if traces:
                st.dataframe(
                    pd.DataFrame(traces),
                    alt="Recent multi-agent execution traces including route, provider, latency, and token usage",
                    hide_index=True,
                )
            else:
                st.info("No execution traces recorded yet.")
        except Exception as exc:
            st.error(f"Could not load observability data: {exc}")
