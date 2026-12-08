"""Unit tests for SQLite short-term history, long-term memory, and trace metrics."""

from __future__ import annotations

from app.memory import MemoryStore
from app.observability.metrics import TraceRecord


def test_short_term_session_lifecycle() -> None:
    store = MemoryStore(db_path=":memory:", short_term_limit=4)
    try:
        store.append_turn("s1", "u1", "Hi", "Hello!", {"route": "direct"})
        store.append_turn("s1", "u1", "How are you?", "Doing great!", {"route": "direct"})
        store.append_turn("s1", "u1", "What is 2+2?", "4", {"route": "tools"})

        history = store.get_history("s1")
        assert len(history) == 4
        assert history[0]["content"] == "How are you?"
        assert history[-1]["content"] == "4"

        store.update_session_summary("s1", "u1", "User greeted and asked math.")
        assert "math" in store.get_session_summary("s1")

        sessions = store.list_sessions("u1")
        assert len(sessions) == 1
        assert sessions[0]["message_count"] == 6

        assert store.clear_session("s1") is True
        assert store.get_history("s1") == []
    finally:
        store.close()


def test_long_term_memory_dedup_recall_and_delete() -> None:
    store = MemoryStore(db_path=":memory:")
    try:
        m1 = store.save_memory("alice", "preferred_language", "Prefer concise Python answers", "preference")
        m2 = store.save_memory("alice", "preferred language", "Prefer concise Hindi and Python answers", "preference")
        assert m1["id"] == m2["id"]  # normalized key deduplicates

        store.save_memory("alice", "role", "Senior ML engineer", "profile")
        recalled = store.recall_memories("alice", "What language do I prefer?", k=2)
        assert recalled[0]["key"] == "preferred_language"
        assert "Hindi" in recalled[0]["content"]

        assert store.delete_memory("alice", m1["id"]) is True
        assert len(store.list_memories("alice")) == 1
    finally:
        store.close()


def test_trace_persistence_and_metrics_summary() -> None:
    store = MemoryStore(db_path=":memory:")
    try:
        store.record_trace(
            TraceRecord(
                trace_id="t1",
                session_id="s1",
                user_id="u1",
                route="rag",
                provider="groq",
                model="openai/gpt-oss-120b",
                latency_ms=120.0,
                total_tokens=200,
                citations_count=2,
            )
        )
        store.record_trace(
            TraceRecord(
                trace_id="t2",
                session_id="s1",
                user_id="u1",
                route="tools",
                provider="gemini",
                model="gemini-3.5-flash",
                fallback_used=True,
                latency_ms=280.0,
                total_tokens=100,
                status="error",
                error="timeout",
            )
        )
        metrics = store.get_metrics_summary()
        assert metrics["total_requests"] == 2
        assert metrics["error_count"] == 1
        assert metrics["fallback_count"] == 1
        assert metrics["total_tokens"] == 300
        assert metrics["avg_latency_ms"] == 200.0
        assert metrics["routes"] == {"rag": 1, "tools": 1}
    finally:
        store.close()
