"""SQLite-backed short-term conversation memory, long-term user memory, and trace store."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.observability.metrics import TraceRecord, summarize_traces

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class MemoryStore:
    """Thread-safe persistent store for conversations, user memories, and traces."""

    def __init__(
        self,
        db_path: str = "data/assistant.db",
        short_term_limit: int = 20,
    ) -> None:
        self.db_path = db_path
        self.short_term_limit = short_term_limit
        self._lock = threading.RLock()
        self._is_memory = db_path == ":memory:"
        if not self._is_memory:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_session_id
                    ON messages(session_id, id);

                CREATE TABLE IF NOT EXISTS user_memories (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    memory_key TEXT NOT NULL,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memories_user_id
                    ON user_memories(user_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    route TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    fallback_used INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    tool_calls_count INTEGER NOT NULL DEFAULT 0,
                    citations_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'ok',
                    error TEXT,
                    path_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_traces_created_at
                    ON traces(created_at DESC);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Short-term session history & summaries
    # ------------------------------------------------------------------

    def get_session_summary(self, session_id: str) -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT summary FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return str(row["summary"]) if row else ""

    def update_session_summary(self, session_id: str, user_id: str, summary: str) -> None:
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions (session_id, user_id, summary, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    summary = excluded.summary,
                    updated_at = excluded.updated_at
                """,
                (session_id, user_id, summary.strip(), now, now),
            )
            self._conn.commit()

    def get_history(
        self, session_id: str, limit: int | None = None
    ) -> list[dict[str, str]]:
        effective_limit = limit if limit is not None else self.short_term_limit
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT role, content FROM (
                    SELECT id, role, content
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                ) sub
                ORDER BY id ASC
                """,
                (session_id, effective_limit),
            ).fetchall()
            return [{"role": str(r["role"]), "content": str(r["content"])} for r in rows]

    def get_session_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, role, content, metadata_json, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                try:
                    meta = json.loads(r["metadata_json"] or "{}")
                except json.JSONDecodeError:
                    meta = {}
                out.append(
                    {
                        "id": r["id"],
                        "role": r["role"],
                        "content": r["content"],
                        "metadata": meta,
                        "created_at": r["created_at"],
                    }
                )
            return out

    def count_session_messages(self, session_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def append_turn(
        self,
        session_id: str,
        user_id: str,
        user_message: str,
        assistant_message: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        now = _utc_now()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions (session_id, user_id, summary, created_at, updated_at)
                VALUES (?, ?, '', ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET updated_at = excluded.updated_at
                """,
                (session_id, user_id, now, now),
            )
            self._conn.execute(
                """
                INSERT INTO messages (session_id, role, content, metadata_json, created_at)
                VALUES (?, 'user', ?, '{}', ?)
                """,
                (session_id, user_message, now),
            )
            self._conn.execute(
                """
                INSERT INTO messages (session_id, role, content, metadata_json, created_at)
                VALUES (?, 'assistant', ?, ?, ?)
                """,
                (session_id, assistant_message, meta_json, now),
            )
            self._conn.commit()

    def list_sessions(self, user_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            if user_id:
                rows = self._conn.execute(
                    """
                    SELECT s.session_id, s.user_id, s.summary, s.created_at, s.updated_at,
                           COUNT(m.id) AS message_count
                    FROM sessions s
                    LEFT JOIN messages m ON m.session_id = s.session_id
                    WHERE s.user_id = ?
                    GROUP BY s.session_id
                    ORDER BY s.updated_at DESC
                    LIMIT ?
                    """,
                    (user_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT s.session_id, s.user_id, s.summary, s.created_at, s.updated_at,
                           COUNT(m.id) AS message_count
                    FROM sessions s
                    LEFT JOIN messages m ON m.session_id = s.session_id
                    GROUP BY s.session_id
                    ORDER BY s.updated_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def clear_session(self, session_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM messages WHERE session_id = ?", (session_id,)
            )
            cur2 = self._conn.execute(
                "DELETE FROM sessions WHERE session_id = ?", (session_id,)
            )
            self._conn.commit()
            return (cur.rowcount + cur2.rowcount) > 0

    # ------------------------------------------------------------------
    # Long-term user memory
    # ------------------------------------------------------------------

    def save_memory(
        self,
        user_id: str,
        key: str,
        content: str,
        category: str = "general",
    ) -> dict[str, Any]:
        norm_key = re.sub(r"[^a-z0-9_]+", "_", key.strip().lower()).strip("_") or "fact"
        clean_content = content.strip()
        now = _utc_now()

        with self._lock:
            existing = self._conn.execute(
                """
                SELECT id, content FROM user_memories
                WHERE user_id = ? AND (memory_key = ? OR LOWER(content) = LOWER(?))
                LIMIT 1
                """,
                (user_id, norm_key, clean_content),
            ).fetchone()

            if existing:
                memory_id = str(existing["id"])
                self._conn.execute(
                    """
                    UPDATE user_memories
                    SET memory_key = ?, content = ?, category = ?, updated_at = ?
                    WHERE id = ? AND user_id = ?
                    """,
                    (norm_key, clean_content, category.strip() or "general", now, memory_id, user_id),
                )
            else:
                memory_id = str(uuid.uuid4())[:12]
                self._conn.execute(
                    """
                    INSERT INTO user_memories (id, user_id, memory_key, content, category, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (memory_id, user_id, norm_key, clean_content, category.strip() or "general", now, now),
                )
            self._conn.commit()
            return {
                "id": memory_id,
                "user_id": user_id,
                "key": norm_key,
                "content": clean_content,
                "category": category.strip() or "general",
                "updated_at": now,
            }

    def list_memories(self, user_id: str, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, user_id, memory_key AS key, content, category, created_at, updated_at
                FROM user_memories
                WHERE user_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def recall_memories(
        self, user_id: str, query: str, k: int = 5
    ) -> list[dict[str, Any]]:
        memories = self.list_memories(user_id, limit=200)
        if not memories:
            return []

        q_tokens = _tokenize(query)
        q_lower = query.strip().lower()
        scored: list[tuple[float, int, dict[str, Any]]] = []
        for idx, mem in enumerate(memories):
            haystack = f"{mem['key']} {mem['category']} {mem['content']}"
            m_tokens = _tokenize(haystack)
            overlap = len(q_tokens & m_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
            substr_bonus = 0.25 if q_lower and q_lower in haystack.lower() else 0.0
            recency_bonus = max(0.0, 0.1 - idx * 0.002)
            score = overlap + substr_bonus + recency_bonus
            scored.append((score, -idx, mem))

        scored.sort(reverse=True, key=lambda item: (item[0], item[1]))
        return [item[2] for item in scored[:k]]

    def delete_memory(self, user_id: str, memory_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM user_memories WHERE user_id = ? AND id = ?",
                (user_id, memory_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Observability traces & metrics
    # ------------------------------------------------------------------

    def record_trace(self, trace: TraceRecord) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO traces (
                    trace_id, session_id, user_id, route, provider, model,
                    fallback_used, latency_ms, prompt_tokens, completion_tokens,
                    total_tokens, tool_calls_count, citations_count, status,
                    error, path_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.trace_id,
                    trace.session_id,
                    trace.user_id,
                    trace.route,
                    trace.provider,
                    trace.model,
                    1 if trace.fallback_used else 0,
                    trace.latency_ms,
                    trace.prompt_tokens,
                    trace.completion_tokens,
                    trace.total_tokens,
                    trace.tool_calls_count,
                    trace.citations_count,
                    trace.status,
                    trace.error,
                    json.dumps(trace.path),
                    trace.created_at,
                ),
            )
            self._conn.commit()

    def list_traces(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM traces
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["fallback_used"] = bool(d.get("fallback_used"))
                try:
                    d["path"] = json.loads(d.pop("path_json", "[]") or "[]")
                except json.JSONDecodeError:
                    d["path"] = []
                out.append(d)
            return out

    def get_metrics_summary(self) -> dict[str, Any]:
        traces = self.list_traces(limit=500)
        return summarize_traces(traces)
