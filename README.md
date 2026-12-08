# Production Agentic AI Assistant

A modular, production-oriented **Multi-Agent AI Assistant** built with **FastAPI**, **LangGraph**, **Hybrid RAG**, **Tool Execution**, **Persistent Memory**, **Security Guardrails**, and **LLMOps Observability** — designed to run out of the box with **open-source / free-tier APIs** (Groq open-weights models, Google Gemini / Gemma, or local Ollama/vLLM) and zero paid API keys required.

## Overview

Unlike a single-prompt chatbot, this assistant routes every request through a **LangGraph `StateGraph` Supervisor** that inspects security guardrails, recalls short- and long-term memory, selects the best specialist agent (`RAG`, `Tools`, or `Direct Chat`), and streams live execution steps over Server-Sent Events (SSE).

```text
User Request
   │
   ▼
[ guard_and_recall ] ──(blocked)───────────────────────────┐
   │                                                       │
   ▼                                                       │
[ supervisor ] ──┬──► [ rag_agent ] (Hybrid RRF + Rewrite) ├──► [ finalize ] ──► Answer + Sources + Trace
                 ├──► [ tool_agent ] (Concurrent Tools)    │
                 └──► [ chat_agent ] (Conversational) ─────┘
```

## Key Features

- **Resilient Open-Source / Free-Tier LLM Layer**
  - Primary support for **Groq** open-weights models (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`).
  - Automatic failover via `FallbackLLMClient` to **Google Gemini / Open-Weights Gemma** (`gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemma-4-31b-it`).
  - Compatible with local **Ollama / vLLM** servers via `OPENAI_BASE_URL`.
- **LangGraph Supervisor & Multi-Agent Workflow**
  - **`guard_and_recall`**: Screens inputs for prompt injection / secret exfiltration and recalls session history + user preferences.
  - **`supervisor`**: Classifies intent and routes dynamically to `rag_agent`, `tool_agent`, or `chat_agent`.
  - **`rag_agent` (Self-Correcting RAG)**: Retrieves chunks, grades relevance, rewrites weak queries (up to `RAG_MAX_REWRITES`), and generates grounded answers with inline `[S1]` citations.
  - **`tool_agent` (Concurrent ReAct)**: Runs tool calls with per-tool timeouts and feeds results back into the reasoning loop.
  - **`finalize`**: Redacts accidental secret/PII leakage, persists conversation history, triggers periodic session summarization, and logs telemetry.
- **Hybrid Multi-Document RAG**
  - Ingests `.pdf`, `.docx`, `.md`, `.txt`, `.html`, `.csv`, and `.json` with SHA-256 deduplication and heading-aware chunking.
  - Combines dense vector similarity (`gemini-embedding-001` with offline deterministic local fallback) and sparse **Okapi BM25** via **Reciprocal Rank Fusion (RRF)**.
  - Persists locally by default (`data/vector_store.json`) with optional **Pinecone** cloud vector support.
- **Built-in Tools**
  - Safe AST `calculator`, timezone-aware `current_datetime`, `search_knowledge_base`, `save_user_memory`, `recall_user_memory`, and zero-key `wikipedia_lookup`.
- **Short- & Long-Term Memory**
  - SQLite-backed persistence (`data/assistant.db`) for multi-turn conversation history, conversation summaries, and deduplicated per-user facts/preferences.
- **Security & LLMOps Observability**
  - Prompt-injection blocking, API key/PII redaction, optional `X-API-Key` / Bearer authentication, latency/token metrics, execution trace history, and optional **LangSmith** tracing.
- **Dual UIs & Docker Packaging**
  - Built-in real-time SSE Web UI (`/ui`), interactive **Streamlit** frontend (`frontend/streamlit_app.py`), Swagger API docs (`/docs`), plus `Dockerfile` and `docker-compose.yml`.

## Project Structure

```text
AGENTIC_AI_ASSISTANT/
├── app/
│   ├── agents/          # Supervisor router, self-correcting RAG, ReAct tool & chat agents
│   ├── api/routes/      # FastAPI endpoints: /health, /api/v1/chat, /documents, /memories, /observability
│   ├── config/          # Pydantic environment settings (.env)
│   ├── graph/           # LangGraph StateGraph workflow & SSE streaming orchestrator
│   ├── llm/             # Groq, Gemini/Gemma, OpenAI-compatible & automatic fallback clients
│   ├── memory/          # SQLite persistence for sessions, summaries, user memories & traces
│   ├── observability/   # Structured logging, metrics aggregation & LangSmith integration
│   ├── rag/             # Multi-format loader, chunker, embedders & hybrid dense+BM25 vector store
│   ├── security/        # Input/output guardrails, secret/PII redaction & API key auth
│   ├── static/          # Built-in SSE Web UI (/ui)
│   ├── tools/           # ToolRegistry and built-in tools
│   └── main.py          # FastAPI app factory and lifespan lifecycle
├── data/knowledge/      # Starter documents auto-indexed on startup
├── frontend/            # Streamlit UI (streamlit_app.py)
├── tests/unit/          # Automated unit & integration test suite
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## Quick Start (Open-Source / Free-Tier APIs)

### 1. Create and Activate Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure `.env`

Copy `.env.example` to `.env` and set your open-source / free-tier credentials:

- `GROQ_API_KEY` — Open-weights models (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`)
- `GEMINI_API_KEY` / `GOOGLE_API_KEY` — Automatic fallback (`gemini-3.5-flash`, open-weights `gemma-4-31b-it`, and `gemini-embedding-001`)
- Optional `OPENAI_BASE_URL` (for Ollama / vLLM), `PINECONE_API_KEY`, and `LANGSMITH_API_KEY`.

### 3. Run the FastAPI Server & Built-In Web UI

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open:
- Web UI: `http://127.0.0.1:8000/ui`
- OpenAPI Docs: `http://127.0.0.1:8000/docs`
- Health / Readiness: `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/health/ready?verify_llm=true`

### 4. Run the Optional Streamlit Frontend

```powershell
streamlit run frontend/streamlit_app.py --server.port 8501
```

### 5. Run All Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
