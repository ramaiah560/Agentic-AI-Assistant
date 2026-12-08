# Production Agentic AI Assistant

A modular, production-oriented **Multi-Agent AI Assistant** built with **FastAPI**, **LangGraph**, **Hybrid RAG**, **Tool Execution**, **Persistent Memory**, **Security Guardrails**, and **LLMOps Observability** — designed to run out of the box with **open-source / free-tier APIs** (Groq open-weights models, Google Gemini / Gemma, or local Ollama/vLLM) and zero paid API keys required.

---

## Project Overview

Unlike a traditional single-prompt chatbot that relies only on static model weights, this assistant acts as a **goal-directed agentic system**:

1. **Validates safety first** — screens incoming prompts for prompt injection and secret exfiltration, and sanitizes outputs.
2. **Remembers context across turns and sessions** — recalls both recent conversation history (with automatic summarization) and durable per-user facts/preferences stored in SQLite.
3. **Routes intelligently via a LangGraph Supervisor** — inspects each query and dispatches it to the right specialist:
   - **Self-Correcting RAG Agent** for document-grounded Q&A with `[S1]` inline citations.
   - **Concurrent ReAct Tool Agent** for exact calculations, timezones, memory persistence, KB queries, and Wikipedia lookup.
   - **Direct Chat Agent** for general reasoning, coding assistance, and conversational follow-ups.
4. **Runs without paid LLM keys** — uses open-weights models on **Groq** (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`) as the primary engine with automatic failover to **Google Gemini / Gemma** (`gemini-3.5-flash`, `gemma-4-31b-it`), or any local OpenAI-compatible server (`Ollama` / `vLLM`).
5. **Streams live progress and tracks telemetry** — emits real-time Server-Sent Events (`guardrail`, `route`, `retrieval`, `tool_call`, `tool_result`, `token`, `final`) and records latency, token usage, fallback events, and execution traces.

---

## Architecture

### System Architecture

```mermaid
flowchart TB
    subgraph Clients["Client Interfaces"]
        WebUI["Built-in SSE Web UI (/ui)"]
        StreamlitUI["Streamlit UI (port 8501)"]
        Swagger["REST & SSE API (/docs)"]
    end

    subgraph API["FastAPI Gateway & Security"]
        Routes["API Routes (/health, /api/v1/chat, /documents, /memories, /observability)"]
        Auth["Optional API Key Auth (X-API-Key / Bearer)"]
        Guard["Input & Output Guardrails (Injection Check, Secret & PII Redaction)"]
    end

    subgraph Orchestration["LangGraph StateGraph Orchestrator"]
        Recall["guard_and_recall"]
        Supervisor["supervisor Router (Fast Open-Weights LLM + Heuristics)"]
        RAGAgent["rag_agent (Retrieve -> Grade -> Query Rewrite -> Grounded Answer)"]
        ToolAgent["tool_agent (Concurrent ReAct Tool Loop)"]
        ChatAgent["chat_agent (Conversational Synthesis)"]
        Finalize["finalize (Output Sanitization, Memory Save, Summarize, Trace)"]
    end

    subgraph Services["Core Services & Storage"]
        LLM["LLM Abstraction (Groq Primary + Gemini/Gemma Fallback + Ollama/vLLM)"]
        RAG["Hybrid RAG Engine (Gemini/Local Embeddings + Okapi BM25 + RRF)"]
        Tools["ToolRegistry (calculator, current_datetime, search_kb, memory, wikipedia)"]
        DB[("SQLite Store (Sessions, Summaries, Long-Term Memories, Traces)")]
        VecDB[("Vector Store (Local JSON/NumPy or Pinecone)")]
        Obs["Observability (Structured Logs, Metrics & Optional LangSmith)"]
    end

    WebUI & StreamlitUI & Swagger --> Auth --> Routes --> Guard --> Recall
    Recall -->|"Blocked"| Finalize
    Recall -->|"Allowed"| Supervisor
    Supervisor -->|"rag"| RAGAgent
    Supervisor -->|"tools"| ToolAgent
    Supervisor -->|"direct"| ChatAgent
    RAGAgent & ToolAgent & ChatAgent --> Finalize

    Supervisor & RAGAgent & ToolAgent & ChatAgent --> LLM
    RAGAgent --> RAG --> VecDB
    ToolAgent --> Tools
    Tools --> RAG
    Tools --> DB
    Recall & Finalize --> DB
    Finalize --> Obs
```

### Layer Breakdown

| Layer | Module | Responsibility |
|---|---|---|
| **API Gateway** | `app/main.py`, `app/api/routes/` | FastAPI lifecycle, CORS, REST & SSE streaming (`/api/v1/chat/stream`), document upload, memory CRUD, and observability endpoints. |
| **Configuration** | `app/config/settings.py` | Typed Pydantic settings loaded from `.env` supporting `auto`, `groq`, `gemini`, and `openai`-compatible providers. |
| **LLM Abstraction** | `app/llm/` | Unified interface across `GroqClient`, `GeminiClient`, `OpenAIClient`, and `FallbackLLMClient` with normalized `ToolCall` and token `LLMUsage` schemas. |
| **LangGraph Workflow** | `app/graph/` | `StateGraph` (`AssistantGraphState`, `MemorySaver`) coordinating `guard_and_recall`, `supervisor`, specialist nodes, and `finalize`. |
| **Specialist Agents** | `app/agents/` | `SupervisorRouter`, self-correcting `RAGAgent` (relevance grader + query rewriter), concurrent `ToolReActAgent`, and `ChatAgent`. |
| **Hybrid RAG** | `app/rag/` | Multi-format extraction (`.pdf`, `.docx`, `.md`, `.txt`, `.html`, `.csv`, `.json`), SHA-256 deduplication, heading-aware chunking, dense + BM25 RRF retrieval. |
| **Tools** | `app/tools/` | Timeout-guarded `ToolRegistry` with AST-safe `calculator`, `current_datetime`, `search_knowledge_base`, `save_user_memory`, `recall_user_memory`, and `wikipedia_lookup`. |
| **Memory** | `app/memory/store.py` | Thread-safe SQLite store (`data/assistant.db`) for short-term history, automatic summaries, deduplicated long-term facts, and traces. |
| **Security** | `app/security/guardrails.py` | Prompt-injection/exfiltration blocking, secret and optional PII redaction, and `require_api_key` dependency. |
| **Observability** | `app/observability/` | Structured text/JSON logging, per-turn latency/token metrics, and optional LangSmith tracing. |
| **Frontends & Infra** | `app/static/index.html`, `frontend/streamlit_app.py`, `Dockerfile`, `docker-compose.yml` | Built-in dark SSE Web UI (`/ui`), interactive Streamlit dashboard, and containerized deployment. |

---

## Key Features

- **Resilient Open-Source / Free-Tier LLM Layer**: Primary **Groq** open-weights models (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) with automatic failover to **Google Gemini / Gemma** (`gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemma-4-31b-it`), plus `OPENAI_BASE_URL` support for **Ollama / vLLM**.
- **Self-Correcting Hybrid RAG**: Combines `gemini-embedding-001` (with offline `LocalHashEmbedder` fallback) and Okapi BM25 via Reciprocal Rank Fusion (RRF), grades retrieved chunks, rewrites weak queries automatically, and cites sources inline (`[S1]`, `[S2]`).
- **Concurrent ReAct Tool Execution**: Executes independent tool calls in parallel with configurable timeouts and feeds errors back safely as tool observations.
- **Persistent Short- & Long-Term Memory**: Remembers multi-turn conversation context (with periodic summarization) and recalls durable per-user facts across sessions.
- **Production Security & Observability**: Prompt-injection detection, credential redaction, trace persistence, aggregate metrics (`/api/v1/observability/metrics`), and LangSmith integration.

---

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

---

## Core API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health`, `/health/ready` | Liveness and readiness probes (`?verify_llm=true` tests live API connectivity) |
| `POST` | `/api/v1/chat` | Run a multi-agent turn and return answer, route, sources, usage, and latency |
| `POST` | `/api/v1/chat/stream` | Stream real-time SSE agent events (`guardrail`, `route`, `retrieval`, `tool_call`, `tool_result`, `token`, `final`) |
| `GET` / `DELETE` | `/api/v1/sessions/{session_id}` | Retrieve or clear conversation history and session summary |
| `POST` / `GET` / `DELETE` | `/api/v1/documents/*` | Upload files, ingest text notes, list indexed docs, or delete documents |
| `GET` / `POST` / `DELETE` | `/api/v1/memories/{user_id}` | Inspect, save, or delete persistent user memories |
| `GET` | `/api/v1/observability/metrics`, `/traces` | View aggregate metrics and recent execution traces |

---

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
