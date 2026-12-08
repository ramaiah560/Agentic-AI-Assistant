# Production Agentic AI Assistant — Architecture & User Guide

## Overview
This application is a modular, production-grade **Agentic AI Assistant** built with **FastAPI**, **LangGraph**, **Open-Source / Free-Tier LLMs (Groq Open-Weights & Google Gemini / Gemma)**, **Hybrid RAG (Dense + BM25 RRF)**, **Tool Execution**, **Short- & Long-Term Memory**, **Security Guardrails**, and **LLMOps Observability**.

## Supported Open-Source & Free-Tier Models
- **Primary (Groq):** `openai/gpt-oss-120b` for complex reasoning and `openai/gpt-oss-20b` for fast supervisor routing and retrieval grading. Also supports `qwen/qwen3.8-27b`.
- **Automatic Fallback (Google Gemini / Gemma):** `gemini-3.5-flash` and open-weights `gemma-4-31b-it`, plus `gemini-embedding-001` for semantic embeddings with automatic offline local fallback.
- **Local OpenAI-Compatible Runtimes:** Configure `OPENAI_BASE_URL` (for example `http://localhost:11434/v1` for Ollama or vLLM) with no paid API key required.

## Multi-Agent Routing
1. **Security Guardrails & Recall (`guard_and_recall`)**: Screens input for prompt injection and exfiltration attempts, optionally redacts PII, and recalls conversation history and durable user preferences.
2. **Supervisor Router (`supervisor`)**: Classifies each request into `rag`, `tools`, or `direct`.
3. **Self-Correcting RAG Agent (`rag_agent`)**: Runs hybrid dense + BM25 retrieval with Reciprocal Rank Fusion, grades retrieved chunks for relevance, rewrites weak queries up to `RAG_MAX_REWRITES` times, and generates grounded answers with inline citations `[S1]`, `[S2]`.
4. **Tool ReAct Agent (`tool_agent`)**: Executes safe AST math (`calculator`), timezone lookups (`current_datetime`), knowledge base searches (`search_knowledge_base`), persistent user memory (`save_user_memory`, `recall_user_memory`), and encyclopedic lookups (`wikipedia_lookup`).
5. **Direct Chat Agent (`chat_agent`)**: Answers conversational and analytical questions while honoring session summaries and long-term user preferences.

## Persistence & Observability
- Conversation turns, session summaries, long-term user memories, and execution traces are persisted in SQLite (`data/assistant.db`).
- Optional LangSmith tracing forwards telemetry when `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` is configured.
