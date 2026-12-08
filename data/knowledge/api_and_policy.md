# API Reference & Usage Policy

## Key HTTP Endpoints
- `GET /health` — Service liveness and local provider status.
- `GET /health/ready?verify_llm=true` — Readiness check with optional remote API verification.
- `POST /api/v1/chat` — Single-turn or multi-turn agentic response returning `route`, `answer`, `sources`, `path`, `usage`, and `latency_ms`.
- `POST /api/v1/chat/stream` — Server-Sent Events (SSE) stream emitting `guardrail`, `route`, `retrieval`, `tool_call`, `tool_result`, `token`, and `final` events.
- `POST /api/v1/documents/upload` — Upload `.pdf`, `.md`, `.txt`, `.docx`, `.html`, `.csv`, or `.json` files into the knowledge base.
- `GET /api/v1/memories/{user_id}` — Inspect long-term facts saved for a user.
- `GET /api/v1/observability/metrics` — Aggregate latency, token consumption, fallback count, and route distribution.

## Security & Support Policy
- API keys and credentials must only be stored in `.env` and are automatically masked in logs and model outputs.
- Standard support SLA is 24 hours for general inquiries and 4 hours for production outages.
- Uploaded files are deduplicated by SHA-256 hash before chunking and indexing.
