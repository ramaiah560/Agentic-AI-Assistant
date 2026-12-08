"""Environment-driven application configuration validated via Pydantic."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Environment = Literal["development", "staging", "production"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
LLMProvider = Literal["auto", "groq", "gemini", "openai"]
EmbeddingProvider = Literal["auto", "gemini", "local", "openai"]
VectorStoreBackend = Literal["local", "pinecone"]


class Settings(BaseSettings):
    """Central configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application metadata
    app_name: str = Field(default="Production Agentic AI Assistant", min_length=1)
    app_version: str = Field(default="1.0.0", min_length=1)
    environment: Environment = Field(default="development")
    debug: bool = Field(default=False)
    log_level: LogLevel = Field(default="INFO")

    # API server settings
    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: str | list[str] = Field(
        default="http://localhost:8501,http://127.0.0.1:8501"
    )

    # Active LLM provider settings
    llm_provider: LLMProvider = Field(default="gemini")
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1536, ge=64, le=32768)
    llm_fallback_enabled: bool = Field(default=True)
    llm_fallback_provider: Literal["groq", "gemini", "openai"] = Field(default="gemini")

    # Groq open-source / free-tier API configuration
    groq_api_key: SecretStr | None = Field(default=None)
    groq_base_url: str = Field(default="https://api.groq.com/openai/v1", min_length=1)
    groq_default_model: str = Field(default="openai/gpt-oss-120b", min_length=1)
    groq_fast_model: str = Field(default="openai/gpt-oss-20b", min_length=1)

    # Google Gemini / Open-Weights Gemma API configuration
    gemini_api_key: SecretStr | None = Field(default=None)
    google_api_key: SecretStr | None = Field(default=None)
    gemini_default_model: str = Field(default="gemini-3.5-flash", min_length=1)
    gemini_fast_model: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    gemini_api_version: str | None = Field(default=None)

    # OpenAI / OpenAI-compatible API configuration (Ollama, vLLM, OpenRouter, etc.)
    openai_api_key: SecretStr | None = Field(default=None)
    openai_base_url: str | None = Field(default=None)
    openai_organization: str | None = Field(default=None)
    openai_default_model: str = Field(default="gpt-4o-mini", min_length=1)

    # Embeddings & RAG
    embedding_provider: EmbeddingProvider = Field(default="auto")
    gemini_embedding_model: str = Field(default="gemini-embedding-001", min_length=1)
    openai_embedding_model: str = Field(default="text-embedding-3-small", min_length=1)
    embedding_dimension: int = Field(default=384, ge=64, le=3072)
    vector_store: VectorStoreBackend = Field(default="local")
    pinecone_api_key: SecretStr | None = Field(default=None)
    pinecone_index: str = Field(default="agentic-rag", min_length=1)
    pinecone_namespace: str = Field(default="assistant-docs", min_length=1)
    chunk_size: int = Field(default=900, ge=150, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    rag_top_k: int = Field(default=5, ge=1, le=25)
    rag_max_rewrites: int = Field(default=2, ge=0, le=5)

    # Agent, Memory & Persistence paths
    data_dir: str = Field(default="data", min_length=1)
    sqlite_db_path: str = Field(default="data/assistant.db", min_length=1)
    knowledge_dir: str = Field(default="data/knowledge", min_length=1)
    agent_max_steps: int = Field(default=8, ge=1, le=20)
    agent_tool_timeout_seconds: float = Field(default=20.0, gt=0.0, le=120.0)
    memory_recall_k: int = Field(default=5, ge=1, le=20)
    short_term_history_limit: int = Field(default=20, ge=2, le=100)
    summarize_after_messages: int = Field(default=16, ge=4, le=200)

    # Security & Guardrails
    guardrails_enabled: bool = Field(default=True)
    pii_redaction_enabled: bool = Field(default=False)
    api_auth_key: SecretStr | None = Field(default=None)

    # Observability / LangSmith
    langsmith_tracing: bool = Field(default=False)
    langsmith_api_key: SecretStr | None = Field(default=None)
    langchain_api_key: SecretStr | None = Field(default=None)
    langsmith_project: str = Field(default="agentic-ai-assistant", min_length=1)

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        """Normalize log level names so lowercase env vars work seamlessly."""
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator(
        "llm_provider", "llm_fallback_provider", "embedding_provider", "vector_store", mode="before"
    )
    @classmethod
    def normalize_provider_name(cls, value: str) -> str:
        """Normalize provider names so `GEMINI` / `OpenAI` / `GROQ` work cleanly."""
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator(
        "gemini_api_key",
        "google_api_key",
        "openai_api_key",
        "groq_api_key",
        "pinecone_api_key",
        "api_auth_key",
        "langsmith_api_key",
        "langchain_api_key",
        mode="before",
    )
    @classmethod
    def normalize_blank_secret(cls, value: str | SecretStr | None) -> str | SecretStr | None:
        """Treat empty string values in `.env` as unset rather than an invalid key."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator(
        "gemini_api_version", "openai_base_url", "openai_organization", mode="before"
    )
    @classmethod
    def normalize_blank_optional_str(cls, value: str | None) -> str | None:
        """Treat empty optional URL, API version, or org strings as None."""
        if isinstance(value, str) and not value.strip():
            return None
        return value.strip() if isinstance(value, str) else value

    @field_validator("cors_origins", mode="after")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        """Support comma-separated strings or JSON lists for CORS origins."""
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return [origin.strip() for origin in value if origin.strip()]

    @property
    def resolved_gemini_api_key(self) -> SecretStr | None:
        """Prefer GEMINI_API_KEY and fall back to GOOGLE_API_KEY when provided."""
        if self.gemini_api_key and self.gemini_api_key.get_secret_value().strip():
            return self.gemini_api_key
        if self.google_api_key and self.google_api_key.get_secret_value().strip():
            return self.google_api_key
        return None

    @property
    def resolved_langsmith_api_key(self) -> SecretStr | None:
        """Return LANGSMITH_API_KEY or LANGCHAIN_API_KEY when configured."""
        if self.langsmith_api_key and self.langsmith_api_key.get_secret_value().strip():
            return self.langsmith_api_key
        if self.langchain_api_key and self.langchain_api_key.get_secret_value().strip():
            return self.langchain_api_key
        return None

    @property
    def is_groq_configured(self) -> bool:
        """Return True when a non-empty Groq API key is configured."""
        return bool(self.groq_api_key and self.groq_api_key.get_secret_value().strip())

    @property
    def is_gemini_configured(self) -> bool:
        """Return True when a non-empty Gemini or Google API key is configured."""
        return self.resolved_gemini_api_key is not None

    @property
    def is_openai_configured(self) -> bool:
        """Return True when OpenAI key or a custom OpenAI-compatible base URL is configured."""
        return bool(self.openai_api_key and self.openai_api_key.get_secret_value().strip())

    @property
    def resolved_llm_provider(self) -> Literal["groq", "gemini", "openai"]:
        """Resolve `"auto"` to the highest-priority configured provider."""
        if self.llm_provider != "auto":
            return self.llm_provider
        if self.is_groq_configured:
            return "groq"
        if self.is_gemini_configured:
            return "gemini"
        if self.is_openai_configured or self.openai_base_url:
            return "openai"
        return "groq"

    @property
    def is_llm_configured(self) -> bool:
        """Return True when the active LLM provider has credentials configured."""
        provider = self.resolved_llm_provider
        if provider == "groq":
            return self.is_groq_configured
        if provider == "gemini":
            return self.is_gemini_configured
        return self.is_openai_configured or bool(self.openai_base_url)

    @property
    def is_pinecone_configured(self) -> bool:
        """Return True when a Pinecone API key is present."""
        return bool(self.pinecone_api_key and self.pinecone_api_key.get_secret_value().strip())

    def ensure_data_dirs(self) -> None:
        """Create local runtime directories for SQLite, vector store, and knowledge docs."""
        Path(self.data_dir).mkdir(parents=True, exist_ok=True)
        Path(self.knowledge_dir).mkdir(parents=True, exist_ok=True)
        Path(self.sqlite_db_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance so `.env` is parsed once per process."""
    return Settings()
