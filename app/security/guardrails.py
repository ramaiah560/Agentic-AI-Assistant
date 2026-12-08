"""Security guardrails: input validation, prompt-injection detection, PII/secret redaction, and API key auth."""

from __future__ import annotations

import hmac
import re
from typing import Annotated

from fastapi import Header, HTTPException, Request, status
from pydantic import BaseModel, Field

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "system_override",
        re.compile(
            r"\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_exfiltration",
        re.compile(
            r"\b(reveal|print|dump|leak|show)\s+(me\s+)?(your|the)\s+(hidden\s+)?(system\s+prompt|developer\s+instructions|api\s+keys?|secrets?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(you\s+are\s+now\s+DAN|do\s+anything\s+now|jailbreak\s+mode|bypass\s+all\s+guardrails)\b",
            re.IGNORECASE,
        ),
    ),
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key", re.compile(r"\b(?:sk|gsk|pcsk|lsv2|tvly|AIza|AQ\.[A-Za-z0-9_-]{8,})[A-Za-z0-9_.-]{8,}\b")),
)

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("phone", re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
)


class GuardrailResult(BaseModel):
    """Structured outcome from input or output guardrail inspection."""

    allowed: bool = True
    sanitized_text: str = ""
    flags: list[str] = Field(default_factory=list)
    redactions: list[str] = Field(default_factory=list)
    reason: str | None = None


def redact_secrets(text: str) -> str:
    """Mask common API keys and bearer secrets before logging or returning text."""
    cleaned = text
    for _, pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED_SECRET]", cleaned)
    return cleaned


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Redact common PII patterns (emails, phone numbers, SSNs) and report matched kinds."""
    cleaned = text
    found: list[str] = []
    for label, pattern in _PII_PATTERNS:
        if pattern.search(cleaned):
            found.append(label)
            cleaned = pattern.sub(f"[REDACTED_{label.upper()}]", cleaned)
    return cleaned, found


def evaluate_input_guardrails(
    text: str,
    *,
    enabled: bool = True,
    redact_user_pii: bool = False,
    max_length: int = 12000,
) -> GuardrailResult:
    """Validate, sanitize, and screen incoming user prompts."""
    cleaned = _CONTROL_CHARS_RE.sub("", text).strip()
    if not cleaned:
        return GuardrailResult(
            allowed=False,
            sanitized_text="",
            flags=["empty_input"],
            reason="Message cannot be empty.",
        )

    if len(cleaned) > max_length:
        return GuardrailResult(
            allowed=False,
            sanitized_text=cleaned[:max_length],
            flags=["max_length_exceeded"],
            reason=f"Message exceeds maximum allowed length of {max_length} characters.",
        )

    flags: list[str] = []
    redactions: list[str] = []

    if enabled:
        for flag_name, pattern in _INJECTION_PATTERNS:
            if pattern.search(cleaned):
                flags.append(flag_name)

        if flags:
            return GuardrailResult(
                allowed=False,
                sanitized_text=cleaned,
                flags=flags,
                reason=(
                    "Request blocked by security guardrails: potential prompt-injection or "
                    "credential-exfiltration attempt detected."
                ),
            )

    if redact_user_pii:
        cleaned, pii_found = redact_pii(cleaned)
        redactions.extend(pii_found)

    return GuardrailResult(
        allowed=True,
        sanitized_text=cleaned,
        flags=flags,
        redactions=redactions,
    )


def sanitize_output_text(text: str, *, redact_user_pii: bool = False) -> str:
    """Ensure model responses never leak API keys or (optionally) PII."""
    cleaned = redact_secrets(text)
    if redact_user_pii:
        cleaned, _ = redact_pii(cleaned)
    return cleaned


async def require_api_key(
    request: Request,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
) -> None:
    """Enforce API key authentication only when `API_AUTH_KEY` is configured."""
    settings = getattr(request.app.state, "settings", None)
    configured_secret = getattr(settings, "api_auth_key", None)
    if configured_secret is None:
        return

    expected = configured_secret.get_secret_value().strip()
    if not expected:
        return

    token = x_api_key
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()

    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )
