"""Centralized runtime configuration for the Whitman Birthday Card Agent.

All settings come from environment variables (with safe local defaults) or
Google Cloud Secret Manager via ``secrets.py``. No API keys or credentials are
ever hardcoded in this module.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Load a local .env file if present (ignored in git; no-op in Cloud Run).
load_dotenv(override=False)

APP_NAME = "birthday_card_agent"
DEFAULT_MAX_POEM_CHARACTERS = 500


def _env_bool(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable safely."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    """Parse an integer environment variable, enforcing a lower bound."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return max(minimum, value)


@dataclass(frozen=True)
class AgentSettings:
    """Immutable configuration snapshot shared across the application."""

    # Google Cloud / Vertex AI
    gcp_project: str | None
    gcp_location: str
    use_vertex_ai: bool
    agent_engine_id: str | None

    # Secret Manager
    use_secret_manager: bool
    gemini_api_key_secret_name: str
    database_url_secret_name: str

    # Strategic model routing tiers (lite -> fast -> reasoning)
    model_lite: str
    model_fast: str
    model_reasoning: str

    # Persistent session & memory storage
    session_database_url: str
    memory_sqlite_path: Path

    # Context compaction & caching
    compaction_interval: int
    compaction_overlap_size: int
    compaction_token_threshold: int
    compaction_event_retention_size: int
    context_cache_min_tokens: int
    context_cache_ttl_seconds: int
    context_cache_intervals: int

    # Observability & privacy
    log_level: str
    trace_exporter: str  # "none" | "console" | "otlp" | "gcp"
    otlp_endpoint: str
    service_name: str
    enable_cloud_dlp: bool
    model_armor_template: str | None

    # Birthday card constraints & local output paths
    max_poem_characters: int
    card_output_dir: Path
    email_outbox_dir: Path
    http_timeout_seconds: float


def load_settings() -> AgentSettings:
    """Build an ``AgentSettings`` instance from the current environment."""
    return AgentSettings(
        gcp_project=os.getenv("GOOGLE_CLOUD_PROJECT") or None,
        gcp_location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
        use_vertex_ai=_env_bool("GOOGLE_GENAI_USE_VERTEXAI", default=False),
        agent_engine_id=os.getenv("AGENT_ENGINE_ID") or None,
        use_secret_manager=_env_bool("USE_SECRET_MANAGER", default=False),
        gemini_api_key_secret_name=os.getenv("GEMINI_API_KEY_SECRET_NAME", "gemini-api-key"),
        database_url_secret_name=os.getenv(
            "DATABASE_URL_SECRET_NAME", "birthday-agent-database-url"
        ),
        model_lite=os.getenv("MODEL_LITE", "gemini-3.5-flash-lite"),
        model_fast=os.getenv("MODEL_FAST", "gemini-3.5-flash"),
        model_reasoning=os.getenv("MODEL_REASONING", "gemini-4-neon"),
        session_database_url=os.getenv(
            "SESSION_DATABASE_URL", "sqlite+aiosqlite:///./data/sessions.db"
        ),
        memory_sqlite_path=Path(os.getenv("MEMORY_SQLITE_PATH", "./data/memory.db")),
        compaction_interval=_env_int("COMPACTION_INTERVAL", 4, minimum=1),
        compaction_overlap_size=_env_int("COMPACTION_OVERLAP_SIZE", 1, minimum=0),
        compaction_token_threshold=_env_int("COMPACTION_TOKEN_THRESHOLD", 8000, minimum=256),
        compaction_event_retention_size=_env_int("COMPACTION_EVENT_RETENTION_SIZE", 6, minimum=1),
        context_cache_min_tokens=_env_int("CONTEXT_CACHE_MIN_TOKENS", 4096, minimum=0),
        context_cache_ttl_seconds=_env_int("CONTEXT_CACHE_TTL_SECONDS", 1800, minimum=60),
        context_cache_intervals=_env_int("CONTEXT_CACHE_INTERVALS", 10, minimum=1),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        trace_exporter=os.getenv("TRACE_EXPORTER", "none").strip().lower(),
        otlp_endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318/v1/traces"),
        service_name=os.getenv("OTEL_SERVICE_NAME", "whitman-birthday-card-agent"),
        enable_cloud_dlp=_env_bool("ENABLE_CLOUD_DLP", default=False),
        model_armor_template=os.getenv("MODEL_ARMOR_TEMPLATE") or None,
        max_poem_characters=_env_int(
            "MAX_POEM_CHARACTERS", DEFAULT_MAX_POEM_CHARACTERS, minimum=50
        ),
        card_output_dir=Path(os.getenv("CARD_OUTPUT_DIR", "./output/cards")),
        email_outbox_dir=Path(os.getenv("EMAIL_OUTBOX_DIR", "./output/outbox")),
        http_timeout_seconds=float(os.getenv("HTTP_TIMEOUT_SECONDS", "6.0")),
    )


@lru_cache(maxsize=1)
def get_settings() -> AgentSettings:
    """Return the cached application settings."""
    return load_settings()
