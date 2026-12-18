"""Persistent session state, long-term memory, compaction, and async consolidation.

This module covers three AgentOps pillars:
1. **Persistent Session State**: Uses ADK's ``DatabaseSessionService`` (SQLite
   locally, Cloud SQL PostgreSQL in production) or ``VertexAiSessionService``
   when ``AGENT_ENGINE_ID`` is set. Conversations survive restarts.
2. **Persistent Long-Term Memory**: Uses ``VertexAiMemoryBankService`` in
   Google Cloud production, or ADK's FTS5-backed ``SqliteMemoryService`` locally.
3. **Async Memory Operations**: ``AsyncMemoryConsolidator`` scrubs PII (via
   ``PiiRedactor``, optionally backed by Cloud DLP) and persists finished
   sessions in a **non-blocking background ``asyncio.Task``** so the user never
   waits for memory ingestion.
"""

from __future__ import annotations

import asyncio
import copy
from pathlib import Path

from google.adk.memory import (
    BaseMemoryService,
    SqliteMemoryService,
    VertexAiMemoryBankService,
)
from google.adk.sessions import (
    BaseSessionService,
    DatabaseSessionService,
    Session,
    VertexAiSessionService,
)
from opentelemetry import trace

from .config import AgentSettings, get_settings
from .observability.logging_config import get_logger
from .observability.pii_redaction import PiiRedactor, get_default_redactor
from .observability.tracing import get_tracer

logger = get_logger(__name__)


def _ensure_sqlite_parent_dir(db_url: str) -> None:
    """Create the parent folder for a file-based SQLite URL if needed."""
    for prefix in ("sqlite+aiosqlite:///", "sqlite:///"):
        if db_url.startswith(prefix):
            raw_path = db_url[len(prefix) :]
            if raw_path and raw_path != ":memory:":
                Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
            return


def create_session_service(
    settings: AgentSettings | None = None,
    *,
    database_url_override: str | None = None,
) -> BaseSessionService:
    """Build a persistent ADK session service (never ephemeral in-memory).

    - If ``AGENT_ENGINE_ID`` and ``GOOGLE_CLOUD_PROJECT`` are configured,
      connects to managed ``VertexAiSessionService``.
    - Otherwise uses ``DatabaseSessionService`` backed by SQLite (local dev) or
      PostgreSQL / Cloud SQL (production).
    """
    cfg = settings or get_settings()

    if cfg.agent_engine_id and cfg.gcp_project:
        logger.info(
            "session_service.initialized",
            backend="vertex_ai_session_service",
            location=cfg.gcp_location,
        )
        return VertexAiSessionService(
            project=cfg.gcp_project,
            location=cfg.gcp_location,
            agent_engine_id=cfg.agent_engine_id,
        )

    db_url = database_url_override or cfg.session_database_url
    _ensure_sqlite_parent_dir(db_url)
    backend_kind = db_url.split("://", maxsplit=1)[0]
    logger.info("session_service.initialized", backend="database", dialect=backend_kind)
    return DatabaseSessionService(db_url=db_url)


def create_memory_service(settings: AgentSettings | None = None) -> BaseMemoryService:
    """Build a persistent ADK long-term memory service.

    - Uses ``VertexAiMemoryBankService`` when ``AGENT_ENGINE_ID`` and
      ``GOOGLE_CLOUD_PROJECT`` are set.
    - Otherwise uses ``SqliteMemoryService`` (persistent SQLite with FTS5 search).
    """
    cfg = settings or get_settings()

    if cfg.agent_engine_id and cfg.gcp_project:
        logger.info(
            "memory_service.initialized",
            backend="vertex_ai_memory_bank",
            location=cfg.gcp_location,
        )
        return VertexAiMemoryBankService(
            project=cfg.gcp_project,
            location=cfg.gcp_location,
            agent_engine_id=cfg.agent_engine_id,
        )

    cfg.memory_sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(
        "memory_service.initialized",
        backend="sqlite_memory_service",
        path=str(cfg.memory_sqlite_path),
    )
    return SqliteMemoryService(db_path=cfg.memory_sqlite_path, fts="auto")


def compact_text_window(
    messages: list[str],
    *,
    max_total_chars: int = 2000,
    keep_recent: int = 3,
) -> list[str]:
    """Apply a lightweight sliding-window + truncation compaction to text history.

    Complements ADK's ``EventsCompactionConfig`` (configured on ``App`` in
    ``agent.py``) for deterministic context-budget enforcement on raw notes or
    memory snippets before storage.
    """
    if not messages:
        return []

    total = sum(len(m) for m in messages)
    if total <= max_total_chars:
        return list(messages)

    recent = list(messages[-keep_recent:]) if keep_recent > 0 else []
    older = messages[: len(messages) - len(recent)]

    # Keep a concise summary marker for dropped older entries.
    older_preview = " | ".join(m.strip().replace("\n", " ")[:80] for m in older if m.strip())
    summary_budget = max(80, max_total_chars // 4)
    summary_line = f"[Compacted {len(older)} earlier notes: {older_preview[:summary_budget]}]"

    remaining_budget = max(0, max_total_chars - len(summary_line))
    compacted_recent: list[str] = []
    used = 0
    for item in reversed(recent):
        if used + len(item) <= remaining_budget:
            compacted_recent.append(item)
            used += len(item)
        else:
            allowed = remaining_budget - used
            if allowed > 20:
                compacted_recent.append(item[-allowed:])
            break

    compacted_recent.reverse()
    return [summary_line, *compacted_recent] if older else compacted_recent


def sanitize_session_for_memory(session: Session, redactor: PiiRedactor) -> Session:
    """Return a deep copy of ``session`` with PII scrubbed from text & state.

    This guarantees emails, phone numbers, SSNs, and API keys are never written
    into long-term memory (SQLite or Vertex AI Memory Bank).
    """
    sanitized = copy.deepcopy(session)
    sanitized.state = redactor.redact_value(dict(sanitized.state), use_cloud_dlp=True)

    for event in sanitized.events:
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    part.text = redactor.redact_text(part.text, use_cloud_dlp=True)
                if part.function_call and part.function_call.args:
                    part.function_call.args = redactor.redact_value(
                        dict(part.function_call.args), use_cloud_dlp=True
                    )
                if part.function_response and part.function_response.response:
                    part.function_response.response = redactor.redact_value(
                        dict(part.function_response.response), use_cloud_dlp=True
                    )
    return sanitized


class AsyncMemoryConsolidator:
    """Schedules PII-redacted memory consolidation as non-blocking async tasks.

    Keeps strong references to active tasks (preventing premature garbage
    collection in Python's ``asyncio``) and caps concurrency with a semaphore.
    """

    def __init__(
        self,
        *,
        redactor: PiiRedactor | None = None,
        max_concurrency: int = 4,
    ) -> None:
        self._redactor = redactor or get_default_redactor()
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._pending_tasks: set[asyncio.Task[None]] = set()

    @property
    def pending_count(self) -> int:
        """Number of background consolidation tasks currently running."""
        return len(self._pending_tasks)

    def schedule_session_consolidation(
        self,
        *,
        memory_service: BaseMemoryService | None,
        session: Session,
    ) -> asyncio.Task[None] | None:
        """Enqueue background memory consolidation without blocking the caller."""
        if memory_service is None or not session.events:
            return None

        # Snapshot the session now so later turns cannot mutate it mid-flight.
        session_snapshot = copy.deepcopy(session)
        parent_context = trace.set_span_in_context(trace.get_current_span())

        task = asyncio.create_task(
            self._consolidate(memory_service, session_snapshot, parent_context),
            name=f"memory-consolidate-{session.id}",
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)

        logger.info(
            "memory.consolidation_scheduled",
            session_id=session.id,
            event_count=len(session_snapshot.events),
            pending_tasks=len(self._pending_tasks),
        )
        return task

    async def _consolidate(
        self,
        memory_service: BaseMemoryService,
        session_snapshot: Session,
        parent_context: object,
    ) -> None:
        tracer = get_tracer(__name__)
        async with self._semaphore:
            with tracer.start_as_current_span(
                "memory.consolidate_session",
                context=parent_context,  # type: ignore[arg-type]
                attributes={
                    "session.id": session_snapshot.id,
                    "session.event_count": len(session_snapshot.events),
                },
            ) as span:
                try:
                    # Run potentially slow DLP/regex scrubbing off the event loop.
                    sanitized = await asyncio.to_thread(
                        sanitize_session_for_memory,
                        session_snapshot,
                        self._redactor,
                    )
                    await memory_service.add_session_to_memory(sanitized)
                    span.set_attribute("memory.status", "stored")
                    logger.info(
                        "memory.consolidation_completed",
                        session_id=session_snapshot.id,
                        status="stored",
                    )
                except Exception as exc:
                    span.record_exception(exc)
                    span.set_attribute("memory.status", "failed")
                    logger.warning(
                        "memory.consolidation_failed",
                        session_id=session_snapshot.id,
                        error_type=type(exc).__name__,
                        error=str(exc),
                    )

    async def drain(self, timeout_seconds: float = 10.0) -> None:
        """Wait for in-flight background memory tasks (call during shutdown)."""
        if not self._pending_tasks:
            return
        tasks = list(self._pending_tasks)
        await asyncio.wait(tasks, timeout=timeout_seconds)
