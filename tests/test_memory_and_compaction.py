"""Tests for persistent sessions, persistent memory, async consolidation, and compaction."""

from __future__ import annotations

import asyncio
from pathlib import Path

from google.adk.events.event import Event
from google.adk.sessions import Session
from google.genai import types

from birthday_card_agent.config import APP_NAME, load_settings
from birthday_card_agent.memory import (
    AsyncMemoryConsolidator,
    compact_text_window,
    create_memory_service,
    create_session_service,
    sanitize_session_for_memory,
)
from birthday_card_agent.observability.pii_redaction import PiiRedactor


async def test_database_session_service_persists_across_instances(isolated_env: Path) -> None:
    cfg = load_settings()
    service_a = create_session_service(cfg)
    created = await service_a.create_session(
        app_name=APP_NAME,
        user_id="alice",
        session_id="persist-1",
        state={"favorite_poet": "Walt Whitman"},
    )
    assert created.id == "persist-1"
    await service_a.close()

    # Re-open a brand-new instance pointing at the same SQLite file.
    service_b = create_session_service(cfg)
    reloaded = await service_b.get_session(
        app_name=APP_NAME,
        user_id="alice",
        session_id="persist-1",
    )
    assert reloaded is not None
    assert reloaded.state["favorite_poet"] == "Walt Whitman"
    assert (isolated_env / "sessions.db").exists()
    await service_b.close()


async def test_async_memory_consolidator_is_non_blocking_and_redacts_pii(
    isolated_env: Path,
) -> None:
    del isolated_env
    cfg = load_settings()
    memory_service = create_memory_service(cfg)
    consolidator = AsyncMemoryConsolidator(redactor=PiiRedactor(enable_cloud_dlp=False))

    session = Session(
        id="mem-sess-1",
        app_name=APP_NAME,
        user_id="alice",
        state={"recipient_email": "clara@example.com"},
        events=[
            Event(
                author="user",
                content=types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text="Clara loves sourdough baking and hiking. Email clara@example.com."
                        )
                    ],
                ),
            )
        ],
    )

    task = consolidator.schedule_session_consolidation(
        memory_service=memory_service,
        session=session,
    )
    assert isinstance(task, asyncio.Task)
    # Caller returns immediately before the background task completes.
    await consolidator.drain(timeout_seconds=5.0)
    assert consolidator.pending_count == 0

    # Original session object was not mutated.
    assert "clara@example.com" in (session.events[0].content.parts[0].text or "")

    # Stored memory is searchable and has PII scrubbed.
    found = await memory_service.search_memory(
        app_name=APP_NAME,
        user_id="alice",
        query="sourdough",
    )
    assert len(found.memories) >= 1
    stored_text = " ".join(
        p.text or ""
        for m in found.memories
        if m.content and m.content.parts
        for p in m.content.parts
    )
    assert "sourdough" in stored_text
    assert "clara@example.com" not in stored_text
    assert "[REDACTED_EMAIL]" in stored_text


def test_sanitize_session_scrubs_state_and_tool_calls() -> None:
    session = Session(
        id="s-1",
        app_name=APP_NAME,
        user_id="u-1",
        state={"api_key": "should-hide", "note": "SSN 123-45-6789"},
        events=[],
    )
    cleaned = sanitize_session_for_memory(session, PiiRedactor())
    assert cleaned.state["api_key"] == "[REDACTED_API_KEY]"
    assert "123-45-6789" not in cleaned.state["note"]


def test_compact_text_window_bounds_context_size() -> None:
    notes = [f"Note {i}: " + ("sunlight and grass " * 10) for i in range(10)]
    compacted = compact_text_window(notes, max_total_chars=600, keep_recent=2)
    assert compacted[0].startswith("[Compacted ")
    assert sum(len(x) for x in compacted) <= 600
