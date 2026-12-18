"""Tests for Human-in-the-Loop (HITL) gated delivery tools."""

from __future__ import annotations

import json
from pathlib import Path

from birthday_card_agent.tools.delivery_tools import (
    dispatch_birthday_card_email,
    dispatch_birthday_card_email_tool,
    publish_birthday_card_file,
    publish_birthday_card_file_tool,
)
from tests.conftest import FakeToolConfirmation, FakeToolContext

SAMPLE_POEM = (
    "I celebrate you, Clara, bright Gemini of the open air!\n"
    "I sing your sunlit trails and the laughing morning tide."
)


def test_publish_file_requires_human_confirmation(isolated_env: Path) -> None:
    ctx = FakeToolContext()
    pending = publish_birthday_card_file(
        person_name="Clara",
        title="A Birthday Song for Clara",
        poem=SAMPLE_POEM,
        filename_slug="clara-card",
        tool_context=ctx,  # type: ignore[arg-type]
    )
    assert pending["status"] == "pending_confirmation"
    assert len(ctx.confirmation_requests) == 1
    assert not (isolated_env / "cards" / "clara-card.md").exists()

    # Rejected by user -> nothing written.
    ctx.tool_confirmation = FakeToolConfirmation(confirmed=False)
    cancelled = publish_birthday_card_file(
        person_name="Clara",
        title="A Birthday Song for Clara",
        poem=SAMPLE_POEM,
        filename_slug="clara-card",
        tool_context=ctx,  # type: ignore[arg-type]
    )
    assert cancelled["status"] == "cancelled"
    assert not (isolated_env / "cards" / "clara-card.md").exists()

    # Approved by user -> file is written.
    ctx.tool_confirmation = FakeToolConfirmation(confirmed=True)
    saved = publish_birthday_card_file(
        person_name="Clara",
        title="A Birthday Song for Clara",
        poem=SAMPLE_POEM,
        filename_slug="clara-card",
        tool_context=ctx,  # type: ignore[arg-type]
    )
    assert saved["status"] == "success"
    card_path = Path(saved["artifact_path"])
    assert card_path.exists()
    content = card_path.read_text(encoding="utf-8")
    assert "# A Birthday Song for Clara" in content
    assert SAMPLE_POEM in content


def test_publish_file_blocks_path_traversal_slug(isolated_env: Path) -> None:
    del isolated_env
    ctx = FakeToolContext(tool_confirmation=FakeToolConfirmation(confirmed=True))
    res = publish_birthday_card_file(
        person_name="Clara",
        title="For Clara",
        poem=SAMPLE_POEM,
        filename_slug="../../etc/passwd",
        tool_context=ctx,  # type: ignore[arg-type]
    )
    assert res["status"] == "error"
    assert res["error_code"] == "INVALID_PUBLISH_INPUT"


def test_dispatch_email_requires_confirmation_and_uses_simulated_outbox(
    isolated_env: Path,
) -> None:
    ctx = FakeToolContext()
    pending = dispatch_birthday_card_email(
        recipient_email="Clara@Example.com",
        person_name="Clara",
        title="A Birthday Song for Clara",
        poem=SAMPLE_POEM,
        tool_context=ctx,  # type: ignore[arg-type]
    )
    assert pending["status"] == "pending_confirmation"
    assert not (isolated_env / "outbox").exists()

    ctx.tool_confirmation = FakeToolConfirmation(confirmed=True)
    sent = dispatch_birthday_card_email(
        recipient_email="Clara@Example.com",
        person_name="Clara",
        title="A Birthday Song for Clara",
        poem=SAMPLE_POEM,
        tool_context=ctx,  # type: ignore[arg-type]
    )
    assert sent["status"] == "success"
    assert sent["simulated"] is True
    envelope = json.loads(Path(sent["artifact_path"]).read_text(encoding="utf-8"))
    assert envelope["to"] == "clara@example.com"
    assert envelope["simulated"] is True


async def test_adk_function_tool_wrappers_require_confirmation() -> None:
    ctx = FakeToolContext()
    assert await publish_birthday_card_file_tool.check_require_confirmation({}, ctx) is True  # type: ignore[arg-type]
    assert await dispatch_birthday_card_email_tool.check_require_confirmation({}, ctx) is True  # type: ignore[arg-type]
