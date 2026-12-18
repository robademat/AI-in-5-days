"""Shared pytest fixtures for the Whitman Birthday Card Agent test suite."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from birthday_card_agent.config import get_settings
from birthday_card_agent.observability.pii_redaction import get_default_redactor


@dataclass
class FakeToolConfirmation:
    """Minimal stand-in for ADK's ``ToolConfirmation``."""

    confirmed: bool
    payload: dict[str, Any] | None = None


@dataclass
class FakeActions:
    """Minimal stand-in for ADK's ``EventActions``."""

    escalate: bool = False


@dataclass
class FakeToolContext:
    """Minimal stand-in for ADK's ``ToolContext`` used in unit tests."""

    agent_name: str = "test_agent"
    invocation_id: str = "inv-test-1"
    function_call_id: str = "call-test-1"
    state: dict[str, Any] = field(default_factory=dict)
    actions: FakeActions = field(default_factory=FakeActions)
    tool_confirmation: FakeToolConfirmation | None = None
    confirmation_requests: list[dict[str, Any]] = field(default_factory=list)

    def request_confirmation(self, *, hint: str | None = None, payload: Any | None = None) -> None:
        self.confirmation_requests.append({"hint": hint, "payload": payload})


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point all local outputs and SQLite databases into a temporary directory."""
    monkeypatch.setenv("CARD_OUTPUT_DIR", str(tmp_path / "cards"))
    monkeypatch.setenv("EMAIL_OUTBOX_DIR", str(tmp_path / "outbox"))
    monkeypatch.setenv("SESSION_DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'sessions.db'}")
    monkeypatch.setenv("MEMORY_SQLITE_PATH", str(tmp_path / "memory.db"))
    monkeypatch.setenv("USE_SECRET_MANAGER", "false")
    monkeypatch.setenv("ENABLE_CLOUD_DLP", "false")
    monkeypatch.delenv("AGENT_ENGINE_ID", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    get_settings.cache_clear()
    get_default_redactor.cache_clear()
    yield tmp_path
    get_settings.cache_clear()
    get_default_redactor.cache_clear()
