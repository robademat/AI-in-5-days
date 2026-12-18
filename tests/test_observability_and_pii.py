"""Tests for PII redaction, structured JSON logging, intent/outcome, and tracing."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from birthday_card_agent.observability import (
    PiiRedactor,
    configure_logging,
    configure_tracing,
    get_logger,
)
from birthday_card_agent.plugins.observability_plugin import ObservabilityAndTracingPlugin
from tests.conftest import FakeToolContext


def test_pii_redactor_scrubs_common_pii_and_synthetic_keys() -> None:
    redactor = PiiRedactor(enable_cloud_dlp=False)
    # Build a synthetic key-shaped string dynamically to avoid secret-scanner false positives.
    fake_key = "AIza" + "0" * 35
    raw = (
        f"Email clara@example.com, phone (415) 555-0142, "
        f"SSN 123-45-6789, IP 198.51.100.7, key {fake_key}"
    )
    cleaned = redactor.redact_text(raw)
    assert "clara@example.com" not in cleaned
    assert "555-0142" not in cleaned
    assert "123-45-6789" not in cleaned
    assert "198.51.100.7" not in cleaned
    assert fake_key not in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_API_KEY]" in cleaned

    nested = redactor.redact_value({"api_key": "top-secret", "note": "hi bob@example.org"})
    assert nested["api_key"] == "[REDACTED_API_KEY]"
    assert nested["note"] == "hi [REDACTED_EMAIL]"


def test_pii_redactor_calls_cloud_dlp_when_enabled() -> None:
    class _FakeDlpClient:
        def deidentify_content(self, request):
            value = request["item"]["value"].replace("742 Evergreen Terrace", "[STREET_ADDRESS]")
            return SimpleNamespace(item=SimpleNamespace(value=value))

    redactor = PiiRedactor(
        enable_cloud_dlp=True,
        project_id="demo-project",
        dlp_client=_FakeDlpClient(),
    )
    out = redactor.redact_text("Lives at 742 Evergreen Terrace, email a@example.com")
    assert "[STREET_ADDRESS]" in out
    assert "[REDACTED_EMAIL]" in out


def test_structured_json_logging_redacts_pii_automatically() -> None:
    buf = io.StringIO()
    configure_logging(level="INFO", stream=buf, force=True)
    log = get_logger("test.logger")
    log.info("card.test_event", recipient_email="clara@example.com", note="call 415-555-0199")

    line = buf.getvalue().strip().splitlines()[-1]
    parsed = json.loads(line)
    assert parsed["event"] == "card.test_event"
    assert parsed["severity"] == "INFO"
    assert "timestamp" in parsed
    assert parsed["recipient_email"] == "[REDACTED_RECIPIENT_EMAIL]"
    assert "555-0199" not in parsed["note"]


async def test_observability_plugin_records_intent_outcome_and_linked_spans() -> None:
    buf = io.StringIO()
    configure_logging(level="INFO", stream=buf, force=True)
    exporter = InMemorySpanExporter()
    configure_tracing(service_name="test-agent", custom_exporter=exporter)

    plugin = ObservabilityAndTracingPlugin()
    fake_session = SimpleNamespace(id="sess-1", events=[])
    inv_ctx = SimpleNamespace(
        invocation_id="inv-1", session=fake_session, app_name="birthday_card_agent"
    )
    fake_agent = SimpleNamespace(name="zodiac_lookup_agent", description="Looks up zodiac.")
    cb_ctx = SimpleNamespace(invocation_id="inv-1", agent_name="zodiac_lookup_agent")
    fake_tool = SimpleNamespace(name="lookup_zodiac_sign_for_date")
    tool_ctx = FakeToolContext(
        agent_name="zodiac_lookup_agent",
        invocation_id="inv-1",
        function_call_id="fc-42",
    )

    await plugin.before_run_callback(invocation_context=inv_ctx)  # type: ignore[arg-type]
    await plugin.before_agent_callback(agent=fake_agent, callback_context=cb_ctx)  # type: ignore[arg-type]
    await plugin.before_tool_callback(
        tool=fake_tool,  # type: ignore[arg-type]
        tool_args={"month": 5, "day": 31, "recipient_email": "secret@example.com"},
        tool_context=tool_ctx,  # type: ignore[arg-type]
    )
    await plugin.after_tool_callback(
        tool=fake_tool,  # type: ignore[arg-type]
        tool_args={"month": 5, "day": 31},
        tool_context=tool_ctx,  # type: ignore[arg-type]
        result={"status": "success", "western_sign": "Gemini"},
    )
    await plugin.after_agent_callback(agent=fake_agent, callback_context=cb_ctx)  # type: ignore[arg-type]
    await plugin.after_run_callback(invocation_context=inv_ctx)  # type: ignore[arg-type]

    records = [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]
    intent = next(r for r in records if r["event"] == "agent.tool.intent")
    outcome = next(r for r in records if r["event"] == "agent.tool.outcome")

    assert intent["correlation_id"] == "fc-42"
    assert outcome["correlation_id"] == "fc-42"
    assert intent["intended_args"]["recipient_email"] == "[REDACTED_RECIPIENT_EMAIL]"
    assert outcome["actual_status"] == "success"
    assert outcome["intent_matched_outcome"] is True
    assert intent["trace_id"] == outcome["trace_id"]

    # Verify all 3 spans share one trace_id and form a parent -> child chain.
    spans = {s.name: s for s in exporter.get_finished_spans()}
    run_span = spans["adk.invocation"]
    agent_span = spans["adk.agent.zodiac_lookup_agent"]
    tool_span = spans["adk.tool.lookup_zodiac_sign_for_date"]
    assert agent_span.parent is not None and agent_span.parent.span_id == run_span.context.span_id
    assert tool_span.parent is not None and tool_span.parent.span_id == agent_span.context.span_id


async def test_observability_plugin_turns_tool_exception_into_guided_error() -> None:
    plugin = ObservabilityAndTracingPlugin()
    fake_tool = SimpleNamespace(name="lookup_zodiac_sign_for_date")
    tool_ctx = FakeToolContext(function_call_id="fc-err")

    await plugin.before_tool_callback(tool=fake_tool, tool_args={}, tool_context=tool_ctx)  # type: ignore[arg-type]
    recovered = await plugin.on_tool_error_callback(
        tool=fake_tool,  # type: ignore[arg-type]
        tool_args={},
        tool_context=tool_ctx,  # type: ignore[arg-type]
        error=RuntimeError("boom"),
    )
    assert recovered is not None
    assert recovered["status"] == "error"
    assert recovered["error_code"] == "UNEXPECTED_TOOL_ERROR"
    assert "recovery_instruction" in recovered
