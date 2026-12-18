"""ADK plugin for **intent vs. outcome** logging and OpenTelemetry tracing.

For every agent turn and every tool invocation, this plugin records two paired,
correlated structured JSON log entries:
1. **Intent** (``*.intent``) — written *before* execution with the correlation
   ID, agent name, tool name, and PII-redacted intended arguments.
2. **Outcome** (``*.outcome``) — written *after* execution (or on error) with
   the same correlation ID, actual status, duration in milliseconds, a redacted
   summary of the result, and ``intent_matched_outcome``.

It also opens and closes linked OpenTelemetry spans so a single request can be
traced end-to-end from user query to final birthday card.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from ..observability.logging_config import get_logger
from ..observability.pii_redaction import PiiRedactor, get_default_redactor
from ..observability.tracing import get_tracer
from ..schemas import ToolErrorResponse

logger = get_logger(__name__)


@dataclass
class _InFlightRecord:
    correlation_id: str
    started_at: float
    span: Span
    intended_summary: dict[str, Any]


def _summarize_result(result: Any, redactor: PiiRedactor) -> dict[str, Any]:
    """Build a compact, PII-safe summary of a tool result for logging."""
    if not isinstance(result, dict):
        return {"type": type(result).__name__}

    summary: dict[str, Any] = {}
    for key in (
        "status",
        "error_code",
        "is_valid",
        "poem_character_count",
        "western_sign",
        "source",
        "action",
        "simulated",
        "loop_exited",
    ):
        if key in result:
            summary[key] = result[key]
    if "highlights" in result and isinstance(result["highlights"], list):
        summary["highlight_count"] = len(result["highlights"])
    if "issues" in result and isinstance(result["issues"], list):
        summary["issue_count"] = len(result["issues"])
    return redactor.redact_value(summary, use_cloud_dlp=False)


def _span_ids(span: Span) -> dict[str, str]:
    """Extract hex ``trace_id`` and ``span_id`` from an explicit span."""
    ctx = span.get_span_context()
    if ctx and ctx.is_valid:
        return {
            "trace_id": format(ctx.trace_id, "032x"),
            "span_id": format(ctx.span_id, "016x"),
        }
    return {}


class ObservabilityAndTracingPlugin(BasePlugin):
    """Captures intent vs. outcome telemetry and linked OpenTelemetry spans."""

    def __init__(self, *, redactor: PiiRedactor | None = None) -> None:
        super().__init__(name="observability_and_tracing_plugin")
        self._redactor = redactor or get_default_redactor()
        self._run_spans: dict[str, _InFlightRecord] = {}
        self._agent_spans: dict[str, _InFlightRecord] = {}
        self._tool_spans: dict[str, _InFlightRecord] = {}

    def _tool_key(self, tool: BaseTool, tool_context: ToolContext) -> str:
        call_id = getattr(tool_context, "function_call_id", None)
        if call_id:
            return str(call_id)
        agent_name = getattr(tool_context, "agent_name", "unknown")
        return f"{agent_name}:{tool.name}"

    def _agent_key(self, agent: BaseAgent, callback_context: CallbackContext) -> str:
        inv_id = getattr(callback_context, "invocation_id", "default")
        return f"{inv_id}:{agent.name}"

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> types.Content | None:
        tracer = get_tracer(__name__)
        inv_id = invocation_context.invocation_id
        span = tracer.start_span(
            "adk.invocation",
            attributes={
                "adk.invocation_id": inv_id,
                "adk.session_id": invocation_context.session.id,
                "adk.app_name": invocation_context.app_name,
            },
        )
        record = _InFlightRecord(
            correlation_id=inv_id,
            started_at=time.perf_counter(),
            span=span,
            intended_summary={"goal": "process_user_birthday_request"},
        )
        self._run_spans[inv_id] = record
        logger.info(
            "agent.run.intent",
            correlation_id=inv_id,
            session_id=invocation_context.session.id,
            intended_action="process_user_birthday_request",
            **_span_ids(span),
        )
        return None

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        inv_id = invocation_context.invocation_id
        record = self._run_spans.pop(inv_id, None)
        if record is None:
            return
        duration_ms = round((time.perf_counter() - record.started_at) * 1000, 2)
        record.span.set_attribute("duration_ms", duration_ms)
        record.span.set_status(Status(StatusCode.OK))
        record.span.end()
        logger.info(
            "agent.run.outcome",
            correlation_id=inv_id,
            session_id=invocation_context.session.id,
            actual_status="completed",
            duration_ms=duration_ms,
            event_count=len(invocation_context.session.events),
            **_span_ids(record.span),
        )

    async def before_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> types.Content | None:
        tracer = get_tracer(__name__)
        inv_id = getattr(callback_context, "invocation_id", "default")
        parent_record = self._run_spans.get(inv_id)
        parent_ctx = trace.set_span_in_context(parent_record.span) if parent_record else None
        span = tracer.start_span(
            f"adk.agent.{agent.name}",
            context=parent_ctx,
            attributes={"adk.agent_name": agent.name, "adk.invocation_id": inv_id},
        )
        correlation_id = uuid.uuid4().hex[:12]
        self._agent_spans[self._agent_key(agent, callback_context)] = _InFlightRecord(
            correlation_id=correlation_id,
            started_at=time.perf_counter(),
            span=span,
            intended_summary={"agent": agent.name, "description": agent.description},
        )
        logger.info(
            "agent.step.intent",
            correlation_id=correlation_id,
            agent_name=agent.name,
            intended_action=f"execute_agent:{agent.name}",
            **_span_ids(span),
        )
        return None

    async def after_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> types.Content | None:
        record = self._agent_spans.pop(self._agent_key(agent, callback_context), None)
        if record is None:
            return None
        duration_ms = round((time.perf_counter() - record.started_at) * 1000, 2)
        record.span.set_attribute("duration_ms", duration_ms)
        record.span.set_status(Status(StatusCode.OK))
        record.span.end()
        logger.info(
            "agent.step.outcome",
            correlation_id=record.correlation_id,
            agent_name=agent.name,
            actual_status="completed",
            duration_ms=duration_ms,
            intent_matched_outcome=True,
            **_span_ids(record.span),
        )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Record the agent's **intended** tool action and open a child span."""
        tracer = get_tracer(__name__)
        agent_name = getattr(tool_context, "agent_name", "unknown")
        inv_id = getattr(tool_context, "invocation_id", "default")
        parent_record = self._agent_spans.get(f"{inv_id}:{agent_name}") or self._run_spans.get(
            inv_id
        )
        parent_ctx = trace.set_span_in_context(parent_record.span) if parent_record else None

        span = tracer.start_span(
            f"adk.tool.{tool.name}",
            context=parent_ctx,
            attributes={"adk.tool_name": tool.name, "adk.agent_name": agent_name},
        )
        correlation_id = getattr(tool_context, "function_call_id", None) or uuid.uuid4().hex[:12]
        redacted_args = self._redactor.redact_value(dict(tool_args), use_cloud_dlp=False)

        self._tool_spans[self._tool_key(tool, tool_context)] = _InFlightRecord(
            correlation_id=str(correlation_id),
            started_at=time.perf_counter(),
            span=span,
            intended_summary=redacted_args,
        )
        logger.info(
            "agent.tool.intent",
            correlation_id=str(correlation_id),
            agent_name=agent_name,
            tool_name=tool.name,
            intended_action=f"call_tool:{tool.name}",
            intended_args=redacted_args,
            **_span_ids(span),
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Record the **actual** tool outcome and close its OpenTelemetry span."""
        del tool_args
        agent_name = getattr(tool_context, "agent_name", "unknown")
        record = self._tool_spans.pop(self._tool_key(tool, tool_context), None)
        duration_ms = round((time.perf_counter() - record.started_at) * 1000, 2) if record else 0.0
        actual_status = str(result.get("status", "unknown")) if isinstance(result, dict) else "ok"
        matched = actual_status in {"success", "approved", "ok"}
        summary = _summarize_result(result, self._redactor)

        ids: dict[str, str] = {}
        if record is not None:
            record.span.set_attribute("tool.actual_status", actual_status)
            record.span.set_attribute("tool.intent_matched_outcome", matched)
            record.span.set_attribute("duration_ms", duration_ms)
            record.span.set_status(
                Status(StatusCode.ERROR if actual_status == "error" else StatusCode.OK)
            )
            ids = _span_ids(record.span)
            record.span.end()

        logger.info(
            "agent.tool.outcome",
            correlation_id=record.correlation_id if record else "unknown",
            agent_name=agent_name,
            tool_name=tool.name,
            intended_action=f"call_tool:{tool.name}",
            actual_status=actual_status,
            actual_outcome=summary,
            intent_matched_outcome=matched,
            duration_ms=duration_ms,
            **ids,
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        """Log failed tool outcomes and turn unexpected crashes into guided errors."""
        del tool_args
        agent_name = getattr(tool_context, "agent_name", "unknown")
        record = self._tool_spans.pop(self._tool_key(tool, tool_context), None)
        duration_ms = round((time.perf_counter() - record.started_at) * 1000, 2) if record else 0.0
        ids: dict[str, str] = {}
        if record is not None:
            record.span.record_exception(error)
            record.span.set_attribute("tool.actual_status", "exception")
            record.span.set_attribute("tool.intent_matched_outcome", False)
            record.span.set_status(Status(StatusCode.ERROR, type(error).__name__))
            ids = _span_ids(record.span)
            record.span.end()

        logger.error(
            "agent.tool.outcome",
            correlation_id=record.correlation_id if record else "unknown",
            agent_name=agent_name,
            tool_name=tool.name,
            intended_action=f"call_tool:{tool.name}",
            actual_status="exception",
            error_type=type(error).__name__,
            intent_matched_outcome=False,
            duration_ms=duration_ms,
            **ids,
        )

        # Never swallow task cancellations; ADK requires them to propagate.
        if isinstance(error, asyncio.CancelledError):
            return None

        return ToolErrorResponse(
            error_code="UNEXPECTED_TOOL_ERROR",
            message=f"Tool '{tool.name}' encountered {type(error).__name__}.",
            recovery_instruction=(
                "Check your arguments and retry once if appropriate; otherwise "
                "continue gracefully without fabricating missing data and inform the user."
            ),
            retryable=True,
        ).model_dump()
