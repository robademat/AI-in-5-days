"""Structured JSON logging powered by ``structlog``.

Every log line is emitted as a single JSON object containing:
- ISO-8601 UTC ``timestamp``
- ``severity`` (matches Google Cloud Logging conventions) and ``level``
- ``logger_name`` and ``event``
- Active OpenTelemetry ``trace_id`` and ``span_id`` (when inside a span)
- Any structured metadata fields passed as keyword arguments

A PII-redaction processor runs automatically on every log record before
serialization, so emails, phone numbers, SSNs, and API keys never hit logs.
"""

from __future__ import annotations

import logging
import sys
from typing import Any, TextIO

import structlog
from opentelemetry import trace

from .pii_redaction import PiiRedactor, get_default_redactor

_CONFIGURED = False


def _add_trace_context(
    _logger: Any, _method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Attach active OpenTelemetry trace/span IDs so logs link to traces."""
    span = trace.get_current_span()
    span_context = span.get_span_context() if span is not None else None
    if span_context is not None and span_context.is_valid:
        event_dict.setdefault("trace_id", format(span_context.trace_id, "032x"))
        event_dict.setdefault("span_id", format(span_context.span_id, "016x"))
    return event_dict


def _add_cloud_logging_severity(
    _logger: Any, _method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Mirror ``level`` into uppercase ``severity`` for Google Cloud Logging."""
    level = str(event_dict.get("level", "info")).upper()
    event_dict["severity"] = level
    return event_dict


def _build_pii_processor(redactor: PiiRedactor) -> Any:
    """Create a structlog processor that scrubs PII from every field."""

    def _scrub_pii(_logger: Any, _method_name: str, event_dict: dict[str, Any]) -> dict[str, Any]:
        # Keep Cloud DLP disabled on the synchronous log path to avoid RPC loops.
        return redactor.redact_value(event_dict, use_cloud_dlp=False)

    return _scrub_pii


def configure_logging(
    *,
    level: str = "INFO",
    stream: TextIO | None = None,
    redactor: PiiRedactor | None = None,
    force: bool = False,
) -> None:
    """Configure process-wide structured JSON logging.

    Args:
        level: Standard Python log level name (e.g., ``"INFO"``, ``"DEBUG"``).
        stream: Destination stream (defaults to ``sys.stderr`` so CLI card
            output on ``stdout`` stays clean).
        redactor: Optional custom ``PiiRedactor`` (useful in tests).
        force: Reconfigure even if ``configure_logging`` already ran.
    """
    global _CONFIGURED
    if _CONFIGURED and not force:
        return

    active_redactor = redactor or get_default_redactor()
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    target_stream = stream if stream is not None else sys.stderr

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            _add_cloud_logging_severity,
            structlog.processors.TimeStamper(fmt="iso", utc=True, key="timestamp"),
            _add_trace_context,
            _build_pii_processor(active_redactor),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(sort_keys=True),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        logger_factory=structlog.PrintLoggerFactory(file=target_stream),
        cache_logger_on_first_use=False,
    )

    # Also align stdlib logging level for third-party libraries.
    logging.basicConfig(level=numeric_level, stream=target_stream, force=force)
    _CONFIGURED = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a structured logger bound with its module name."""
    if not _CONFIGURED:
        configure_logging()
    return structlog.get_logger(logger_name=name)
