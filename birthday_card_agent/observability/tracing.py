"""OpenTelemetry distributed tracing setup.

Links spans from the incoming user query down through each ADK agent, tool call,
external Wikipedia HTTP lookup, and background memory consolidation job.

Supported ``TRACE_EXPORTER`` modes:
- ``"none"``:    Creates valid trace/span IDs locally without exporting (default).
- ``"console"``: Prints spans to stderr for quick local debugging.
- ``"otlp"``:    Exports spans over HTTP to an OTLP collector (Jaeger, Tempo, etc.).
- ``"gcp"``:     Exports spans to Google Cloud Trace (requires ``[gcp]`` extra).
"""

from __future__ import annotations

import sys

from opentelemetry import trace
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)

from .logging_config import get_logger

logger = get_logger(__name__)

_TRACER_PROVIDER: TracerProvider | None = None


def _build_exporter(
    exporter_mode: str,
    *,
    otlp_endpoint: str,
    gcp_project: str | None,
) -> SpanExporter | None:
    """Instantiate the configured OpenTelemetry span exporter."""
    mode = exporter_mode.strip().lower()
    if mode == "none":
        return None
    if mode == "console":
        return ConsoleSpanExporter(out=sys.stderr)
    if mode == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        return OTLPSpanExporter(endpoint=otlp_endpoint)
    if mode == "gcp":
        from opentelemetry.exporter.cloud_trace import (  # type: ignore[import-not-found]
            CloudTraceSpanExporter,
        )

        return CloudTraceSpanExporter(project_id=gcp_project)

    logger.warning("tracing.unknown_exporter", exporter_mode=mode, fallback="none")
    return None


def configure_tracing(
    *,
    service_name: str = "whitman-birthday-card-agent",
    exporter_mode: str = "none",
    otlp_endpoint: str = "http://localhost:4318/v1/traces",
    gcp_project: str | None = None,
    custom_exporter: SpanExporter | None = None,
) -> TracerProvider:
    """Initialize and register the OpenTelemetry ``TracerProvider``.

    Passing ``custom_exporter`` (for example, ``InMemorySpanExporter`` in tests)
    attaches a ``SimpleSpanProcessor`` so spans are flushed synchronously.
    """
    global _TRACER_PROVIDER

    resource = Resource.create({SERVICE_NAME: service_name})
    provider = TracerProvider(resource=resource)

    if custom_exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(custom_exporter))
    else:
        exporter = _build_exporter(
            exporter_mode,
            otlp_endpoint=otlp_endpoint,
            gcp_project=gcp_project,
        )
        if exporter is not None:
            provider.add_span_processor(BatchSpanProcessor(exporter))

    # OpenTelemetry's global set_tracer_provider only accepts the first call;
    # keep a module-level reference so `get_tracer()` always uses the latest one.
    if _TRACER_PROVIDER is None:
        trace.set_tracer_provider(provider)
    _TRACER_PROVIDER = provider

    logger.info(
        "tracing.configured",
        service_name=service_name,
        exporter="custom" if custom_exporter is not None else exporter_mode,
    )
    return provider


def get_tracer(name: str = "birthday_card_agent") -> trace.Tracer:
    """Return an OpenTelemetry tracer backed by the active provider."""
    if _TRACER_PROVIDER is not None:
        return _TRACER_PROVIDER.get_tracer(name)
    return trace.get_tracer(name)


def shutdown_tracing() -> None:
    """Flush and close any queued OpenTelemetry spans on shutdown."""
    if _TRACER_PROVIDER is not None:
        _TRACER_PROVIDER.force_flush()
