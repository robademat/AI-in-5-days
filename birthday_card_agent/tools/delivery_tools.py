"""Human-in-the-Loop (HITL) gated delivery tools for birthday cards.

Writing a file or dispatching a card to a recipient are **side-effecting
(high-stakes) actions**. Both tools therefore enforce an explicit human
confirmation gate in two complementary ways:
1. Wrapped in ADK's ``FunctionTool(..., require_confirmation=True)`` so ADK
   pauses the run and emits an ``adk_request_confirmation`` event.
2. Verified directly inside each function via ``tool_context.tool_confirmation``
   so even a direct invocation without the wrapper cannot bypass approval.

Note on safety: ``dispatch_birthday_card_email`` writes to a **simulated local
outbox** (``EMAIL_OUTBOX_DIR``) rather than sending real external emails, keeping
this educational project 100% safe and self-contained.
"""

from __future__ import annotations

import datetime
import json
import uuid
from pathlib import Path
from typing import Any

from google.adk.tools import FunctionTool
from google.adk.tools.tool_context import ToolContext
from pydantic import ValidationError

from ..config import get_settings
from ..observability.logging_config import get_logger
from ..observability.tracing import get_tracer
from ..schemas import (
    DeliveryActionOutput,
    DispatchCardEmailInput,
    PublishCardFileInput,
    ToolErrorResponse,
)

logger = get_logger(__name__)


def _check_human_confirmation(
    *,
    tool_context: ToolContext | None,
    action: str,
    hint: str,
    payload: dict[str, Any],
) -> dict[str, Any] | None:
    """Return ``None`` when approved, or a pending/cancelled payload otherwise."""
    confirmation = getattr(tool_context, "tool_confirmation", None) if tool_context else None

    if confirmation is None:
        if tool_context is not None and hasattr(tool_context, "request_confirmation"):
            tool_context.request_confirmation(hint=hint, payload=payload)
        logger.info("hitl.confirmation_requested", action=action)
        return DeliveryActionOutput(
            status="pending_confirmation",
            action=action,  # type: ignore[arg-type]
            message=(
                f"Human approval is required before executing '{action}'. "
                "Please review the preview and confirm or reject."
            ),
        ).model_dump()

    if not getattr(confirmation, "confirmed", False):
        logger.info("hitl.confirmation_rejected", action=action)
        return DeliveryActionOutput(
            status="cancelled",
            action=action,  # type: ignore[arg-type]
            message=f"Action '{action}' was rejected by the user. Nothing was executed.",
        ).model_dump()

    logger.info("hitl.confirmation_approved", action=action)
    return None


def publish_birthday_card_file(
    person_name: str,
    title: str,
    poem: str,
    filename_slug: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Save an approved birthday card to a local Markdown file (requires human approval).

    This is a high-stakes write action: execution pauses until the user
    explicitly confirms. The file is strictly confined inside ``CARD_OUTPUT_DIR``
    to prevent path-traversal attacks.

    Args:
        person_name: Name of the birthday person.
        title: Final birthday card title (must include the person's name).
        poem: Final Walt Whitman-style poem body (at most 500 characters).
        filename_slug: Safe lowercase filename stem containing only ``a-z``,
            ``0-9``, hyphens, and underscores (e.g., ``"clara-birthday-card"``).
            ``.md`` is appended automatically.
        tool_context: Injected automatically by ADK to check or request
            human-in-the-loop confirmation.

    Returns:
        A dictionary matching ``DeliveryActionOutput`` with ``status`` set to
        ``"success"``, ``"pending_confirmation"``, or ``"cancelled"``. On invalid
        arguments or unsafe paths, returns a ``ToolErrorResponse``.
    """
    tracer = get_tracer(__name__)
    with tracer.start_as_current_span("tool.publish_birthday_card_file") as span:
        try:
            validated = PublishCardFileInput(
                person_name=person_name,
                title=title,
                poem=poem,
                filename_slug=filename_slug,
            )
        except ValidationError as exc:
            span.set_attribute("tool.status", "validation_error")
            return ToolErrorResponse(
                error_code="INVALID_PUBLISH_INPUT",
                message=f"Cannot publish card: {exc.errors()[0]['msg']}",
                recovery_instruction=(
                    "Ensure `poem` is 20-500 characters and `filename_slug` contains "
                    "only lowercase letters, digits, hyphens, or underscores (no slashes "
                    "or '..')."
                ),
                retryable=True,
            ).model_dump()

        output_dir = Path(get_settings().card_output_dir).resolve()
        target_path = (output_dir / f"{validated.filename_slug}.md").resolve()
        if not target_path.is_relative_to(output_dir):
            span.set_attribute("tool.status", "blocked_path_traversal")
            return ToolErrorResponse(
                error_code="PATH_TRAVERSAL_BLOCKED",
                message="Target filename resolves outside the allowed card output directory.",
                recovery_instruction="Use a simple slug like 'clara-birthday-card' with no path separators.",
                retryable=True,
            ).model_dump()

        gate = _check_human_confirmation(
            tool_context=tool_context,
            action="publish_file",
            hint=f"Approve saving birthday card for {validated.person_name} to {target_path.name}?",
            payload={
                "filename": target_path.name,
                "title": validated.title,
                "poem": validated.poem,
            },
        )
        if gate is not None:
            span.set_attribute("tool.status", gate["status"])
            return gate

        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            card_content = f"# {validated.title}\n\n{validated.poem}\n"
            target_path.write_text(card_content, encoding="utf-8")
        except OSError as exc:
            span.record_exception(exc)
            span.set_attribute("tool.status", "io_error")
            return ToolErrorResponse(
                error_code="FILE_WRITE_FAILED",
                message=f"Failed to write birthday card file: {type(exc).__name__}.",
                recovery_instruction=(
                    "Present the birthday card text directly in your reply and let "
                    "the user know the output directory could not be written."
                ),
                retryable=False,
            ).model_dump()

        span.set_attribute("tool.status", "success")
        logger.info("card.published", filename=target_path.name, char_count=len(validated.poem))
        return DeliveryActionOutput(
            status="success",
            action="publish_file",
            message=f"Saved birthday card to {target_path}.",
            artifact_path=str(target_path),
            simulated=False,
        ).model_dump()


def dispatch_birthday_card_email(
    recipient_email: str,
    person_name: str,
    title: str,
    poem: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Queue a birthday card email in the simulated outbox (requires human approval).

    Sending a message to another person is an irreversible, high-stakes action,
    so this tool ALWAYS pauses for explicit human confirmation first. In this
    synthetic sample project, approved emails are saved as JSON files inside
    ``EMAIL_OUTBOX_DIR`` instead of contacting an SMTP server.

    Args:
        recipient_email: Destination email address (validated format, e.g.,
            ``"clara@example.com"``). Automatically redacted in logs.
        person_name: Name of the birthday person.
        title: Final birthday card title (also used as the email subject).
        poem: Final Walt Whitman-style poem body (at most 500 characters).
        tool_context: Injected automatically by ADK to check or request
            human-in-the-loop confirmation.

    Returns:
        A dictionary matching ``DeliveryActionOutput`` with ``status`` set to
        ``"success"`` (with ``simulated=True``), ``"pending_confirmation"``, or
        ``"cancelled"``. On invalid arguments, returns a ``ToolErrorResponse``.
    """
    tracer = get_tracer(__name__)
    with tracer.start_as_current_span("tool.dispatch_birthday_card_email") as span:
        try:
            validated = DispatchCardEmailInput(
                recipient_email=recipient_email,
                person_name=person_name,
                title=title,
                poem=poem,
            )
        except ValidationError as exc:
            span.set_attribute("tool.status", "validation_error")
            return ToolErrorResponse(
                error_code="INVALID_EMAIL_INPUT",
                message=f"Cannot dispatch email: {exc.errors()[0]['msg']}",
                recovery_instruction=(
                    "Ask the user for a valid recipient email address (like "
                    "'name@example.com') and confirm the poem is 20-500 characters."
                ),
                retryable=True,
            ).model_dump()

        gate = _check_human_confirmation(
            tool_context=tool_context,
            action="dispatch_email",
            hint=(
                f"Approve dispatching (simulated outbox) birthday card for "
                f"{validated.person_name} to {validated.recipient_email}?"
            ),
            payload={
                "recipient_email": validated.recipient_email,
                "subject": validated.title,
                "poem": validated.poem,
                "simulated": True,
            },
        )
        if gate is not None:
            span.set_attribute("tool.status", gate["status"])
            return gate

        outbox_dir = Path(get_settings().email_outbox_dir).resolve()
        message_id = uuid.uuid4().hex[:12]
        outbox_file = outbox_dir / f"email-{message_id}.json"
        envelope = {
            "message_id": message_id,
            "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
            "simulated": True,
            "to": validated.recipient_email,
            "subject": validated.title,
            "body": f"{validated.title}\n\n{validated.poem}",
        }

        try:
            outbox_dir.mkdir(parents=True, exist_ok=True)
            outbox_file.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
        except OSError as exc:
            span.record_exception(exc)
            span.set_attribute("tool.status", "io_error")
            return ToolErrorResponse(
                error_code="OUTBOX_WRITE_FAILED",
                message=f"Failed to record simulated email: {type(exc).__name__}.",
                recovery_instruction=(
                    "Display the birthday card directly in the conversation and "
                    "inform the user that the email outbox could not be written."
                ),
                retryable=False,
            ).model_dump()

        span.set_attribute("tool.status", "success")
        # `recipient_email` is automatically redacted by our logging PII processor.
        logger.info(
            "card.email_queued_simulated",
            message_id=message_id,
            recipient_email=validated.recipient_email,
        )
        return DeliveryActionOutput(
            status="success",
            action="dispatch_email",
            message=(
                f"Birthday card queued in simulated outbox ({outbox_file.name}). "
                "No real external email was sent."
            ),
            artifact_path=str(outbox_file),
            simulated=True,
        ).model_dump()


# ADK FunctionTool wrappers with native Human-in-the-Loop confirmation enabled.
publish_birthday_card_file_tool = FunctionTool(
    publish_birthday_card_file,
    require_confirmation=True,
)
dispatch_birthday_card_email_tool = FunctionTool(
    dispatch_birthday_card_email,
    require_confirmation=True,
)
