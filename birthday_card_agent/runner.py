"""Programmatic runner and interactive CLI with Human-in-the-Loop approval.

Usage examples:
    python -m birthday_card_agent.runner \\
        "Create a birthday card for Clara, born May 31, 1992. She loves hiking, \
         baking sourdough, and reading poetry by the sea."

    # Interactive multi-turn chat (persists sessions in SQLite):
    python -m birthday_card_agent.runner --interactive
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from collections.abc import Callable
from typing import Any

from google.adk.runners import Runner
from google.genai import types

from .agent import build_app
from .config import APP_NAME, AgentSettings, get_settings
from .memory import AsyncMemoryConsolidator, create_memory_service, create_session_service
from .observability import (
    configure_logging,
    configure_tracing,
    get_logger,
    get_tracer,
    shutdown_tracing,
)
from .secrets import bootstrap_runtime_secrets

CONFIRMATION_CALL_NAME = "adk_request_confirmation"

logger = get_logger(__name__)

# Callback signature: receives (hint, payload) and returns True to approve.
ApprovalPrompt = Callable[[str, dict[str, Any]], bool]


def _default_cli_approval_prompt(hint: str, payload: dict[str, Any]) -> bool:
    """Ask the human operator on stdin to approve or reject a high-stakes tool call."""
    sys.stdout.write("\n--- HUMAN APPROVAL REQUIRED ---\n")
    sys.stdout.write(f"{hint}\n")
    if payload:
        sys.stdout.write(f"Details: {json.dumps(payload, indent=2)}\n")
    if not sys.stdin.isatty():
        sys.stdout.write("Non-interactive terminal detected: rejecting action by default.\n")
        return False
    answer = input("Approve this action? [y/N]: ").strip().lower()
    return answer in {"y", "yes"}


def _find_confirmation_requests(event: Any) -> list[types.FunctionCall]:
    """Extract any ADK ``adk_request_confirmation`` function calls from an event."""
    content = getattr(event, "content", None)
    if not content or not content.parts:
        return []
    return [
        part.function_call
        for part in content.parts
        if part.function_call and part.function_call.name == CONFIRMATION_CALL_NAME
    ]


async def run_turn(
    *,
    runner: Runner,
    user_id: str,
    session_id: str,
    message: str,
    approval_prompt: ApprovalPrompt = _default_cli_approval_prompt,
) -> str:
    """Run one user turn, pausing for human confirmation whenever ADK requests it."""
    tracer = get_tracer(__name__)
    with tracer.start_as_current_span(
        "birthday_card.request",
        attributes={"user.id": user_id, "session.id": session_id},
    ):
        next_content: types.Content | None = types.Content(
            role="user",
            parts=[types.Part.from_text(text=message)],
        )
        final_text = ""

        while next_content is not None:
            pending_confirmations: list[types.FunctionCall] = []
            async for event in runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=next_content,
            ):
                pending_confirmations.extend(_find_confirmation_requests(event))
                if event.is_final_response() and event.content and event.content.parts:
                    text = "".join(p.text for p in event.content.parts if p.text).strip()
                    if text:
                        final_text = text

            if not pending_confirmations:
                break

            # Ask the human reviewer for each pending high-stakes action and resume.
            response_parts: list[types.Part] = []
            for call in pending_confirmations:
                args = dict(call.args or {})
                tool_conf = args.get("toolConfirmation") or {}
                original = args.get("originalFunctionCall") or {}
                hint = str(
                    tool_conf.get("hint")
                    or f"Approve calling '{original.get('name', 'protected tool')}'?"
                )
                payload = dict(tool_conf.get("payload") or original.get("args") or {})
                approved = approval_prompt(hint, payload)
                response_parts.append(
                    types.Part.from_function_response(
                        name=CONFIRMATION_CALL_NAME,
                        response={"confirmed": approved},
                    )
                )
                if call.id and response_parts[-1].function_response is not None:
                    response_parts[-1].function_response.id = call.id

            next_content = types.Content(role="user", parts=response_parts)

        return final_text


async def create_runtime(
    settings: AgentSettings | None = None,
) -> tuple[Runner, AsyncMemoryConsolidator]:
    """Initialize secrets, logging, tracing, persistent storage, and the ADK Runner."""
    cfg = settings or get_settings()
    configure_logging(level=cfg.log_level)
    configure_tracing(
        service_name=cfg.service_name,
        exporter_mode=cfg.trace_exporter,
        otlp_endpoint=cfg.otlp_endpoint,
        gcp_project=cfg.gcp_project,
    )

    resolved_secrets = bootstrap_runtime_secrets(cfg)
    session_service = create_session_service(
        cfg,
        database_url_override=resolved_secrets.get("SESSION_DATABASE_URL"),
    )
    memory_service = create_memory_service(cfg)
    consolidator = AsyncMemoryConsolidator()

    adk_app = build_app(cfg, consolidator=consolidator)
    runner = Runner(
        app=adk_app,
        session_service=session_service,
        memory_service=memory_service,
        auto_create_session=True,
    )
    logger.info("runtime.ready", app_name=APP_NAME)
    return runner, consolidator


async def _async_main(args: argparse.Namespace) -> int:
    runner, consolidator = await create_runtime()
    session_id = args.session_id or f"session-{uuid.uuid4().hex[:8]}"

    try:
        if args.interactive or not args.prompt:
            sys.stdout.write(
                f"Whitman Birthday Card Agent (session: {session_id}). Type 'quit' to exit.\n"
            )
            while True:
                try:
                    user_text = input("\nYou: ").strip()
                except EOFError:
                    break
                if not user_text or user_text.lower() in {"quit", "exit"}:
                    break
                reply = await run_turn(
                    runner=runner,
                    user_id=args.user_id,
                    session_id=session_id,
                    message=user_text,
                )
                sys.stdout.write(f"\n{reply}\n")
        else:
            reply = await run_turn(
                runner=runner,
                user_id=args.user_id,
                session_id=session_id,
                message=args.prompt,
            )
            sys.stdout.write(f"{reply}\n")
    finally:
        # Let any background memory consolidation finish cleanly before exiting.
        await consolidator.drain(timeout_seconds=5.0)
        await runner.close()
        shutdown_tracing()
    return 0


def main() -> None:
    """CLI entry point registered as ``birthday-card-agent``."""
    parser = argparse.ArgumentParser(
        description="Generate a Walt Whitman-style birthday card (max 500 chars)."
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Text containing the person's name, date of birth, and personal notes.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive multi-turn session.",
    )
    parser.add_argument("--user-id", default="local-user", help="User identifier for sessions.")
    parser.add_argument("--session-id", default=None, help="Reuse an existing session ID.")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_async_main(args)))


if __name__ == "__main__":
    main()
