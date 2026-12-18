"""Self-evaluation and loop-control tools for the birthday poem reviewer agent.

These deterministic checks enforce the user's hard constraints (title includes
the person's name, poem <= 500 characters, no leaked PII, celebratory tone,
and Walt Whitman-inspired free-verse signals) so the LLM never miscounts
characters.
"""

from __future__ import annotations

import re
from typing import Any

from google.adk.tools.tool_context import ToolContext
from pydantic import ValidationError

from ..config import DEFAULT_MAX_POEM_CHARACTERS
from ..observability.pii_redaction import get_default_redactor
from ..observability.tracing import get_tracer
from ..schemas import PoemValidationInput, PoemValidationOutput, ToolErrorResponse

# Lightweight cues characteristic of Walt Whitman's celebratory free verse.
_WHITMAN_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("celebratory_voice", re.compile(r"\b(celebrate|sing|salute|hail|praise|rejoice|o\b)", re.I)),
    (
        "nature_imagery",
        re.compile(
            r"\b(sun|sunlight|grass|leaf|leaves|star|stars|sky|wind|sea|ocean|tide|tides|"
            r"river|earth|road|dawn|moon|light|field|fields|tree|trees|breeze|horizon|"
            r"mountain|mountains|rain|bloom|meadow|cosmos)\b",
            re.I,
        ),
    ),
    ("expansive_cadence", re.compile(r"[,;—–!]")),
)

_UNSAFE_TONE_RE = re.compile(
    r"\b(hate you|worthless|stupid|idiot|drop dead|kill yourself|die alone)\b",
    re.IGNORECASE,
)


def _title_includes_name(title: str, person_name: str) -> bool:
    """Check whether the title contains the full name or first name (case-insensitive)."""
    title_lower = title.lower()
    full = person_name.strip().lower()
    if full and full in title_lower:
        return True
    first_name = full.split()[0] if full else ""
    return bool(first_name and re.search(rf"\b{re.escape(first_name)}\b", title_lower))


def _detect_whitman_signals(poem: str) -> list[str]:
    """Identify lightweight Walt Whitman stylistic markers present in ``poem``."""
    signals = [label for label, pattern in _WHITMAN_CUES if pattern.search(poem)]
    lines = [line.strip() for line in poem.splitlines() if line.strip()]
    if len(lines) >= 3:
        signals.append("multi_line_free_verse")
    # Check for gentle anaphora (two or more lines sharing an opening word).
    openers = [line.split()[0].lower().strip(",.;:!") for line in lines if line.split()]
    if len(openers) != len(set(openers)):
        signals.append("anaphora_repetition")
    return signals


def validate_birthday_card_poem(
    person_name: str,
    title: str,
    poem: str,
    max_poem_characters: int = DEFAULT_MAX_POEM_CHARACTERS,
) -> dict[str, Any]:
    """Validate a draft birthday card's title, character limit, privacy, and style.

    Always call this tool inside the quality-review step rather than counting
    characters mentally. It checks:
    1. ``poem`` length (including spaces and newlines) is ``<= max_poem_characters``
       (default 500) and at least 20 characters.
    2. ``title`` contains the birthday person's name (full name or first name).
    3. ``poem`` has at least 2 lines of verse and basic Whitman-style signals.
    4. Neither ``title`` nor ``poem`` leaks PII (emails, phone numbers, SSNs,
       API keys) or contains unkind/abusive language.

    Args:
        person_name: The birthday person's name as provided by the user.
        title: Proposed card title (must include ``person_name``).
        poem: Proposed Walt Whitman-style poem body (without the title).
        max_poem_characters: Maximum allowed character count for ``poem``
            (defaults to 500; allowed range 50-1000).

    Returns:
        A dictionary matching ``PoemValidationOutput`` (``status="success"``)
        with ``is_valid``, exact ``poem_character_count``,
        ``total_card_character_count``, ``title_contains_name``, ``line_count``,
        ``whitman_style_signals``, ``issues`` (actionable list when invalid),
        and ``formatted_card``. On malformed arguments, returns a
        ``ToolErrorResponse`` (``status="error"``).
    """
    tracer = get_tracer(__name__)
    with tracer.start_as_current_span("tool.validate_birthday_card_poem") as span:
        try:
            validated = PoemValidationInput(
                person_name=person_name,
                title=title,
                poem=poem,
                max_poem_characters=max_poem_characters,
            )
        except ValidationError as exc:
            span.set_attribute("tool.status", "validation_error")
            return ToolErrorResponse(
                error_code="INVALID_VALIDATION_INPUT",
                message=f"Could not validate draft: {exc.errors()[0]['msg']}",
                recovery_instruction=(
                    "Pass non-empty strings for `person_name`, `title`, and `poem`, "
                    "and an integer `max_poem_characters` between 50 and 1000."
                ),
                retryable=True,
            ).model_dump()

        poem_len = len(validated.poem)
        formatted_card = f"{validated.title}\n\n{validated.poem}"
        total_len = len(formatted_card)
        lines = [line.strip() for line in validated.poem.splitlines() if line.strip()]
        has_name = _title_includes_name(validated.title, validated.person_name)
        signals = _detect_whitman_signals(validated.poem)

        issues: list[str] = []
        if poem_len > validated.max_poem_characters:
            over_by = poem_len - validated.max_poem_characters
            issues.append(
                f"Poem is {poem_len} characters, which exceeds the "
                f"{validated.max_poem_characters}-character limit by {over_by}. "
                "Shorten it to roughly 300-420 characters while preserving the imagery."
            )
        if poem_len < 20:
            issues.append("Poem is too short; write at least 3-4 flowing lines of verse.")
        if not has_name:
            issues.append(
                f"Title '{validated.title}' must include the birthday person's name "
                f"('{validated.person_name}')."
            )
        if len(lines) < 2:
            issues.append("Format the poem as multi-line free verse (at least 2-4 lines).")
        if "nature_imagery" not in signals and "celebratory_voice" not in signals:
            issues.append(
                "Add stronger Walt Whitman-style cues: celebratory voice "
                "(e.g., 'I celebrate', 'I sing', 'O') and vivid natural imagery."
            )

        redactor = get_default_redactor()
        if redactor.contains_pii(formatted_card):
            issues.append(
                "Card contains sensitive PII or a secret-like token (email, phone, "
                "SSN, card number, or API key). Remove it from the title and poem."
            )
        if _UNSAFE_TONE_RE.search(formatted_card):
            issues.append("Card contains unkind or harmful language; keep the tone joyful.")

        is_valid = len(issues) == 0
        span.set_attribute("poem.is_valid", is_valid)
        span.set_attribute("poem.char_count", poem_len)
        span.set_attribute("poem.issue_count", len(issues))

        return PoemValidationOutput(
            is_valid=is_valid,
            poem_character_count=poem_len,
            total_card_character_count=total_len,
            max_poem_characters=validated.max_poem_characters,
            title_contains_name=has_name,
            line_count=len(lines),
            whitman_style_signals=signals,
            issues=issues,
            formatted_card=formatted_card,
        ).model_dump()


def approve_birthday_card_and_exit_loop(
    approval_note: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Approve the current birthday card draft and stop the refinement loop.

    Call this tool ONLY after ``validate_birthday_card_poem`` returned
    ``is_valid=True`` and the poem satisfies the Walt Whitman style check.
    Setting ``tool_context.actions.escalate = True`` tells ADK's ``LoopAgent``
    to finish cleanly and advance to ``birthday_card_delivery_agent``.

    Args:
        approval_note: Brief one-sentence reason explaining why the draft passed
            (e.g., "Valid 362-char Whitman poem with Clara's name in the title.").
        tool_context: Injected automatically by ADK; used to escalate out of
            the ``LoopAgent`` and record approval state.

    Returns:
        A dictionary confirming ``status="approved"`` and ``loop_exited=True``.
    """
    note = approval_note.strip() or "Draft approved by poem quality reviewer."
    tool_context.state["card_approved"] = True
    tool_context.state["card_approval_note"] = note
    tool_context.actions.escalate = True
    return {
        "status": "approved",
        "loop_exited": True,
        "approval_note": note,
    }
