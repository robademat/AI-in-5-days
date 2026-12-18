"""Historical "On This Day" lookup tool backed by Wikipedia's public REST API.

Because a birthday card should feel joyful, this tool actively filters out
tragic or violent entries (wars, disasters, shootings, deaths) and ignores the
``deaths`` feed completely. If the external API is unavailable (for example,
offline runs or rate limits), it falls back gracefully to verified curated
highlights or a truthful seasonal note — never fabricating fake history.
"""

from __future__ import annotations

import calendar
import datetime
import re
from typing import Any

import httpx
from pydantic import ValidationError

from ..config import get_settings
from ..observability.logging_config import get_logger
from ..observability.tracing import get_tracer
from ..schemas import (
    HistoricalEventsInput,
    HistoricalEventsOutput,
    HistoricalHighlight,
    ToolErrorResponse,
)

logger = get_logger(__name__)

WIKIPEDIA_ON_THIS_DAY_URL = (
    "https://en.wikipedia.org/api/rest_v1/feed/onthisday/all/{month:02d}/{day:02d}"
)
USER_AGENT = (
    "WhitmanBirthdayCardAgent/0.1 "
    "(https://github.com/robademat/AI-in-5-days; educational ADK project)"
)

# Word-boundary pattern so words like "award" never falsely match "war".
_SOMBER_KEYWORDS_RE = re.compile(
    r"\b("
    r"kill(?:ed|ing|s)?|dead|death(?:s)?|died|dying|murder(?:ed|s)?|massacre|"
    r"assassinat(?:ed|ion)|shoot(?:ing|ings|s)?|shot|bomb(?:ed|ing|s)?|"
    r"explod(?:ed|es)|explosion|terror(?:ist|ism)?|attack(?:ed|s)?|war(?:s)?|"
    r"battle|invasion|invaded|siege|army|troops|conquer(?:ed|s)?|surrender(?:ed)?|genocide|execution|executed|hanged|"
    r"crash(?:ed|es)?|disaster|earthquake|tsunami|tornado|hurricane|flood(?:s)?|"
    r"sank|sinking|shipwreck|famine|plague|epidemic|pandemic|victim(?:s)?|"
    r"casualt(?:y|ies)|hostage(?:s)?|prison|arrest(?:ed)?|coup|riot(?:s)?|"
    r"suicide|fatal|traged(?:y|ies)|destroy(?:ed)?|burned|firestorm|slavery|"
    r"nazi|holocaust|dictator|criminal|serial killer|torture|collapse(?:d)?"
    r")\b",
    re.IGNORECASE,
)

# Small set of verified, joyful fallback highlights for offline testing/demos.
_CURATED_FALLBACK: dict[tuple[int, int], list[HistoricalHighlight]] = {
    (2, 29): [
        HistoricalHighlight(
            category="holiday",
            summary="Leap Day, the rare extra day added nearly every four years to keep calendars in step with Earth's orbit.",
        ),
        HistoricalHighlight(
            category="notable_birth",
            year=1792,
            summary="Gioachino Rossini, celebrated Italian opera composer, was born.",
        ),
    ],
    (3, 14): [
        HistoricalHighlight(
            category="holiday",
            summary="Pi Day, celebrating the mathematical constant 3.14 and curiosity worldwide.",
        ),
        HistoricalHighlight(
            category="notable_birth",
            year=1879,
            summary="Albert Einstein, theoretical physicist who reshaped our view of space and time, was born.",
        ),
    ],
    (5, 31): [
        HistoricalHighlight(
            category="notable_birth",
            year=1819,
            summary="Walt Whitman, the American poet of Leaves of Grass, was born on Long Island.",
        ),
        HistoricalHighlight(
            category="event",
            year=1859,
            summary="The Great Clock of Westminster (Big Ben) in London began keeping time.",
        ),
    ],
    (7, 20): [
        HistoricalHighlight(
            category="event",
            year=1969,
            summary="Apollo 11 landed on the Moon, and humans first walked upon the lunar surface.",
        ),
        HistoricalHighlight(
            category="holiday",
            summary="International Moon Day and International Chess Day are observed.",
        ),
    ],
    (10, 24): [
        HistoricalHighlight(
            category="event",
            year=1945,
            summary="The United Nations Charter entered into force, celebrated annually as United Nations Day.",
        ),
    ],
    (12, 18): [
        HistoricalHighlight(
            category="event",
            year=1892,
            summary="Tchaikovsky's ballet The Nutcracker premiered in Saint Petersburg.",
        ),
        HistoricalHighlight(
            category="event",
            year=1958,
            summary="Project SCORE launched the world's first communications satellite, broadcasting a message of peace.",
        ),
    ],
}


def is_uplifting_summary(text: str) -> bool:
    """Return ``True`` when a historical summary contains no grim/violent terms."""
    cleaned = text.strip()
    if len(cleaned) < 10:
        return False
    return _SOMBER_KEYWORDS_RE.search(cleaned) is None


def _truncate(text: str, limit: int = 320) -> str:
    """Keep summaries short and clean so they never bloat LLM context."""
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def _extract_uplifting_highlights(
    payload: dict[str, Any],
    *,
    max_items: int,
) -> list[HistoricalHighlight]:
    """Select a balanced, cheerful mix of events, notable births, and holidays."""
    picked: list[HistoricalHighlight] = []
    seen: set[str] = set()

    def _collect(
        bucket_name: str,
        category: str,
        quota: int,
    ) -> None:
        added = 0
        for item in payload.get(bucket_name, []) or []:
            if added >= quota or len(picked) >= max_items:
                return
            raw_text = str(item.get("text", "")).strip()
            if not raw_text or raw_text in seen or not is_uplifting_summary(raw_text):
                continue
            seen.add(raw_text)
            year = item.get("year")
            picked.append(
                HistoricalHighlight(
                    category=category,  # type: ignore[arg-type]
                    year=int(year) if isinstance(year, int) else None,
                    summary=_truncate(raw_text),
                )
            )
            added += 1

    # Aim for a nice variety: notable events first, then a birth and a holiday.
    event_quota = max(1, max_items - 2)
    _collect("selected", "event", event_quota)
    if len(picked) < event_quota:
        _collect("events", "event", event_quota - len(picked))
    _collect("births", "notable_birth", 1)
    _collect("holidays", "holiday", 1)

    # Top up with additional uplifting events or births if we still have room.
    if len(picked) < max_items:
        _collect("events", "event", max_items - len(picked))
    if len(picked) < max_items:
        _collect("births", "notable_birth", max_items - len(picked))

    return picked


def _build_offline_fallback(month: int, day: int, max_items: int) -> list[HistoricalHighlight]:
    """Return verified curated highlights, or a truthful calendar/seasonal note."""
    curated = _CURATED_FALLBACK.get((month, day))
    if curated:
        return curated[:max_items]

    month_name = calendar.month_name[month]
    day_of_year = datetime.date(2024, month, day).timetuple().tm_yday
    return [
        HistoricalHighlight(
            category="seasonal_note",
            summary=(
                f"{month_name} {day} marks day {day_of_year} of a leap-year turn "
                f"around the sun (live historical feed was unavailable; no "
                f"unverified historical event is cited)."
            ),
        )
    ]


def fetch_historical_events_for_date(
    month: int,
    day: int,
    max_items: int = 5,
) -> dict[str, Any]:
    """Fetch uplifting historical events, notable births, and holidays for a calendar day.

    Queries Wikipedia's public "On This Day" REST API (no API key required) and
    filters out violent, tragic, or somber events so every returned highlight is
    appropriate for a birthday card. Falls back cleanly to curated offline notes
    if the network is unreachable or rate-limited.

    Args:
        month: Calendar month as an integer from 1 (January) to 12 (December).
        day: Day of the month as an integer from 1 to 31 (must be a real date;
            February 29 is supported).
        max_items: Maximum number of highlights to return, between 1 and 10
            (defaults to 5).

    Returns:
        A dictionary matching ``HistoricalEventsOutput`` (``status="success"``)
        containing ``source`` (``"wikipedia_on_this_day"`` or
        ``"curated_offline_fallback"``) and ``highlights`` (each with
        ``category``, optional ``year``, and ``summary``). On invalid input,
        returns a ``ToolErrorResponse`` (``status="error"``) with a
        ``recovery_instruction``.
    """
    tracer = get_tracer(__name__)
    with tracer.start_as_current_span(
        "tool.fetch_historical_events_for_date",
        attributes={"birthday.month": month, "birthday.day": day, "max_items": max_items},
    ) as span:
        try:
            validated = HistoricalEventsInput(month=month, day=day, max_items=max_items)
        except ValidationError as exc:
            span.set_attribute("tool.status", "validation_error")
            return ToolErrorResponse(
                error_code="INVALID_HISTORY_INPUT",
                message=f"Input failed schema validation: {exc.errors()[0]['msg']}",
                recovery_instruction=(
                    "Provide integer `month` (1-12), integer `day` (1-31), and "
                    "`max_items` between 1 and 10, then retry."
                ),
                retryable=True,
            ).model_dump()

        try:
            datetime.date(2024, validated.month, validated.day)
        except ValueError:
            span.set_attribute("tool.status", "invalid_date")
            return ToolErrorResponse(
                error_code="INVALID_CALENDAR_DATE",
                message=(
                    f"{calendar.month_name[validated.month]} {validated.day} "
                    "is not a valid calendar date."
                ),
                recovery_instruction=(
                    "Verify month and day are not swapped, or ask the user to "
                    "confirm the birthday date before calling this tool again."
                ),
                retryable=True,
            ).model_dump()

        url = WIKIPEDIA_ON_THIS_DAY_URL.format(month=validated.month, day=validated.day)
        timeout = get_settings().http_timeout_seconds

        try:
            with tracer.start_as_current_span(
                "http.wikipedia.on_this_day",
                attributes={"http.method": "GET", "http.url": url},
            ) as http_span:
                response = httpx.get(
                    url,
                    headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                    timeout=timeout,
                    follow_redirects=True,
                )
                http_span.set_attribute("http.status_code", response.status_code)
                response.raise_for_status()
                payload = response.json()

            highlights = _extract_uplifting_highlights(payload, max_items=validated.max_items)
            if highlights:
                span.set_attribute("tool.status", "success")
                span.set_attribute("history.source", "wikipedia_on_this_day")
                span.set_attribute("history.count", len(highlights))
                return HistoricalEventsOutput(
                    month=validated.month,
                    day=validated.day,
                    source="wikipedia_on_this_day",
                    highlights=highlights,
                ).model_dump()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning(
                "history_tool.wikipedia_fallback",
                month=validated.month,
                day=validated.day,
                error_type=type(exc).__name__,
            )
            span.set_attribute("history.fallback_reason", type(exc).__name__)

        fallback = _build_offline_fallback(validated.month, validated.day, validated.max_items)
        span.set_attribute("tool.status", "success_fallback")
        span.set_attribute("history.source", "curated_offline_fallback")
        return HistoricalEventsOutput(
            month=validated.month,
            day=validated.day,
            source="curated_offline_fallback",
            highlights=fallback,
            note=(
                "Live Wikipedia lookup was unavailable or returned no uplifting items; "
                "using verified fallback notes. Do not invent additional historical events."
            ),
        ).model_dump()
