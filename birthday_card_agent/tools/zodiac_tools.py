"""Deterministic zodiac, birthstone, and season lookup tool."""

from __future__ import annotations

import calendar
import datetime
from typing import Any, Literal

from pydantic import ValidationError

from ..observability.tracing import get_tracer
from ..schemas import ToolErrorResponse, ZodiacLookupInput, ZodiacLookupOutput

Element = Literal["Fire", "Earth", "Air", "Water"]
Season = Literal["Spring", "Summer", "Autumn", "Winter"]

# Each entry: (end_month, end_day, sign, symbol, element, ruling_body, date_range, traits)
# Ordered chronologically through the calendar year; dates after Dec 21 wrap to Capricorn.
_ZODIAC_TABLE: tuple[tuple[int, int, str, str, Element, str, str, list[str]], ...] = (
    (
        1,
        19,
        "Capricorn",
        "The Sea-Goat",
        "Earth",
        "Saturn",
        "Dec 22 – Jan 19",
        ["steadfast", "ambitious", "grounded", "patient"],
    ),
    (
        2,
        18,
        "Aquarius",
        "The Water-Bearer",
        "Air",
        "Uranus",
        "Jan 20 – Feb 18",
        ["visionary", "independent", "original", "humanitarian"],
    ),
    (
        3,
        20,
        "Pisces",
        "The Fish",
        "Water",
        "Neptune",
        "Feb 19 – Mar 20",
        ["imaginative", "compassionate", "poetic", "intuitive"],
    ),
    (
        4,
        19,
        "Aries",
        "The Ram",
        "Fire",
        "Mars",
        "Mar 21 – Apr 19",
        ["bold", "energetic", "pioneering", "warm-hearted"],
    ),
    (
        5,
        20,
        "Taurus",
        "The Bull",
        "Earth",
        "Venus",
        "Apr 20 – May 20",
        ["loyal", "patient", "sensual", "resilient"],
    ),
    (
        6,
        20,
        "Gemini",
        "The Twins",
        "Air",
        "Mercury",
        "May 21 – Jun 20",
        ["curious", "expressive", "lively", "adaptable"],
    ),
    (
        7,
        22,
        "Cancer",
        "The Crab",
        "Water",
        "Moon",
        "Jun 21 – Jul 22",
        ["nurturing", "intuitive", "devoted", "reflective"],
    ),
    (
        8,
        22,
        "Leo",
        "The Lion",
        "Fire",
        "Sun",
        "Jul 23 – Aug 22",
        ["radiant", "generous", "courageous", "joyful"],
    ),
    (
        9,
        22,
        "Virgo",
        "The Maiden",
        "Earth",
        "Mercury",
        "Aug 23 – Sep 22",
        ["thoughtful", "observant", "kind", "craft-loving"],
    ),
    (
        10,
        22,
        "Libra",
        "The Scales",
        "Air",
        "Venus",
        "Sep 23 – Oct 22",
        ["harmonious", "gracious", "fair-minded", "artistic"],
    ),
    (
        11,
        21,
        "Scorpio",
        "The Scorpion",
        "Water",
        "Pluto",
        "Oct 23 – Nov 21",
        ["passionate", "perceptive", "fearless", "deep-feeling"],
    ),
    (
        12,
        21,
        "Sagittarius",
        "The Archer",
        "Fire",
        "Jupiter",
        "Nov 22 – Dec 21",
        ["adventurous", "optimistic", "free-spirited", "philosophical"],
    ),
)

_BIRTHSTONES: dict[int, str] = {
    1: "Garnet",
    2: "Amethyst",
    3: "Aquamarine",
    4: "Diamond",
    5: "Emerald",
    6: "Pearl",
    7: "Ruby",
    8: "Peridot",
    9: "Sapphire",
    10: "Opal",
    11: "Topaz",
    12: "Turquoise",
}

_CHINESE_ZODIAC: tuple[str, ...] = (
    "Rat",
    "Ox",
    "Tiger",
    "Rabbit",
    "Dragon",
    "Snake",
    "Horse",
    "Goat",
    "Monkey",
    "Rooster",
    "Dog",
    "Pig",
)


def _season_for_date(month: int, day: int) -> Season:
    """Return the astronomical season (Northern Hemisphere) for a month/day."""
    md = (month, day)
    if (3, 20) <= md < (6, 21):
        return "Spring"
    if (6, 21) <= md < (9, 22):
        return "Summer"
    if (9, 22) <= md < (12, 21):
        return "Autumn"
    return "Winter"


def lookup_zodiac_sign_for_date(
    month: int,
    day: int,
    year: int | None = None,
) -> dict[str, Any]:
    """Look up the Western zodiac sign, traits, birthstone, and season for a birth date.

    Also computes the approximate Chinese zodiac animal (by Gregorian year) when
    ``year`` is supplied. Use this tool whenever preparing a birthday card so
    all astrological details are accurate and never guessed.

    Args:
        month: Birth month as an integer from 1 (January) to 12 (December).
        day: Birth day of the month as an integer from 1 to 31. Must be valid
            for the given month (February 29 is allowed when ``year`` is omitted
            or is a leap year).
        year: Optional four-digit birth year (1850-2100). Used to validate leap
            years and compute the approximate Chinese zodiac animal.

    Returns:
        A dictionary matching ``ZodiacLookupOutput`` (``status="success"``) with
        ``western_sign``, ``symbol``, ``element``, ``ruling_body``,
        ``date_range``, ``key_traits``, ``birthstone``,
        ``season_northern_hemisphere``, and optional ``chinese_zodiac``.
        On invalid input, returns a ``ToolErrorResponse`` (``status="error"``)
        containing a ``recovery_instruction`` explaining how to fix the call.
    """
    tracer = get_tracer(__name__)
    with tracer.start_as_current_span(
        "tool.lookup_zodiac_sign_for_date",
        attributes={"birthday.month": month, "birthday.day": day},
    ) as span:
        try:
            validated = ZodiacLookupInput(month=month, day=day, year=year)
        except ValidationError as exc:
            span.set_attribute("tool.status", "validation_error")
            return ToolErrorResponse(
                error_code="INVALID_ZODIAC_INPUT",
                message=f"Input failed schema validation: {exc.errors()[0]['msg']}",
                recovery_instruction=(
                    "Pass integer `month` (1-12), integer `day` (1-31), and an optional "
                    "four-digit `year` (1850-2100). If the user did not provide a valid "
                    "date, ask them to clarify their birth month and day."
                ),
                retryable=True,
            ).model_dump()

        # Use a leap year (2024) when no year is supplied so Feb 29 stays valid.
        check_year = validated.year if validated.year is not None else 2024
        try:
            datetime.date(check_year, validated.month, validated.day)
        except ValueError:
            span.set_attribute("tool.status", "invalid_date")
            month_name = calendar.month_name[validated.month]
            year_note = f" in {validated.year}" if validated.year is not None else ""
            return ToolErrorResponse(
                error_code="INVALID_CALENDAR_DATE",
                message=f"{month_name} {validated.day}{year_note} is not a valid calendar date.",
                recovery_instruction=(
                    "Double-check the user's message for swapped month/day (e.g., DD/MM vs "
                    "MM/DD) or a non-leap-year February 29. If still ambiguous, ask the "
                    "user to confirm the date of birth before writing the poem."
                ),
                retryable=True,
            ).model_dump()

        # Default to Capricorn for December 22-31.
        match = _ZODIAC_TABLE[0]
        for entry in _ZODIAC_TABLE:
            end_month, end_day = entry[0], entry[1]
            if (validated.month, validated.day) <= (end_month, end_day):
                match = entry
                break

        _, _, sign, symbol, element, ruling_body, date_range, traits = match
        month_name = calendar.month_name[validated.month]
        formatted_date = (
            f"{month_name} {validated.day}, {validated.year}"
            if validated.year is not None
            else f"{month_name} {validated.day}"
        )
        chinese = _CHINESE_ZODIAC[(validated.year - 4) % 12] if validated.year is not None else None

        output = ZodiacLookupOutput(
            formatted_date=formatted_date,
            western_sign=sign,
            symbol=symbol,
            element=element,
            ruling_body=ruling_body,
            date_range=date_range,
            key_traits=traits,
            birthstone=_BIRTHSTONES[validated.month],
            season_northern_hemisphere=_season_for_date(validated.month, validated.day),
            chinese_zodiac=chinese,
        )
        span.set_attribute("tool.status", "success")
        span.set_attribute("zodiac.sign", sign)
        return output.model_dump()
