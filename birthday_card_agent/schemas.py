"""Strict Pydantic v2 schemas (and exported JSON Schemas) for agents and tools.

Every tool validates its incoming arguments and outgoing payload against these
models. ``extra="forbid"`` rejects unexpected fields so malformed LLM calls are
caught early and turned into actionable recovery instructions.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import DEFAULT_MAX_POEM_CHARACTERS


class StrictSchema(BaseModel):
    """Base schema that rejects unknown properties and strips stray whitespace."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ---------------------------------------------------------------------------
# Shared error contract (guided error handling for the LLM)
# ---------------------------------------------------------------------------


class ToolErrorResponse(StrictSchema):
    """Structured, LLM-friendly error payload returned instead of crashing."""

    status: Literal["error"] = "error"
    error_code: str = Field(
        ...,
        min_length=2,
        max_length=64,
        description="Machine-readable error identifier (e.g., INVALID_DATE).",
    )
    message: str = Field(
        ...,
        min_length=1,
        description="Clear description of what went wrong.",
    )
    recovery_instruction: str = Field(
        ...,
        min_length=1,
        description="Concrete next step the calling agent should take to recover.",
    )
    retryable: bool = Field(
        default=False,
        description="Whether retrying the same call (possibly after fixing input) can succeed.",
    )


# ---------------------------------------------------------------------------
# Agent-level structured schemas (used as ADK `output_schema`)
# ---------------------------------------------------------------------------


class BirthdayPersonProfile(StrictSchema):
    """Structured details extracted from the user's free-form birthday request."""

    name: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Name of the person celebrating their birthday.",
    )
    birth_month: int = Field(
        ...,
        ge=1,
        le=12,
        description="Birth month as an integer from 1 (January) to 12 (December).",
    )
    birth_day: int = Field(
        ...,
        ge=1,
        le=31,
        description="Birth day of the month as an integer from 1 to 31.",
    )
    birth_year: int | None = Field(
        default=None,
        ge=1850,
        le=2100,
        description="Optional four-digit birth year, if mentioned by the user.",
    )
    personal_notes: str = Field(
        ...,
        min_length=1,
        max_length=1500,
        description="Hobbies, personality traits, passions, or memories about the person.",
    )
    requested_delivery: Literal["display_only", "save_file", "send_email"] = Field(
        default="display_only",
        description=(
            "Whether the user only wants to see the card, save it to a file, or send it via email."
        ),
    )
    recipient_email: str | None = Field(
        default=None,
        max_length=254,
        description="Optional recipient email address ONLY if the user explicitly asked to send.",
    )


class BirthdayCardDraft(StrictSchema):
    """Structured birthday card draft produced by the Walt Whitman poem writer."""

    title: str = Field(
        ...,
        min_length=3,
        max_length=100,
        description="Celebratory card title that MUST include the birthday person's name.",
    )
    poem: str = Field(
        ...,
        min_length=20,
        max_length=DEFAULT_MAX_POEM_CHARACTERS,
        description=(
            "Original Walt Whitman-style free-verse birthday poem of at most "
            "500 characters (aim for 280-420 characters so the whole card stays concise)."
        ),
    )
    zodiac_referenced: str = Field(
        ...,
        min_length=2,
        max_length=40,
        description="Zodiac sign woven into the poem (e.g., 'Gemini').",
    )
    historical_detail_referenced: str = Field(
        ...,
        min_length=2,
        max_length=200,
        description="Short note naming the 'on this day' fact echoed in the poem.",
    )


# ---------------------------------------------------------------------------
# Tool 1: Zodiac lookup
# ---------------------------------------------------------------------------


class ZodiacLookupInput(StrictSchema):
    """Input schema for ``lookup_zodiac_sign_for_date``."""

    month: int = Field(..., ge=1, le=12, description="Calendar month (1-12).")
    day: int = Field(..., ge=1, le=31, description="Day of month (1-31).")
    year: int | None = Field(
        default=None,
        ge=1850,
        le=2100,
        description="Optional birth year used for leap-year checks and Chinese zodiac.",
    )


class ZodiacLookupOutput(StrictSchema):
    """Output schema for ``lookup_zodiac_sign_for_date``."""

    status: Literal["success"] = "success"
    formatted_date: str
    western_sign: str
    symbol: str
    element: Literal["Fire", "Earth", "Air", "Water"]
    ruling_body: str
    date_range: str
    key_traits: list[str] = Field(..., min_length=2)
    birthstone: str
    season_northern_hemisphere: Literal["Spring", "Summer", "Autumn", "Winter"]
    chinese_zodiac: str | None = None


# ---------------------------------------------------------------------------
# Tool 2: Historical events ("On This Day")
# ---------------------------------------------------------------------------


class HistoricalEventsInput(StrictSchema):
    """Input schema for ``fetch_historical_events_for_date``."""

    month: int = Field(..., ge=1, le=12, description="Calendar month (1-12).")
    day: int = Field(..., ge=1, le=31, description="Day of month (1-31).")
    max_items: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of uplifting historical highlights to return.",
    )


class HistoricalHighlight(StrictSchema):
    """A single uplifting event, notable birth, or observance on a calendar day."""

    category: Literal["event", "notable_birth", "holiday", "seasonal_note"]
    year: int | None = None
    summary: str = Field(..., min_length=3, max_length=400)


class HistoricalEventsOutput(StrictSchema):
    """Output schema for ``fetch_historical_events_for_date``."""

    status: Literal["success"] = "success"
    month: int = Field(..., ge=1, le=12)
    day: int = Field(..., ge=1, le=31)
    source: Literal["wikipedia_on_this_day", "curated_offline_fallback"]
    highlights: list[HistoricalHighlight] = Field(..., min_length=1, max_length=10)
    note: str | None = None


# ---------------------------------------------------------------------------
# Tool 3: Poem validation (self-evaluation guardrail)
# ---------------------------------------------------------------------------


class PoemValidationInput(StrictSchema):
    """Input schema for ``validate_birthday_card_poem``."""

    person_name: str = Field(..., min_length=1, max_length=100)
    title: str = Field(..., min_length=1, max_length=200)
    poem: str = Field(..., min_length=1, max_length=2000)
    max_poem_characters: int = Field(default=DEFAULT_MAX_POEM_CHARACTERS, ge=50, le=1000)


class PoemValidationOutput(StrictSchema):
    """Output schema for ``validate_birthday_card_poem``."""

    status: Literal["success"] = "success"
    is_valid: bool
    poem_character_count: int = Field(..., ge=0)
    total_card_character_count: int = Field(..., ge=0)
    max_poem_characters: int = Field(..., ge=50)
    title_contains_name: bool
    line_count: int = Field(..., ge=0)
    whitman_style_signals: list[str]
    issues: list[str]
    formatted_card: str


# ---------------------------------------------------------------------------
# Tool 4 & 5: HITL-protected card delivery
# ---------------------------------------------------------------------------


class PublishCardFileInput(StrictSchema):
    """Input schema for ``publish_birthday_card_file``."""

    person_name: str = Field(..., min_length=1, max_length=100)
    title: str = Field(..., min_length=3, max_length=120)
    poem: str = Field(..., min_length=20, max_length=DEFAULT_MAX_POEM_CHARACTERS)
    filename_slug: str = Field(
        ...,
        min_length=1,
        max_length=60,
        pattern=r"^[a-z0-9][a-z0-9_-]*$",
        description="Safe lowercase filename stem (letters, digits, hyphens, underscores only).",
    )


class DispatchCardEmailInput(StrictSchema):
    """Input schema for ``dispatch_birthday_card_email``."""

    recipient_email: str = Field(
        ...,
        min_length=5,
        max_length=254,
        pattern=r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$",
        description="Validated recipient email address.",
    )
    person_name: str = Field(..., min_length=1, max_length=100)
    title: str = Field(..., min_length=3, max_length=120)
    poem: str = Field(..., min_length=20, max_length=DEFAULT_MAX_POEM_CHARACTERS)

    @field_validator("recipient_email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.lower()


class DeliveryActionOutput(StrictSchema):
    """Output schema for HITL-protected card publishing and email dispatch tools."""

    status: Literal["success", "pending_confirmation", "cancelled"]
    action: Literal["publish_file", "dispatch_email"]
    message: str
    artifact_path: str | None = None
    simulated: bool = False


# ---------------------------------------------------------------------------
# Exported JSON Schema registry (for inspection, docs, and contract tests)
# ---------------------------------------------------------------------------

TOOL_JSON_SCHEMAS: dict[str, dict[str, Any]] = {
    "lookup_zodiac_sign_for_date": {
        "input": ZodiacLookupInput.model_json_schema(),
        "output": ZodiacLookupOutput.model_json_schema(),
    },
    "fetch_historical_events_for_date": {
        "input": HistoricalEventsInput.model_json_schema(),
        "output": HistoricalEventsOutput.model_json_schema(),
    },
    "validate_birthday_card_poem": {
        "input": PoemValidationInput.model_json_schema(),
        "output": PoemValidationOutput.model_json_schema(),
    },
    "publish_birthday_card_file": {
        "input": PublishCardFileInput.model_json_schema(),
        "output": DeliveryActionOutput.model_json_schema(),
    },
    "dispatch_birthday_card_email": {
        "input": DispatchCardEmailInput.model_json_schema(),
        "output": DeliveryActionOutput.model_json_schema(),
    },
    "error": ToolErrorResponse.model_json_schema(),
}
