"""Unit tests for zodiac, historical-event, and poem-validation tools & schemas."""

from __future__ import annotations

import httpx
import pytest
from pydantic import ValidationError

from birthday_card_agent.schemas import (
    TOOL_JSON_SCHEMAS,
    BirthdayCardDraft,
    BirthdayPersonProfile,
    ZodiacLookupInput,
)
from birthday_card_agent.tools import (
    approve_birthday_card_and_exit_loop,
    fetch_historical_events_for_date,
    is_uplifting_summary,
    lookup_zodiac_sign_for_date,
    validate_birthday_card_poem,
)
from tests.conftest import FakeToolContext


def test_zodiac_lookup_valid_dates_and_cusps() -> None:
    may = lookup_zodiac_sign_for_date(5, 31, 1992)
    assert may["status"] == "success"
    assert may["western_sign"] == "Gemini"
    assert may["element"] == "Air"
    assert may["birthstone"] == "Emerald"
    assert may["chinese_zodiac"] == "Monkey"

    # Year-end wrap to Capricorn
    dec = lookup_zodiac_sign_for_date(12, 22, 2024)
    assert dec["western_sign"] == "Capricorn"
    assert dec["chinese_zodiac"] == "Dragon"

    # Leap day without year is allowed
    leap = lookup_zodiac_sign_for_date(2, 29)
    assert leap["status"] == "success"
    assert leap["western_sign"] == "Pisces"
    assert leap["chinese_zodiac"] is None


def test_zodiac_lookup_returns_guided_errors_instead_of_raising() -> None:
    non_leap = lookup_zodiac_sign_for_date(2, 29, 1999)
    assert non_leap["status"] == "error"
    assert non_leap["error_code"] == "INVALID_CALENDAR_DATE"
    assert "recovery_instruction" in non_leap and non_leap["retryable"] is True

    bad_month = lookup_zodiac_sign_for_date(14, 1)
    assert bad_month["status"] == "error"
    assert bad_month["error_code"] == "INVALID_ZODIAC_INPUT"
    assert "month" in bad_month["recovery_instruction"]


def test_strict_schemas_forbid_extra_fields_and_export_json_schema() -> None:
    with pytest.raises(ValidationError):
        ZodiacLookupInput(month=5, day=31, unexpected="nope")  # type: ignore[call-arg]

    profile = BirthdayPersonProfile(
        name="  Clara  ",
        birth_month=5,
        birth_day=31,
        personal_notes="Loves hiking and poetry.",
    )
    assert profile.name == "Clara"
    assert profile.requested_delivery == "display_only"

    with pytest.raises(ValidationError):
        BirthdayCardDraft(
            title="Song for Clara",
            poem="x" * 501,
            zodiac_referenced="Gemini",
            historical_detail_referenced="Big Ben",
        )

    for tool_name in (
        "lookup_zodiac_sign_for_date",
        "fetch_historical_events_for_date",
        "validate_birthday_card_poem",
        "publish_birthday_card_file",
        "dispatch_birthday_card_email",
    ):
        assert TOOL_JSON_SCHEMAS[tool_name]["input"]["additionalProperties"] is False
        assert TOOL_JSON_SCHEMAS[tool_name]["output"]["additionalProperties"] is False


def test_history_tool_filters_tragedies_and_keeps_uplifting_mix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_payload = {
        "selected": [
            {"year": 2019, "text": "A shooting left 13 people dead in a building."},
            {"year": 1859, "text": "The Great Clock of Westminster (Big Ben) began keeping time."},
        ],
        "events": [
            {"year": 1911, "text": "A celebrated observatory received an international award."},
        ],
        "births": [
            {"year": 1819, "text": "Walt Whitman, American poet and essayist, was born."},
        ],
        "holidays": [
            {"text": "World Parrot Day celebrating bright and colorful birds."},
        ],
        "deaths": [
            {"year": 1809, "text": "Should never be included from the deaths bucket."},
        ],
    }

    class _FakeResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return sample_payload

    monkeypatch.setattr(httpx, "get", lambda *args, **kwargs: _FakeResponse())

    result = fetch_historical_events_for_date(5, 31, max_items=5)
    assert result["status"] == "success"
    assert result["source"] == "wikipedia_on_this_day"
    summaries = " ".join(h["summary"] for h in result["highlights"])
    assert "shooting" not in summaries
    assert "Should never be included" not in summaries
    assert "Big Ben" in summaries
    assert "Walt Whitman" in summaries
    assert "award" in summaries


def test_history_tool_falls_back_cleanly_on_network_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_timeout(*args, **kwargs):
        raise httpx.ConnectTimeout("network unreachable")

    monkeypatch.setattr(httpx, "get", _raise_timeout)

    curated = fetch_historical_events_for_date(7, 20)
    assert curated["status"] == "success"
    assert curated["source"] == "curated_offline_fallback"
    assert any("Apollo 11" in h["summary"] for h in curated["highlights"])

    generic = fetch_historical_events_for_date(4, 11)
    assert generic["status"] == "success"
    assert generic["highlights"][0]["category"] == "seasonal_note"

    invalid = fetch_historical_events_for_date(2, 30)
    assert invalid["status"] == "error"
    assert invalid["error_code"] == "INVALID_CALENDAR_DATE"


def test_is_uplifting_summary_word_boundaries() -> None:
    assert is_uplifting_summary("The scientist won a prestigious award for botany.") is True
    assert is_uplifting_summary("The war ended after a long battle.") is False


def test_poem_validator_enforces_500_chars_name_and_pii() -> None:
    good_poem = (
        "I celebrate you, Clara, bright Gemini of the open air!\n"
        "I sing your sunlit trails, warm bread, and laughing tide,\n"
        "Walking freely beneath the wide and generous sky."
    )
    ok = validate_birthday_card_poem("Clara", "A Birthday Song for Clara", good_poem)
    assert ok["is_valid"] is True
    assert ok["poem_character_count"] <= 500
    assert ok["title_contains_name"] is True
    assert ok["formatted_card"].startswith("A Birthday Song for Clara\n\n")
    assert "celebratory_voice" in ok["whitman_style_signals"]

    too_long = validate_birthday_card_poem(
        "Clara",
        "A Song for Clara",
        "I sing the sunlit grass and open road beneath the stars.\n" * 12,
    )
    assert too_long["is_valid"] is False
    assert too_long["poem_character_count"] > 500
    assert any("exceeds" in issue for issue in too_long["issues"])

    missing_name = validate_birthday_card_poem("Clara", "Happy Birthday!", good_poem)
    assert missing_name["is_valid"] is False
    assert missing_name["title_contains_name"] is False

    pii_leak = validate_birthday_card_poem(
        "Clara",
        "For Clara",
        "I celebrate the bright sun and open sea,\nEmail clara@example.com today!",
    )
    assert pii_leak["is_valid"] is False
    assert any("PII" in issue for issue in pii_leak["issues"])


def test_approve_and_exit_loop_sets_escalate() -> None:
    ctx = FakeToolContext()
    res = approve_birthday_card_and_exit_loop("Looks great!", ctx)  # type: ignore[arg-type]
    assert res["status"] == "approved"
    assert ctx.actions.escalate is True
    assert ctx.state["card_approved"] is True
