"""Strategic model routing across lightweight, fast, and reasoning tiers.

Instead of sending every step to one expensive model, each agent task is routed
to the smallest model tier that reliably handles it:

- ``LITE``:      High-volume, low-cost tasks (input parsing, history compaction).
- ``FAST``:      Balanced tool-calling, orchestration, review, and formatting.
- ``REASONING``: Creative writing and nuanced planning (Walt Whitman poetry and
                 escalated retries after a failed quality review).
"""

from __future__ import annotations

from enum import StrEnum

from .config import AgentSettings, get_settings
from .observability.logging_config import get_logger

logger = get_logger(__name__)


class ModelTier(StrEnum):
    """Cost/capability tiers used for routing agent calls."""

    LITE = "lite"
    FAST = "fast"
    REASONING = "reasoning"


class TaskType(StrEnum):
    """Distinct agent responsibilities in the birthday card workflow."""

    HISTORY_COMPACTION = "history_compaction"
    INPUT_EXTRACTION = "input_extraction"
    COORDINATION = "coordination"
    ZODIAC_LOOKUP = "zodiac_lookup"
    HISTORY_RESEARCH = "history_research"
    POEM_COMPOSITION = "poem_composition"
    POEM_REVIEW = "poem_review"
    CARD_DELIVERY = "card_delivery"


# Explicit mapping from each task to its default model tier.
TASK_TIER_MAP: dict[TaskType, ModelTier] = {
    TaskType.HISTORY_COMPACTION: ModelTier.LITE,
    TaskType.INPUT_EXTRACTION: ModelTier.LITE,
    TaskType.ZODIAC_LOOKUP: ModelTier.LITE,
    TaskType.COORDINATION: ModelTier.FAST,
    TaskType.HISTORY_RESEARCH: ModelTier.FAST,
    TaskType.POEM_REVIEW: ModelTier.FAST,
    TaskType.CARD_DELIVERY: ModelTier.FAST,
    TaskType.POEM_COMPOSITION: ModelTier.REASONING,
}


def resolve_tier_model(tier: ModelTier, settings: AgentSettings | None = None) -> str:
    """Return the configured Gemini model ID for a given ``ModelTier``."""
    cfg = settings or get_settings()
    if tier is ModelTier.LITE:
        return cfg.model_lite
    if tier is ModelTier.FAST:
        return cfg.model_fast
    return cfg.model_reasoning


def select_model_for_task(
    task: TaskType,
    *,
    retry_attempt: int = 0,
    input_length: int = 0,
    settings: AgentSettings | None = None,
) -> str:
    """Select the best Gemini model for a task, escalating when complexity rises.

    Args:
        task: The workflow responsibility being executed.
        retry_attempt: Zero-based retry count; retries of ``POEM_REVIEW`` or
            ``INPUT_EXTRACTION`` automatically step up one tier.
        input_length: Optional character count of the input text; unusually long
            inputs (> 2,500 chars) escalate ``LITE`` extraction to ``FAST``.
        settings: Optional settings override (useful in tests).

    Returns:
        A Gemini model identifier string (e.g., ``"gemini-3.5-flash"``).
    """
    tier = TASK_TIER_MAP[task]
    reason = "default_task_tier"

    if retry_attempt >= 1 and tier is ModelTier.LITE:
        tier = ModelTier.FAST
        reason = "escalated_on_retry"
    elif retry_attempt >= 2 and tier is ModelTier.FAST:
        tier = ModelTier.REASONING
        reason = "escalated_on_repeated_retry"
    elif input_length > 2500 and tier is ModelTier.LITE:
        tier = ModelTier.FAST
        reason = "escalated_for_long_input"

    model_name = resolve_tier_model(tier, settings=settings)
    logger.debug(
        "model_router.selected",
        task=task.value,
        tier=tier.value,
        model=model_name,
        reason=reason,
    )
    return model_name
