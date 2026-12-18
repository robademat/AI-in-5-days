"""Multi-agent definition and ADK ``App`` for the Whitman Birthday Card Agent.

Architecture (simple, self-explanatory agent hierarchy):

    birthday_card_coordinator (LlmAgent — Coordinator, FAST tier)
    └── birthday_card_pipeline (SequentialAgent — end-to-end workflow)
        ├── 1. birthday_input_parser_agent (LlmAgent — LITE tier, strict JSON output)
        ├── 2. birthday_date_research_team (ParallelAgent — concurrent lookups)
        │      ├── zodiac_lookup_agent (LlmAgent — LITE tier)
        │      └── historical_events_research_agent (LlmAgent — FAST tier)
        ├── 3. poem_refinement_loop (LoopAgent — Generator/Critic, max 3 passes)
        │      ├── whitman_poem_writer_agent (LlmAgent — REASONING tier)
        │      └── poem_quality_reviewer_agent (LlmAgent — FAST tier, self-eval)
        └── 4. birthday_card_delivery_agent (LlmAgent — FAST tier, HITL tools)

The top-level ``app`` wraps ``root_agent`` with:
- ``EventsCompactionConfig`` + ``LlmEventSummarizer`` (sliding-window & token compaction)
- ``ContextCacheConfig`` (Gemini context caching for repeated instructions/schemas)
- ``ResumabilityConfig`` (pause/resume support for Human-in-the-Loop approvals)
- ``SafetyAndPolicyGuardrailPlugin``, ``ObservabilityAndTracingPlugin``, and
  ``AsyncMemoryConsolidationPlugin``
"""

from __future__ import annotations

from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps.app import App, EventsCompactionConfig, ResumabilityConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.models import Gemini
from google.adk.tools import load_memory
from google.genai import types

from .config import APP_NAME, AgentSettings, get_settings
from .memory import AsyncMemoryConsolidator
from .model_router import TaskType, select_model_for_task
from .plugins import (
    AsyncMemoryConsolidationPlugin,
    ObservabilityAndTracingPlugin,
    SafetyAndPolicyGuardrailPlugin,
)
from .prompts import (
    CARD_DELIVERY_INSTRUCTION,
    COORDINATOR_INSTRUCTION,
    HISTORICAL_EVENTS_INSTRUCTION,
    INPUT_PARSER_INSTRUCTION,
    POEM_QUALITY_REVIEWER_INSTRUCTION,
    WHITMAN_POEM_WRITER_INSTRUCTION,
    ZODIAC_LOOKUP_INSTRUCTION,
)
from .schemas import BirthdayCardDraft, BirthdayPersonProfile
from .tools import (
    approve_birthday_card_and_exit_loop,
    dispatch_birthday_card_email_tool,
    fetch_historical_events_for_date,
    lookup_zodiac_sign_for_date,
    publish_birthday_card_file_tool,
    validate_birthday_card_poem,
)

# Standard Gemini safety thresholds applied across all LLM agents.
DEFAULT_SAFETY_SETTINGS = [
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
        threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    ),
    types.SafetySetting(
        category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
    ),
]


def _gen_config(*, temperature: float) -> types.GenerateContentConfig:
    """Create a ``GenerateContentConfig`` with shared safety guardrails."""
    return types.GenerateContentConfig(
        temperature=temperature,
        safety_settings=DEFAULT_SAFETY_SETTINGS,
    )


def build_root_agent(settings: AgentSettings | None = None) -> LlmAgent:
    """Construct the complete multi-agent hierarchy using strategic model routing."""
    cfg = settings or get_settings()

    # Step 1: Parse free-form text into a strict BirthdayPersonProfile JSON object.
    birthday_input_parser_agent = LlmAgent(
        name="birthday_input_parser_agent",
        model=select_model_for_task(TaskType.INPUT_EXTRACTION, settings=cfg),
        description="Extracts the person's name, birth date, notes, and delivery choice.",
        instruction=INPUT_PARSER_INSTRUCTION,
        output_schema=BirthdayPersonProfile,
        output_key="person_profile",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        generate_content_config=_gen_config(temperature=0.0),
    )

    # Step 2: Research the zodiac sign and uplifting historical events in parallel.
    zodiac_lookup_agent = LlmAgent(
        name="zodiac_lookup_agent",
        model=select_model_for_task(TaskType.ZODIAC_LOOKUP, settings=cfg),
        description="Looks up the Western zodiac sign, traits, birthstone, and Chinese zodiac.",
        instruction=ZODIAC_LOOKUP_INSTRUCTION,
        tools=[lookup_zodiac_sign_for_date],
        output_key="zodiac_info",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        generate_content_config=_gen_config(temperature=0.1),
    )

    historical_events_research_agent = LlmAgent(
        name="historical_events_research_agent",
        model=select_model_for_task(TaskType.HISTORY_RESEARCH, settings=cfg),
        description="Finds joyful historical events, notable births, and holidays on the birth date.",
        instruction=HISTORICAL_EVENTS_INSTRUCTION,
        tools=[fetch_historical_events_for_date],
        output_key="historical_events",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        generate_content_config=_gen_config(temperature=0.2),
    )

    birthday_date_research_team = ParallelAgent(
        name="birthday_date_research_team",
        description="Runs zodiac lookup and historical-event research concurrently.",
        sub_agents=[zodiac_lookup_agent, historical_events_research_agent],
    )

    # Step 3: Write and self-evaluate the Walt Whitman-style poem (max 3 attempts).
    whitman_poem_writer_agent = LlmAgent(
        name="whitman_poem_writer_agent",
        model=select_model_for_task(TaskType.POEM_COMPOSITION, settings=cfg),
        description="Composes a Walt Whitman-style birthday poem (max 500 characters) with a title.",
        instruction=WHITMAN_POEM_WRITER_INSTRUCTION,
        output_schema=BirthdayCardDraft,
        output_key="draft_card",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        generate_content_config=_gen_config(temperature=0.8),
    )

    poem_quality_reviewer_agent = LlmAgent(
        name="poem_quality_reviewer_agent",
        model=select_model_for_task(TaskType.POEM_REVIEW, settings=cfg),
        description="Validates character count (<= 500), title, privacy, and Whitman style.",
        instruction=POEM_QUALITY_REVIEWER_INSTRUCTION,
        tools=[validate_birthday_card_poem, approve_birthday_card_and_exit_loop],
        output_key="poem_review_feedback",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        generate_content_config=_gen_config(temperature=0.1),
    )

    poem_refinement_loop = LoopAgent(
        name="poem_refinement_loop",
        description="Iteratively drafts and validates the birthday poem until it passes all checks.",
        sub_agents=[whitman_poem_writer_agent, poem_quality_reviewer_agent],
        max_iterations=3,
    )

    # Step 4: Present the finished card and handle optional HITL-gated delivery.
    birthday_card_delivery_agent = LlmAgent(
        name="birthday_card_delivery_agent",
        model=select_model_for_task(TaskType.CARD_DELIVERY, settings=cfg),
        description="Formats the final card and runs human-approved file save or email dispatch.",
        instruction=CARD_DELIVERY_INSTRUCTION,
        tools=[publish_birthday_card_file_tool, dispatch_birthday_card_email_tool],
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        generate_content_config=_gen_config(temperature=0.1),
    )

    # Sequential workflow uniting parsing -> parallel research -> draft/review -> delivery.
    birthday_card_pipeline = SequentialAgent(
        name="birthday_card_pipeline",
        description=(
            "End-to-end birthday card workflow: parses input, researches zodiac and "
            "historical events, writes and reviews a Walt Whitman-style poem (<= 500 "
            "chars), and presents or delivers the card."
        ),
        sub_agents=[
            birthday_input_parser_agent,
            birthday_date_research_team,
            poem_refinement_loop,
            birthday_card_delivery_agent,
        ],
    )

    # Root coordinator handles user turns, missing info, memory recall, and follow-ups.
    return LlmAgent(
        name="birthday_card_coordinator",
        model=select_model_for_task(TaskType.COORDINATION, settings=cfg),
        description="Coordinates birthday card creation, past-card recall, and approved delivery.",
        instruction=COORDINATOR_INSTRUCTION,
        sub_agents=[birthday_card_pipeline],
        tools=[
            load_memory,
            publish_birthday_card_file_tool,
            dispatch_birthday_card_email_tool,
        ],
        generate_content_config=_gen_config(temperature=0.2),
    )


def build_app(
    settings: AgentSettings | None = None,
    *,
    consolidator: AsyncMemoryConsolidator | None = None,
) -> App:
    """Build the configured ADK ``App`` with compaction, caching, and plugins."""
    cfg = settings or get_settings()
    coordinator = build_root_agent(cfg)

    # Use the cheapest model tier to summarize older conversation events.
    summarizer = LlmEventSummarizer(
        llm=Gemini(model=select_model_for_task(TaskType.HISTORY_COMPACTION, settings=cfg))
    )

    return App(
        name=APP_NAME,
        root_agent=coordinator,
        events_compaction_config=EventsCompactionConfig(
            summarizer=summarizer,
            compaction_interval=cfg.compaction_interval,
            overlap_size=cfg.compaction_overlap_size,
            token_threshold=cfg.compaction_token_threshold,
            event_retention_size=cfg.compaction_event_retention_size,
        ),
        context_cache_config=ContextCacheConfig(
            min_tokens=cfg.context_cache_min_tokens,
            ttl_seconds=cfg.context_cache_ttl_seconds,
            cache_intervals=cfg.context_cache_intervals,
        ),
        resumability_config=ResumabilityConfig(is_resumable=True),
        plugins=[
            SafetyAndPolicyGuardrailPlugin(
                max_poem_chars=cfg.max_poem_characters,
                model_armor_template=cfg.model_armor_template,
            ),
            ObservabilityAndTracingPlugin(),
            AsyncMemoryConsolidationPlugin(consolidator=consolidator),
        ],
    )


# Module-level exports expected by `adk web`, `adk run`, `adk eval`, and `adk deploy`.
app = build_app()
root_agent = app.root_agent
