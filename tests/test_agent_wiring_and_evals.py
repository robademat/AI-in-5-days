"""Integration-level wiring tests for the ADK App, Runner, and evaluation suites."""

from __future__ import annotations

import json
import re
from pathlib import Path

from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.evaluation.eval_set import EvalSet

from birthday_card_agent import app, root_agent
from birthday_card_agent.config import load_settings
from birthday_card_agent.runner import create_runtime
from evals.run_static_eval import run_evaluation

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_adk_app_and_multi_agent_hierarchy() -> None:
    assert app.name == "birthday_card_agent"
    assert app.events_compaction_config is not None
    assert app.events_compaction_config.summarizer is not None
    assert app.context_cache_config is not None
    assert app.resumability_config is not None and app.resumability_config.is_resumable is True
    assert len(app.plugins) == 3

    assert isinstance(root_agent, LlmAgent)
    assert root_agent.name == "birthday_card_coordinator"

    pipeline = root_agent.sub_agents[0]
    assert isinstance(pipeline, SequentialAgent)
    assert pipeline.name == "birthday_card_pipeline"

    parser, research, loop, delivery = pipeline.sub_agents
    assert parser.name == "birthday_input_parser_agent"
    assert isinstance(research, ParallelAgent)
    assert [a.name for a in research.sub_agents] == [
        "zodiac_lookup_agent",
        "historical_events_research_agent",
    ]
    assert isinstance(loop, LoopAgent)
    assert loop.max_iterations == 3
    assert [a.name for a in loop.sub_agents] == [
        "whitman_poem_writer_agent",
        "poem_quality_reviewer_agent",
    ]
    assert delivery.name == "birthday_card_delivery_agent"


async def test_create_runtime_initializes_and_closes_cleanly(isolated_env: Path) -> None:
    del isolated_env
    runner, consolidator = await create_runtime(load_settings())
    assert runner.app_name == "birthday_card_agent"
    await consolidator.drain()
    await runner.close()


def test_static_golden_dataset_passes_100_percent() -> None:
    report = run_evaluation()
    assert report["total"] >= 20
    assert report["failures"] == []
    assert report["pass_rate"] == 1.0


def test_adk_evalset_matches_official_schema() -> None:
    raw = json.loads(
        (REPO_ROOT / "evals" / "birthday_card.evalset.json").read_text(encoding="utf-8")
    )
    eval_set = EvalSet.model_validate(raw)
    assert eval_set.eval_set_id == "whitman_birthday_card_evalset"
    assert len(eval_set.eval_cases) == 2


def test_no_hardcoded_api_keys_or_print_calls_in_agent_package() -> None:
    key_pattern = re.compile(r"AIza[0-9A-Za-z_-]{30,}|(?:ghp|github_pat)_[0-9A-Za-z_-]{20,}")
    print_pattern = re.compile(r"(?<!\w)print\s*\(")

    for py_file in (REPO_ROOT / "birthday_card_agent").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert not key_pattern.search(text), f"Possible hardcoded key in {py_file}"
        assert not print_pattern.search(text), (
            f"Use structured logger instead of print() in {py_file}"
        )
