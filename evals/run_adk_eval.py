"""Live ADK ``AgentEvaluator`` runner for end-to-end LLM regression checks.

Requires Gemini credentials (``GOOGLE_API_KEY`` or Vertex AI ADC) and the
optional ``eval`` extra (``pip install -e '.[eval]'``).

You can also run the same dataset directly with the ADK CLI:
    adk eval birthday_card_agent evals/birthday_card.evalset.json \\
        --config_file_path=evals/test_config.json
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from google.adk.evaluation.agent_evaluator import AgentEvaluator

from birthday_card_agent.secrets import bootstrap_runtime_secrets

EVAL_SET_PATH = Path(__file__).with_name("birthday_card.evalset.json")


async def main() -> None:
    bootstrap_runtime_secrets()
    await AgentEvaluator.evaluate(
        agent_module="birthday_card_agent",
        eval_dataset_file_path_or_dir=str(EVAL_SET_PATH),
        num_runs=1,
    )


if __name__ == "__main__":
    asyncio.run(main())
