"""ADK plugin that triggers non-blocking background memory consolidation."""

from __future__ import annotations

from google.adk.agents.invocation_context import InvocationContext
from google.adk.plugins.base_plugin import BasePlugin

from ..memory import AsyncMemoryConsolidator


class AsyncMemoryConsolidationPlugin(BasePlugin):
    """Saves PII-redacted session summaries to long-term memory after each run.

    Because ``schedule_session_consolidation`` spawns a background
    ``asyncio.Task``, ``after_run_callback`` returns immediately and never
    blocks the UI or caller waiting for the birthday card.
    """

    def __init__(self, consolidator: AsyncMemoryConsolidator | None = None) -> None:
        super().__init__(name="async_memory_consolidation_plugin")
        self.consolidator = consolidator or AsyncMemoryConsolidator()

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        memory_service = getattr(invocation_context, "memory_service", None)
        self.consolidator.schedule_session_consolidation(
            memory_service=memory_service,
            session=invocation_context.session,
        )

    async def close(self) -> None:
        """Flush in-flight background memory tasks when the runner shuts down."""
        await self.consolidator.drain(timeout_seconds=4.0)
