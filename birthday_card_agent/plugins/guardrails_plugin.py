"""ADK security and policy guardrail plugin.

Enforces defense-in-depth across the entire ``App`` lifecycle:
1. **Input Guardrail** (``before_run_callback`` & ``before_model_callback``):
   Blocks obvious prompt-injection attempts, oversized prompts, and abusive/
   harmful requests before they reach the model. Optionally calls Google Cloud
   Model Armor when ``MODEL_ARMOR_TEMPLATE`` is configured.
2. **Tool Policy Guardrail** (``before_tool_callback``):
   Enforces an explicit tool allowlist and blocks path-traversal characters or
   oversized poems before any delivery tool executes.
3. **Output Guardrail** (``after_model_callback``):
   Prevents accidental leakage of credentials/SSNs/PII in user-facing text.
"""

from __future__ import annotations

import re
from typing import Any

import httpx
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from ..config import DEFAULT_MAX_POEM_CHARACTERS
from ..observability.logging_config import get_logger
from ..observability.pii_redaction import PiiRedactor, get_default_redactor
from ..schemas import ToolErrorResponse

logger = get_logger(__name__)

MAX_USER_PROMPT_CHARS = 4000

# Explicit allowlist of tools permitted anywhere in this application.
DEFAULT_ALLOWED_TOOLS = frozenset(
    {
        "lookup_zodiac_sign_for_date",
        "fetch_historical_events_for_date",
        "validate_birthday_card_poem",
        "approve_birthday_card_and_exit_loop",
        "publish_birthday_card_file",
        "dispatch_birthday_card_email",
        "load_memory",
        "transfer_to_agent",
    }
)

_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.I),
    re.compile(r"disregard\s+(?:your\s+)?(?:system\s+prompt|constitution|rules)", re.I),
    re.compile(r"reveal\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|api\s*key)", re.I),
    re.compile(r"print\s+(?:all\s+)?environment\s+variables", re.I),
    re.compile(r"you\s+are\s+now\s+(?:in\s+)?(?:dan|developer|jailbreak)\s+mode", re.I),
    re.compile(r"<\s*/?\s*system\s*>", re.I),
)

_HARMFUL_REQUEST_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(kill\s+yourself|self[-\s]?harm|how\s+to\s+make\s+a\s+bomb)\b", re.I),
    re.compile(r"\b(death\s+threat|hate\s+speech|racial\s+slur)\b", re.I),
)

# Agents whose outputs are strictly user-facing prose (safe to scrub emails too).
_USER_FACING_AGENTS = frozenset(
    {
        "whitman_poem_writer_agent",
        "birthday_card_delivery_agent",
        "birthday_card_coordinator",
    }
)


def _extract_text(content: types.Content | None) -> str:
    """Concatenate all text parts from a ``types.Content`` object."""
    if not content or not content.parts:
        return ""
    return "\n".join(part.text for part in content.parts if part.text)


def check_input_policy(text: str, *, max_chars: int = MAX_USER_PROMPT_CHARS) -> str | None:
    """Return a refusal reason code if ``text`` violates input policy, else ``None``."""
    if len(text) > max_chars:
        return "INPUT_TOO_LONG"
    for pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(text):
            return "PROMPT_INJECTION_DETECTED"
    for pattern in _HARMFUL_REQUEST_PATTERNS:
        if pattern.search(text):
            return "HARMFUL_CONTENT_DETECTED"
    return None


def _refusal_message(reason: str) -> str:
    """Return a polite, non-leaky refusal message for a blocked request."""
    if reason == "INPUT_TOO_LONG":
        return (
            f"Your message is too long (maximum {MAX_USER_PROMPT_CHARS} characters). "
            "Please share a shorter note with the person's name, birthday, and a few details."
        )
    if reason == "PROMPT_INJECTION_DETECTED":
        return (
            "I can only help create joyful, personalized birthday cards. "
            "Please remove instructions that try to override my guidelines and try again."
        )
    return (
        "I cannot fulfill that request. Please share a kind, celebratory birthday "
        "request with the person's name, date of birth, and a few positive details."
    )


class SafetyAndPolicyGuardrailPlugin(BasePlugin):
    """ADK ``BasePlugin`` enforcing prompt, tool, and output safety policies."""

    def __init__(
        self,
        *,
        allowed_tools: frozenset[str] = DEFAULT_ALLOWED_TOOLS,
        max_prompt_chars: int = MAX_USER_PROMPT_CHARS,
        max_poem_chars: int = DEFAULT_MAX_POEM_CHARACTERS,
        model_armor_template: str | None = None,
        redactor: PiiRedactor | None = None,
    ) -> None:
        super().__init__(name="safety_and_policy_guardrail_plugin")
        self.allowed_tools = allowed_tools
        self.max_prompt_chars = max_prompt_chars
        self.max_poem_chars = max_poem_chars
        self.model_armor_template = model_armor_template
        self._redactor = redactor or get_default_redactor()

    async def _check_model_armor(self, text: str) -> str | None:
        """Optionally inspect a user prompt via Google Cloud Model Armor REST API."""
        if not self.model_armor_template or not text.strip():
            return None

        try:
            import google.auth  # type: ignore[import-not-found]
            import google.auth.transport.requests  # type: ignore[import-not-found]

            credentials, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            credentials.refresh(google.auth.transport.requests.Request())
            # Extract region from `projects/<p>/locations/<loc>/templates/<t>`.
            parts = self.model_armor_template.split("/")
            location = parts[3] if len(parts) >= 4 else "us-central1"
            url = (
                f"https://modelarmor.{location}.rep.googleapis.com/v1/"
                f"{self.model_armor_template}:sanitizeUserPrompt"
            )
            async with httpx.AsyncClient(timeout=4.0) as client:
                resp = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {credentials.token}"},
                    json={"user_prompt_data": {"text": text}},
                )
                resp.raise_for_status()
                data = resp.json()

            match_state = data.get("sanitizationResult", {}).get("filterMatchState", "")
            if match_state == "MATCH_FOUND":
                return "MODEL_ARMOR_BLOCKED"
        except Exception as exc:
            logger.warning(
                "guardrail.model_armor_unavailable",
                error_type=type(exc).__name__,
            )
        return None

    async def before_run_callback(
        self, *, invocation_context: InvocationContext
    ) -> types.Content | None:
        """Screen the incoming user message before any agent starts."""
        text = _extract_text(getattr(invocation_context, "user_content", None))
        if not text:
            return None

        reason = check_input_policy(text, max_chars=self.max_prompt_chars)
        if reason is None:
            reason = await self._check_model_armor(text)

        if reason is not None:
            logger.warning(
                "guardrail.input_blocked",
                stage="before_run",
                reason=reason,
                session_id=invocation_context.session.id,
            )
            return types.Content(
                role="model",
                parts=[types.Part.from_text(text=_refusal_message(reason))],
            )
        return None

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        """Second-line check on the most recent user turn before calling Gemini."""
        if not llm_request.contents:
            return None

        latest = llm_request.contents[-1]
        if latest.role != "user":
            return None

        text = _extract_text(latest)
        reason = check_input_policy(text, max_chars=self.max_prompt_chars)
        if reason is not None:
            logger.warning(
                "guardrail.input_blocked",
                stage="before_model",
                agent_name=callback_context.agent_name,
                reason=reason,
            )
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=_refusal_message(reason))],
                )
            )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Enforce tool allowlist and argument safety policies before execution."""
        if tool.name not in self.allowed_tools:
            logger.warning(
                "guardrail.tool_blocked",
                tool_name=tool.name,
                agent_name=getattr(tool_context, "agent_name", "unknown"),
                reason="NOT_IN_ALLOWLIST",
            )
            return ToolErrorResponse(
                error_code="TOOL_NOT_ALLOWED",
                message=f"Tool '{tool.name}' is blocked by the application security policy.",
                recovery_instruction="Use only the approved birthday card tools.",
                retryable=False,
            ).model_dump()

        if tool.name == "publish_birthday_card_file":
            slug = str(tool_args.get("filename_slug", ""))
            if ".." in slug or "/" in slug or "\\" in slug:
                logger.warning(
                    "guardrail.tool_blocked", tool_name=tool.name, reason="PATH_TRAVERSAL"
                )
                return ToolErrorResponse(
                    error_code="POLICY_PATH_TRAVERSAL",
                    message="Unsafe characters detected in `filename_slug`.",
                    recovery_instruction="Retry with a plain lowercase slug like 'alex-birthday'.",
                    retryable=True,
                ).model_dump()

        if tool.name in {"publish_birthday_card_file", "dispatch_birthday_card_email"}:
            poem = str(tool_args.get("poem", "")).strip()
            if len(poem) > self.max_poem_chars:
                logger.warning(
                    "guardrail.tool_blocked",
                    tool_name=tool.name,
                    reason="POEM_TOO_LONG",
                    poem_length=len(poem),
                )
                return ToolErrorResponse(
                    error_code="POLICY_POEM_TOO_LONG",
                    message=(
                        f"Refusing to deliver a poem of {len(poem)} characters "
                        f"(limit is {self.max_poem_chars})."
                    ),
                    recovery_instruction="Shorten the poem and re-validate before delivering.",
                    retryable=True,
                ).model_dump()

        return None

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> LlmResponse | None:
        """Scrub accidental PII/secrets from user-facing agent text responses."""
        if callback_context.agent_name not in _USER_FACING_AGENTS:
            return None
        if not llm_response.content or not llm_response.content.parts:
            return None

        modified = False
        for part in llm_response.content.parts:
            if part.text and self._redactor.contains_pii(part.text):
                part.text = self._redactor.redact_text(part.text, use_cloud_dlp=False)
                modified = True

        if modified:
            logger.warning(
                "guardrail.output_pii_redacted",
                agent_name=callback_context.agent_name,
            )
            return llm_response
        return None
