"""Active PII and secret redaction for logs and long-term memory pipelines.

Supports two layers:
1. Fast, deterministic local regex scrubbing (always runs so emails, phone
   numbers, SSNs, payment cards, IPv4 addresses, and API keys/tokens are
   stripped even offline or before a network call).
2. Optional Google Cloud Sensitive Data Protection (Cloud DLP API) when
   ``ENABLE_CLOUD_DLP=true`` and ``GOOGLE_CLOUD_PROJECT`` is set, catching
   harder contextual PII (such as street addresses or government IDs).
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

# Ordered from most specific to broadest so tokens are not partially matched.
_REDACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Common API key / bearer token shapes (never allow secrets into logs/memory).
    ("API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("API_KEY", re.compile(r"\b(?:sk|ghp|gho|github_pat)_[0-9A-Za-z_-]{16,}\b")),
    ("BEARER_TOKEN", re.compile(r"(?i)\bBearer\s+[0-9A-Za-z._~+/-]{12,}=*")),
    # Email addresses.
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    # US Social Security Numbers (dashed or spaced).
    ("SSN", re.compile(r"\b\d{3}[-\s]\d{2}[-\s]\d{4}\b")),
    # Payment card numbers (13-19 digits, optionally grouped by spaces or dashes).
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]*?){13,16}\b")),
    # International and North American phone numbers (requires separators or +).
    (
        "PHONE",
        re.compile(
            r"(?<!\d)(?:\+\d{1,3}[-.\s]?)?(?:\(\d{2,4}\)[-.\s]?|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?!\d)"
        ),
    ),
    # IPv4 addresses.
    (
        "IP_ADDRESS",
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
        ),
    ),
)

# Dictionary keys whose values should always be replaced regardless of pattern.
_SENSITIVE_FIELD_NAMES = frozenset(
    {
        "api_key",
        "google_api_key",
        "authorization",
        "password",
        "secret",
        "token",
        "access_token",
        "refresh_token",
        "database_url",
        "session_database_url",
        "recipient_email",
        "ssn",
    }
)

# Default Cloud DLP infoTypes used when ENABLE_CLOUD_DLP=true.
_DLP_INFO_TYPES = (
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "US_SOCIAL_SECURITY_NUMBER",
    "CREDIT_CARD_NUMBER",
    "STREET_ADDRESS",
    "IP_ADDRESS",
    "PASSPORT",
)


class PiiRedactor:
    """Scrubs PII and credentials from strings and nested JSON-like structures."""

    def __init__(
        self,
        *,
        enable_cloud_dlp: bool = False,
        project_id: str | None = None,
        dlp_client: Any | None = None,
    ) -> None:
        self.enable_cloud_dlp = enable_cloud_dlp
        self.project_id = project_id
        self._dlp_client = dlp_client

    def _get_dlp_client(self) -> Any:
        if self._dlp_client is None:
            from google.cloud import dlp_v2  # type: ignore[import-not-found]

            self._dlp_client = dlp_v2.DlpServiceClient()
        return self._dlp_client

    def _redact_with_regex(self, text: str) -> str:
        """Apply deterministic regex-based redaction."""
        scrubbed = text
        for label, pattern in _REDACTION_PATTERNS:
            scrubbed = pattern.sub(f"[REDACTED_{label}]", scrubbed)
        return scrubbed

    def _redact_with_cloud_dlp(self, text: str) -> str:
        """Call Google Cloud DLP ``deidentify_content`` when enabled."""
        if not self.enable_cloud_dlp or not self.project_id or not text.strip():
            return text

        try:
            client = self._get_dlp_client()
            response = client.deidentify_content(
                request={
                    "parent": f"projects/{self.project_id}/locations/global",
                    "item": {"value": text},
                    "inspect_config": {
                        "info_types": [{"name": name} for name in _DLP_INFO_TYPES],
                    },
                    "deidentify_config": {
                        "info_type_transformations": {
                            "transformations": [
                                {"primitive_transformation": {"replace_with_info_type_config": {}}}
                            ]
                        }
                    },
                }
            )
            return str(response.item.value)
        except Exception:
            # Fail safe to the already regex-scrubbed text rather than crashing
            # logging or memory persistence (and avoid recursive logging here).
            return text

    def redact_text(self, text: str, *, use_cloud_dlp: bool = True) -> str:
        """Return a copy of ``text`` with PII and secret tokens redacted."""
        if not text:
            return text
        scrubbed = self._redact_with_regex(text)
        if use_cloud_dlp and self.enable_cloud_dlp:
            scrubbed = self._redact_with_cloud_dlp(scrubbed)
        return scrubbed

    def redact_value(self, value: Any, *, use_cloud_dlp: bool = False) -> Any:
        """Recursively redact strings inside dicts, lists, and tuples.

        Args:
            value: Arbitrary JSON-like payload.
            use_cloud_dlp: Set to ``True`` for async/memory storage pipelines;
                keep ``False`` on hot synchronous log lines to avoid latency.
        """
        if isinstance(value, str):
            return self.redact_text(value, use_cloud_dlp=use_cloud_dlp)
        if isinstance(value, dict):
            cleaned: dict[Any, Any] = {}
            for key, item in value.items():
                if isinstance(key, str) and key.lower() in _SENSITIVE_FIELD_NAMES:
                    cleaned[key] = f"[REDACTED_{key.upper()}]"
                else:
                    cleaned[key] = self.redact_value(item, use_cloud_dlp=use_cloud_dlp)
            return cleaned
        if isinstance(value, list):
            return [self.redact_value(item, use_cloud_dlp=use_cloud_dlp) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact_value(item, use_cloud_dlp=use_cloud_dlp) for item in value)
        return value

    def contains_pii(self, text: str) -> bool:
        """Return ``True`` if ``text`` matches any local PII or secret pattern."""
        return any(pattern.search(text) for _, pattern in _REDACTION_PATTERNS)


@lru_cache(maxsize=1)
def get_default_redactor() -> PiiRedactor:
    """Return the process-wide ``PiiRedactor`` configured from settings."""
    from ..config import get_settings

    cfg = get_settings()
    return PiiRedactor(
        enable_cloud_dlp=cfg.enable_cloud_dlp,
        project_id=cfg.gcp_project,
    )
