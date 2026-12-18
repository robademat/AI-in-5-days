"""Secure secret resolution via Google Cloud Secret Manager with env fallback.

Why this module exists:
- Prevents hardcoded API keys or database credentials anywhere in code.
- Uses Google Cloud Secret Manager in production (``USE_SECRET_MANAGER=true``).
- Falls back cleanly to runtime environment variables (for example, Cloud Run
  ``secret_key_ref`` mounts or a local, git-ignored ``.env`` file).
- Never logs secret values; only secret names and resolution status are logged.
"""

from __future__ import annotations

import os
from typing import Any

from .config import AgentSettings, get_settings
from .observability.logging_config import get_logger

logger = get_logger(__name__)


class SecretResolutionError(RuntimeError):
    """Raised when a required secret cannot be retrieved from any secure source."""


class SecretProvider:
    """Loads and caches secrets from Google Cloud Secret Manager or environment variables."""

    def __init__(
        self,
        *,
        project_id: str | None = None,
        use_secret_manager: bool = False,
        client: Any | None = None,
    ) -> None:
        self.project_id = project_id
        self.use_secret_manager = use_secret_manager
        self._client = client
        self._cache: dict[str, str] = {}

    def _get_client(self) -> Any:
        """Lazily create the Secret Manager client so local runs need no GCP SDK."""
        if self._client is None:
            from google.cloud import secretmanager  # type: ignore[import-not-found]

            self._client = secretmanager.SecretManagerServiceClient()
        return self._client

    def _fetch_from_secret_manager(self, secret_name: str, version: str = "latest") -> str | None:
        """Read a single secret version from Google Cloud Secret Manager."""
        if not self.use_secret_manager or not self.project_id:
            return None

        resource_name = f"projects/{self.project_id}/secrets/{secret_name}/versions/{version}"
        try:
            response = self._get_client().access_secret_version(request={"name": resource_name})
            value = response.payload.data.decode("utf-8").strip()
            if value:
                logger.info(
                    "secret.resolved",
                    secret_name=secret_name,
                    source="gcp_secret_manager",
                    version=version,
                )
                return value
        except Exception as exc:
            # Never include payload or response details that might contain a secret.
            logger.warning(
                "secret.manager_lookup_failed",
                secret_name=secret_name,
                error_type=type(exc).__name__,
            )
        return None

    def get_secret(
        self,
        *,
        secret_name: str,
        env_var: str,
        version: str = "latest",
        required: bool = False,
    ) -> str | None:
        """Resolve a secret from Secret Manager first, then from ``env_var``.

        Args:
            secret_name: Logical secret ID inside Google Cloud Secret Manager.
            env_var: Environment variable name used as a fallback (or when
                Secret Manager is mounted directly by Cloud Run).
            version: Secret Manager version alias (defaults to ``"latest"``).
            required: If ``True``, raise ``SecretResolutionError`` when missing.

        Returns:
            The secret string, or ``None`` when optional and unset.
        """
        cache_key = f"{secret_name}:{version}:{env_var}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        value = self._fetch_from_secret_manager(secret_name, version=version)
        if not value:
            env_value = os.getenv(env_var, "").strip()
            if env_value:
                value = env_value
                logger.info("secret.resolved", secret_name=secret_name, source="environment")

        if value:
            self._cache[cache_key] = value
            return value

        if required:
            raise SecretResolutionError(
                f"Required secret '{secret_name}' is not available in Secret Manager "
                f"or environment variable '{env_var}'."
            )
        return None


def bootstrap_runtime_secrets(
    settings: AgentSettings | None = None,
    provider: SecretProvider | None = None,
) -> dict[str, str]:
    """Hydrate runtime secrets needed by ADK/GenAI and the session database.

    When running with Vertex AI (``GOOGLE_GENAI_USE_VERTEXAI=true``), no API key
    is required because Application Default Credentials (IAM) are used instead.
    """
    cfg = settings or get_settings()
    resolver = provider or SecretProvider(
        project_id=cfg.gcp_project,
        use_secret_manager=cfg.use_secret_manager,
    )

    resolved: dict[str, str] = {}

    if not cfg.use_vertex_ai:
        api_key = resolver.get_secret(
            secret_name=cfg.gemini_api_key_secret_name,
            env_var="GOOGLE_API_KEY",
            required=False,
        )
        if api_key:
            os.environ.setdefault("GOOGLE_API_KEY", api_key)
            resolved["GOOGLE_API_KEY"] = "configured"

    db_url = resolver.get_secret(
        secret_name=cfg.database_url_secret_name,
        env_var="SESSION_DATABASE_URL",
        required=False,
    )
    if db_url:
        resolved["SESSION_DATABASE_URL"] = db_url

    return resolved
