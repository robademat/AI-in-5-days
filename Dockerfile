# Production container for the Whitman Birthday Card Agent (Google Cloud Run)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

WORKDIR /app

# Install runtime dependencies (including Google Cloud integrations)
COPY pyproject.toml README.md ./
COPY birthday_card_agent ./birthday_card_agent
RUN pip install --upgrade pip && pip install ".[gcp]"

# Run as a non-root user for container security
RUN useradd --create-home --shell /bin/bash agentuser \
    && mkdir -p /app/data /app/output \
    && chown -R agentuser:agentuser /app
USER agentuser

EXPOSE 8080

# Serve the ADK agent over HTTP for Cloud Run, wired to the persistent session DB
CMD ["sh", "-c", "adk api_server --host=0.0.0.0 --port=${PORT} --session_service_uri=\"${SESSION_DATABASE_URL:-sqlite+aiosqlite:///./data/sessions.db}\" ."]
