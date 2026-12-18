# Whitman Birthday Card Agent

> **Track:** Concierge Agents — *AI in 5 Days* capstone project (100% synthetic/educational, built with [Google ADK for Python](https://google.github.io/adk-docs/)).

A readable, production-patterned multi-agent Python application that turns a short note about someone's birthday into an original **Walt Whitman–style birthday card** (maximum **500 characters** for the poem).

Given free-form text containing:
1. the **person's name**,
2. their **date of birth**, and
3. a few **details about the person** (hobbies, traits, memories),

the agent:
- looks up their **Western zodiac sign** (element, symbol, traits, birthstone, season, plus approximate Chinese zodiac when a birth year is given),
- fetches **uplifting historical events, notable births, and holidays** from that calendar day via Wikipedia's public *On This Day* API (filtering out tragic/violent entries, with a verified offline fallback),
- drafts and self-evaluates an original **Walt Whitman–style free-verse poem** of **at most 500 characters**,
- outputs a **title containing the birthday person's name**, followed by the **poem**, and
- optionally **saves the card to a file** or **queues a simulated email** only after explicit **Human-in-the-Loop (HITL)** confirmation.

---

## Example

**Input:**
> Create a birthday card for Clara, born May 31, 1992. She loves hiking, baking sourdough bread, and reading by the sea.

**Output:**
```text
A Birthday Song for Clara

I celebrate you, Clara, bright child of Gemini and the open air!
I sing your warm loaves rising, your boots upon the sunlit ridge,
Your quiet pages turning beside the laughing salt tide.
On this May day when old Big Ben first chimed the hour,
Walk onward, radiant and curious, beneath the wide blue sky!
```

---

## Multi-Agent Architecture

Every agent has a single, self-explanatory responsibility and is routed to the smallest Gemini model tier suited to its job:

```text
birthday_card_coordinator  (LlmAgent — Coordinator, FAST tier)
└── birthday_card_pipeline  (SequentialAgent — end-to-end workflow)
    ├── 1. birthday_input_parser_agent       (LlmAgent — LITE tier, strict JSON output_schema)
    ├── 2. birthday_date_research_team       (ParallelAgent — concurrent lookups)
    │      ├── zodiac_lookup_agent           (LlmAgent — LITE tier)
    │      └── historical_events_research_agent (LlmAgent — FAST tier)
    ├── 3. poem_refinement_loop              (LoopAgent — Generator/Critic, max 3 passes)
    │      ├── whitman_poem_writer_agent     (LlmAgent — REASONING tier, strict JSON output_schema)
    │      └── poem_quality_reviewer_agent   (LlmAgent — FAST tier, self-eval + exit_loop)
    └── 4. birthday_card_delivery_agent      (LlmAgent — FAST tier, HITL-gated delivery tools)
```

Wrapped in a single ADK `App` (`birthday_card_agent/agent.py`) with:
- **History compaction:** `EventsCompactionConfig` + `LlmEventSummarizer` (sliding window + token threshold)
- **Context caching:** `ContextCacheConfig` for repeated instructions and schemas
- **Resumability:** `ResumabilityConfig(is_resumable=True)` for pausing/resuming on HITL approvals
- **App-wide plugins (`BasePlugin`):**
  - `SafetyAndPolicyGuardrailPlugin` — prompt-injection/harm screening (plus optional Google Cloud Model Armor), tool allowlist, path-traversal blocking, and output PII scrubbing
  - `ObservabilityAndTracingPlugin` — paired **intent vs. outcome** structured JSON logs and linked **OpenTelemetry** spans
  - `AsyncMemoryConsolidationPlugin` — non-blocking background `asyncio.Task` that redacts PII and persists completed sessions to long-term memory

---

## Project Layout

```text
.
├── birthday_card_agent/          # Root ADK package (exports `app` and `root_agent`)
│   ├── agent.py                  # Multi-agent hierarchy & ADK App wiring
│   ├── config.py                 # Typed environment settings (no hardcoded secrets)
│   ├── secrets.py                # Google Cloud Secret Manager + env fallback
│   ├── model_router.py           # Strategic 3-tier model routing (LITE / FAST / REASONING)
│   ├── schemas.py                # Strict Pydantic v2 input/output & JSON Schemas
│   ├── prompts.py                # Shared Agent Constitution & per-agent instructions
│   ├── memory.py                 # Persistent sessions/memory, compaction, async consolidator
│   ├── runner.py                 # Programmatic runner & interactive CLI with HITL prompts
│   ├── tools/                    # Zodiac, Wikipedia history, poem validator, HITL delivery
│   ├── plugins/                  # Guardrails, observability/tracing, async memory plugins
│   └── observability/            # structlog JSON logging, OpenTelemetry, PII redaction (Cloud DLP)
├── evals/                        # Golden dataset, offline regression harness & ADK EvalSet
├── tests/                        # Pytest unit & integration tests (offline, no API key needed)
├── infra/terraform/              # Google Cloud IaC (APIs, IAM, Secrets, Cloud SQL, GCS, Cloud Run)
├── .github/workflows/ci.yml      # CI: Ruff lint, pytest, static evals, Terraform fmt/validate
├── Dockerfile                    # Non-root Cloud Run container
├── Makefile                      # Convenient developer commands
└── .env.example                  # Placeholder configuration (copy to `.env`)
```

---

## Quick Start (Local)

### 1. Clone and install

```bash
git clone https://github.com/robademat/AI-in-5-days.git
cd AI-in-5-days

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

*(Or with `uv`: `uv venv && source .venv/bin/activate && uv pip install -e ".[dev]"`.)*

### 2. Configure credentials (never commit `.env`)

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY (AI Studio) OR set GOOGLE_GENAI_USE_VERTEXAI=true
# with GOOGLE_CLOUD_PROJECT and run `gcloud auth application-default login`.
```

### 3. Run the agent

**Using the project CLI (includes persistent SQLite sessions and interactive HITL approval):**
```bash
# Single request
python -m birthday_card_agent.runner \
  "Create a birthday card for Clara, born May 31, 1992. She loves hiking, baking sourdough, and reading by the sea."

# Interactive multi-turn mode (try asking to save the card to a file to trigger HITL approval)
python -m birthday_card_agent.runner --interactive
```

**Using the ADK CLI (`adk`):**
```bash
# Launch the local ADK web playground (supports interactive tool confirmation)
adk web .

# Run directly in the terminal
adk run birthday_card_agent

# Start the local HTTP API server
adk api_server --host=127.0.0.1 --port=8080 .
```

**Using the Google Agents CLI (`google-agents-cli` / `agents-cli`):**
```bash
# Install or invoke via uvx to inspect/test/deploy alongside ADK
uvx google-agents-cli --help
# Typical lifecycle commands in an Agents CLI workflow:
#   agents-cli playground
#   agents-cli eval
#   agents-cli infra
#   agents-cli deploy --project YOUR_PROJECT_ID
```

---

## Testing & Automated Evaluation

Run everything offline (no API key required):

```bash
# Lint
ruff check birthday_card_agent evals tests

# Unit & integration tests
pytest

# Static golden-dataset regression harness (21 synthetic cases)
python -m evals.run_static_eval --min-pass-rate 1.0
```

Run the **live** ADK evaluation suite (requires Gemini credentials and `pip install -e ".[eval]"`):

```bash
adk eval birthday_card_agent evals/birthday_card.evalset.json \
  --config_file_path=evals/test_config.json

# Or via the Python AgentEvaluator wrapper
python -m evals.run_adk_eval
```

---

## Infrastructure as Code & Deployment (Google Cloud)

Terraform in `infra/terraform/` provisions:
- Required Google Cloud APIs (Vertex AI, Cloud Run, Secret Manager, Artifact Registry, Cloud Trace, Cloud Logging, Cloud DLP, Cloud SQL, Cloud Storage)
- A dedicated, least-privilege runtime service account
- **Secret Manager** secret containers (`birthday-agent-database-url`, `gemini-api-key`) — values are **never** stored in Terraform
- **Artifact Registry** Docker repository
- **Cloud Storage** bucket (uniform bucket-level access, public access prevented, 90-day lifecycle)
- **Cloud SQL (PostgreSQL 16)** instance and `adk_sessions` database for persistent ADK sessions
- **Cloud Run v2** service injecting `SESSION_DATABASE_URL` via `secret_key_ref`, with `TRACE_EXPORTER=gcp` and `ENABLE_CLOUD_DLP=true`

### Deploy with Terraform + Docker

```bash
# 1. Configure variables
cp infra/terraform/terraform.tfvars.example infra/terraform/terraform.tfvars
# Edit infra/terraform/terraform.tfvars with your project_id and container_image

# 2. Validate & provision infrastructure
terraform -chdir=infra/terraform init
terraform -chdir=infra/terraform validate
terraform -chdir=infra/terraform apply

# 3. Populate secret values out-of-band (never commit them!)
printf '%s' 'postgresql+asyncpg://USER:PASSWORD@/adk_sessions?host=/cloudsql/PROJECT:REGION:INSTANCE' \
  | gcloud secrets versions add birthday-agent-database-url --data-file=-

# 4. Build and push the container image
gcloud builds submit --tag "us-central1-docker.pkg.dev/YOUR_PROJECT_ID/whitman-birthday-card-agent/agent:latest" .
```

### Alternative: Deploy directly with the ADK CLI

```bash
# Deploy to Cloud Run
adk deploy cloud_run \
  --project=YOUR_PROJECT_ID \
  --region=us-central1 \
  --service_name=whitman-birthday-card-agent \
  birthday_card_agent
```

*(To use managed Vertex AI Agent Engine Sessions & Memory Bank instead of SQLite/Cloud SQL, set `AGENT_ENGINE_ID` in the environment.)*

---

## AgentOps Rubric Mapping (19 Criteria / 95 Points)

| Category | Criterion | Where to Find It |
| --- | --- | --- |
| **1. Tool & Interface Design** | Comprehensive Tool Docstrings | `birthday_card_agent/tools/*.py` (Google-style `Args:` / `Returns:` on every tool) |
| | Descriptive Naming | `lookup_zodiac_sign_for_date`, `fetch_historical_events_for_date`, `validate_birthday_card_poem`, `approve_birthday_card_and_exit_loop`, `publish_birthday_card_file`, `dispatch_birthday_card_email` |
| | Explicit JSON Schemas | `birthday_card_agent/schemas.py` (`extra="forbid"`, `Field` bounds, `TOOL_JSON_SCHEMAS`, ADK `output_schema`) |
| | Guided Error Handling | `ToolErrorResponse` with `recovery_instruction` in all tools + `on_tool_error_callback` |
| **2. Context & Memory** | Robust System Instructions | `birthday_card_agent/prompts.py` (`AGENT_CONSTITUTION` + role prompts) |
| | History Compaction | `EventsCompactionConfig` + `LlmEventSummarizer` + `ContextCacheConfig` in `agent.py`; `compact_text_window` in `memory.py` |
| | Persistent Session State | `DatabaseSessionService` (SQLite / Cloud SQL) & `VertexAiSessionService`; `SqliteMemoryService` & `VertexAiMemoryBankService` in `memory.py` |
| | Async Memory Operations | `AsyncMemoryConsolidator` (`asyncio.create_task` + semaphore + `drain`) & `AsyncMemoryConsolidationPlugin` |
| **3. Orchestration & Logic** | Multi-Agent Patterns | Coordinator (`LlmAgent`), `SequentialAgent`, `ParallelAgent`, and `LoopAgent` in `agent.py` |
| | Strategic Model Routing | `birthday_card_agent/model_router.py` (`LITE` / `FAST` / `REASONING` tiers + retry/length escalation) |
| | Guardrails & Policy Plugins | `SafetyAndPolicyGuardrailPlugin` (incl. optional Model Armor), Gemini `SafetySetting`, and `poem_quality_reviewer_agent` self-eval |
| | Human-in-the-Loop Hooks | `FunctionTool(..., require_confirmation=True)` + `tool_context.request_confirmation` in `delivery_tools.py` + `runner.py` approval loop |
| **4. Observability & Tracing** | Structured JSON Logging | `birthday_card_agent/observability/logging_config.py` (`structlog` JSON + Cloud Logging `severity`) |
| | Intent vs. Outcome Capture | `ObservabilityAndTracingPlugin` (`*.intent` before, `*.outcome` + `intent_matched_outcome` after) |
| | Distributed Tracing | `birthday_card_agent/observability/tracing.py` (OpenTelemetry, linked spans, Cloud Trace / OTLP / console) |
| | PII Redaction | `PiiRedactor` (regex + optional Google Cloud DLP `deidentify_content`) wired into logs and memory |
| **5. Infrastructure & CI/CD** | Automated Evaluation Suites | `evals/golden_dataset.json`, `evals/run_static_eval.py`, `evals/birthday_card.evalset.json`, `evals/run_adk_eval.py`, `tests/` |
| | Infrastructure as Code | `infra/terraform/*.tf`, `Dockerfile`, `.github/workflows/ci.yml`, ADK CLI & Agents CLI docs above |
| | Secure Secret Management | `birthday_card_agent/secrets.py` (Secret Manager + env fallback), Terraform `secret_key_ref`, `.env.example` |

---

## Security & Privacy Note

This repository is strictly a **synthetic, educational example**. It contains no proprietary code, customer data, internal URLs, or credentials. `dispatch_birthday_card_email` writes approved messages to a local simulated outbox (`output/outbox/`) and never transmits real emails.
