# PII-Safe FHIR Healthcare Agent

A healthcare chat agent powered by Claude (Anthropic) that connects to a FHIR server via MCP tools — with a hard guarantee that **patient identifiers never reach the LLM**.

---

## The Problem

When building AI chat over healthcare records you face a tension:

- The agent needs to call FHIR APIs using real patient / practitioner IDs.
- Those IDs are PII — they should never be stored in LLM conversation memory, logged in prompt traces, or leaked to external systems via the model.

Most implementations simply inject identifiers into the system prompt or pass them in tool results, where they become part of the model's context window and are trivially exposed.

---

## How This Agent Solves It

The agent uses a **token-substitution layer** that sits between the API caller, the LLM, and the MCP toolchain:

```
Caller sends                    Claude only sees
─────────────────────────────   ──────────────────────────────────────────
patient_id  = "P-12345"    →    "::::patient_id:::::"   (placeholder token)
patient_name = "John Doe"  →    "::::patient_name:::::"
practitioner_id = "PR-99"  →    "::::practitioner_id:::::"
organization_id = "ORG-7"  →    "::::organization_id:::::"
```

**What the LLM can do:** use these tokens as parameter values in tool calls.

**What happens at tool-call time:** the server intercepts the call, substitutes real values in-memory, executes the MCP tool with the real identifiers, then returns the **filtered FHIR response as Markdown** — never the raw identifiers as literals in the conversation.

**Conversation history:** stores tokenised responses, not real values. If Claude writes "The patient ::::patient_name::::: has…", the history keeps that form; only the final response sent to the caller is unmasked.

---

## Architecture

```
┌──────────────────────────────────────────────────────┐
│  POST /api/v1/chat                                   │
│  { message, user_context, conversation_history }     │
└───────────────────────┬──────────────────────────────┘
                        │
                        ▼
              ┌─────────────────┐
              │   PIISession    │  Stores real values.
              │  (per-request)  │  LLM never receives them.
              └────────┬────────┘
                       │  system prompt with token names only
                       ▼
            ┌──────────────────────┐
            │   Claude Streaming   │  claude-sonnet-4-6
            │   (manual loop)      │  Sees only ::::tokens:::::
            └──────────┬───────────┘
                       │  stop_reason = tool_use
                       ▼
         ┌─────────────────────────────┐
         │  Tool Call Interceptor      │
         │  1. Scan inputs for tokens  │
         │  2. Unmask (in memory only) │  ← real values never logged
         │  3. Call MCP FHIR server    │
         │  4. Process response        │
         └─────────────┬───────────────┘
                       │  FHIR JSON
                       ▼
         ┌─────────────────────────────┐
         │   FHIR Processor            │
         │  • Filter fields (config)   │  Per-resource include / exclude rules
         │  • Convert → Markdown       │  Human-readable, not raw JSON
         └─────────────┬───────────────┘
                       │  Filtered Markdown (no raw PII tokens as literals)
                       ▼
            ┌──────────────────────┐
            │ Continue agent loop  │
            └──────────┬───────────┘
                       │  end_turn
                       ▼
         ┌─────────────────────────────┐
         │  Unmask final response      │  ::::tokens::::: → real values
         │  for caller display only.   │  History keeps tokenised form.
         └─────────────────────────────┘
```

---

## Project Structure

```
pii_friendly_agent/
├── main.py                     # FastAPI app + MCP server lifecycle
├── pyproject.toml
├── .env.example                # All environment variables documented
│
├── config/
│   └── fhir_config.yaml        # Per-resource field include / exclude rules
│
├── agent/
│   ├── pii_handler.py          # PIISession — token ↔ real-value registry
│   ├── loop.py                 # Streaming manual agentic loop
│   ├── mcp_client.py           # MCP stdio client wrapper
│   └── fhir_processor.py       # FHIR JSON → filtered Markdown
│
├── api/
│   ├── models.py               # Pydantic request / response models
│   └── routes.py               # POST /api/v1/chat, GET /api/v1/health
│
├── utils/
│   └── tracer.py               # Rich-based colour trace output
│
└── tests/
    ├── test_pii_handler.py      # 27 unit tests (token format, masking, safety)
    ├── test_fhir_processor.py   # 19 unit tests (field filtering, Markdown output)
    └── test_api.py              # 9 integration tests (mocked loop + MCP)
```

---

## Quick Start

### 1. Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) (or `pip`)
- An Anthropic API key
- A running FHIR MCP server (see [FHIR MCP Server](#fhir-mcp-server))

### 2. Install

```bash
git clone <this-repo>
cd pii_friendly_agent
uv sync --extra dev
```

### 3. Configure

```bash
cp .env.example .env
```

Edit `.env`:

```dotenv
ANTHROPIC_API_KEY=sk-ant-your-key-here

# URL of your FHIR MCP server (must be running before starting the agent)
MCP_FHIR_URL=http://localhost:3000/mcp

# Optional: auth or other headers the MCP server requires
# MCP_FHIR_HEADERS={"Authorization": "Bearer your-token"}
```

### 4. Run

Start your FHIR MCP server first, then:

```bash
uv run uvicorn main:app --reload --port 8000
```

You will see startup output like:

```
Connecting to FHIR MCP server: http://localhost:3000/mcp
✓ MCP connected. Tools: get_patient, search_observations, ...
✓ Agent ready.  Model: claude-sonnet-4-6
  POST /api/v1/chat  |  GET /api/v1/health
```

### 5. Send a Request

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What active conditions does this patient have?",
    "user_context": {
      "patient_id": "P-12345",
      "patient_name": "Jane Smith",
      "practitioner_id": "PR-99",
      "organization_id": "ORG-7"
    }
  }'
```

**Response:**

```json
{
  "response": "Jane Smith has 2 active conditions: Type 2 Diabetes (onset 2019) and Hypertension (onset 2021).",
  "conversation_history": [...],
  "session_id": "a3f9c1d2"
}
```

Pass `conversation_history` from the previous response to continue the conversation:

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What medications is she currently on?",
    "user_context": { "patient_id": "P-12345", "patient_name": "Jane Smith" },
    "conversation_history": [ ...previous history... ]
  }'
```

---

## API Reference

### `POST /api/v1/chat`

| Field | Type | Required | Description |
|---|---|---|---|
| `message` | string | yes | The user's question or instruction |
| `user_context.patient_id` | string | no | FHIR Patient resource ID |
| `user_context.patient_name` | string | no | Patient display name |
| `user_context.practitioner_id` | string | no | FHIR Practitioner resource ID |
| `user_context.organization_id` | string | no | FHIR Organization resource ID |
| `conversation_history` | array | no | Prior turns from a previous response |

**Response fields:**

| Field | Description |
|---|---|
| `response` | Assistant reply — PII tokens replaced with real values for display |
| `conversation_history` | Updated history — **PII stored as tokens, not real values** |
| `session_id` | Short ID for log correlation |

### `GET /api/v1/health`

```json
{ "status": "ok", "mcp_connected": true, "model": "claude-sonnet-4-6" }
```

---

## PII Token Format

Tokens use the pattern `::::field_name:::::` (4 colons, name, 5 colons):

| Field | Token |
|---|---|
| Patient ID | `::::patient_id:::::` |
| Patient name | `::::patient_name:::::` |
| Practitioner ID | `::::practitioner_id:::::` |
| Organization ID | `::::organization_id:::::` |

Claude is told these tokens exist and what they represent — but never their values. When Claude uses a token as a tool parameter (e.g. `{"patient": "::::patient_id:::::"}`), the server substitutes the real value before the MCP call fires.

---

## FHIR Resource Field Config

`config/fhir_config.yaml` controls which fields from each FHIR resource type are forwarded to the agent. This limits context size and prevents over-sharing.

```yaml
resources:
  Patient:
    mode: include           # "include" → only listed fields pass through
    fields:
      - id
      - name
      - birthDate
      - gender
      # telecom, address, photo etc. are silently dropped

  Observation:
    mode: include
    fields:
      - id
      - status
      - code
      - valueQuantity
      - effectiveDateTime

  # Resources not listed → ALL fields pass through (default)
```

`mode: exclude` is also supported — list the fields you want to drop:

```yaml
  Patient:
    mode: exclude
    fields:
      - telecom
      - address
      - photo
```

The resource is then converted to Markdown before being added to the conversation, so Claude receives readable summaries rather than raw JSON blobs.

---

## Tracing

When `TRACE_ENABLED=true` (default), every request produces structured Rich output in the terminal:

```
╭──────────────────────── ▶ CHAT REQUEST ─────────────────────────╮
│ Session              a3f9c1d2                                    │
│ Message              What active conditions does this patient... │
│ PII tokens available ::::patient_id:::::, ::::patient_name::::: │
╰──────────────────────────────────────────────────────────────────╯

── Agent turn 1 ────────────────────────────────────────────────────

╭────────────────── 🔧 TOOL CALL  →  search_conditions ────────────╮
│ ⚠ PII tokens detected: ::::patient_id:::::                       │
│   → Tokens will be replaced with real values before the MCP call │
│                                                                   │
│ Parameters (as sent to Claude — tokens intact):                  │
│ {                                                                 │
│   "patient": "::::patient_id:::::",                              │
│   "clinical-status": "active"                                    │
│ }                                                                 │
╰──────────────────────────────────────────────────────────────────╯
  ↳ Executing search_conditions with substituted values (real PII not logged)

╭──────────────────── 📋 TOOL RESULT  ←  search_conditions ────────╮
│ ## Bundle (searchset, 2 results)                                  │
│                                                                   │
│ ### Condition `cond-001`                                          │
│ - **clinicalStatus:** active                                      │
│ - **code:** Type 2 Diabetes (ICD-10: E11)                        │
│ ...                                                               │
╰──────────────────────────────────────────────────────────────────╯

🔓 Final response contains PII tokens — unmasking for user display.
   Conversation history retains tokens (real values never stored in memory).
```

Notice: the **TOOL CALL panel shows masked inputs** (tokens intact). The line below it confirms execution happened with real values — but those values never appear in the logs.

Disable tracing for production:

```dotenv
TRACE_ENABLED=false
```

---

## FHIR MCP Server

The agent connects to any FHIR MCP server that speaks the **Streamable HTTP** transport. The server must be running independently — the agent does not start it.

```dotenv
# Required: URL of the MCP endpoint
MCP_FHIR_URL=http://localhost:3000/mcp

# Optional: HTTP headers for every MCP request (auth, tenant ID, etc.)
MCP_FHIR_HEADERS={"Authorization": "Bearer your-token"}
```

If `MCP_FHIR_URL` is not set the agent starts without FHIR tools and Claude answers from its training knowledge only.

---

## Running Tests

```bash
uv run pytest           # all 55 tests
uv run pytest -v        # verbose
uv run pytest tests/test_pii_handler.py   # PII layer only
```

Tests run without an Anthropic API key or a live FHIR server — the LLM and MCP client are mocked.

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | **Required.** Anthropic API key |
| `CLAUDE_MODEL` | `claude-sonnet-4-6` | Claude model ID |
| `MCP_FHIR_URL` | — | Streamable HTTP URL of the FHIR MCP server |
| `MCP_FHIR_HEADERS` | — | JSON object of HTTP headers sent to the MCP server |
| `FHIR_CONFIG_PATH` | `config/fhir_config.yaml` | Path to the FHIR field config |
| `TRACE_ENABLED` | `true` | Set to `false` to suppress Rich trace output |

---

## Security Notes

- **Real PII values are never passed to `anthropic.AsyncAnthropic()`** — they exist only in `PIISession._values` which is scoped to a single request and garbage-collected after it completes.
- **Conversation history returned to the caller** contains tokenised form only. Clients must not unmask and re-store this history outside the session context.
- **Tool results** (filtered FHIR Markdown) may contain clinical data returned by the FHIR server — this is intentional and expected. The protection is specifically against the *caller-supplied* identifiers leaking into the LLM's context.
- **Tracing never logs unmasked values.** The tool-call trace shows masked parameters; the execution line confirms substitution happened without showing what was substituted.
