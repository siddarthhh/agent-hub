# Agent Hub

A model-agnostic LangGraph agent for internal CRM tools. One codebase runs on Claude, OpenAI,
Gemini or a local Ollama model. It calls tools (natively or over MCP), always returns validated
structured output, is served through a REST API on Postgres, and comes with an eval suite that
compares models on tool choice, answer accuracy, latency and tokens, traced in LangSmith.

It is a small version of a common problem: a company has many internal tools, each wired to a
different LLM in a different way. Agent Hub shows one shared foundation they can all move onto.

**Live demo:** _link added once the Hugging Face Space is deployed_ (runs on Gemini, 20 questions per hour per visitor)

## Architecture

```
            POST /ask {question, model}
                    │
              FastAPI (api.py)
                    │
   ┌────────────────▼─────────────────┐
   │  LangGraph agent (graph.py)      │
   │                                  │
   │  START → agent ──tool calls──► tools
   │            ▲                  │  │
   │            └──────────────────┘  │
   │          no tool calls           │
   │            ▼                     │
   │         respond → AgentAnswer    │      structured output (Pydantic)
   └────────┬───────────────┬─────────┘
            │               │
   model layer (llm.py)   CRM tools (tools.py)  ── or over MCP ──  mcp_server.py
   init_chat_model:            │
   claude | openai |      crm.py (shared functions)
   gemini | ollama             │
                         SQLAlchemy → Postgres / SQLite (db.py)
```

| File | What it does |
| --- | --- |
| `agent_hub/llm.py` | Model-agnostic layer: profile name → `init_chat_model("provider:model")` |
| `agent_hub/graph.py` | The LangGraph `StateGraph`: agent, tool node, structured-output node, checkpointer |
| `agent_hub/crm.py` | CRM operations as plain functions (single source of truth) |
| `agent_hub/tools.py` | The same functions as LangChain tools, or loaded from MCP |
| `agent_hub/mcp_server.py` | The same functions as an MCP server (FastMCP, stdio) |
| `agent_hub/schemas.py` | `AgentAnswer`, the structured output every model must return |
| `agent_hub/api.py` | FastAPI: `/ask`, `/models`, `/health`, chat page at `/`; multi-turn via `thread_id`; demo rate limit |
| `evals/` | 16 test questions and a runner that compares models |
| `tests/` | Unit and integration tests with a scripted fake model, no API keys needed |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # add at least one provider key, or run Ollama locally

uvicorn agent_hub.api:app --reload
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Which open deals does Nordwind have?", "model": "claude"}'
```

Open http://localhost:8000 for the chat page, or http://localhost:8000/docs for the API.

With Postgres: `docker compose up --build` (API on port 8000).

Load the tools over MCP instead of in-process: set `USE_MCP=true`. The MCP server also works
on its own with any MCP client: `python -m agent_hub.mcp_server`.

Tests (no keys needed): `pytest -q`

## Deploy the demo (Hugging Face Spaces)

`.github/workflows/deploy-space.yml` builds the Docker image on a free Hugging Face Space on every
push to `main`. One-time setup in the GitHub repo under Settings > Secrets and variables > Actions:

| Name | Kind | Value |
| --- | --- | --- |
| `HF_TOKEN` | secret | Hugging Face access token with write access |
| `GOOGLE_API_KEY` | secret | Gemini API key the demo runs on |
| `HF_SPACE` | variable | `<your-hf-username>/agent-hub` |

The workflow creates the Space if needed and sets the demo limits (Gemini only, 20 questions per
hour per visitor, 500 characters per question).

## Compare models

```bash
LANGSMITH_TRACING=true python -m evals.run_evals --models claude gemini ollama
```

Each case checks that the right tools were called (and no follow-up task was created when
none was asked for), that the structured answer names the right customers, and that the output
was valid. Every run is traced in LangSmith with the model and case id as metadata.

### Results

_Run the evals and paste the table printed at the end here, with the date and model versions._

### Which model for which job

_Write 3 to 5 lines from your own results: which model you would use for cheap, high-volume
lookups, which for multi-step tasks, and when a local model is worth it (cost, data privacy)._

## Next steps

- RAG over deal notes with pgvector
- A webhook endpoint for HubSpot deal-stage changes
- Middleware for PII redaction and human approval before tasks are created
