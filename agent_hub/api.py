"""REST API around the agent, plus a small chat page at /.

    uvicorn agent_hub.api:app --reload
    curl -X POST localhost:8000/ask -H 'content-type: application/json' \
         -d '{"question": "Which open deals does Nordwind have?", "model": "gemini"}'
"""

import logging
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from agent_hub import crm
from agent_hub.config import get_settings
from agent_hub.db import init_db
from agent_hub.graph import build_graph, tool_steps, tools_called
from agent_hub.llm import enabled_profiles, get_model, model_profiles
from agent_hub.schemas import AgentAnswer
from agent_hub.tools import load_tools

STATIC = Path(__file__).parent / "static"
log = logging.getLogger("agent_hub")

_graphs: dict = {}
_tools: list = []
_requests: dict[str, deque] = defaultdict(deque)  # client ip -> request times (demo limit)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    _tools.extend(await load_tools(get_settings().use_mcp))
    yield


app = FastAPI(title="Agent Hub", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str
    model: str | None = None  # profile name, e.g. "claude"; default from settings
    thread_id: str | None = None  # reuse to continue a conversation


class AskResponse(BaseModel):
    result: AgentAnswer
    model: str
    tools_called: list[str]
    steps: list[dict]  # each tool call with its arguments and shortened result
    latency_ms: int
    thread_id: str


def graph_for(profile: str):
    if profile not in _graphs:
        _graphs[profile] = build_graph(get_model(profile), _tools)
    return _graphs[profile]


def check_rate_limit(request: Request) -> None:
    """Simple in-memory limit per client IP, for the public demo."""
    limit = get_settings().rate_limit_per_hour
    if limit <= 0:
        return
    forwarded = request.headers.get("x-forwarded-for", "")
    ip = forwarded.split(",")[0].strip() or (request.client.host if request.client else "?")
    now, times = time.time(), _requests[ip]
    while times and now - times[0] > 3600:
        times.popleft()
    if len(times) >= limit:
        raise HTTPException(429, f"Demo limit reached ({limit} questions per hour). Try later.")
    times.append(now)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/crm")
def crm_snapshot() -> dict:
    """The demo CRM data, so the page can show what the agent can look up."""
    return {
        "customers": crm.list_customers(),
        "open_deals": crm.list_open_deals(),
        "tasks": crm.list_tasks(),
    }


@app.get("/models")
def models() -> dict:
    profiles = model_profiles()
    return {
        "default": get_settings().default_model,
        "profiles": {p: profiles[p] for p in enabled_profiles()},
    }


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest, request: Request) -> AskResponse:
    profile = req.model or get_settings().default_model
    if profile not in enabled_profiles():
        raise HTTPException(400, f"Unknown or disabled model {profile!r}")
    if len(req.question) > get_settings().max_question_chars:
        raise HTTPException(400, "Question is too long.")
    check_rate_limit(request)
    thread_id = req.thread_id or str(uuid.uuid4())
    start = time.perf_counter()
    try:
        state = await graph_for(profile).ainvoke(
            {"messages": [("user", req.question)]},
            config={"configurable": {"thread_id": thread_id}, "recursion_limit": 12},
        )
    except Exception as exc:  # report provider errors (quota, auth) cleanly
        log.exception("Model call failed for profile %s", profile)
        if "RESOURCE_EXHAUSTED" in str(exc) or "rate" in type(exc).__name__.lower():
            raise HTTPException(
                429, "The model's free quota is used up for now. Try again in a minute."
            ) from exc
        detail = f"The model call failed: {type(exc).__name__}: {str(exc)[:300]}"
        raise HTTPException(502, detail) from exc
    return AskResponse(
        result=state["structured_response"],
        model=model_profiles()[profile],
        tools_called=tools_called(state),
        steps=tool_steps(state),
        latency_ms=int((time.perf_counter() - start) * 1000),
        thread_id=thread_id,
    )
