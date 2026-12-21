"""REST API around the agent.

    uvicorn agent_hub.api:app --reload
    curl -X POST localhost:8000/ask -H 'content-type: application/json' \
         -d '{"question": "Which open deals does Nordwind have?", "model": "gemini"}'
"""

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agent_hub.config import get_settings
from agent_hub.db import init_db
from agent_hub.graph import build_graph, tools_called
from agent_hub.llm import get_model, model_profiles
from agent_hub.schemas import AgentAnswer
from agent_hub.tools import load_tools

_graphs: dict = {}
_tools: list = []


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
    latency_ms: int
    thread_id: str


def graph_for(profile: str):
    if profile not in _graphs:
        _graphs[profile] = build_graph(get_model(profile), _tools)
    return _graphs[profile]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/models")
def models() -> dict:
    return {"default": get_settings().default_model, "profiles": model_profiles()}


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    profile = req.model or get_settings().default_model
    if profile not in model_profiles():
        raise HTTPException(400, f"Unknown model {profile!r}")
    thread_id = req.thread_id or str(uuid.uuid4())
    start = time.perf_counter()
    state = await graph_for(profile).ainvoke(
        {"messages": [("user", req.question)]},
        config={"configurable": {"thread_id": thread_id}, "recursion_limit": 12},
    )
    return AskResponse(
        result=state["structured_response"],
        model=model_profiles()[profile],
        tools_called=tools_called(state),
        latency_ms=int((time.perf_counter() - start) * 1000),
        thread_id=thread_id,
    )
