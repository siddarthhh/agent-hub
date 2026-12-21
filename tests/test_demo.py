"""The public-demo parts of the API: chat page, model allow-list, limits, error handling."""

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from agent_hub import api
from agent_hub.config import get_settings
from agent_hub.schemas import AgentAnswer
from tests.conftest import ScriptedModel


@pytest.fixture
def client(monkeypatch):
    answer = AgentAnswer(answer="ok", intent="other", confidence=1)
    fake = ScriptedModel(replies=[AIMessage("hi")], answer=answer)
    monkeypatch.setattr(api, "get_model", lambda profile: fake)
    monkeypatch.setattr(api, "init_db", lambda: None)
    monkeypatch.setenv("ENABLED_MODELS", "gemini")
    monkeypatch.setenv("DEFAULT_MODEL", "gemini")
    monkeypatch.setenv("RATE_LIMIT_PER_HOUR", "2")
    get_settings.cache_clear()
    api._graphs.clear()
    api._requests.clear()
    with TestClient(api.app) as c:
        yield c
    get_settings.cache_clear()


def test_chat_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Agent Hub" in r.text


def test_only_enabled_models_are_offered(client):
    body = client.get("/models").json()
    assert body["default"] == "gemini" and list(body["profiles"]) == ["gemini"]
    assert client.post("/ask", json={"question": "hi", "model": "claude"}).status_code == 400


def test_rate_limit_and_question_length(client):
    assert client.post("/ask", json={"question": "x" * 501}).status_code == 400
    assert client.post("/ask", json={"question": "hi"}).status_code == 200
    assert client.post("/ask", json={"question": "hi"}).status_code == 200
    assert client.post("/ask", json={"question": "hi"}).status_code == 429


def test_provider_error_becomes_502(client, monkeypatch):
    class Broken(ScriptedModel):
        def _generate(self, *args, **kwargs):
            raise RuntimeError("quota exceeded")

    broken = Broken(replies=[], answer=AgentAnswer(answer="x", intent="other", confidence=0))
    monkeypatch.setattr(api, "get_model", lambda profile: broken)
    api._graphs.clear()
    r = client.post("/ask", json={"question": "hi"})
    assert r.status_code == 502 and "RuntimeError" in r.json()["detail"]


def test_only_configured_models_hides_profiles_without_keys(monkeypatch):
    from agent_hub.llm import enabled_profiles

    monkeypatch.setenv("ENABLED_MODELS", "gemini,claude")
    monkeypatch.setenv("ONLY_CONFIGURED_MODELS", "true")
    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    get_settings.cache_clear()
    assert enabled_profiles() == ["gemini"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert enabled_profiles() == ["claude", "gemini"]
    get_settings.cache_clear()
