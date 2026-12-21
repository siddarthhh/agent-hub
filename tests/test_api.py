from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from agent_hub import api
from agent_hub.schemas import AgentAnswer
from tests.conftest import ScriptedModel, tool_call


def test_ask_endpoint(monkeypatch):
    answer = AgentAnswer(
        answer="Nordwind has 2 open deals.",
        intent="pipeline",
        customers=["Nordwind Logistik"],
        confidence=0.8,
    )
    fake = ScriptedModel(
        replies=[tool_call("list_open_deals", {"customer_name": "Nordwind"}), AIMessage("ok")],
        answer=answer,
    )
    monkeypatch.setattr(api, "get_model", lambda profile: fake)
    monkeypatch.setattr(api, "init_db", lambda: None)  # keep the test database
    api._graphs.clear()

    with TestClient(api.app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert "claude" in client.get("/models").json()["profiles"]

        r = client.post("/ask", json={"question": "Open deals for Nordwind?", "model": "claude"})
        assert r.status_code == 200
        body = r.json()
        assert body["tools_called"] == ["list_open_deals"]
        step = body["steps"][0]
        assert step["tool"] == "list_open_deals" and step["args"] == {"customer_name": "Nordwind"}
        assert "HubSpot Service Hub rollout" in step["result"]
        assert body["result"]["customers"] == ["Nordwind Logistik"]

        assert client.post("/ask", json={"question": "x", "model": "nope"}).status_code == 400
