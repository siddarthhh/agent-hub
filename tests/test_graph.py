from langchain_core.messages import AIMessage, ToolMessage

from agent_hub.graph import build_graph, tools_called
from agent_hub.schemas import AgentAnswer
from agent_hub.tools import LOCAL_TOOLS
from tests.conftest import ScriptedModel, tool_call

CONFIG = {"configurable": {"thread_id": "t1"}}


def test_agent_calls_tool_then_returns_structured_answer():
    answer = AgentAnswer(
        answer="Anna owns Nordwind Logistik.",
        intent="lookup",
        customers=["Nordwind Logistik"],
        confidence=0.9,
    )
    model = ScriptedModel(
        replies=[tool_call("find_customer", {"name": "Nordwind"}), AIMessage(content="done")],
        answer=answer,
    )
    state = build_graph(model, LOCAL_TOOLS).invoke(
        {"messages": [("user", "Who owns Nordwind?")]}, CONFIG
    )

    assert tools_called(state) == ["find_customer"]
    tool_results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert "Nordwind Logistik" in tool_results[0].content  # the real tool ran
    assert state["structured_response"] == answer


def test_agent_without_tool_calls_goes_straight_to_respond():
    answer = AgentAnswer(answer="I can look up customers.", intent="other", confidence=1)
    model = ScriptedModel(replies=[AIMessage(content="hi")], answer=answer)
    state = build_graph(model, LOCAL_TOOLS).invoke({"messages": [("user", "Hello")]}, CONFIG)
    assert tools_called(state) == []
    assert state["structured_response"].intent == "other"


def test_tools_called_counts_only_latest_question():
    answer = AgentAnswer(answer="ok", intent="lookup", confidence=1)
    graph = build_graph(
        ScriptedModel(
            replies=[tool_call("find_customer", {"name": "Fjord"}), AIMessage(content="x")],
            answer=answer,
        ),
        LOCAL_TOOLS,
    )
    graph.invoke({"messages": [("user", "Fjord?")]}, CONFIG)
    # Same thread, second question: the scripted model now answers without tools.
    state = graph.invoke({"messages": [("user", "Thanks")]}, CONFIG)
    assert len(state["messages"]) > 2  # history kept by the checkpointer
    assert tools_called(state) == []


def test_respond_step_ends_with_a_user_turn():
    """Gemini and newer Claude models reject requests that end on an assistant turn."""
    from langchain_core.messages import HumanMessage
    from langchain_core.runnables import RunnableLambda

    seen = []

    class Recording(ScriptedModel):
        def with_structured_output(self, schema, **kwargs):
            def capture(messages):
                seen.append(messages)
                return self.answer

            return RunnableLambda(capture)

    answer = AgentAnswer(answer="ok", intent="other", confidence=1)
    model = Recording(replies=[AIMessage(content="hi")], answer=answer)
    build_graph(model, LOCAL_TOOLS).invoke({"messages": [("user", "Hello")]}, CONFIG)
    assert isinstance(seen[0][-1], HumanMessage)
