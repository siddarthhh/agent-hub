"""The agent as an explicit LangGraph graph.

    START -> agent --(tool calls?)--> tools -> agent ... --(no tool calls)--> respond -> END

* agent:   the chat model with the CRM tools bound; decides which tool to call next.
* tools:   runs the requested tools (LangGraph's prebuilt ToolNode).
* respond: turns the conversation into a validated AgentAnswer (structured output).

The graph is built from any chat model, so the same code runs on Claude, OpenAI, Gemini
or a local Ollama model.
"""

from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from agent_hub.schemas import AgentAnswer

SYSTEM_PROMPT = """You are an internal CRM assistant for a HubSpot consultancy.
Use the tools to look up customers and deals; never invent CRM data.
Only create follow-up tasks when the user explicitly asks for one.
If a customer is not found, say so."""

RESPOND_PROMPT = """Summarise the result of the conversation above as the final answer.
Use only facts that came from tool results."""


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    structured_response: AgentAnswer


def build_graph(model: BaseChatModel, tools: list[BaseTool], checkpointer=None):
    model_with_tools = model.bind_tools(tools)
    answer_model = model.with_structured_output(AgentAnswer)

    def agent(state: AgentState) -> dict:
        reply = model_with_tools.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])
        return {"messages": [reply]}

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else "respond"

    def respond(state: AgentState) -> dict:
        # The closing instruction is a user turn: several providers (Gemini, newer Claude
        # models) reject a request whose last turn is the assistant's ("prefilling").
        answer = answer_model.invoke(
            [SystemMessage(SYSTEM_PROMPT), *state["messages"], HumanMessage(RESPOND_PROMPT)]
        )
        return {"structured_response": answer}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("respond", respond)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", "respond": "respond"})
    graph.add_edge("tools", "agent")
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())


def tools_called(state: AgentState) -> list[str]:
    """Names of the tools called for the latest user question, in order."""
    messages = state.get("messages", [])
    last_user = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
    return [
        call["name"]
        for m in messages[last_user + 1 :]
        if isinstance(m, AIMessage)
        for call in m.tool_calls
    ]


def token_usage(state: AgentState) -> int:
    """Total tokens reported by the provider for the latest question (0 if not reported)."""
    messages = state.get("messages", [])
    last_user = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
    return sum(
        (m.usage_metadata or {}).get("total_tokens", 0)
        for m in messages[last_user + 1 :]
        if isinstance(m, AIMessage)
    )
