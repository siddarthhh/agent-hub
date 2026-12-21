"""Test helpers: a scripted fake chat model, so tests run without API keys or network."""

from collections.abc import Iterator

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from agent_hub import db
from agent_hub.schemas import AgentAnswer


class ScriptedModel(BaseChatModel):
    """Returns pre-written AI messages in order, and a fixed structured answer."""

    replies: list[AIMessage]
    answer: AgentAnswer
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda _: self.answer)


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


@pytest.fixture(autouse=True)
def fresh_db(tmp_path) -> Iterator[None]:
    db.init_db(f"sqlite:///{tmp_path}/test.db")
    yield
