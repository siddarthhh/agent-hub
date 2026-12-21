"""Structured output the agent always returns, whatever model runs it."""

from typing import Literal

from pydantic import BaseModel, Field


class AgentAnswer(BaseModel):
    """Final answer to a CRM question."""

    answer: str = Field(description="Short answer for the user, in plain English.")
    intent: Literal["lookup", "pipeline", "follow_up", "other"] = Field(
        description="lookup = customer facts, pipeline = deals, follow_up = task created."
    )
    customers: list[str] = Field(
        default_factory=list, description="Exact customer names the answer is about."
    )
    confidence: float = Field(ge=0, le=1, description="How sure you are, 0 to 1.")
