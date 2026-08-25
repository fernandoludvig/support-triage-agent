"""The contract between the layers.

Everything the agent produces is validated into `AgentDraft`, and everything the
pipeline returns is a `Decision`. The split matters: a draft is what the model
*wants* to do, a decision is what the system *allows* to happen after the
deterministic verifier has had its say.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class Action(str, Enum):
    ANSWER = "answer"
    ESCALATE = "escalate"


class Ticket(BaseModel):
    id: str
    subject: str = ""
    body: str
    customer_plan: Literal["team", "business"] = "team"


class Chunk(BaseModel):
    """A retrievable slice of the knowledge base — one `##` section of one file."""

    id: str  # e.g. "billing.md#refund-window"
    doc: str
    heading: str
    text: str

    def cite(self) -> str:
        return f"[{self.id}]"


class Retrieved(BaseModel):
    chunk: Chunk
    score: float


class AgentDraft(BaseModel):
    """Raw model output, schema-constrained but not yet trusted."""

    action: Action
    answer: str = ""
    citations: list[str] = Field(default_factory=list)
    reason: str = ""


class Decision(BaseModel):
    """What the system actually does with the ticket."""

    ticket_id: str
    action: Action
    answer: str = ""
    citations: list[str] = Field(default_factory=list)
    reason: str
    # Audit trail: what was retrieved, and every rule that fired.
    retrieved: list[str] = Field(default_factory=list)
    top_score: float = 0.0
    checks_failed: list[str] = Field(default_factory=list)
    source: Literal["policy", "model", "verifier"] = "model"
