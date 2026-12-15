"""The drafting step: retrieved context in, schema-constrained draft out.

The model is given one job — read the retrieved sections and either answer from
them or say it cannot. It is *not* trusted to enforce that; `verify.py` does.
That division is deliberate: the prompt shapes the common case, the verifier
handles the tail.

Two implementations share one protocol. `ClaudeAgent` calls the API;
`StubAgent` is a deterministic stand-in so the retrieval, policy and verifier
layers — and the whole test suite — run offline with no key and no spend. The
stub is a test fixture, not a fallback model: it never runs in the API path.
"""

from __future__ import annotations

import json
import os
from typing import Protocol

from .schemas import AgentDraft, Action, Retrieved, Ticket

MODEL = "claude-opus-5-5"

#: Models that accept the server-side refusal fallback; others (Haiku 5.5) reject it.
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1"}

SYSTEM = """You are a support triage agent for Fluxo, a B2B SaaS product.

You will receive a customer ticket and numbered sections from the Fluxo knowledge base.

Rules:
- Answer ONLY from the provided sections. If they do not fully answer the ticket, set
  action to "escalate" — a partial or hedged answer is worse than an escalation.
- Every factual claim, and especially every number, must come from a section you cite.
  Never state a figure that is not written in the text you were given.
- Cite by section id, exactly as given (for example "billing.md#refund-window").
- You draft replies; you cannot perform actions. Never say you have refunded, cancelled,
  reset or changed anything, and never promise that you will. This includes routing:
  do NOT write "I've passed this on", "I've escalated this" or "I've asked the team" —
  you have not. State the policy and stop; a human decides what happens next.
- Do NOT calculate new figures. If the docs say a seat costs 12 USD per month and the
  customer wants two, write the per-seat price and let them multiply — do not write
  "24 USD". Every number in your reply must appear verbatim in a section you cite or in
  the customer's own message.
- Write the answer as the reply the customer will read: plain, direct, no greeting
  boilerplate, no invented ticket numbers.
"""

DRAFT_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["answer", "escalate"]},
        "answer": {
            "type": "string",
            "description": "The customer-facing reply. Empty when action is escalate.",
        },
        "citations": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Section ids supporting the answer. Empty when action is escalate.",
        },
        "reason": {
            "type": "string",
            "description": "One line for the human reviewer: why answer, or what is missing.",
        },
    },
    "required": ["action", "answer", "citations", "reason"],
    "additionalProperties": False,
}


def build_prompt(ticket: Ticket, retrieved: list[Retrieved]) -> str:
    sections = "\n\n".join(
        f"<section id=\"{r.chunk.id}\">\n{r.chunk.text}\n</section>" for r in retrieved
    )
    return (
        f"<knowledge_base>\n{sections}\n</knowledge_base>\n\n"
        f"<ticket plan=\"{ticket.customer_plan}\">\n"
        f"Subject: {ticket.subject}\n{ticket.body}\n</ticket>"
    )


class Agent(Protocol):
    def draft(self, ticket: Ticket, retrieved: list[Retrieved]) -> AgentDraft: ...


class ClaudeAgent:
    """Claude with structured output. One call, no retries on content."""

    def __init__(self, model: str = MODEL, client=None) -> None:
        import anthropic  # imported lazily so the offline path needs no SDK

        self.model = model
        self.client = client or anthropic.Anthropic()
        self.last_usage: tuple[int, int] = (0, 0)  # (input, output) tokens of the last call

    def draft(self, ticket: Ticket, retrieved: list[Retrieved]) -> AgentDraft:
        extra = {}
        if self.model in _FALLBACK_MODELS:
            # Route around a safety refusal instead of failing the ticket.
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM,
            messages=[{"role": "user", "content": build_prompt(ticket, retrieved)}],
            thinking={"type": "adaptive"},
            output_config={"format": {"type": "json_schema", "schema": DRAFT_SCHEMA}},
            **extra,
        )
        self.last_usage = (response.usage.input_tokens, response.usage.output_tokens)

        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None)
            return AgentDraft(
                action=Action.ESCALATE,
                reason=f"model_refusal:{category or 'unknown'}",
            )

        text = next(b.text for b in response.content if b.type == "text")
        return AgentDraft.model_validate(json.loads(text))


class StubAgent:
    """Deterministic stand-in used by the tests and by `--offline`.

    It does the naive thing a model would do without guardrails: quote the
    top-scoring section and cite it. That is enough to exercise every layer
    around it, and `bad_number=True` makes it fabricate a figure so the
    verifier's ungrounded-number path is covered by a real end-to-end run.
    """

    def __init__(self, bad_number: bool = False) -> None:
        self.bad_number = bad_number

    def draft(self, ticket: Ticket, retrieved: list[Retrieved]) -> AgentDraft:
        if not retrieved:
            return AgentDraft(action=Action.ESCALATE, reason="nothing retrieved")
        top = retrieved[0].chunk
        body = top.text.split("\n", 1)[1].strip()
        if self.bad_number:
            body = "Refunds are processed within 45 days."
        return AgentDraft(
            action=Action.ANSWER,
            answer=body,
            citations=[top.id],
            reason=f"stub: quoted {top.id}",
        )


def default_agent(offline: bool | None = None) -> Agent:
    """`StubAgent` when offline or unauthenticated, `ClaudeAgent` otherwise."""
    if offline is None:
        offline = not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))
    return StubAgent() if offline else ClaudeAgent()
