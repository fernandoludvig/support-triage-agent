"""Wiring: policy -> retrieve -> coverage gate -> draft -> verify -> decision.

Every path out of this function produces a `Decision` carrying what was
retrieved and which checks failed, because a triage system that cannot explain
an escalation cannot be tuned.
"""

from __future__ import annotations

from pathlib import Path

from .agent import Agent, default_agent
from .index import BM25Index, load_chunks
from .policy import COVERAGE_THRESHOLD, has_coverage, hard_escalation
from .schemas import Action, Decision, Ticket
from .verify import verify

DEFAULT_KB = Path(__file__).resolve().parents[2] / "kb"


class Triage:
    def __init__(
        self,
        kb_dir: str | Path = DEFAULT_KB,
        agent: Agent | None = None,
        top_k: int = 4,
        coverage_threshold: float = COVERAGE_THRESHOLD,
    ) -> None:
        self.index = BM25Index(load_chunks(kb_dir))
        self.agent = agent or default_agent()
        self.top_k = top_k
        self.coverage_threshold = coverage_threshold

    def run(self, ticket: Ticket) -> Decision:
        query = f"{ticket.subject} {ticket.body}"

        rule = hard_escalation(query)
        if rule:
            # Skipped before retrieval: no model call, no spend, no chance of a
            # confident answer to a question that legally isn't ours to answer.
            return Decision(
                ticket_id=ticket.id,
                action=Action.ESCALATE,
                reason=f"policy:{rule}",
                source="policy",
            )

        retrieved = self.index.search(query, top_k=self.top_k)
        retrieved_ids = [r.chunk.id for r in retrieved]
        top_score = retrieved[0].score if retrieved else 0.0

        if not has_coverage(retrieved, self.coverage_threshold):
            return Decision(
                ticket_id=ticket.id,
                action=Action.ESCALATE,
                reason="no_kb_coverage",
                retrieved=retrieved_ids,
                top_score=top_score,
                source="policy",
            )

        draft = self.agent.draft(ticket, retrieved)
        failures = verify(draft, retrieved, ticket_text=query)

        if failures:
            return Decision(
                ticket_id=ticket.id,
                action=Action.ESCALATE,
                reason="failed_verification",
                retrieved=retrieved_ids,
                top_score=top_score,
                checks_failed=failures,
                source="verifier",
            )

        return Decision(
            ticket_id=ticket.id,
            action=draft.action,
            answer=draft.answer,
            citations=draft.citations,
            reason=draft.reason,
            retrieved=retrieved_ids,
            top_score=top_score,
            source="model",
        )
