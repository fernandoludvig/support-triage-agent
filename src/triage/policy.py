"""Rules that run before the model, and the coverage gate that runs after retrieval.

Two things belong here rather than in a prompt. First, escalations that must
never depend on a sampled token — a chargeback or an erasure request is a legal
obligation, not a judgement call. Second, the gate that refuses to let the model
answer from a knowledge base that plainly does not cover the question, which is
where hallucinations start.
"""

from __future__ import annotations

import re

from .schemas import Retrieved

#: (rule name, pattern). Ordered — the first match wins and is reported as the reason.
HARD_ESCALATIONS: list[tuple[str, re.Pattern[str]]] = [
    ("legal_or_privacy", re.compile(r"\b(gdpr|lgpd|erasure|right to be forgotten|subpoena|lawyer|legal team)\b", re.I)),
    ("chargeback", re.compile(r"\b(chargeback|dispute(d)? the charge|charge ?back)\b", re.I)),
    ("security_incident", re.compile(r"\b(breach|leaked (key|token|data)|unauthori[sz]ed access|hacked)\b", re.I)),
    ("human_requested", re.compile(r"\b(speak|talk|escalate) (to|with) (a )?(human|person|agent|manager)\b", re.I)),
    ("cancellation_intent", re.compile(r"\b(cancel (my |our )?(account|subscription|plan)|churn|terminate the contract)\b", re.I)),
]

#: Per-term BM25 score below which the knowledge base is treated as not covering
#: the ticket. Picked as the midpoint of the gap in `samples/tickets.jsonl`
#: between the worst covered ticket (0.75) and the best uncovered one (0.47).
#: Raising it trades deflection rate for safety; every point of it is measurable
#: by re-running the sample set.
COVERAGE_THRESHOLD = 0.6


def hard_escalation(text: str) -> str | None:
    """Return the name of the first hard rule the ticket trips, if any."""
    for name, pattern in HARD_ESCALATIONS:
        if pattern.search(text):
            return name
    return None


def has_coverage(retrieved: list[Retrieved], threshold: float = COVERAGE_THRESHOLD) -> bool:
    return bool(retrieved) and retrieved[0].score >= threshold
