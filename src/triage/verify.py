"""The grounding verifier — the part of this system that does the real work.

A schema-constrained model reliably returns *a* citation. It does not reliably
return a citation that supports what it wrote. So every draft is re-checked
against the retrieved text by code that cannot be talked out of its result:

1. every cited chunk must be one that retrieval actually returned;
2. every number in the answer (14 days, 12 USD, 600 requests) must appear in the
   cited text *or in the customer's own ticket* — fabricated quantities are the
   failure mode customers notice, and they are cheap to catch exactly;
3. the answer must not promise an action the agent cannot take.

A draft that fails any check is not repaired or retried: it is downgraded to an
escalation with the failure recorded. Silent repair is how a wrong answer ends
up in front of a customer with a citation stapled to it.
"""

from __future__ import annotations

import re

from .schemas import AgentDraft, Action, Retrieved

_NUMBER = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_PROMISES = re.compile(
    # `i(?:'ve| have)?` rather than `i (have |'ve )?`: "I've" carries no space
    # after the "i", so the spaced form silently matched nothing.
    r"\bi(?:'ve| have)? ?"
    # Claiming to have routed the ticket is still claiming an action. A live run
    # produced "I've passed your request to the team that can process it" — the
    # agent had done no such thing, and the customer would have waited on it.
    r"(refunded|issued|cancell?ed|reset|deleted|upgraded"
    r"|passed|forwarded|escalated|sent|flagged|notified)\b"
    r"|\bi will (refund|issue|cancel|reset|delete|process|pass|forward|escalate)\b"
    r"|\byour (refund|request|ticket) has been\b",
    re.I,
)


def _normalize_numbers(text: str) -> set[str]:
    """Numbers as comparable strings: `1,000`, `1000` and `1000.0` are one claim.

    Trailing zeros are stripped from the fractional part only. The original
    `rstrip(".0")` ran on every number, and since `rstrip` works on a character
    set it silently turned "10" into "1" and "100" into "1" — collapsing
    distinct figures and letting fabricated numbers pass as grounded. Caught by
    the first live run against the API.
    """
    out: set[str] = set()
    for m in _NUMBER.finditer(text):
        n = m.group().replace(",", "")
        if "." in n:  # only decimals: "10".rstrip("0") would give "1"
            n = n.rstrip("0").rstrip(".") or "0"
        out.add(n)
    return out


def verify(
    draft: AgentDraft, retrieved: list[Retrieved], ticket_text: str = ""
) -> list[str]:
    """Return the names of every check the draft fails (empty means grounded).

    `ticket_text` widens the grounding set: a number the customer themselves
    wrote ("I was charged 6 days ago") is not a fabrication when the reply
    repeats it back. Without this the verifier escalates almost every correct
    answer to a question containing a figure.
    """
    if draft.action is not Action.ANSWER:
        return []

    failures: list[str] = []
    allowed = {r.chunk.id: r.chunk.text for r in retrieved}

    if not draft.answer.strip():
        failures.append("empty_answer")
    if not draft.citations:
        failures.append("no_citation")

    unknown = [c for c in draft.citations if c not in allowed]
    if unknown:
        failures.append("unknown_citation")

    grounded_in = " ".join(
        [allowed[c] for c in draft.citations if c in allowed] + [ticket_text]
    )
    unsupported = _normalize_numbers(draft.answer) - _normalize_numbers(grounded_in)
    if unsupported:
        failures.append("ungrounded_number")

    if _PROMISES.search(draft.answer):
        failures.append("promised_action")

    return failures
