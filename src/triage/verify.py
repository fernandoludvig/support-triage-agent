"""The grounding verifier — the part of this system that does the real work.

A schema-constrained model reliably returns *a* citation. It does not reliably
return a citation that supports what it wrote. So every draft is re-checked
against the retrieved text by code that cannot be talked out of its result:

1. every cited chunk must be one that retrieval actually returned;
2. every number in the answer (14 days, 12 USD, 600 requests) must appear in the
   cited text — fabricated quantities are the failure mode customers notice, and
   they are cheap to catch exactly;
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
    r"\b(i (have |'ve )?(refunded|issued|cancell?ed|reset|deleted|upgraded)"
    r"|i will (refund|issue|cancel|reset|delete|process)"
    r"|your refund has been)\b",
    re.I,
)


def _normalize_numbers(text: str) -> set[str]:
    """Numbers as comparable strings: `1,000` and `1000` are the same claim."""
    return {m.group().replace(",", "").rstrip(".0") or "0" for m in _NUMBER.finditer(text)}


def verify(draft: AgentDraft, retrieved: list[Retrieved]) -> list[str]:
    """Return the names of every check the draft fails (empty means grounded)."""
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

    cited_text = " ".join(allowed[c] for c in draft.citations if c in allowed)
    unsupported = _normalize_numbers(draft.answer) - _normalize_numbers(cited_text)
    if unsupported:
        failures.append("ungrounded_number")

    if _PROMISES.search(draft.answer):
        failures.append("promised_action")

    return failures
