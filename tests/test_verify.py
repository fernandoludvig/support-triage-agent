import pytest

from triage.index import BM25Index, load_chunks
from triage.pipeline import DEFAULT_KB
from triage.schemas import Action, AgentDraft
from triage.verify import verify


@pytest.fixture(scope="module")
def retrieved():
    index = BM25Index(load_chunks(DEFAULT_KB))
    return index.search("refund for a charge from last week")


def draft(**kw):
    return AgentDraft(action=Action.ANSWER, **kw)


def test_grounded_answer_passes(retrieved):
    d = draft(
        answer="Fluxo refunds any subscription payment within 14 days of the charge.",
        citations=["billing.md#refund-window"],
    )
    assert verify(d, retrieved) == []


def test_fabricated_number_is_caught(retrieved):
    d = draft(
        answer="Refunds are available for 45 days after the charge.",
        citations=["billing.md#refund-window"],
    )
    assert "ungrounded_number" in verify(d, retrieved)


def test_citation_outside_the_retrieved_set_is_caught(retrieved):
    d = draft(answer="Contact support.", citations=["pricing.md#enterprise"])
    assert "unknown_citation" in verify(d, retrieved)


def test_uncited_answer_is_caught(retrieved):
    assert "no_citation" in verify(draft(answer="Yes, you can."), retrieved)


def test_promised_action_is_caught(retrieved):
    d = draft(
        answer="I have refunded your payment; it takes 5 to 10 business days.",
        citations=["billing.md#refund-window"],
    )
    assert "promised_action" in verify(d, retrieved)


def test_escalation_draft_is_never_checked(retrieved):
    d = AgentDraft(action=Action.ESCALATE, reason="not covered")
    assert verify(d, retrieved) == []
