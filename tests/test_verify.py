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


# --- regressions from the first live run against the API ---


def test_number_echoed_from_the_ticket_is_grounded(retrieved):
    """"I was charged 6 days ago" -> "a charge from 6 days ago" is not a fabrication."""
    d = draft(
        answer="A charge from 6 days ago is inside the 14-day refund window.",
        citations=["billing.md#refund-window"],
    )
    assert verify(d, retrieved, ticket_text="I was charged 6 days ago") == []
    # ...and without the ticket in the grounding set, it is correctly flagged.
    assert "ungrounded_number" in verify(d, retrieved)


def test_round_numbers_are_not_collapsed():
    """`rstrip(".0")` turned 10 into 1 and 100 into 1, hiding fabrications."""
    from triage.verify import _normalize_numbers

    assert _normalize_numbers("10 100 1000 1,000 5.0 5.50") == {
        "10", "100", "1000", "5", "5.5",
    }


def test_claiming_to_have_routed_the_ticket_is_a_promised_action(retrieved):
    d = draft(
        answer="I've passed your request to the team that can process it.",
        citations=["billing.md#refund-window"],
    )
    assert "promised_action" in verify(d, retrieved)
