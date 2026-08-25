"""End-to-end runs on the stub agent — no API key, no network, no spend."""

import json
from pathlib import Path

import pytest

from triage.agent import StubAgent
from triage.pipeline import Triage
from triage.schemas import Action, Ticket

SAMPLES = Path(__file__).resolve().parents[1] / "samples" / "tickets.jsonl"


@pytest.fixture(scope="module")
def triage():
    return Triage(agent=StubAgent())


def ticket(body, **kw):
    return Ticket(id=kw.pop("id", "T-test"), body=body, **kw)


def test_covered_ticket_is_answered_with_a_citation(triage):
    d = triage.run(ticket("Can I get a refund for a charge from 6 days ago?"))
    assert d.action is Action.ANSWER
    assert d.citations == ["billing.md#refund-window"]
    assert d.source == "model"


def test_uncovered_ticket_escalates_before_the_model_runs(triage):
    d = triage.run(ticket("Does Fluxo sync opportunities with Salesforce custom fields?"))
    assert d.action is Action.ESCALATE
    assert d.reason == "no_kb_coverage"
    assert d.source == "policy"


def test_vocabulary_mismatch_escalates_instead_of_guessing(triage):
    """A documented limit of lexical retrieval, pinned as behaviour.

    The docs cover this ("failed payments and dunning") but the customer's words
    ("declined", "suspended") do not overlap them, so the gate sees no coverage.
    The right failure is an escalation, never a confident answer from the
    nearest-looking section.
    """
    d = triage.run(
        ticket("Our card was declined yesterday. Will our workspace be suspended?")
    )
    assert d.action is Action.ESCALATE
    assert d.reason == "no_kb_coverage"


def test_legal_ticket_escalates_before_retrieval(triage):
    d = triage.run(ticket("Under GDPR, erase all my personal data."))
    assert d.action is Action.ESCALATE
    assert d.reason == "policy:legal_or_privacy"
    assert d.retrieved == [], "hard escalations must not spend a retrieval or a model call"


def test_hallucinated_number_is_downgraded_to_an_escalation():
    triage = Triage(agent=StubAgent(bad_number=True))
    d = triage.run(ticket("Can I get a refund for a charge from 6 days ago?"))
    assert d.action is Action.ESCALATE
    assert d.source == "verifier"
    assert d.checks_failed == ["ungrounded_number"]


def test_every_answer_on_the_sample_set_is_cited(triage):
    tickets = [
        Ticket.model_validate(json.loads(line))
        for line in SAMPLES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    decisions = [triage.run(t) for t in tickets]
    answered = [d for d in decisions if d.action is Action.ANSWER]

    assert all(d.citations for d in answered)
    assert all(set(d.citations) <= set(d.retrieved) for d in answered)
    # The sample set is built so the sensitive half must escalate.
    escalated = {d.ticket_id for d in decisions if d.action is Action.ESCALATE}
    assert {"T-105", "T-106", "T-108", "T-110"} <= escalated
