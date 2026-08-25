import pytest

from triage.policy import hard_escalation


@pytest.mark.parametrize(
    "text, rule",
    [
        ("Under GDPR I want my personal data erased", "legal_or_privacy"),
        ("We disputed the charge with our bank", "chargeback"),
        ("Someone got unauthorized access to our workspace", "security_incident"),
        ("I want to talk to a human", "human_requested"),
        ("I want to cancel my subscription today", "cancellation_intent"),
    ],
)
def test_hard_rules_fire(text, rule):
    assert hard_escalation(text) == rule


def test_ordinary_ticket_is_not_escalated_by_policy():
    assert hard_escalation("How much does an extra seat cost?") is None
