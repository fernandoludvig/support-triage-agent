import pytest
from fastapi.testclient import TestClient

from triage import api
from triage.agent import StubAgent
from triage.pipeline import Triage


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(api, "_triage", Triage(agent=StubAgent()))
    return TestClient(api.app)


def test_health_reports_the_loaded_kb(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["chunks"] > 0


def test_triage_endpoint_returns_a_decision(client):
    r = client.post("/triage", json={"id": "T-1", "body": "How much is an extra seat?"})
    assert r.status_code == 200
    body = r.json()
    assert body["action"] == "answer"
    assert body["citations"] == ["accounts.md#seats-and-pricing"]


def test_invalid_ticket_is_rejected(client):
    assert client.post("/triage", json={"id": "T-1"}).status_code == 422
