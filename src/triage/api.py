"""HTTP surface: one endpoint, and a health check that proves the KB loaded."""

from __future__ import annotations

from fastapi import FastAPI

from .pipeline import Triage
from .schemas import Decision, Ticket

app = FastAPI(title="Fluxo support triage", version="0.1.0")
_triage: Triage | None = None


def triage() -> Triage:
    global _triage
    if _triage is None:  # built once: chunking and BM25 stats are startup work
        _triage = Triage()
    return _triage


@app.get("/health")
def health() -> dict[str, object]:
    t = triage()
    return {
        "status": "ok",
        "chunks": len(t.index.chunks),
        "agent": type(t.agent).__name__,
    }


@app.post("/triage", response_model=Decision)
def post_triage(ticket: Ticket) -> Decision:
    return triage().run(ticket)
