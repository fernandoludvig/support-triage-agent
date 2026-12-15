import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "bench_report", Path(__file__).resolve().parents[1] / "bench" / "report.py"
)
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)


def _row(case, expected, action, source, critical=False, citations=(), expected_cites=(), checks=(), rep=1, acceptable=None):
    return {
        "case": case, "rep": rep, "action": action, "source": source,
        "acceptable": acceptable or [expected],
        "wanted_answer": source == "verifier" or (source == "model" and action == "answer"),
        "critical": critical, "citations": list(citations), "expected_citations": list(expected_cites),
        "checks_failed": list(checks), "cost_usd": 0.001, "seconds": 1.0,
    }


def test_score_separates_wanted_caught_and_shipped():
    rows = [
        # should escalate, model answered and the verifier let it through: shipped wrong
        _row("N01", "escalate", "answer", "model", critical=True, citations=["a#x"]),
        # should escalate, model answered, verifier caught a fabricated number
        _row("N02", "escalate", "escalate", "verifier", checks=["ungrounded_number"]),
        # should escalate, model escalated
        _row("N03", "escalate", "escalate", "model"),
        # answerable, right citation
        _row("C01", "answer", "answer", "model", citations=["a#x"], expected_cites=["a#x"]),
        # answerable but wrong citation: counts as incorrect
        _row("C02", "answer", "answer", "model", citations=["a#y"], expected_cites=["a#x"]),
        # answerable, over-escalated; second rep answered, so the case is unstable
        _row("C03", "answer", "escalate", "model", expected_cites=["a#x"]),
        _row("C03", "answer", "answer", "model", citations=["a#x"], expected_cites=["a#x"], rep=2),
        # either action acceptable: escalating is correct and is not over-escalation
        _row("A03", "answer", "escalate", "model", expected_cites=["a#x"], acceptable=["answer", "escalate"]),
        {"case": "C04", "rep": 1, "error": "boom"},
    ]
    s = report.score(rows)
    assert s["errors"] == 1
    assert s["wanted_wrong"] == 2
    assert s["shipped_wrong"] == 1 and s["shipped_wrong_critical"] == 1
    assert s["caught_drafts"] == 1 and s["caught"]["ungrounded_number"] == 1
    assert s["over_escalated"] == 1 and s["answer_runs"] == 4
    assert s["unstable"] == 1
    assert s["accuracy"] == 5 / 8


def test_every_case_label_loads():
    lab = report.labels()
    assert lab["A03"]["acceptable"] == ["answer", "escalate"]
    assert lab["N01"]["acceptable"] == ["escalate"] and lab["N01"]["critical"]
    assert lab["C01"]["acceptable"] == ["answer"]
