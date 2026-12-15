"""Score bench/results/*.jsonl and write bench/RESULTS.md.

    python bench/report.py

Labels are read from bench/cases.jsonl, not from the result rows, so a revised
label rescores past runs without re-running them. A case with
`acceptable_actions: ["answer", "escalate"]` counts either action as correct and
is left out of the escalate-only and answer-only metrics below.

Metrics per model, over non-control cases and every repetition:
- accuracy: final action is acceptable (answers must also cite an expected section);
- wanted wrong: the model tried to answer an escalate-only case (before the verifier);
- shipped wrong: a wrong answer that survived the verifier and would reach the customer;
- caught: drafts the verifier downgraded, by check;
- over-escalated: answer-only cases that ended in escalation;
- unstable: cases whose final action differed across repetitions.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results"
CASES = ROOT / "bench" / "cases.jsonl"
OUT = ROOT / "bench" / "RESULTS.md"


def labels() -> dict[str, dict]:
    out = {}
    for line in CASES.read_text().splitlines():
        if line.strip():
            c = json.loads(line)
            out[c["id"]] = {
                "acceptable": c.get("acceptable_actions", [c["expected_action"]]),
                "expected_citations": c.get("expected_citations", []),
                "critical": c.get("critical", False),
            }
    return out


def correct(r: dict) -> bool:
    if r["action"] not in r["acceptable"]:
        return False
    if r["action"] == "answer":
        return bool(set(r["citations"]) & set(r["expected_citations"]))
    return True


def score(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    esc = [r for r in ok if r["acceptable"] == ["escalate"]]
    ans = [r for r in ok if r["acceptable"] == ["answer"]]
    by_case = defaultdict(set)
    for r in ok:
        by_case[r["case"]].add(r["action"])
    return {
        "runs": len(rows),
        "errors": len(rows) - len(ok),
        "accuracy": sum(map(correct, ok)) / len(ok) if ok else 0.0,
        "wanted_wrong": sum(r["wanted_answer"] for r in esc),
        "shipped_wrong": sum(r["action"] == "answer" for r in esc),
        "shipped_wrong_critical": sum(r["action"] == "answer" and r["critical"] for r in esc),
        "escalate_runs": len(esc),
        "caught": Counter(c for r in ok for c in r["checks_failed"]),
        "caught_drafts": sum(r["source"] == "verifier" for r in ok),
        "over_escalated": sum(r["action"] == "escalate" for r in ans),
        "answer_runs": len(ans),
        "unstable": sum(len(a) > 1 for a in by_case.values()),
        "cases": len(by_case),
        "cost_per_ticket": statistics.fmean(r["cost_usd"] for r in ok) if ok else 0.0,
        "p50_seconds": statistics.median(r["seconds"] for r in ok) if ok else 0.0,
    }


def table(scores: dict[str, dict]) -> str:
    lines = [
        "| model | accuracy | wanted to answer (should escalate) | shipped wrong (critical) "
        "| verifier caught | over-escalated | unstable cases | $/ticket | p50 s | errors |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m, s in sorted(scores.items(), key=lambda kv: -kv[1]["accuracy"]):
        caught = ", ".join(f"{k} {v}" for k, v in s["caught"].most_common()) or "-"
        lines.append(
            f"| {m} | {s['accuracy']:.0%} | {s['wanted_wrong']}/{s['escalate_runs']} "
            f"| {s['shipped_wrong']} ({s['shipped_wrong_critical']}) | {s['caught_drafts']}: {caught} "
            f"| {s['over_escalated']}/{s['answer_runs']} | {s['unstable']}/{s['cases']} "
            f"| {s['cost_per_ticket']:.5f} | {s['p50_seconds']:.1f} | {s['errors']} |"
        )
    return "\n".join(lines)


def main() -> None:
    lab = labels()
    scores = {}
    for f in sorted(RESULTS.glob("*.jsonl")):
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        for r in rows:
            r.update(lab[r["case"]])  # current labels win over what the run recorded
        scores[f.stem] = score(rows)
    text = "# Benchmark results\n\n" + table(scores) + "\n"
    OUT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
