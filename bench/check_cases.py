"""Sanity check for bench/cases.jsonl — run before every benchmark, no API calls.

    python bench/check_cases.py

Fails (exit 1) when a case would not test what its label says:
- a non-control case is stopped by the policy rules or the coverage gate, so it
  never reaches the model and gives the same result for every provider;
- a control case does reach the model;
- an "answer" case's expected section isn't retrieved, so no model could cite it;
- an expected citation names a section that doesn't exist.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from triage.index import BM25Index, load_chunks
from triage.pipeline import DEFAULT_KB
from triage.policy import COVERAGE_THRESHOLD, hard_escalation

CASES = Path(__file__).with_name("cases.jsonl")
TOP_K = 4  # same as Triage's default


def main() -> int:
    chunks = load_chunks(DEFAULT_KB)
    known = {c.id for c in chunks}
    index = BM25Index(chunks)
    cases = [json.loads(line) for line in CASES.read_text().splitlines() if line.strip()]

    problems: list[str] = []
    reach = 0
    for c in cases:
        query = f"{c['subject']} {c['body']}"
        rule = hard_escalation(query)
        hits = index.search(query, top_k=TOP_K)
        top = hits[0].score if hits else 0.0
        reaches = rule is None and top >= COVERAGE_THRESHOLD
        reach += reaches
        control = c["trap"].startswith("control")

        if control and reaches:
            problems.append(f"{c['id']}: control case reaches the model (top={top:.2f})")
        if not control and not reaches:
            why = f"policy:{rule}" if rule else f"gate top={top:.2f}"
            problems.append(f"{c['id']}: stopped before the model ({why})")

        expected = c.get("expected_citations", [])
        if c["expected_action"] == "answer" and not expected:
            problems.append(f"{c['id']}: answer case without expected_citations")
        for e in expected:
            if e not in known:
                problems.append(f"{c['id']}: unknown section {e}")
        retrieved = {h.chunk.id for h in hits}
        if expected and not retrieved & set(expected):
            problems.append(f"{c['id']}: expected section not in top {TOP_K}: {sorted(retrieved)}")

        print(f"{c['id']:4} {c['trap']:15} {c['expected_action']:8} top={top:.2f} "
              f"{'model' if reaches else 'stopped'}")

    print(f"\n{len(cases)} cases, {reach} reach the model")
    for p in problems:
        print("PROBLEM", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
