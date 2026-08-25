"""`python -m triage.cli` — run one ticket, or a whole JSONL file.

The batch mode prints the deflection rate, which is the number this system is
judged on: what share of tickets it closed without a human, with every closed
one grounded in a citation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import StubAgent, default_agent
from .pipeline import DEFAULT_KB, Triage
from .schemas import Action, Ticket


def _print(decision) -> None:
    mark = "ANSWER  " if decision.action is Action.ANSWER else "ESCALATE"
    print(f"{mark} {decision.ticket_id}  ({decision.reason})")
    if decision.action is Action.ANSWER:
        print(f"  {decision.answer}")
        print(f"  sources: {', '.join(decision.citations)}")
    elif decision.checks_failed:
        print(f"  failed: {', '.join(decision.checks_failed)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="triage")
    parser.add_argument("--text", help="a single ticket body")
    parser.add_argument("--file", help="JSONL file of tickets")
    parser.add_argument("--kb", default=str(DEFAULT_KB))
    parser.add_argument("--offline", action="store_true", help="use the stub agent")
    parser.add_argument("--json", action="store_true", help="emit decisions as JSONL")
    args = parser.parse_args(argv)

    agent = StubAgent() if args.offline else default_agent()
    triage = Triage(kb_dir=args.kb, agent=agent)

    if args.text:
        tickets = [Ticket(id="cli-1", body=args.text)]
    elif args.file:
        tickets = [
            Ticket.model_validate(json.loads(line))
            for line in Path(args.file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        parser.error("pass --text or --file")

    answered = 0
    for ticket in tickets:
        decision = triage.run(ticket)
        answered += decision.action is Action.ANSWER
        if args.json:
            print(decision.model_dump_json())
        else:
            _print(decision)

    if len(tickets) > 1 and not args.json:
        print(f"\ndeflected {answered}/{len(tickets)} ({answered / len(tickets):.0%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
