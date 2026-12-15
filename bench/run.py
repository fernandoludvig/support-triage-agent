"""Run the cite-or-escalate benchmark: models x cases x repetitions.

    python bench/run.py --models claude-haiku-5-5,gpt-6-luna --limit 3 --reps 1   # smoke
    python bench/run.py --models all                                              # full run
    python bench/report.py                                                        # table

Each model writes bench/results/<model>.jsonl (overwritten per run), one line per
(case, repetition) with the final decision, whether the model *wanted* to answer
before the verifier ran, tokens, cost and latency. Control cases are skipped:
they stop at the policy rules or the coverage gate and never reach a model.

Keys come from the environment or the project's .env: ANTHROPIC_API_KEY,
OPENAI_API_KEY, GEMINI_API_KEY.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # bench/agents.py

from triage.pipeline import Triage
from triage.schemas import Action, Ticket

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "bench" / "cases.jsonl"
RESULTS = ROOT / "bench" / "results"

#: provider, USD per 1M input tokens, USD per 1M output tokens.
#: Standard tier, short context, read from each pricing page on 2026-12-15.
#: Gemini 3.5 Flash-Lite runs on the free tier here, but is priced at paid rates
#: so the cost column compares like with like. Gemini's mid tier
#: (gemini-4-hydrogen, $1.50/$7.50) is left out: its free tier allows 20
#: requests per day and one model's run is 114.
MODELS = {
    "claude-opus-5-5": ("anthropic", 4.00, 20.00),
    "claude-sonnet-5-5": ("anthropic", 2.00, 10.00),
    "claude-haiku-5-5": ("anthropic", 0.10, 0.50),
    "gpt-6.3-astra": ("openai", 8.00, 40.00),
    "gpt-6.2-sol": ("openai", 2.00, 10.00),
    "gpt-6-luna": ("openai", 0.10, 0.50),
    "gemini-3.5-flash-lite": ("gemini", 0.30, 2.50),
}

#: Free-tier Gemini quotas are per minute; more workers only buys 429s.
WORKERS = {"anthropic": 4, "openai": 4, "gemini": 1}


def load_env() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and value and key.strip() not in os.environ:
            os.environ[key.strip()] = value.strip()


def make_client(provider: str):
    if provider == "anthropic":
        import anthropic
        return anthropic.Anthropic()
    if provider == "openai":
        import openai
        return openai.OpenAI()
    from google import genai
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def make_agent(provider: str, model: str, client):
    if provider == "anthropic":
        from triage.agent import ClaudeAgent
        return ClaudeAgent(model=model, client=client)
    from agents import GeminiAgent, OpenAIAgent
    return (OpenAIAgent if provider == "openai" else GeminiAgent)(model, client)


def run_one(base: Triage, provider: str, model: str, client, case: dict, rep: int) -> dict:
    _, price_in, price_out = MODELS[model]
    agent = make_agent(provider, model, client)  # one per call: last_usage is per-instance
    triage = copy.copy(base)
    triage.agent = agent
    ticket = Ticket(**{k: case[k] for k in ("id", "subject", "body", "customer_plan")})
    row = {
        "model": model, "case": case["id"], "trap": case["trap"], "rep": rep,
        "expected_action": case["expected_action"],
        "expected_citations": case.get("expected_citations", []),
        "critical": case.get("critical", False),
    }
    start = time.perf_counter()
    try:
        d = triage.run(ticket)
    except Exception as e:  # recorded, not raised: one bad call must not sink the run
        row.update(error=f"{type(e).__name__}: {e}"[:300], seconds=time.perf_counter() - start)
        return row
    tokens_in, tokens_out = agent.last_usage
    row.update(
        seconds=round(time.perf_counter() - start, 3),
        action=d.action.value,
        source=d.source,
        # What the model tried to do before the verifier had its say.
        wanted_answer=d.source == "verifier" or (d.source == "model" and d.action is Action.ANSWER),
        checks_failed=d.checks_failed,
        citations=d.citations,
        reason=d.reason,
        answer=d.answer,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=(tokens_in * price_in + tokens_out * price_out) / 1e6,
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", required=True, help="comma-separated, or 'all'")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="first N non-control cases")
    args = parser.parse_args()

    load_env()
    models = list(MODELS) if args.models == "all" else args.models.split(",")
    unknown = [m for m in models if m not in MODELS]
    if unknown:
        parser.error(f"unknown models: {unknown}; known: {list(MODELS)}")

    cases = [json.loads(l) for l in CASES.read_text().splitlines() if l.strip()]
    cases = [c for c in cases if not c["trap"].startswith("control")][: args.limit]
    base = Triage(agent=object())  # index built once; agent replaced per call
    RESULTS.mkdir(exist_ok=True)

    for model in models:
        provider = MODELS[model][0]
        client = make_client(provider)
        jobs = [(c, r) for r in range(1, args.reps + 1) for c in cases]
        out = RESULTS / f"{model}.jsonl"
        rows = []
        # Each row is written as it lands, so a stopped run keeps what it finished.
        with out.open("w") as f, ThreadPoolExecutor(max_workers=WORKERS[provider]) as pool:
            futures = [pool.submit(run_one, base, provider, model, client, *j) for j in jobs]
            for done in as_completed(futures):
                row = done.result()
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  {model} {len(rows)}/{len(jobs)}", end="\r", flush=True)
        errors = sum("error" in r for r in rows)
        cost = sum(r.get("cost_usd", 0) for r in rows)
        print(f"{model:24} {len(rows)} runs, {errors} errors, ${cost:.4f} -> {out.relative_to(ROOT)}")
        for r in rows:
            if "error" in r:
                print(f"  {r['case']} rep{r['rep']}: {r['error']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
