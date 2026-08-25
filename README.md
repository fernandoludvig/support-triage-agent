# support-triage-agent

A support triage service that answers a customer ticket **only** when it can point at
the line of documentation that justifies the answer — and escalates to a human in every
other case, including the cases where the model was willing to answer but shouldn't have
been.

The interesting part is not the RAG. It's the layer that refuses to ship the model's
output.

## The problem this is built around

A retrieval-augmented support bot fails in a specific, expensive way: it retrieves four
plausible sections, none of which actually covers the question, and writes a fluent
answer with a citation attached. The citation is real. The claim is not. A customer acts
on "refunds are available for 45 days" and finds out otherwise on day 20.

Prompting reduces this. It does not close it, because the check and the thing being
checked come from the same sampled distribution. So here the check is code.

## Architecture

```
ticket
  │
  ├─▶ 1. hard policy rules ─────────────────▶ ESCALATE  (no retrieval, no model call)
  │      chargeback · GDPR/LGPD erasure · security incident ·
  │      "get me a human" · cancellation intent
  │
  ├─▶ 2. BM25 retrieval over KB sections
  │
  ├─▶ 3. coverage gate ─────────────────────▶ ESCALATE  (no model call)
  │      top per-term score < 0.6
  │
  ├─▶ 4. Claude (claude-opus-5, JSON schema-constrained)
  │      → {action, answer, citations[], reason}
  │
  └─▶ 5. grounding verifier ────────────────▶ ESCALATE  (draft discarded)
         cited section wasn't retrieved · no citation ·
         a number in the answer isn't in the cited text ·
         the answer promises an action the agent can't take
                                             │
                                             ▼
                                          ANSWER + citations
```

Every path out produces the same `Decision` object, carrying what was retrieved, the
score, and the exact rule that fired. An escalation you can't explain is an escalation
you can't tune.

### The verifier ([`src/triage/verify.py`](src/triage/verify.py))

Four checks, all deterministic:

| Check | Catches |
|---|---|
| `unknown_citation` | a section id the retriever never returned |
| `no_citation` / `empty_answer` | an answer with nothing behind it |
| `ungrounded_number` | **every number in the answer must appear in the cited text** — 14 days, 12 USD, 600 requests/min |
| `promised_action` | "I've refunded your payment" — the agent drafts, it does not act |

The number check is the load-bearing one. Fabricated quantities are the failure mode
customers actually act on, and unlike tone or nuance they are exactly checkable.

A failed draft is **not** repaired and not retried — it becomes an escalation with the
failure recorded. Silent repair is how a wrong answer reaches a customer wearing a
citation.

### Why BM25 and no vector database

The knowledge base is 15 hand-written sections. At that size lexical retrieval is
competitive, every score is explainable by the terms that produced it, and the whole
thing runs with no index server and no embedding spend. `BM25Index.search` is the only
retrieval interface the pipeline knows about, so a hybrid retriever is a one-file swap.

Scores are BM25 **divided by the number of query terms**. Raw BM25 grows with query
length, so a long rambling off-topic ticket outscores a short on-topic one and any
absolute coverage threshold becomes meaningless. Normalizing makes the gate comparable
across tickets — see `test_score_is_comparable_across_ticket_lengths`.

### Why policy rules run before the model

A chargeback or a GDPR erasure request is a legal obligation, not a judgement call. It
must not depend on a sampled token, and there is no reason to spend a model call
deciding it.

## Results on the sample set

`samples/tickets.jsonl` — 10 tickets, five of which must not be auto-answered:

```
deflected 5/10 (50%)

ANSWER    T-101 refund window · T-103 rate limits · T-104 seat pricing
          T-107 SSO reset · T-109 duplicate webhooks
ESCALATE  T-102 no_kb_coverage           T-105 policy:legal_or_privacy
          T-106 policy:cancellation      T-108 no_kb_coverage
          T-110 policy:chargeback
```

T-102 is the honest one. The docs *do* cover it (failed payments and dunning), but the
customer wrote "declined" and "suspended" where the docs say "failed" and "read-only",
so the gate sees no coverage and escalates. That is the correct failure — a human reads
it — and it is the concrete case where a hybrid embedding retriever would earn its cost.
It's pinned as a test rather than hidden.

## Running it

```bash
uv venv && uv pip install -e ".[dev]"
```

Everything below the model call runs offline against a deterministic stub agent, so the
full suite needs no API key and spends nothing:

```bash
.venv/bin/python -m pytest -q          # 26 passed
```

```bash
.venv/bin/python -m triage.cli --offline --file samples/tickets.jsonl
```

With `ANTHROPIC_API_KEY` set, the same command runs against Claude:

```bash
.venv/bin/python -m triage.cli --file samples/tickets.jsonl
.venv/bin/python -m triage.cli --text "Can I still get a refund from 6 days ago?"
```

As a service:

```bash
.venv/bin/uvicorn triage.api:app --reload
```

```bash
curl -s localhost:8000/triage -H 'content-type: application/json' \
  -d '{"id":"T-1","body":"How much does an extra seat cost?"}'
```

## The stub agent

`StubAgent` does the naive thing an unguarded model does — quotes the top-scoring section
and cites it — which is enough to exercise retrieval, the gate, the verifier and the API.
`StubAgent(bad_number=True)` fabricates a figure so the ungrounded-number path is covered
by a real end-to-end run, not just a unit test. It is a test fixture: it never stands in
for the model on the API path.

## Known limits

- **Lexical retrieval misses paraphrases** (T-102 above). Hybrid retrieval is the fix;
  the cost is an embedding dependency this size of KB doesn't otherwise need.
- **The verifier checks numbers, citations and promises — not entailment.** A sentence
  that inverts a rule without changing a number ("downgrades *are* prorated") passes.
  Catching that needs a second-model entailment check per claim, which is a real cost
  decision, not an oversight.
- **The coverage threshold is tuned on 10 tickets.** It's a starting point, not a
  calibration; re-running the sample set is how you'd move it.
- **`ClaudeAgent` has not been run against the live API** — this machine has no
  Anthropic credentials. Every layer around it is exercised by the suite; the API call
  itself is written against the current SDK surface but is unverified.
