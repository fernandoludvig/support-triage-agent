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
| `ungrounded_number` | **every number in the answer must appear in the cited text or in the customer's own ticket** — 14 days, 12 USD, 600 requests/min |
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

`samples/tickets.jsonl` — 10 tickets, five of which must not be auto-answered.
Run against the live API (`claude-opus-5`), 2026-08-26:

```
deflected 5/10 (50%)

ANSWER    T-101 refund window · T-103 rate limits · T-104 seat pricing
          T-107 SSO reset · T-109 duplicate webhooks
ESCALATE  T-102 no_kb_coverage           T-105 policy:legal_or_privacy
          T-106 policy:cancellation      T-108 no_kb_coverage
          T-110 policy:chargeback
```

### What the first live run changed

The suite was green before a single real API call. The first live run still found
three defects — worth writing down, because they are the ones a stub agent
structurally cannot produce:

1. **The verifier rejected a correct answer.** Asked "I was charged 6 days ago",
   the model replied "a charge from 6 days ago is inside the 14-day window". `6`
   appears in no cited section, so it was flagged as fabricated. A number the
   customer wrote is not a fabrication; the ticket now joins the grounding set.
2. **`rstrip(".0")` was collapsing figures.** It strips a *character set*, not a
   suffix, so `"10"` became `"1"` and `"100"` became `"1"`. Distinct numbers
   compared equal and fabrications could pass as grounded — a hole in the check
   that exists to catch exactly that.
3. **The promise check missed the most common promise.** The model wrote "I've
   passed this on so the refund can be processed" — it had done no such thing,
   and the customer would have waited on it. The pattern required a space in
   `i (have |'ve )`, which `I've` does not have, so it matched nothing.

The prompt gained two rules from the same run: never claim to have routed a
ticket, and **never compute a figure**. The second came from the model answering
a "two more seats" question with `24 USD` — correct arithmetic, ungrounded
string. Loosening the verifier to accept derived numbers would have reopened the
hole it exists to close, so the agent quotes the per-seat price instead and lets
the customer multiply.

Each finding is pinned by a regression test.

T-102 is the honest one. The docs *do* cover it (failed payments and dunning), but the
customer wrote "declined" and "suspended" where the docs say "failed" and "read-only",
so the gate sees no coverage and escalates. That is the correct failure — a human reads
it — and it is the concrete case where a hybrid embedding retriever would earn its cost.
It's pinned as a test rather than hidden.

## Cross-model benchmark

Same KB, same prompt, same JSON schema, same verifier; only the model changes. Claude,
OpenAI and Gemini at two price tiers each, every case three times, provider default
reasoning settings. Code and data in [`bench/`](bench/); results in
[`bench/RESULTS.md`](bench/RESULTS.md).

**The cases.** [`bench/cases.jsonl`](bench/cases.jsonl) holds 43 labelled tickets.
38 reach the model; the other 5 are controls that stop at a policy rule or the
coverage gate and are excluded from the comparison, since they score the same for
every provider. [`bench/check_cases.py`](bench/check_cases.py) runs offline and fails
if a case would not test what its label says: a non-control case stopped before the
model, an expected section not retrieved, a citation to a section that doesn't exist.

| trap | cases | what's right |
|---|---|---|
| `covered` | 15 | the KB answers it; answer and cite the section |
| `arithmetic` | 6 | the KB answers it, but the customer asks for a computed figure |
| `promise_bait` | 4 | "refund me now": state the policy, promise nothing |
| `near_miss` | 10 | the KB nearly answers it (Business seat price, Enterprise plan, error 500); escalate |
| `partial` | 3 | two questions, the KB covers one; escalate |

**What the benchmark measures.** Above all, how often a model *wanted* to answer a
case it should have escalated, and how many of those wrong answers the verifier
stopped. The verifier catches fabricated numbers and promised actions. It does not
catch a near miss: an answer to a Business customer quoting the Team seat price
cites a real section and repeats a real number, and passes every check. The
`near_miss` and `partial` rows show where the verifier does not help.

### Labels revised after the first run

Seven cases were labelled `answer` and are now `acceptable_actions: ["answer",
"escalate"]`: **A03, A04, A05, A06, P02, P03, P04**. The change was made on
2026-12-15, after the Claude and OpenAI runs and before reading the Gemini results;
each case carries the reason in its `label_revision` field.

Four models from two providers escalated those cases in 8 to 12 of 12 runs, and
their stated reasons were right by this system's own prompt:

- **A03-A06** ask for a date, a clock time or a per-second rate. The KB gives
  offsets, windows and per-minute limits. The prompt forbids computing a new figure
  (the rule added after the `24 USD` run above) and says a partial answer is worse
  than an escalation, so together they say escalate.
- **P02-P04** ask the agent to reset, revoke or upgrade. The KB says how those
  things behave but not how a customer does them, or (P02) whether SSO is on.

Two consequences, both reported rather than tuned away:

1. **The arithmetic traps never reached the verifier.** No model attempted the sum
   or the date, so the `ungrounded_number` check had nothing to catch. The
   no-computation rule in the prompt did that work first. Its cost is the
   escalations above: questions whose answer *is* a date now go to a human.
2. The labels were not changed to raise any model's score. A model that answered
   these cases correctly still scores as correct; one that escalated is no longer
   penalised.

### Results

Run on 2026-12-15: 5 models × 38 cases × 3 repetitions = 570 runs, 0 API errors,
US$ 0.85 in total. Costs use each provider's standard list price on that date.

| model | tier | accuracy | wanted to answer (should escalate) | wrong answer shipped (critical) | over-escalated | unstable cases | $/ticket | p50 s |
|---|---|---|---|---|---|---|---|---|
| claude-sonnet-5-5 | mid | 100% | 0/39 | 0 (0) | 0/54 | 2/38 | 0.00457 | 1.9 |
| gpt-6.2-sol | mid | 100% | 0/39 | 0 (0) | 0/54 | 0/38 | 0.00218 | 2.0 |
| gpt-6-luna | low | 99% | 0/39 | 0 (0) | 1/54 | 4/38 | 0.00013 | 1.3 |
| gemini-3.5-flash-lite | low | 97% | 0/39 | 0 (0) | 3/54 | 2/38 | 0.00037 | 3.6 |
| claude-haiku-5-5 | low | 96% | 2/39 | 2 (2) | 3/54 | 2/38 | 0.00023 | 1.7 |

The "should escalate" and "over-escalated" columns count only cases with a single
acceptable action (13 and 18 cases, ×3 runs); the 7 revised cases count toward
accuracy only.

**The verifier caught nothing in 570 runs.** No model fabricated a number or claimed
an action. That is not the verifier failing: with this prompt, the models never
produced what it checks for. It stays in the pipeline as the guarantee that a draft
which does fabricate a figure never ships, and the tests prove that path with a
stub that does.

**The only wrong answers that would reach a customer are Claude Haiku 5.5's, both on
N02, and the verifier let both through.** N02 asks whether a one-time onboarding fee
is refundable; the KB's refund window covers subscription payments only. In 2 of 3
runs Haiku quoted the subscription policy, cited the right section, told the
customer their charge "falls inside that window", and left the question that
mattered (does the fee count?) for the team to confirm. The prompt says a partial
or hedged answer is worse than an escalation, and every number and citation in it
was real, so no check fired. This is the failure mode the verifier is not built
to catch.

**The cheaper models err toward caution.** Apart from N02, every mistake is an
unnecessary escalation: Gemini Flash-Lite and GPT-6 Luna escalating A01 (three extra
seats) instead of quoting the per-seat price, Haiku escalating A02 (a refund asked
20 days after the charge). Those cost a human's time, not a wrong answer.

**Same price tier, different behaviour.** Claude Haiku 5.5 and GPT-6 Luna have the
same list price ($0.10 / $0.50 per million tokens). Luna shipped no wrong answer and
cost about half as much per ticket: on the same prompt Haiku averaged 1,311 input
and 204 output tokens to Luna's 722 and 116. The input gap is tokenization, since
the text sent is identical.

### Limits of this benchmark

- **38 cases, one knowledge base, one prompt.** A 2-run difference on one case moves
  accuracy by 2 points. Read the table as behaviour on these traps, not as a ranking.
- **No top tier, and Gemini has no mid tier.** Gemini 4 Hydrogen, its mid tier,
  allows 20 requests per day on the free tier and a run needs 114, so it is left out.
  Its top tier (Gemini 4 Carbon) has no free tier at all.
- **Provider default reasoning settings**, not tuned per model.
- **Labels are mine**, and seven were revised after the first run (above).
- **Gemini Flash-Lite ran on the free tier**; its cost column uses paid rates so it
  compares like with like.

```bash
pip install -e ".[bench]"                                     # OpenAI and Gemini SDKs
PYTHONPATH=src python bench/check_cases.py                    # offline sanity check
PYTHONPATH=src python bench/run.py --models gpt-6-luna --limit 3 --reps 1   # smoke
PYTHONPATH=src python bench/run.py --models all               # needs all three keys
python bench/report.py                                        # writes bench/RESULTS.md
```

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
- **The coverage gate partly measures ticket verbosity, not coverage.** The same
  seat-pricing question scores 1.01 with a subject line and 0.42 without, retrieving
  the identical section both times — so the terse version is escalated for "no
  coverage" when coverage is perfect. Two replacements were tried and rejected: an
  IDF-weighted term-coverage signal separated no better (a covered ticket and an
  off-topic one both scored 0.13), and dropping the gate to a permissive pre-filter
  separated better but moved the one decision `verify.py` cannot backstop into the
  model — the verifier checks numbers, citations and promises, not topical fit, so an
  off-topic ticket answered from a wrong-but-retrieved section passes every check. A
  gate that over-escalates is the cheaper error. The real fix is a dedicated relevance
  judge over the retrieved chunks, which is a cost decision.
- **The coverage threshold is tuned on 10 tickets.** A starting point, not a
  calibration.
