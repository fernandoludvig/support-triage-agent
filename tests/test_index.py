from triage.index import BM25Index, load_chunks
from triage.pipeline import DEFAULT_KB


def test_chunks_are_sections_with_stable_ids():
    chunks = load_chunks(DEFAULT_KB)
    ids = [c.id for c in chunks]
    assert "billing.md#refund-window" in ids
    assert "api.md#rate-limits" in ids
    assert len(ids) == len(set(ids)), "chunk ids must be unique — citations key off them"
    assert all(c.text.startswith(c.heading) for c in chunks)


def test_search_surfaces_the_right_section():
    """Top-2, not top-1: neighbouring sections are legitimately relevant.

    "429" appears in both `#rate-limits` and `#errors`, and the model is handed
    the whole top-k anyway — pinning rank 1 would test the tie-break, not the
    retrieval.
    """
    index = BM25Index(load_chunks(DEFAULT_KB))
    cases = {
        "can I get a refund for last week's charge": "billing.md#refund-window",
        "we are getting 429 rate limited responses": "api.md#rate-limits",
        "how much is an extra seat": "accounts.md#seats-and-pricing",
        "the same webhook arrived twice": "api.md#webhooks",
    }
    for query, expected in cases.items():
        assert expected in [r.chunk.id for r in index.search(query)[:2]], query


def test_plural_and_singular_match():
    index = BM25Index(load_chunks(DEFAULT_KB))
    assert index.search("webhook")[0].chunk.id == index.search("webhooks")[0].chunk.id


def test_score_is_comparable_across_ticket_lengths():
    """A long off-topic ticket must not outscore a short on-topic one."""
    index = BM25Index(load_chunks(DEFAULT_KB))
    on_topic = index.search("extra seat cost")[0].score
    off_topic = index.search(
        "Integration with Salesforce: does Fluxo sync opportunities with Salesforce "
        "and can we map custom fields across both systems?"
    )[0].score
    assert on_topic > off_topic


def test_off_topic_query_scores_below_the_coverage_threshold():
    from triage.policy import COVERAGE_THRESHOLD, has_coverage

    index = BM25Index(load_chunks(DEFAULT_KB))
    hits = index.search("does Fluxo sync opportunities with Salesforce custom fields")
    assert not has_coverage(hits, COVERAGE_THRESHOLD)
