"""Chunking and BM25 retrieval, with no vector database.

A support knowledge base is a few dozen sections of hand-written prose. At that
size lexical retrieval beats embeddings on the failure mode that actually hurts
here — a near-miss neighbour that reads plausible and is wrong — and it stays
inspectable: every score can be explained by the terms that produced it. The
interface is deliberately narrow (`search`), so swapping in a hybrid retriever
later touches one file.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from .schemas import Chunk, Retrieved

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "i",
    "in", "is", "it", "my", "of", "on", "or", "our", "the", "to", "we", "what",
    "when", "why", "with", "you", "your",
}


def _stem(token: str) -> str:
    """Strip a plural `s`. Crude on purpose.

    Support tickets and support docs disagree on number constantly — "webhook"
    against "Webhooks", "seat" against "seats". A full stemmer buys nothing at
    this vocabulary size and starts conflating words a reader would not.
    """
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def _slug(heading: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")


def load_chunks(kb_dir: str | Path) -> list[Chunk]:
    """Split every markdown file into its `##` sections.

    Sections are the natural unit here: each one is a self-contained rule the
    agent may cite, which is what makes a citation verifiable later.
    """
    chunks: list[Chunk] = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        current: str | None = None
        buf: list[str] = []

        def flush() -> None:
            if current and buf:
                body = "\n".join(buf).strip()
                if body:
                    chunks.append(
                        Chunk(
                            id=f"{path.name}#{_slug(current)}",
                            doc=path.name,
                            heading=current,
                            text=f"{current}\n{body}",
                        )
                    )

        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                flush()
                current, buf = line[3:].strip(), []
            elif not line.startswith("# "):
                buf.append(line)
        flush()
    return chunks


class BM25Index:
    """Okapi BM25 over the knowledge-base chunks."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("empty knowledge base")
        self.chunks = chunks
        self.k1, self.b = k1, b
        self._tf = [Counter(tokenize(c.text)) for c in chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg_len = sum(self._len) / len(self._len)
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(chunks)
        self._idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 4) -> list[Retrieved]:
        """Rank chunks, scoring per query term.

        The score is BM25 divided by the number of query terms. Raw BM25 grows
        with query length, so a long rambling ticket about something the docs
        never cover outscores a short ticket about something they do — which
        makes any absolute coverage threshold meaningless. Dividing makes the
        number comparable across tickets, which is what the gate needs.
        """
        terms = tokenize(query)
        if not terms:
            return []
        scored: list[Retrieved] = []
        for i, chunk in enumerate(self.chunks):
            tf, length = self._tf[i], self._len[i]
            score = 0.0
            for term in terms:
                f = tf.get(term)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * length / self._avg_len)
                score += self._idf[term] * f * (self.k1 + 1) / denom
            if score > 0:
                scored.append(Retrieved(chunk=chunk, score=round(score / len(terms), 4)))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    def by_id(self, chunk_id: str) -> Chunk | None:
        return next((c for c in self.chunks if c.id == chunk_id), None)
