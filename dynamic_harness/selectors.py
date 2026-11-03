"""Chunk scoring strategies for query-aware selection.

All selectors share one signature: score(chunks, query) -> list[float].
Higher is better. Everything here is dependency-light (numpy only) so the
selector itself never dominates the latency we are trying to save.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .chunking import Chunk

_TERM_RE = re.compile(r"[A-Za-z0-9_]+")

_STOP = frozenset(
    "a an and are as at be by for from has have he her his i in is it its m of on "
    "or s she t that the their there they this to was we were what when which who "
    "will with you your".split()
)


def terms(text: str) -> list[str]:
    return [t.lower() for t in _TERM_RE.findall(text) if t.lower() not in _STOP]


class ChunkIndex:
    """Precomputed per-chunk term statistics, built once per haystack."""

    def __init__(self, chunks: list[Chunk]):
        self.docs = [terms(c.text) for c in chunks]
        self.tfs = [Counter(d) for d in self.docs]
        self.bigram_sets = [set(zip(d, d[1:])) for d in self.docs]
        self.df = Counter(t for d in self.docs for t in set(d))
        self.n = len(self.docs)
        self.avg_len = (sum(len(d) for d in self.docs) / self.n) if self.n else 1.0


_INDEX_MEMO: dict[int, ChunkIndex] = {}


def get_index(chunks: list[Chunk]) -> ChunkIndex:
    key = id(chunks)
    idx = _INDEX_MEMO.get(key)
    if idx is None or idx.n != len(chunks):
        idx = ChunkIndex(chunks)
        _INDEX_MEMO.clear()  # keep at most one haystack resident
        _INDEX_MEMO[key] = idx
    return idx


def bm25_scores(chunks: list[Chunk], query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
    idx = get_index(chunks)
    qterms = terms(query)
    if not idx.n:
        return []
    out: list[float] = []
    for d, tf in zip(idx.docs, idx.tfs):
        score = 0.0
        for t in qterms:
            f = tf[t]
            if not f:
                continue
            idf = math.log(1.0 + (idx.n - idx.df[t] + 0.5) / (idx.df[t] + 0.5))
            score += idf * f * (k1 + 1.0) / (f + k1 * (1.0 - b + b * len(d) / idx.avg_len))
        out.append(score)
    return out


def tfidf_cosine_scores(chunks: list[Chunk], query: str) -> list[float]:
    idx = get_index(chunks)
    q = Counter(terms(query))
    if not idx.n:
        return []

    def idf(t: str) -> float:
        return math.log((idx.n + 1.0) / (idx.df.get(t, 0) + 1.0)) + 1.0

    qvec = {t: f * idf(t) for t, f in q.items()}
    qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
    out: list[float] = []
    for tf in idx.tfs:
        dot = 0.0
        dnorm_sq = 0.0
        for t, f in tf.items():
            w = f * idf(t)
            dnorm_sq += w * w
            if t in qvec:
                dot += qvec[t] * w
        dnorm = math.sqrt(dnorm_sq) or 1.0
        out.append(dot / (qnorm * dnorm))
    return out


def bigram_overlap_scores(chunks: list[Chunk], query: str) -> list[float]:
    """Exact bigram anchors: strong for entity/phrase questions, cheap."""
    idx = get_index(chunks)
    qt = terms(query)
    qb = set(zip(qt, qt[1:]))
    if not qb:
        return [0.0] * len(chunks)
    return [len(qb & bs) / len(qb) for bs in idx.bigram_sets]


def hybrid_scores(chunks: list[Chunk], query: str) -> list[float]:
    """BM25 plus a bigram-anchor bonus (tie-aware rank-normalized sum)."""
    def ranks(scores: list[float]) -> list[float]:
        # average rank for ties so a sea of zeros contributes no noise
        order = sorted(range(len(scores)), key=lambda i: scores[i])
        r = [0.0] * len(scores)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
                j += 1
            avg = (i + j) / 2.0 / max(1, len(scores) - 1)
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    a, b = bm25_scores(chunks, query), bigram_overlap_scores(chunks, query)
    ra, rb = ranks(a), ranks(b)
    return [x + 0.5 * y for x, y in zip(ra, rb)]


def random_scores(chunks: list[Chunk], query: str, seed: int = 0) -> list[float]:
    import random as _random

    rng = _random.Random(seed)
    return [rng.random() for _ in chunks]


def positional_scores(chunks: list[Chunk], query: str) -> list[float]:
    """Head+tail prior (the 'lost in the middle' heuristic), query-agnostic."""
    n = len(chunks)
    return [max(1.0 - i / n, i / n) for i in range(n)]


SELECTORS = {
    "bm25": bm25_scores,
    "tfidf": tfidf_cosine_scores,
    "bigram": bigram_overlap_scores,
    "hybrid": hybrid_scores,
    "random": random_scores,
    "positional": positional_scores,
}
