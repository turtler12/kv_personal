"""Budgeted, order-preserving selection and assembly with instrumentation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .chunking import Chunk, chunk_documents, est_tokens
from .selectors import SELECTORS


@dataclass
class SelectionResult:
    selected: list[Chunk]
    scores: list[float]
    budget_tokens: int
    total_chunks: int
    selected_tokens: int
    total_tokens: int
    selector: str
    selector_seconds: float
    neighbor_expansion: int
    meta: dict = field(default_factory=dict)

    @property
    def retained_fraction(self) -> float:
        return self.selected_tokens / max(1, self.total_tokens)

    def assemble(self, separator: str = "\n\n[...]\n\n") -> str:
        """Original-order assembly with explicit elision markers."""
        parts: list[str] = []
        prev_end: int | None = None
        for c in self.selected:
            if prev_end is not None and c.start > prev_end:
                parts.append(separator)
            parts.append(c.text)
            prev_end = c.end
        return "".join(parts)


def select(
    chunks: list[Chunk],
    query: str,
    budget_tokens: int,
    selector: str = "bm25",
    neighbor_expansion: int = 1,
    keep_head: int = 1,
    keep_tail: int = 0,
) -> SelectionResult:
    """Greedy highest-score-first selection under a token budget.

    neighbor_expansion pulls in +-N adjacent chunks around every hit so answers
    that straddle a chunk boundary survive. keep_head/keep_tail always retain
    the first/last chunks (instructions and recency anchors).
    """
    t0 = time.perf_counter()
    scores = SELECTORS[selector](chunks, query)
    selector_seconds = time.perf_counter() - t0

    total_tokens = sum(c.est_tokens for c in chunks)
    chosen: set[int] = set(range(min(keep_head, len(chunks))))
    chosen.update(range(max(0, len(chunks) - keep_tail), len(chunks)))
    used = sum(chunks[i].est_tokens for i in chosen)

    order = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))
    for i in order:
        group = [j for j in range(i - neighbor_expansion, i + neighbor_expansion + 1)
                 if 0 <= j < len(chunks) and j not in chosen]
        cost = sum(chunks[j].est_tokens for j in group)
        if not group:
            continue
        if used + cost > budget_tokens:
            # try the hit alone before giving up on it
            if i not in chosen and used + chunks[i].est_tokens <= budget_tokens:
                chosen.add(i)
                used += chunks[i].est_tokens
            continue
        chosen.update(group)
        used += cost

    selected = [chunks[i] for i in sorted(chosen)]
    return SelectionResult(
        selected=selected,
        scores=scores,
        budget_tokens=budget_tokens,
        total_chunks=len(chunks),
        selected_tokens=used,
        total_tokens=total_tokens,
        selector=selector,
        selector_seconds=selector_seconds,
        neighbor_expansion=neighbor_expansion,
    )


def select_from_documents(
    docs: list[tuple[str, str]],
    query: str,
    budget_tokens: int,
    chunk_tokens: int = 400,
    **kwargs,
) -> SelectionResult:
    chunks = chunk_documents(docs, target_tokens=chunk_tokens)
    return select(chunks, query, budget_tokens, **kwargs)


def select_doc_level(
    chunks: list[Chunk],
    query: str,
    budget_tokens: int,
    selector: str = "bm25",
    top_chunks_per_doc: int = 3,
) -> SelectionResult:
    """Two-stage: score chunks, rank DOCUMENTS by their top-k chunk scores,
    then take whole documents (budget-permitting) best-first; fall back to the
    doc's best chunks when the whole doc no longer fits."""
    t0 = time.perf_counter()
    scores = SELECTORS[selector](chunks, query)
    selector_seconds = time.perf_counter() - t0

    by_doc: dict[str | None, list[int]] = {}
    for i, c in enumerate(chunks):
        by_doc.setdefault(c.doc_id, []).append(i)
    doc_score = {
        d: sum(sorted((scores[i] for i in idxs), reverse=True)[:top_chunks_per_doc])
        for d, idxs in by_doc.items()
    }

    total_tokens = sum(c.est_tokens for c in chunks)
    chosen: set[int] = set()
    used = 0
    for d in sorted(by_doc, key=lambda d: -doc_score[d]):
        idxs = by_doc[d]
        cost = sum(chunks[i].est_tokens for i in idxs)
        if used + cost <= budget_tokens:
            chosen.update(idxs)
            used += cost
        else:
            for i in sorted(idxs, key=lambda i: -scores[i]):
                if used + chunks[i].est_tokens <= budget_tokens:
                    chosen.add(i)
                    used += chunks[i].est_tokens
        if used >= budget_tokens * 0.98:
            break

    selected = [chunks[i] for i in sorted(chosen)]
    return SelectionResult(
        selected=selected,
        scores=scores,
        budget_tokens=budget_tokens,
        total_chunks=len(chunks),
        selected_tokens=used,
        total_tokens=total_tokens,
        selector=f"{selector}+doc",
        selector_seconds=selector_seconds,
        neighbor_expansion=0,
        meta={"top_chunks_per_doc": top_chunks_per_doc},
    )
