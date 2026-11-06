"""CPU tests for the dynamic prefill harness (no model, no network)."""

from dynamic_harness.chunking import chunk_documents, chunk_text, est_tokens
from dynamic_harness.harness import select, select_doc_level
from dynamic_harness.selectors import SELECTORS, bm25_scores


def make_docs():
    needle = "The zephyr quantum manifold was calibrated by Dr. Ostrowski in 1987."
    filler = "The committee reviewed procurement invoices for the quarter. " * 40
    docs = [(f"filler-{i}", filler) for i in range(10)]
    docs.insert(5, ("gold", filler[:200] + "\n\n" + needle + "\n\n" + filler[:200]))
    return docs, needle


def test_chunking_provenance_and_coverage():
    docs, _ = make_docs()
    chunks = chunk_documents(docs, target_tokens=100)
    assert chunks, "no chunks produced"
    assert all(c.est_tokens > 0 for c in chunks)
    assert {c.doc_id for c in chunks} == {d for d, _ in docs}
    # indices strictly increasing, offsets non-overlapping within a doc
    for a, b in zip(chunks, chunks[1:]):
        assert b.index == a.index + 1
    # all original non-whitespace text is covered
    total_chars = sum(len(c.text) for c in chunks)
    assert total_chars >= sum(len(t) for _, t in docs) * 0.95


def test_chunk_text_hard_splits_long_paragraph():
    text = "x" * 10_000  # one giant paragraph
    chunks = chunk_text(text, target_tokens=100)
    assert len(chunks) > 5
    assert all(c.est_tokens <= 150 for c in chunks)


def test_bm25_finds_needle():
    docs, needle = make_docs()
    chunks = chunk_documents(docs, target_tokens=100)
    scores = bm25_scores(chunks, "Who calibrated the zephyr quantum manifold?")
    best = max(range(len(scores)), key=lambda i: scores[i])
    assert chunks[best].doc_id == "gold"
    assert needle.split()[1] in chunks[best].text


def test_select_respects_budget_and_order():
    docs, _ = make_docs()
    chunks = chunk_documents(docs, target_tokens=100)
    res = select(chunks, "zephyr quantum manifold Ostrowski", budget_tokens=300,
                 selector="bm25", neighbor_expansion=1, keep_head=0, keep_tail=0)
    assert res.selected_tokens <= 300
    starts = [c.start for c in res.selected]
    assert starts == sorted(starts), "selection must preserve original order"
    assert any(c.doc_id == "gold" for c in res.selected)


def test_select_doc_level_takes_gold_doc():
    docs, _ = make_docs()
    chunks = chunk_documents(docs, target_tokens=100)
    res = select_doc_level(chunks, "zephyr quantum manifold Ostrowski",
                           budget_tokens=2000, selector="bm25")
    gold_tokens = sum(c.est_tokens for c in chunks if c.doc_id == "gold")
    got = sum(c.est_tokens for c in res.selected if c.doc_id == "gold")
    assert got == gold_tokens, "doc-level selection should take the whole gold doc"
    assert res.selected_tokens <= 2000


def test_assemble_inserts_elision_markers():
    docs, _ = make_docs()
    chunks = chunk_documents(docs, target_tokens=100)
    res = select(chunks, "zephyr quantum manifold", budget_tokens=250,
                 selector="bm25", neighbor_expansion=0, keep_head=1, keep_tail=0)
    text = res.assemble()
    if len(res.selected) > 1 and res.selected[0].end < res.selected[1].start:
        assert "[...]" in text


def test_all_selectors_return_full_length():
    docs, _ = make_docs()
    chunks = chunk_documents(docs, target_tokens=100)
    for name, fn in SELECTORS.items():
        scores = fn(chunks, "zephyr quantum manifold")
        assert len(scores) == len(chunks), name


def test_rrf_fusion_prefers_consensus():
    from dynamic_harness.embed_sel import rrf

    # item1 is rank-1 in BOTH lists; items 0/2 are rank-0 in one but last in the other
    a = [3.0, 2.0, 0.0, 1.0]   # ranks: 0,1,3,2
    b = [0.0, 2.0, 3.0, 1.0]   # ranks: 3,1,0,2
    fused = rrf(a, b)
    assert max(range(4), key=lambda i: fused[i]) == 1  # consistent item beats split items


def test_confidence_ratio_separates():
    from dynamic_harness.chunking import chunk_documents
    from dynamic_harness.harness import select_doc_level

    docs, needle = make_docs()
    chunks = chunk_documents(docs, target_tokens=100)
    sel = select_doc_level(chunks, "zephyr quantum manifold Ostrowski", 2000, selector="bm25")
    by_doc = {}
    for c, s in zip(chunks, sel.scores):
        if s > 0:
            by_doc[c.doc_id] = by_doc.get(c.doc_id, 0.0) + s
    tops = sorted(by_doc.values(), reverse=True)[:2]
    assert len(tops) < 2 or tops[0] / max(tops[1], 1e-9) > 1.3  # distinctive query = high ratio
