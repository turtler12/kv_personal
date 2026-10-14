from collections import Counter

import pytest

from kvt.benchmarks.spec import load_benchmark_rows, mc_benchmark, with_doc_sampling


def _spec(per_doc):
    recs = [{"doc": f"d{d}", "q": f"question {d}-{i}", "label": 0} for d, n in enumerate(per_doc) for i in range(n)]
    return mc_benchmark("toy", dataset_id="toy", revision="0", question_key="q", choices=lambda m: [" a", " b"],
                        metadata_keys=("doc", "q", "label"), context=lambda m: f"{m['doc']}\n\n",
                        tail=lambda m: f"Question: {m['q']}\nAnswer:", load_records=lambda: recs, group_key="doc",
                        num_choices=2)


def test_docs_x_questions():
    base = _spec([12, 3, 15, 10, 20, 11, 9, 14])
    spec = with_doc_sampling(base, 4, 10)
    assert spec.name == "toy_d4q10" and spec.base == "toy" and spec.default_examples == 40
    rows = load_benchmark_rows(spec)
    per_doc = Counter(r.context for r in rows)
    assert len(rows) == 40 and len(per_doc) == 4 and set(per_doc.values()) == {10}
    # documents in the base eval's hash order, skipping those with < 10 questions
    base_order = list(dict.fromkeys(r.context for r in load_benchmark_rows(base, examples=10**6)))
    eligible = [d for d in base_order if per_doc.get(d) or d.strip() in {"d0", "d2", "d3", "d4", "d5", "d7"}]
    assert list(per_doc) == eligible[:4]
    # each document's questions = the FIRST 10 of the base eval's (selection-key) order: a subset of the base rows
    base_rows = load_benchmark_rows(base, examples=10**6)
    for d in per_doc:
        assert [r.exact_id for r in rows if r.context == d] == [r.exact_id for r in base_rows if r.context == d][:10]
    # rows are grouped document by document (one context prefill per document)
    ctx = [r.context for r in rows]
    assert all(ctx[i] == ctx[i - 1] for i in range(1, 40) if i % 10)
    # a smaller --examples is a prefix; a larger one is clamped to the design
    assert [r.exact_id for r in load_benchmark_rows(spec, examples=15)] == [r.exact_id for r in rows[:15]]
    assert len(load_benchmark_rows(spec, examples=500)) == 40


def test_too_few_documents():
    with pytest.raises(ValueError, match="only 2 documents"):
        load_benchmark_rows(with_doc_sampling(_spec([12, 3, 15, 9]), 3, 10))
