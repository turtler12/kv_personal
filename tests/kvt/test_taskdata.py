import random
from collections import Counter

import pytest

import kvt.reason_benches as RB
from kvt import taskdata as TD
from kvt.benchmarks import BENCHMARKS
from kvt.benchmarks.spec import build_row, load_benchmark_rows, mc_benchmark, register, with_letter_options
from kvt.reason import REASON_BENCHES, ReasonItem


def _recs(per_doc, salt=""):
    return [{"doc": f"Document {salt}{d} " + "body " * (d + 1), "q": f"question {salt}{d}-{i}?",
             "opts": ["red", "green", "blue", "pink"], "label": (d + i) % 4}
            for d, n in enumerate(per_doc) for i in range(n)]


def _spec(name, recs):
    return mc_benchmark(name, dataset_id="toy", revision="0", question_key="q",
                        choices=lambda m: [" " + o for o in m["opts"]], metadata_keys=("doc", "q", "opts", "label"),
                        context=lambda m: f"Paper:\n{m['doc']}\n\n", tail=lambda m: f"Question: {m['q']}\nAnswer:",
                        load_records=lambda: recs, group_key="doc", num_choices=4)


@pytest.fixture
def toy():
    recs = _recs([3, 1, 4, 2, 5])
    spec = register(_spec("toy_td", recs))
    yield spec, recs
    BENCHMARKS.pop("toy_td")


def test_build_row_equals_load_rows(toy):
    spec, recs = toy
    lspec = with_letter_options(spec)
    by_q = {r["q"]: r for r in recs}
    rows = load_benchmark_rows(lspec, examples=500)
    assert len(rows) == len(recs)
    for row in rows:
        q = row.tail.split("\n")[0][len("Question: "):]
        assert build_row(lspec, by_q[q], row.exact_id) == row


def test_training_items_have_the_eval_think_format(toy):
    """Items built by taskdata from raw records == the eval's <bench>_think items (same context/question/answer)."""
    spec, recs = toy
    ev = RB._letters_think_items("toy_td")
    tr = TD._letters_items("toy_td", recs, lambda m: "id-" + m["q"], lambda m, c: TD._h(c), "toy")
    assert len(ev) == len(tr) == len(recs)
    key = lambda it: (it.context, it.question, it.answer)  # noqa: E731
    assert sorted(map(key, ev)) == sorted(map(key, tr))
    it = tr[0]
    assert it.question.endswith(RB.THINK_INSTRUCTION) and "\nA. red\nB. green" in it.question
    assert "Answer:" not in it.question.replace('"Answer: X"', "")
    assert it.meta["doc_id"] == TD._h(it.context) and it.meta["bench"] == "toy"
    # eval items: round-robin over documents (first N items span min(N, #docs) documents)
    assert len({x.context for x in ev[:5]}) == 5


def test_letters_think_items_unchanged_format(toy):
    """The refactor kept the former inline construction byte for byte."""
    from kvt.benchmarks.spec import _ANSWER_CUE

    lspec = with_letter_options(toy[0])
    for row in load_benchmark_rows(lspec, examples=500):
        tail = row.tail[: -len(_ANSWER_CUE)] if row.tail.endswith(_ANSWER_CUE) else row.tail
        old = tail.strip() + ('\n\nThink it through, then answer with the letter of the correct option, in the '
                              'form "Answer: X".')
        assert RB.letters_think_item(row, {}).question == old


def _items(per_doc, prefix="d"):
    out = []
    for d, n in enumerate(per_doc):
        for i in range(n):
            out.append(ReasonItem(id=f"{prefix}{d:03d}-q{i:02d}", context=f"Paper:\ntext of {prefix}{d} " + "w " * d,
                                  question=f"Q{i} about {d}\n\nThink", answer="A",
                                  meta={"doc_id": f"{prefix}{d:03d}", "bench": "t"}))
    return out


def _count(text):
    return len(text.split())


def test_split_val_by_document_and_order():
    per_doc = [random.Random(d).randint(1, 9) for d in range(120)]
    items = _items(per_doc)
    rec = TD.split_items("t", items, fixed_val=None, eval_keys=set(), count_tokens=_count)
    n = sum(per_doc)
    assert len(rec["train"]) + len(rec["val"]) == n
    vdocs = {r["doc_id"] for r in rec["val"]}
    tdocs = {r["doc_id"] for r in rec["train"]}
    assert not (vdocs & tdocs)  # val chosen by document
    # every item of a val document is val
    assert Counter(r["doc_id"] for r in rec["val"]) == {d: per_doc[int(d[1:])] for d in vdocs}
    assert TD.val_target(n) <= len(rec["val"]) <= TD.VAL_MAX
    assert {d["doc_id"] for d in rec["docs"] if d["split"] == "val"} == vdocs
    # train order = Random(0) shuffle of the id-sorted list (not length-sorted, deterministic)
    ids = sorted(it.id for it in items if it.meta["doc_id"] not in vdocs)
    random.Random(0).shuffle(ids)
    assert [r["id"] for r in rec["train"]] == ids
    rec2 = TD.split_items("t", list(reversed(items)), fixed_val=None, eval_keys=set(), count_tokens=_count)
    assert rec2 == rec


def test_val_bounds():
    assert TD.val_target(10) == 4 and TD.val_target(517) == 52 and TD.val_target(5000) == 100
    # documents of 17 items: never past 100 (5 x 17 = 85; a 6th would be 102)
    v = TD.choose_val_docs({f"c{i}": 17 for i in range(400)})
    assert len(v) == 5
    v = TD.choose_val_docs({f"c{i}": 1 for i in range(19)})
    assert len(v) == 4


def test_eval_overlap_and_length_filters():
    items = _items([2, 3, 2, 4])
    ev = ReasonItem(id="e", context="Paper:\n  TEXT of d1   w \n", question="q", answer="A")  # same body as d001
    rec = TD.split_items("t", items, fixed_val=None, eval_keys=set(TD.doc_keys(ev.context)), count_tokens=_count,
                         max_tokens=7)
    assert rec["dropped_eval_overlap_docs"] == ["d001"]
    # prefill of d003 = "<|im_start|>user\nPaper:\ntext of d3 w w w\n\n" -> 8 whitespace tokens > 7 (d002: 7)
    assert rec["dropped_too_long_docs"] == ["d003"]
    kept = {r["doc_id"] for r in rec["train"] + rec["val"]}
    assert kept == {"d000", "d002"}


def test_fixed_val_and_dedupe():
    items = _items([3, 3, 3, 3, 3])
    items.append(ReasonItem(id="d000-zz", context=items[0].context, question=items[0].question, answer="B",
                            meta=dict(items[0].meta)))  # duplicate question on the same doc: dropped
    rec = TD.split_items("t", items, fixed_val=["d002", "d004"], eval_keys=set(), count_tokens=_count)
    assert {r["doc_id"] for r in rec["val"]} == {"d002", "d004"} and len(rec["val"]) == 6
    assert len(rec["train"]) == 9


def test_task_items_cap_and_documents(monkeypatch):
    items = _items([8] * 300)  # 2,400 items -> 100 val (by doc), 2,300 train -> capped at 1,280
    rec = TD.split_items("t", items, fixed_val=None, eval_keys=set(), count_tokens=_count)
    monkeypatch.setattr(TD, "_load", lambda b: rec)
    tr, va = TD.task_items("t", "train"), TD.task_items("t", "val")
    assert len(tr) == TD.TRAIN_CAP and len(va) == len(rec["val"]) <= 100
    assert [it.id for it in tr] == [r["id"] for r in rec["train"][:TD.TRAIN_CAP]]
    by_id = {it.id: it for it in items}
    for it in tr[:50] + va:  # same context / question as the candidate item; meta carries doc_id + bench + split
        assert (it.context, it.question) == (by_id[it.id].context, by_id[it.id].question)
        assert it.meta["doc_id"] == by_id[it.id].meta["doc_id"] and it.meta["bench"] == "t"
    docs = TD.task_documents("t", "train")
    assert [d for d, _ in docs] == sorted({r["doc_id"] for r in rec["train"]})  # ALL train docs, not only capped
    assert all(text == TD.prefill_text(by_id[f"{d}-q00"].context) for d, text in docs)
    assert not ({d for d, _ in docs} & {d for d, _ in TD.task_documents("t", "val")})


def test_prefill_text_is_build_ids_context_span():
    from kvt import reason as R

    class Tok:  # character tokenizer: encode(a) + encode(b) == encode(a + b)
        def encode(self, s, add_special_tokens=False):
            return [ord(c) for c in s]

    it = ReasonItem(id="x", context="  Paper:\nbody\n\n", question="Q?", answer="A")
    ids, split = R.build_ids(Tok(), it)
    assert Tok().encode(TD.prefill_text(it.context)) == ids[:split]


def test_doc_keys():
    a = TD.doc_keys("Contract:\nThe  Party\nshall not.\n\n")
    assert a == TD.doc_keys("The party shall NOT.") and a != TD.doc_keys("The party shall.")


def test_registered_benches():
    for b in ("longbench2_28k_think", "longhealth_test_think", "quality_d50q10_think", "contractnli_d50q10_think",
              "bamboo_paperqa_16k_think", "zebralogic"):
        assert b in REASON_BENCHES
    for b in TD.TASK_BENCHES:
        assert TD.EVAL_BENCH[b] in REASON_BENCHES
        for s in ("train", "val"):
            assert f"{b}_task_{s}" in REASON_BENCHES
    for b in ("longhealth_test", "longhealth_test_qonly", "longbench2_28k_qonly"):
        assert b in BENCHMARKS
