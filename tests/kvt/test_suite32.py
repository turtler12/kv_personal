"""8B->32B suite loaders (instructions/1014_8b32b_suite.md): LogiQA 2.0 (``logiqa2``, ``_qonly``, ``_think``, task pool)
and GSM-Infinite 16k (``gsminf16k_op<N>`` eval / pool split, answer extraction). CPU only, synthetic data in the real
raw formats; the data-dependent checks on the real files run on the pod (tools in the spec)."""

import json

import pytest

import kvt.reason_benches as RB
from kvt import taskdata as TD
from kvt.benchmarks import BENCHMARKS, load_benchmark_rows
from kvt.benchmarks import logiqa2 as LQ
from kvt.benchmarks.qonly import PLACEHOLDER
from kvt.benchmarks.spec import with_letter_options
from kvt.reason import REASON_BENCHES, ReasonItem, build_ids, final_part


# ------------------------------------------------------------------------------------------------ LogiQA 2.0
REAL_LINE = ('{"id": 2920, "answer": 3, "text": "One seminar had 18 participants. It is known that :(1) At least 5 young '
             'teachers are female; (2) At least 6 female teachers are over middle age; (3) At least seven young women '
             'are teachers;", "question": "According to the above information, which of the following can be '
             'concluded about the participants?", "options": ["Some young teachers are not women", "Some young women '
             'are not teachers", "There are at least 11 young teachers", "There are at least 13 female teachers"], '
             '"type": {"Sufficient Conditional Reasoning": true, "Conjunctive Reasoning": true}}')


def _raw(n_passages, salt, multi=()):
    """Raw LogiQA lines: one question per passage, plus a second question on the passages in ``multi``."""
    lines = []
    for p in range(n_passages):
        for q in range(2 if p in multi else 1):
            lines.append(json.dumps({"id": 100 + p, "answer": (p + q) % 4, "text": f"Passage {salt}{p}: all  cats are {p}.",
                                     "question": f"Which follows {q}?", "options": [f"o{p}a", f"o{p}b", f"o{p}c", f"o{p}d"],
                                     "type": {"Categorical Reasoning": True, "Disjunctive Reasoning": False}}))
    return "\n".join(lines) + "\n"


@pytest.fixture
def lq(monkeypatch):
    data = {"test": tuple(LQ.parse_lines(_raw(620, "T", multi=range(0, 40)), "test")),
            "train": tuple(LQ.parse_lines(_raw(300, "R"), "train"))}
    monkeypatch.setattr(LQ, "records", lambda split: data[split])
    return data


def test_logiqa_record_parse():
    r = LQ.parse_lines(REAL_LINE + "\n\n", "test")
    assert len(r) == 1
    r = r[0]
    assert r["id"] == "logiqa2-test-00000-2920" and r["label"] == 3 and len(r["options"]) == 4
    assert r["passage"].startswith("One seminar had 18") and r["question"].startswith("According to the above")
    assert r["types"] == "Conjunctive Reasoning|Sufficient Conditional Reasoning"
    assert r["doc"] == LQ.passage_key("one  seminar had 18" + r["passage"][len("One seminar had 18"):])  # spacing/case
    bad = json.loads(REAL_LINE)
    bad["options"] = bad["options"][:3]
    with pytest.raises(ValueError):
        LQ.record(bad, "test", 0)


def test_logiqa_eval_selection(lq):
    spec = with_letter_options(BENCHMARKS["logiqa2"])
    rows = load_benchmark_rows(spec, examples=500)
    assert len(rows) == LQ.EVAL_PASSAGES == 500
    assert len({r.context for r in rows}) == 500  # 500 passages x 1 question
    assert len({r.exact_id for r in rows}) == 500
    assert rows == load_benchmark_rows(spec, examples=500)  # deterministic
    assert load_benchmark_rows(spec, examples=100) == rows[:100]  # a prefix
    # the exact ids carry the dataset, split, row index and record id (pinned file -> stable ids)
    assert all(r.exact_id.startswith("datatune/LogiQA2.0:test:") and ":logiqa2-test-" in r.exact_id for r in rows)
    # the full test bench keeps every question
    assert len(load_benchmark_rows(with_letter_options(BENCHMARKS["logiqa2_test"]), examples=2000)) == 660


def test_logiqa_prompts(lq):
    spec = with_letter_options(BENCHMARKS["logiqa2"])
    row = load_benchmark_rows(spec, examples=1)[0]
    m = next(r for r in lq["test"] if f"Passage:\n{r['passage']}\n\n" == row.context)
    assert row.context == f"Passage:\n{m['passage']}\n\n"
    assert row.tail == (f"Question: {m['question']}\nA. {m['options'][0]}\nB. {m['options'][1]}\nC. {m['options'][2]}"
                        f"\nD. {m['options'][3]}\nAnswer:")
    assert row.prompt == row.context + row.tail and row.choices == [" A", " B", " C", " D"] and row.label == m["label"]
    q = load_benchmark_rows(with_letter_options(BENCHMARKS["logiqa2_qonly"]), examples=500)
    rows = load_benchmark_rows(spec, examples=500)
    assert [r.exact_id for r in q] == [r.exact_id for r in rows]  # same rows, same ids
    assert all(a.context == PLACEHOLDER and a.tail == b.tail for a, b in zip(q, rows))
    # thinking on: the same 500 rows / ids / gold, tail cue replaced by the instruction
    items = REASON_BENCHES["logiqa2_think"].load()
    assert [it.id for it in items] == [r.exact_id for r in rows]  # one question per passage: round-robin = order
    it = items[0]
    assert it.context == row.context and it.answer == "ABCD"[row.label]
    assert it.question == row.tail[: -len("\nAnswer:")] + RB.THINK_INSTRUCTION

    class Tok:
        def encode(self, s, add_special_tokens=False):
            return [ord(c) for c in s]

    ids, split = build_ids(Tok(), it)
    text = "".join(map(chr, ids))
    assert text == ("<|im_start|>user\nPassage:\n" + m["passage"] + "\n\n" + it.question
                    + "<|im_end|>\n<|im_start|>assistant\n")
    assert text[:split] == "<|im_start|>user\nPassage:\n" + m["passage"] + "\n\n"


def test_logiqa_letter_extraction():
    ex = REASON_BENCHES["logiqa2_think"].extract
    assert ex(final_part("<think>maybe A</think>\n\nAnswer: C")) == "C"
    assert ex("**Answer:** (b)") == "B" and ex("\\boxed{\\text{D}}") == "D" and ex("I think it is B") is None


def test_logiqa_task_pool_disjoint(lq, monkeypatch):
    # three train passages repeat eval passages (one verbatim, one with other spacing/case) -> dropped
    ev_rows = load_benchmark_rows(with_letter_options(BENCHMARKS["logiqa2"]), examples=500)
    ev_passages = [r.context[len("Passage:\n"):].strip() for r in ev_rows[:3]]
    train = list(lq["train"])
    extra = [dict(train[0], id="logiqa2-train-99990-1", passage=ev_passages[0]),
             dict(train[1], id="logiqa2-train-99991-1", passage="  " + ev_passages[1].upper().replace(" ", "   ")),
             dict(train[2], id="logiqa2-train-99992-1", passage=ev_passages[2])]
    lq["train"] = tuple(train + extra)
    items, fixed = TD._logiqa2()
    assert fixed is None and len(items) == 303
    assert all(it.question.endswith(RB.THINK_INSTRUCTION) and it.context.startswith("Passage:\n") for it in items)
    ekeys = TD.eval_doc_keys("logiqa2")
    rec = TD.split_items("logiqa2", items, fixed_val=None, eval_keys=ekeys, count_tokens=lambda t: len(t.split()))
    assert len(rec["dropped_eval_overlap_docs"]) == 3
    tr, va = {r["doc_id"] for r in rec["train"]}, {r["doc_id"] for r in rec["val"]}
    assert not tr & va and len(rec["val"]) == TD.val_target(300) and len(rec["train"]) == 300 - len(rec["val"])
    ctx = {d["doc_id"]: d["context"] for d in rec["docs"]}
    assert not any(set(TD.doc_keys(ctx[d])) & ekeys for d in tr | va)


# ------------------------------------------------------------------------------------------------ GSM-Infinite
_INS = ("Answer the questions below. Note: the total number of adult animals in one location refers to sum of all types "
        "of adult animals ever mentioned. Final answer needs to be presented in the format 'Answer: xxx', where xxx is "
        "the number you calculated.")


def _gsm_row(i, op=8, gold=True):
    prob = f"The number of adult owl in Zoo{i} equals 3. The number of adult crow in Zoo{i} equals {i} more than owl. "
    return {"problem": prob, "question": f"How many adult crow does Zoo{i} have?",
            "solution": f"Define adult owl in Zoo{i} as R; so R = 3. Define adult crow as E; so E = {i} + 3 = {i + 3}. "
                        + (f"Answer: {i + 3}." if gold else "Done."),
            "op": op, "id": i % 7, "template": "crazy_zootopia", "mode": "normalforward", "length": "16k", "d": 2,
            "messages": [{"role": "system", "content": "You are a helpful assistant"},
                         {"role": "user", "content": _INS},
                         {"role": "user", "content": f"Problem: {prob} Question: How many adult crow does Zoo{i} "
                                                     "have? Solution: "}]}


def test_gsminf_item_format():
    it = RB.gsminf_item(_gsm_row(5), 8, 17)
    assert it.id == "op8-17" and it.answer == 8
    assert it.context == _INS + "\n\nProblem: " + _gsm_row(5)["problem"].rstrip()
    assert it.question == "Question: How many adult crow does Zoo5 have?\nPresent the final answer as 'Answer: xxx'."
    assert it.meta == {"template": "crazy_zootopia", "mode": "normalforward"}
    assert RB.gsminf_item(_gsm_row(5, gold=False), 8, 0) is None


def test_gsminf_eval_pool_split(monkeypatch):
    rows = [_gsm_row(i) for i in range(1000)] + [_gsm_row(1000, gold=False)]
    monkeypatch.setattr(RB, "_parquet", lambda repo, rev, path: rows if path == "data/ops_8-00000-of-00001.parquet"
                        else pytest.fail(path))
    RB._gsminf_items.cache_clear()
    try:
        ev = REASON_BENCHES["gsminf16k_op8"].load()
        pool = RB.gsminf_pool(8)
        assert len(ev) == RB.GSMINF_EVAL_N == 400 and len(pool) == 600  # the no-gold row is dropped
        assert not {it.id for it in ev} & {it.id for it in pool}
        assert not {it.context for it in ev} & {it.context for it in pool}
        assert [it.id for it in ev] == [it.id for it in REASON_BENCHES["gsminf16k_op8"].load()]  # deterministic
        order = sorted(ev + pool, key=lambda it: RB._order(it.id, "gsminf"))
        assert [it.id for it in order[:400]] == [it.id for it in ev]  # eval = the first 400 of the hash order
        items, fixed = TD.CANDIDATES["gsminf16k_op8"]()
        assert fixed is None and [it.id for it in items] == [it.id for it in pool]
        assert all(it.meta == {"doc_id": f"gsminf-{it.id}", "bench": "gsminf16k_op8"} for it in items)
        rec = TD.split_items("gsminf16k_op8", items, fixed_val=None,
                             eval_keys=frozenset(k for it in ev for k in TD.doc_keys(it.context)),
                             count_tokens=lambda t: len(t.split()))
        assert rec["dropped_eval_overlap_docs"] == [] and len(rec["val"]) == 60 and len(rec["train"]) == 540
    finally:
        RB._gsminf_items.cache_clear()


@pytest.mark.parametrize("text,want", [
    ("<think>so 7</think>\n\nThe crow count is 11.\nAnswer: 11", 11),
    ("**Answer:** 11", 11), ("**Answer: 11**", 11), ("answer: 1,234.", 1234), ("Final Answer: $42$", 42),
    ("Answer: \\boxed{5}", 5), ("\\boxed{17}", 17), ("\\boxed{\\text{17}}", 17), ("Answer: -3", -3),
    ("Answer: 2\nWait, recheck.\nAnswer: 9", 9), ("Answer: 3.5", None), ("The answer is 11", None),
    ("Answer: xxx", None), ("no number here", None), ("Answer: 11, since E = 8 + 3", 11),
])
def test_gsminf_extraction(text, want):
    bench = REASON_BENCHES["gsminf16k_op8"]
    assert bench.extract(final_part(text)) == want


def test_gsminf_check_exact():
    bench = REASON_BENCHES["gsminf16k_op12"]
    it = ReasonItem(id="x", context="c", question="q", answer=11)
    assert bench.check(11, it) and not bench.check(12, it) and not bench.check(None, it)


def test_registered():
    for op in RB.GSMINF_OPS:
        assert f"gsminf16k_op{op}" in REASON_BENCHES
    assert RB.GSMINF_OPS == tuple(range(2, 31))
    for b in ("logiqa2", "logiqa2_qonly", "logiqa2_test"):
        assert b in BENCHMARKS
    assert "logiqa2_think" in REASON_BENCHES
    for b in ("logiqa2", *(f"gsminf16k_op{op}" for op in TD.GSMINF_TASK_OPS)):
        assert b in TD.TASK_BENCHES and TD.EVAL_BENCH[b] in REASON_BENCHES and b in TD.CANDIDATES
        assert f"{b}_task_train" in REASON_BENCHES and f"{b}_task_val" in REASON_BENCHES
