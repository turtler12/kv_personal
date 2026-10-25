"""fair-evals: RULER / OpenAI MRCR scorers (the reference metrics) and the stratified eval-set order."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from h_evals_util import RULES

from kvt.config.keys import result_key
from kvt.config.load import load_evals, load_model
from kvt.evals import benches
from kvt.evals.base import BenchItem, ResultRow
from kvt.evals.benches.core import Record
from kvt.evals.benches.longctx import (
    LONGCTX_PIN,
    MRCR_DIR,
    MRCR_FILES,
    RULER_CATEGORY,
    RULER_DIR,
    RULER_LENGTHS,
    RULER_SOURCES,
    MrcrBench,
    RulerBench,
    build_ruler_pin,
    mrcr_bin,
    round_robin_cells,
    ruler_set,
    ruler_tasks,
    split_ruler_input,
)
from kvt.models.chat import chat_format
from kvt.scoring.common import Reply
from kvt.scoring.mrcr import grade
from kvt.scoring.ruler import ruler_score, score


def test_ruler_metric() -> None:
    assert ruler_score("The numbers are 123 and 456.", ["123", "456", "789"], "niah_multivalue") == 2 / 3
    assert ruler_score("It is PARIS.", ["paris", "lyon"], "qa_1") == 1.0          # part: any reference
    assert ruler_score("no idea", ["paris"], "qa_2") == 0.0
    assert ruler_score("a\x00b 77", ["77"], "vt") == 1.0


def test_mrcr_grade() -> None:
    assert grade("abcHello world", "abcHello world", "abc") == 1.0
    assert grade("Hello world", "abcHello world", "abc") == 0.0                   # the prefix is required
    assert 0.0 < grade("abcHello", "abcHello world", "abc") < 1.0


def test_round_robin_and_bins() -> None:
    cells = {(k, t): [Record(id=f"{k}-{t}-{i}", fields={}) for i in range(5)] for k in (1, 2) for t in ("a", "b")}
    out = round_robin_cells(cells, "s", 3)
    assert len(out) == 12 and len({r.id.rsplit("-", 1)[0] for r in out[:4]}) == 4   # first 4 = one per cell
    assert [mrcr_bin(c) for c in (1000, 4 * 6000, 4 * 9000, 4 * 300_000, 4 * 2_000_000)] == [0, 0, 1, 6, 7]


# ---------------------------------------------- ruler_gen (RULER generated in a pair's tokenizer; eval ruler_mistral)
RULER_INPUTS = {   # RULER prepare.py ``input`` shapes (the prompt without its answer prefix), one per task family
    "niah_single_1": ("A special magic number is hidden within the following text. Make sure to memorize it. I will "
                      "quiz you about the number afterwards.\nThe grass is green.\nOne of the special magic numbers for "
                      "x-y is: 1234567.\n", "What is the special magic number for x-y mentioned in the provided text?"),
    "niah_multivalue": ("Some special magic numbers are hidden within the following text. ...\nOne of the special "
                        "magic numbers for x-y is: 1.\n", "What are all the special magic numbers for x-y mentioned in "
                        "the provided text?"),
    "vt": ("Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n VAR AB = 5\n",
           "Question: Find all variables that are assigned the value 5 in the text above."),
    "cwe": ("Below is a numbered list of words. ...\n1. a 2. b\n",
            "Question: What are the 10 most common words in the above list?"),
    "fwe": ("Read the following coded text and track the frequency of each coded word. ... abc ... abc\n",
            "Question: Do not provide any explanation. Please ignore the dots '....'. What are the three most "
            "frequently appeared words in the above coded text?"),
    "qa_2": ("Answer the question based on the given documents. Only give me the answer and do not output any other "
             "words.\n\nThe following are given documents.\n\nDocument 1:\nT\nText.\n\n",
             "Answer the question based on the given documents. Only give me the answer and do not output any other "
             "words.\n\nQuestion: Is it?"),
}


def test_split_ruler_input() -> None:
    for task, (ctx, q) in RULER_INPUTS.items():
        assert split_ruler_input(task, ctx + q) == (ctx, q), task       # qa: the LAST instruction starts the question
    with pytest.raises(ValueError, match="no question"):
        split_ruler_input("vt", "no question here")


WINDOWS = tuple(1 << k for k in range(12, 19))


def _fake_ruler_work(work: Path, n: int) -> Path:
    """A ruler_generate.sh work dir: n rows per (window, task), the generator inputs; returns a tokenizer dir."""
    for window in WINDOWS:
        for task in RULER_CATEGORY:
            fam = next((t for t in RULER_INPUTS if t.split("_")[0] == task.split("_")[0]), "niah_single_1")
            ctx, q = RULER_INPUTS[fam]
            d = work / "out" / str(window) / task
            d.mkdir(parents=True)
            d.joinpath("validation.jsonl").write_text("".join(json.dumps(
                {"index": i, "input": f"{ctx}[{window} {task} {i}]\n{q}", "outputs": [f"ans{i}", "x"],
                 "length": window - 300 + i, "answer_prefix": " Answer: the answer is"}) + "\n" for i in range(n)))
    (work / "sources").mkdir()
    for name in RULER_SOURCES:
        (work / "sources" / name).write_text(name)
    tok = work / "tok"
    tok.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (tok / name).write_text("{}")
    return tok


def test_ruler_sets() -> None:
    """ruler = the published set (no pin in its limits: every key and file unchanged); ruler_gen = the globals table."""
    assert ruler_set(RULES.bench("ruler")) == (LONGCTX_PIN, RULER_DIR, RULER_LENGTHS, "ruler-v1")
    assert RULER_LENGTHS == (4096, 8192, 16384) and RULER_DIR == "ruler/24adceac8a0e"
    assert ruler_set(RULES.bench("ruler_gen")) == ("eval-ruler-mistral", "ruler/c3f5e3b4f87f", WINDOWS,
                                                   "ruler-mistral-v1")
    with pytest.raises(ValueError, match="windows"):
        ruler_set({"pin": "p", "dir": "d", "windows": (), "salt": "s"})


def test_ruler_gen_pin_and_loader(roots: Path, tmp_path: Path) -> None:
    tok = _fake_ruler_work(tmp_path / "work", 2)
    build_ruler_pin("ruler_gen", str(tmp_path / "work"), str(tok), "org/tok", "abc", num_samples=2)
    root = roots / "data" / "eval-ruler-mistral"
    man = json.loads((root / "MANIFEST.json").read_text())
    assert len(man["files"]) == 7 + 4 and man["provenance"]["ruler"]["windows"] == list(WINDOWS)
    assert man["provenance"]["tokenizer"] == {"id": "org/tok", "revision": "abc", "files_sha256": {
        n: hashlib.sha256(b"{}").hexdigest() for n in ("tokenizer.json", "tokenizer_config.json")}}
    for f in man["files"]:
        assert hashlib.sha256((root / f["path"]).read_bytes()).hexdigest() == f["sha256"]
    assert man["cells"]["262144/qa_2"] == {"rows": 2, "ruler_length_min": 262144 - 300,
                                           "ruler_length_max": 262145 - 300}
    with pytest.raises(ValueError, match="2 rows, want 3"):                       # a short cell is refused
        build_ruler_pin("ruler_gen", str(tmp_path / "work"), str(tok), "org/tok", "abc", num_samples=3)
    with pytest.raises(ValueError, match="no generated pin"):
        build_ruler_pin("ruler", str(tmp_path / "work"), str(tok), "org/tok", "abc", num_samples=2)

    spec = load_evals().evals["ruler_mistral@off"]
    assert (spec.bench, spec.scorer, spec.n, spec.budget_first, spec.plot_split, spec.data) == (
        "ruler_gen", "ruler", 910, 128, "category", ("eval-ruler-mistral",))
    its = benches.bench("ruler_gen").items("eval", prompt=spec.prompt, rules=RULES)
    assert len(its) == 7 * 13 * 2
    first = {(it.meta["length"], it.meta["task"]) for it in its[:91]}            # round robin: one per cell first
    assert len(first) == 91 and {int(w) for w, _ in first} == set(WINDOWS)
    it = next(i for i in its if i.id == "262144-vt-1")
    assert it.context == RULER_INPUTS["vt"][0] + "[262144 vt 1]\n"
    assert it.question == RULER_INPUTS["vt"][1] + "\n\nAnswer in the form: Answer: the answer is ..."
    assert json.loads(it.gold) == ["ans1", "x"] and it.meta["max_new_tokens"] == "30"
    assert it.meta["category"] == "multi-hop tracing" and it.doc == "document:262144-vt-1"


def test_existing_longctx_keys_unchanged() -> None:
    """Result keys of the existing long-context evals = their values before ruler_mistral was added (datamix 8387ae44,
    computed on the pod with this payload; the 390 real ruler items were also compared there, unchanged). re-key:
    filter_tokenizer removed (lily-merge 2026-10-23, decision 5): the items globals section changed, so every result
    key did; recomputed on the pod. re-key: MRCR as a real multi-turn chat (decision 6d: loader v2, context template
    ""), recomputed on the pod. re-key: D29 (``per_cell`` sizes the item set and is no longer hashed,
    ``schema.BENCH_SIZE_KEYS``; before it 900698260bf565cd / 51711c509a1ed36a / 9db2298c73204acc / eecd2a7e62ea6d2e /
    dc2f5c06d2a1d7db / f97ca255f855e26d), recomputed on the pod. re-key: D50 (ruler 128 -> 2048, mrcr 1280 -> 2048; before it
    7b2da0886e038f0e / 7a75b916e1a0b1ec, mrcr 06595672936f313e / 30b7fd53214c3fce)."""
    golden = {("ruler@off", "mistral-128b"): "7ef5767fb64107e3", ("ruler@off", "qwen3-8b"): "cbf418a8efc0f37d",
              ("ruler_fp32@off", "mistral-128b"): "091b810b82a535ac",
              ("ruler_fp32@off", "qwen3-8b"): "d08b2e0620dd0be7",
              ("mrcr@off", "mistral-128b"): "e3c932d93a6d5414", ("mrcr@off", "qwen3-8b"): "3ecf14f57c325dcd"}
    evals = load_evals().evals
    for (eid, model), key in golden.items():
        spec = evals[eid]
        assert result_key(spec=spec, bench_version=benches.bench(spec.bench).version, items="eval",
                          arm={"kind": "native", "model": model}, sampling=load_model(model).sampling,
                          rules=RULES) == key, (eid, model)


# ------------------------------------------------- ruler_vt (RULER variable tracking only; thinking off + on, rulervt)
def _fake_ruler_pin(hot: Path, rows_per_task: int) -> None:
    """The published RULER layout (eval-longctx pin): per length, rows grouped by task, ``rows_per_task`` each."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    for length in RULER_LENGTHS:
        rows = [{"context": f"ctx {length} {t} {i}", "question": f" Question: {t} {i}? ",
                 "answer_prefix": " Answer: ", "answer": [f"a{i}"], "task": t, "max_new_tokens": 30}
                for t in RULER_CATEGORY for i in range(rows_per_task)]
        p = hot / "data" / LONGCTX_PIN / RULER_DIR / str(length) / "test-00000-of-00001.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), p)


def test_ruler_vt_items(roots: Path) -> None:
    """ruler_vt = ruler's vt rows only: 30 per length (90), ruler's ids / fields; its first 13 per length = ruler's vt
    items in ruler's order; ruler itself 13 tasks x 3 lengths x 13 (D29: >= 500 items; its first 390 = the old set)."""
    _fake_ruler_pin(roots, 40)
    evals = load_evals().evals
    spec, vspec = evals["ruler@off"], evals["ruler_vt@off"]
    full = RulerBench(name="ruler").items("eval", prompt=spec.prompt, rules=RULES)      # fresh instances: no cache
    vt = RulerBench(name="ruler_vt").items("eval", prompt=vspec.prompt, rules=RULES)
    assert len(full) == 507 and len({(i.meta["length"], i.meta["task"]) for i in full}) == 39
    assert len(vt) == 90 and {i.meta["task"] for i in vt} == {"vt"}
    assert {L: sum(i.meta["length"] == str(L) for i in vt) for L in RULER_LENGTHS} == {L: 30 for L in RULER_LENGTHS}
    assert [i.meta["length"] for i in vt[:3]] == [str(L) for L in RULER_LENGTHS]          # round robin over lengths
    assert len({i.id for i in vt}) == 90 and all(i.id.split("-")[1] == "vt" for i in vt)
    full_vt = [i for i in full if i.meta["task"] == "vt"]
    assert vt[:39] == full_vt                       # the overlap: same ids, texts, gold, meta and order as ruler's vt
    for i in vt:                                    # ids name the task's own row of the file
        length, _, j = i.id.split("-")
        assert i.context == f"ctx {length} vt {j}" and i.gold == json.dumps([f"a{j}"])
    assert ruler_tasks(RULES.bench("ruler")) is None and ruler_tasks(RULES.bench("ruler_gen")) is None
    assert ruler_tasks(RULES.bench("ruler_vt")) == {"vt"} and RULES.bench("ruler_vt")["per_cell"] == 30
    with pytest.raises(ValueError, match="tasks"):
        ruler_tasks({"tasks": "vt,nope"})


def test_ruler_vt_spec() -> None:
    """ruler_vt@off = ruler@off's protocol but its budget (128; ruler 1024, D50); ruler_vt@on = thinking on as
    zebralogic@on (think sampling, 4096 -> retry 8192) scored after </think>; both modes with ruler's prompt."""
    evals = load_evals().evals
    ruler, off, on = evals["ruler@off"], evals["ruler_vt@off"], evals["ruler_vt@on"]
    assert off.protocol() == {**ruler.protocol(), "budget_first": 128} and off.scorer == on.scorer == "ruler"
    assert (off.thinking, off.sampling, off.budget_first, off.budget_retry) == (False, "nothink", 128, None)
    assert (on.thinking, on.mode, on.format, on.sampling, on.budget_first, on.budget_retry, on.score_after_think) == (
        True, "generate", "chat", "think", 4096, 8192, True)
    zl = evals["zebralogic@on"]
    assert (on.sampling, on.budget_first, on.budget_retry) == (zl.sampling, zl.budget_first, zl.budget_retry)
    assert on.prompt == off.prompt == ruler.prompt and on.split == off.split == "ctx"
    assert (off.bench, off.n, on.n) == ("ruler_vt", 90, 90)
    assert on.map_dtype == off.map_dtype == ruler.map_dtype and on.seed == off.seed == ruler.seed


def test_ruler_scorer_thinking_on() -> None:
    """The ruler scorer under thinking on: the text after </think> is scored; an unclosed block, a looped or an
    out-of-budget row score 0 and are counted (one score row each)."""
    spec = load_evals().evals["ruler_vt@on"]
    model = load_model("qwen3-8b")
    reply = Reply(fmt=chat_format(model.chat, dict(model.chat_options)), thinking=True,
                  after_think=spec.score_after_think, answer_pattern=None, boxed_fallback=False)
    item = BenchItem(id="4096-vt-0", doc="d", context="c", question="q", options=(), gold=json.dumps(["XK", "YQ"]),
                     meta={"task": "vt", "length": "4096"})

    def row(rid: str, text: str, *, closed: bool, finish: str = "stop", looped: bool = False) -> ResultRow:
        return ResultRow(id=rid, doc="d", arm="a", pass_="first", pred=None, gold=None, correct=None, score=None,
                         finish=finish, looped=looped, think_closed=closed, think_tokens=0, gen_tokens=0,  # type: ignore[arg-type]
                         prompt_tokens=0, context_tokens=0, max_new=4096, text=text, gen_ids=None, option_nll=None,
                         option_mass=None, sampler=None)

    rows = [row("ok", "<think>\nmaybe ZZ\n</think>\n\nAnswer: XK YQ<|im_end|>", closed=True),
            row("think_only", "<think>\nXK YQ\n</think>\n\nAnswer: XK<|im_end|>", closed=True),
            row("unclosed", "<think>\nXK YQ", closed=False),
            row("loop", "<think>\nXK YQ XK YQ", closed=False, finish="length", looped=True),
            row("oob", "<think>\nXK YQ", closed=False, finish="length")]
    out = {s.id: s for s in score(rows, {r.id: item for r in rows}, harness=None, reply=reply)}
    assert len(out) == 5
    assert out["ok"].score == 1.0 and out["ok"].correct
    assert out["think_only"].score == 0.5                        # YQ inside the think block does not count
    assert [out[k].score for k in ("unclosed", "loop", "oob")] == [0.0, 0.0, 0.0]
    assert [out[k].detail["kind"] for k in ("ok", "unclosed", "loop", "oob")] == ["ok", "ok", "looped", "out_of_budget"]


# ------------------------------------------------------------------ MRCR as a real multi-turn chat (decision 6d)
MRCR_MSGS = [{"role": "user", "content": "Here are some examples:\n\nUser: a\nAssistant: b\n"},
             {"role": "user", "content": "write a poem about tea"},
             {"role": "assistant", "content": "Tea, warm and kind,  \n"},
             {"role": "user", "content": "write a poem about rain"}, {"role": "assistant", "content": "Rain falls."},
             {"role": "user", "content": "Prepend xY12 to the 1st (1 indexed) poem about rain. "}]


def _fake_mrcr_pin(hot: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    for f in MRCR_FILES:
        k = int(f.split("needle")[0])
        rows = [{"n_needles": k, "n_chars": 1000 + i, "random_string_to_prepend": "xY12", "desired_msg_index": 4,
                 "total_messages": len(MRCR_MSGS), "prompt": json.dumps(MRCR_MSGS[:-1] + [
                     {"role": "user", "content": MRCR_MSGS[-1]["content"] + f"#{f}-{i}"}]),
                 "answer": "xY12Rain falls."} for i in range(3)]
        p = hot / "data" / LONGCTX_PIN / MRCR_DIR / f
        p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), p)


@pytest.mark.parametrize("model", ["qwen3-8b", "mistral-128b"])
def test_mrcr_is_a_real_multi_turn_chat(roots: Path, model: str) -> None:
    """MRCR items carry the prior messages as a chat history: the prompt ids == the receiver tokenizer's
    ``apply_chat_template`` of (history + the ask) with thinking off; ``context_len`` = the history's tokens (the
    mapped piece), the ask + assistant opening native; qonly = the ask alone; the per-pair window counts the same ids;
    an API backend gets the real turns."""
    from h_evals_util import tokenizer

    from kvt.evals.lengths import item_length
    from kvt.evals.protocol import build_prompt
    from kvt.models import chat

    _fake_mrcr_pin(roots)
    spec = load_evals().evals["mrcr@off"]
    assert spec.prompt.context == "" and MrcrBench(name="mrcr").version == "v2"
    its = MrcrBench(name="mrcr").items("eval", prompt=spec.prompt, rules=RULES)
    assert len(its) == 18 and all(it.context == "" and len(it.history) == 5 for it in its)
    it = its[0]
    assert it.question.startswith("Prepend xY12 to the 1st") and it.question == it.question.strip()
    assert [m.role for m in it.history] == ["user", "user", "assistant", "user", "assistant"]
    tok, m = tokenizer(model), load_model(model)
    p = build_prompt(spec, it, m, tok, qonly=False)
    msgs = [*(dict(x.as_api()) for x in it.history), {"role": "user", "content": it.question}]
    kw = {"enable_thinking": False} if model == "qwen3-8b" else {"reasoning_effort": "none"}
    sys_ = [{"role": "system", "content": ""}] if model == "mistral-128b" else []
    want = tok.apply_chat_template(sys_ + msgs, tokenize=True, add_generation_prompt=True, **kw)
    want = list(want["input_ids"] if hasattr(want, "keys") else want)
    assert list(p.ids) == want and not p.thinking
    fmt = chat.for_spec(m)
    assert list(p.ids[: p.context_len]) == chat.encode(tok, fmt.render(it.history, thinking=False, then_user=True))
    assert list(p.ids[p.context_len:]) == chat.encode(tok, fmt.user_open + it.question + fmt.assistant_open(False))
    assert p.messages == tuple(msgs)
    q = build_prompt(spec, it, m, tok, qonly=True)
    assert q.context_len == 0 and list(q.ids) == chat.prompt_ids(fmt, tok, first="", rest=it.question,
                                                                  thinking=False)[0]
    assert q.messages == ({"role": "user", "content": it.question},)
    n = item_length(spec, p)
    assert n.context == p.context_len and n.prompt == len(p.ids)
