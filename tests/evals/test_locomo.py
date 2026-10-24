"""LoCoMo (user 2026-10-24): the official scorer, the loader (conversation -> real chat turns, official question texts),
the multi-turn render in each template (Qwen3, Gemma 4, Mistral), the D29 walk, the pin builder and a pipeline plan
with ``evals = ["locomo"]``.

The real-data checks (category counts, every conversation within a 32k Qwen3 window) run when ``KVT_LOCOMO_JSON``
names the pinned ``locomo10.json`` (the pod: ``/root/kvt/data/eval-locomo-v1/locomo/3eb6f2c585f5/locomo10.json``)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest
from h_evals_util import RULES

from kvt.config.load import load_evals, load_model
from kvt.evals.base import BenchItem, ResultRow
from kvt.evals.benches.core import Record
from kvt.evals.benches.locomo import CATEGORY, LOCOMO_FILE, LOCOMO_PIN, LocomoBench, build_pin, subset_order
from kvt.models.chat import chat_format
from kvt.scoring.common import Reply
from kvt.scoring.locomo import locomo_score, official_answer, score

# (reply, category, gold, options, post-processed answer, score) computed by the OFFICIAL code on the pod:
# task_eval/evaluation.py eval_question_answering @ 3eb6f2c5 (bert_score stubbed) after the verbatim
# hf_llm_utils.get_hf_answers post-processing, nltk 3.10.3.
OFFICIAL = [
    ["7 May 2023", 2, "7 May 2023", None, "7 may 2023", 1.0],
    ["The answer is: on 7 May, 2023.", 2, "7 May 2023", None, "the answer is: on 7 may, 2023.", 0.6666666666666666],
    ["Answer: Adoption agencies\nThey said so.", 1, "Adoption agencies", None, "adoption agencies", 1.0],
    ["Psychology, counseling", 1, "Psychology, counseling certification", None, "psychology, counseling",
     0.8333333333333333],
    ["counseling", 1, "Psychology, counseling certification", None, "counseling", 0.3333333333333333],
    ["Likely no", 3, "Likely no; she would not", None, "likely no", 1.0],
    ["Yes, since she collects classic children's books", 3, "Yes, since she collects classic children's books", None,
     "yes, since she collects classic children's books", 1.0],
    ["mental health awareness", 4, "mental health", None, "mental health awareness", 0.8],
    ["She was running and running", 4, "by carving out some me-time each day for activities like running", None,
     "she was running and running", 0.13333333333333333],
    ["(a)", 5, None, {"a": "No information available", "b": "self-care is important"}, "No information available", 1.0],
    ["(b) self-care is important", 5, None, {"a": "No information available", "b": "self-care is important"},
     "self-care is important", 0.0],
    ["No information available", 5, None, {"a": "No information available", "b": "self-care is important"},
     "self-care is important", 0.0],
    ["No information available", 5, None, {"a": "self-care is important", "b": "No information available"},
     "No information available", 1.0],
    ["", 4, "mental health", None, "", 0.0],
    ['The \\"pizza\\" (b) place', 4, "pizza place", None, "the 'pizza'  place", 1.0],
    ["Paris and the Louvre", 4, "the Louvre, Paris", None, "paris and the louvre", 1.0],
    ["3", 4, 3, None, "3", 1.0],
]


@pytest.mark.parametrize("case", OFFICIAL, ids=[f"{i}" for i in range(len(OFFICIAL))])
def test_scorer_matches_the_official_code(case: list) -> None:  # type: ignore[type-arg]
    reply, cat, gold, opts, want_answer, want = case
    options = {"option_a": opts["a"], "option_b": opts["b"]} if opts else {}
    answer = official_answer(reply, str(cat), options)
    assert answer == want_answer
    assert locomo_score(answer, "No information available" if gold is None else str(gold), str(cat)) \
        == pytest.approx(want, abs=1e-12)


def _row(rid: str, text: str, *, finish: str = "stop", looped: bool = False) -> ResultRow:
    return ResultRow(id=rid, doc="d", arm="a", pass_="first", pred=None, gold=None, correct=None, score=None,
                     finish=finish, looped=looped, think_closed=False, think_tokens=0, gen_tokens=0,  # type: ignore[arg-type]
                     prompt_tokens=0, context_tokens=0, max_new=50, text=text, gen_ids=None, option_nll=None,
                     option_mass=None, sampler=None)


def test_score_rows() -> None:
    """Rows: the reply after the stop strings, looped = 0, out of budget graded on its text (official)."""
    m = load_model("qwen3-8b")
    reply = Reply(fmt=chat_format(m.chat, dict(m.chat_options)), thinking=False, after_think=False,
                  answer_pattern=None, boxed_fallback=False)
    it = BenchItem(id="c-0", doc="d", context="", question="q", options=(), gold="mental health",
                   meta={"cat": "4", "category": "single-hop"})
    rows = [_row("ok", "Mental health.<|im_end|>"), _row("loop", "mental health mental", looped=True),
            _row("oob", "mental health and so on and", finish="length")]
    out = {s.id: s for s in score(rows, dict.fromkeys(("ok", "loop", "oob"), it), harness=None, reply=reply)}
    assert out["ok"].score == 1.0 and out["ok"].correct and out["ok"].detail["answer"] == "mental health."
    assert out["loop"].score == 0.0 and out["loop"].detail["kind"] == "looped"
    assert 0 < out["oob"].score < 1 and out["oob"].detail["finish"] == "length"


# ------------------------------------------------------------------------------------------------- the loader
def _turn(spk: str, dia: str, text: str, **kw: object) -> dict[str, object]:
    return {"speaker": spk, "dia_id": dia, "text": text, **kw}


FAKE = [
    {"sample_id": "conv-x", "conversation": {   # opens with speaker_b; Bo ends s1 and opens s2; ends with Bo (dropped)
        "speaker_a": "Ann", "speaker_b": "Bo",
        "session_1_date_time": "1:00 pm on 1 May, 2023",
        "session_1": [_turn("Bo", "D1:1", "Hi Ann!"), _turn("Ann", "D1:2", "Hi Bo, look.", blip_caption="a dog",
                                                            img_url=["u"]), _turn("Bo", "D1:3", "Cute!")],
        "session_2_date_time": "2:00 pm on 9 May, 2023",
        "session_2": [_turn("Bo", "D2:1", "Back again."), _turn("Ann", "D2:2", "Yes, I ran 5k."),
                      _turn("Bo", "D2:3", "Bye!")]},
     "qa": [{"question": "What did Ann share?", "answer": "a photo of a dog", "evidence": ["D1:2"], "category": 4},
            {"question": "When did Ann run?", "answer": "9 May 2023", "evidence": ["D2:2"], "category": 2},
            {"question": "What did Bo adopt?", "adversarial_answer": "a cat", "evidence": ["D1:3"], "category": 5},
            {"question": "How far, and when?", "answer": 5, "evidence": ["D2:2"], "category": 1},
            {"question": "Would Ann like dogs?", "answer": "Yes; she shares one", "evidence": [], "category": 3}],
     "event_summary": {}, "observation": {}, "session_summary": {}},
    {"sample_id": "conv-y", "conversation": {
        "speaker_a": "Cy", "speaker_b": "Di", "session_1_date_time": "9:00 am on 2 June, 2023",
        "session_1": [_turn("Cy", "D1:1", "Long " * 400), _turn("Di", "D1:2", "Ok.")]},
     "qa": [{"question": "What did Cy say?", "answer": "long", "evidence": ["D1:1"], "category": 4}],
     "event_summary": {}, "observation": {}, "session_summary": {}},
]


def _fake_pin(hot: Path, data: list | None = None) -> None:  # type: ignore[type-arg]
    p = hot / "data" / LOCOMO_PIN / LOCOMO_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(FAKE if data is None else data))


def _items(hot: Path) -> list[BenchItem]:
    spec = load_evals().evals["locomo@off"]
    return list(LocomoBench(name="locomo").items("eval", prompt=spec.prompt, rules=RULES))


def test_loader_renders_the_conversation_as_chat_turns(roots: Path) -> None:
    _fake_pin(roots)
    order = _items(roots)
    # subset order: conversations round-robin (conv-x's 1st, conv-y's only, then the rest of conv-x)
    assert order[1].id == "conv-y-0" and sorted(i.id for i in order) == [*(f"conv-x-{j}" for j in range(5)), "conv-y-0"]
    by_id = {i.id: i for i in order}
    its = [by_id[f"conv-x-{j}"] for j in range(5)] + [by_id["conv-y-0"]]
    h = its[0].history
    assert [(m.role, m.content) for m in h] == [
        ("user", "[1:00 pm on 1 May, 2023] Hi Ann!"),                     # the first speaker (Bo = speaker_b) = user
        ("assistant", "Hi Bo, look. [shares a photo: a dog]"),
        ("user", "Cute!\n\n[2:00 pm on 9 May, 2023] Back again."),        # Bo ends s1 and opens s2: one message
        ("assistant", "Yes, I ran 5k.")]                                  # Bo's trailing "Bye!" is left out
    assert all(i.history == h and i.context == "" and i.doc == "document:conv-x" for i in its[:5])
    pre = ("Based on the above conversations, write a short answer for the following question in a few words. Do not "
           "write complete and lengthy sentences. Answer with exact words from the conversations whenever possible."
           "\n\nQuestion: ")
    assert its[0].question == pre + "What did Ann share?"
    assert its[1].question == pre + "When did Ann run? Use DATE of CONVERSATION to answer with an approximate date."
    a, b = its[2].meta["option_a"], its[2].meta["option_b"]
    assert {a, b} == {"No information available", "a cat"} and its[2].gold == "No information available"
    assert its[2].question == pre + f"What did Bo adopt? (a) {a} (b) {b}. Select the correct answer by writing (a) or (b)."
    first = int(hashlib.sha256(b"locomo-v1\0conv-x-2").hexdigest()[0], 16) % 2 == 0
    assert (a == "No information available") == first                  # salted, deterministic order
    assert its[3].gold == "5" and its[4].gold == "Yes; she shares one"
    assert [i.meta["category"] for i in its] == ["single-hop", "temporal", "adversarial", "multi-hop", "open-domain",
                                                "single-hop"]
    assert its[0].meta["evidence"] == "D1:2" and its[0].meta["conv"] == "conv-x"
    assert [(m.role, m.content) for m in its[5].history] == [("user", "[9:00 am on 2 June, 2023] " + "Long " * 400),
                                                             ("assistant", "Ok.")]


def test_loader_refuses_evidence_on_a_left_out_turn(roots: Path) -> None:
    bad = json.loads(json.dumps(FAKE))
    bad[0]["qa"][0]["evidence"] = ["D2:3"]
    _fake_pin(roots, bad)
    with pytest.raises(ValueError, match="left-out trailing turn"):
        _items(roots)


# --------------------------------------------------------------- the render in each template + D29 walk
MODELS = {"qwen3-8b": {"enable_thinking": False}, "gemma-4-31b": {"enable_thinking": False},
          "mistral-128b": {"reasoning_effort": "none"}}


@pytest.mark.parametrize("model", sorted(MODELS))
def test_prompt_is_the_templates_multi_turn_render(roots: Path, model: str) -> None:
    """build_prompt ids == the tokenizer's own chat template over (history + the question as a new user turn);
    context_len = the history (mapped), the final user turn + assistant opening native; qonly = the question alone."""
    from h_evals_util import tokenizer

    from kvt.evals.protocol import build_prompt
    from kvt.models import chat

    _fake_pin(roots)
    spec = load_evals().evals["locomo@off"]
    it = _items(roots)[2]
    tok, m = tokenizer(model), load_model(model)
    p = build_prompt(spec, it, m, tok, qonly=False)
    msgs = [*(dict(x.as_api()) for x in it.history), {"role": "user", "content": it.question}]
    sys_ = [{"role": "system", "content": ""}] if model == "mistral-128b" else []
    text = tok.apply_chat_template(sys_ + msgs, tokenize=False, add_generation_prompt=True, **MODELS[model])
    assert list(p.ids) == chat.encode(tok, text) and not p.thinking
    fmt = chat.for_spec(m)
    assert list(p.ids[: p.context_len]) == chat.encode(tok, fmt.render(it.history, thinking=False, then_user=True))
    assert list(p.ids[p.context_len:]) == chat.encode(tok, fmt.user_open + it.question + fmt.assistant_open(False))
    assert p.messages == tuple(msgs)
    chat.check_plain(tok, chat.message_texts(it.history), "locomo history")
    q = build_prompt(spec, it, m, tok, qonly=True)
    assert q.context_len == 0 and q.messages == ({"role": "user", "content": it.question},)


def test_d29_walk_skips_conversations_beyond_the_window(roots: Path) -> None:
    """Canonical order (conversation, then QA order); items beyond the pair window are skipped and counted."""
    from h_evals_util import tokenizer

    from kvt.evals.lengths import item_lengths, pair_walk

    data = [FAKE[1], FAKE[0]]                       # the long conversation first
    _fake_pin(roots, data)
    spec = load_evals().evals["locomo@off"]
    its = _items(roots)
    assert its[0].id == "conv-y-0" and sorted(i.id for i in its[1:]) == [f"conv-x-{j}" for j in range(5)]
    lens = item_lengths(spec, its, load_model("qwen3-8b"), tokenizer("qwen3-8b"), bench_version="v1")
    short = max(lens[f"conv-x-{j}"].need for j in range(5))
    assert lens["conv-y-0"].need > short and all(lens[i.id].need == lens[i.id].prompt + 50 for i in its)
    kept, skipped = pair_walk([i.id for i in its], 3, short, [lens, lens])
    assert (kept, skipped) == ([i.id for i in its[1:4]], 1)
    assert pair_walk([i.id for i in its], 10, short - 1_000_000, [lens])[0] == []   # ran out: fewer than n


def test_build_pin(roots: Path, tmp_path: Path) -> None:
    src = tmp_path / "locomo10.json"
    src.write_text("[]")
    with pytest.raises(ValueError, match="sha256"):
        build_pin(str(src))
    real = os.environ.get("KVT_LOCOMO_JSON")
    if not real:
        pytest.skip("KVT_LOCOMO_JSON not set (the pinned locomo10.json)")
    build_pin(real)
    man = json.loads((roots / "data" / LOCOMO_PIN / "MANIFEST.json").read_text())
    assert man["files"][0]["path"] == LOCOMO_FILE and man["qa"] == 1986 and man["conversations"] == 10
    with pytest.raises(FileExistsError):
        build_pin(real)


# ----------------------------------------------------------------------------------- the real pinned file
@pytest.fixture
def real_pin(roots: Path) -> Path:
    real = os.environ.get("KVT_LOCOMO_JSON")
    if not real:
        pytest.skip("KVT_LOCOMO_JSON not set (the pinned locomo10.json)")
    p = roots / "data" / LOCOMO_PIN / LOCOMO_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(real, p)
    return roots


def test_real_set(real_pin: Path) -> None:
    from collections import Counter

    its = _items(real_pin)
    assert len(its) == load_evals().evals["locomo@off"].n == 1986
    assert Counter(i.meta["category"] for i in its) == {"multi-hop": 282, "temporal": 321, "open-domain": 96,
                                                       "single-hop": 841, "adversarial": 446}
    assert set(CATEGORY.values()) == {i.meta["category"] for i in its}
    convs = list(dict.fromkeys(i.meta["conv"] for i in its))
    assert len(convs) == 10 and convs[0] == "conv-26"
    head = its[:100]                                 # the subset order: 10 per conversation in the first 100
    assert Counter(i.meta["conv"] for i in head) == dict.fromkeys(convs, 10)
    for c in convs:                                  # every QA once; its first 10 in the conversation's category mix
        mine = [i for i in its if i.meta["conv"] == c]
        assert sorted(int(i.meta["qa"]) for i in mine) == list(range(len(mine)))
        mix = Counter(i.meta["cat"] for i in mine)
        for cat, k in Counter(i.meta["cat"] for i in mine[:10]).items():
            assert abs(k - 10 * mix[cat] / len(mine)) < 1.0 + 1e-9
    for i in its:
        h = i.history
        assert h[0].role == "user" and h[-1].role == "assistant"
        assert all(a.role != b.role for a, b in zip(h, h[1:], strict=False))
    adv = [i for i in its if i.meta["cat"] == "5"]
    assert 150 < sum(i.meta["option_a"] == "No information available" for i in adv) < 296


def test_real_set_fits_a_qwen3_window(real_pin: Path) -> None:
    """Every item (prompt + 50) within Qwen3's 32,768 window: the D29 walk answers the first 500 in order."""
    from collections import Counter

    from h_evals_util import tokenizer

    from kvt.evals.lengths import item_lengths, pair_walk

    spec = load_evals().evals["locomo@off"]
    its = _items(real_pin)
    m = load_model("qwen3-8b")
    lens = item_lengths(spec, its, m, tokenizer("qwen3-8b"), bench_version="v1")
    need = {c: max(lens[i.id].need for i in its if i.meta["conv"] == c) for c in dict.fromkeys(
        i.meta["conv"] for i in its)}
    fit = Counter(i.meta["category"] for i in its if lens[i.id].need <= m.context_max)
    print("qwen3 max need per conversation:", need, "items within 32k by category:", dict(fit))
    assert max(need.values()) <= m.context_max and sum(fit.values()) == len(its)
    kept, skipped = pair_walk([i.id for i in its], RULES.runner.full_n, m.context_max, [lens, lens])
    assert skipped == 0 and kept == [i.id for i in its[:500]]


# ------------------------------------------------------------------------------------- a pipeline plan
def test_ladder_plans_with_locomo(monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.models.placement import Gpus
    from kvt.pipeline.dag import load_context, plan

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    ctx = load_context(Path(__file__).resolve().parents[2] / "configs" / "pipelines" / "ladder-qwen1.7b.toml",
                       gpus=Gpus.parse("4x141"))
    jobs = tuple(dataclasses.replace(j, evals=("locomo",), think=("off",)) for j in ctx.pipeline.jobs)
    dag = plan(dataclasses.replace(ctx, pipeline=dataclasses.replace(ctx.pipeline, evals=("locomo",), jobs=jobs)))
    assert not dag.errors(), "\n".join(map(str, dag.errors()))
    names = [k.name for k in dag.steps if k.kind in ("eval", "native", "score")]
    assert names and all("locomo@off" in n.split("/") for n in names)
    assert {"screen", "full"} <= {s for n in names for s in n.split("/")}
    assert load_evals().suites["longchat"] == ("mrcr", "locomo")


def test_subset_order_every_prefix_is_representative() -> None:
    """Conversations round-robin (first-appearance order); within a conversation every prefix holds each category within one item of its share
    (user 2026-10-24: "n=100 (or whatever n) is a SUBSET"); deterministic; a permutation of the input."""
    recs = []
    for conv, mix in (("a", {"1": 30, "4": 60, "5": 10}), ("b", {"2": 5, "4": 15}), ("c", {"3": 7})):
        for cat, n in mix.items():
            recs += [Record(id=f"{conv}-{cat}-{j}", doc=conv, fields={}, meta={"conv": conv, "cat": cat})
                     for j in range(n)]
    out = subset_order(recs, "s")
    assert sorted(r.id for r in out) == sorted(r.id for r in recs) and out == subset_order(list(recs), "s")
    assert [r.meta["conv"] for r in out[:9]] == ["a", "b", "c"] * 3
    for conv in ("a", "b", "c"):
        mine = [r for r in out if r.meta["conv"] == conv]
        total = {cat: sum(r.meta["cat"] == cat for r in mine) for cat in {r.meta["cat"] for r in mine}}
        for k in range(1, len(mine) + 1):
            for cat, n in total.items():
                got = sum(r.meta["cat"] == cat for r in mine[:k])
                assert abs(got - k * n / len(mine)) < 1.0 + 1e-9, (conv, k, cat)
