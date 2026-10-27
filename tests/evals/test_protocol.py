"""Protocol units on toy items: format assembly, splits, qonly, thinking resolution, fill order."""

from __future__ import annotations

from dataclasses import replace

import pytest
from h_evals_util import RULES, TEMPLATES, ChatTok, FakeBench, item, make_spec

from kvt.config.load import load_evals
from kvt.config.schema import ConfigError
from kvt.evals.protocol import api_messages, build_prompt, chat_question, eval_items, head_ids, round_robin
from kvt.models.base import StartTokenError
from kvt.models.chat import encode, for_spec
from kvt.models.thinking import ThinkingUnsupported
from tests.fakes.fake_adapter import FakeConfig, fake_spec

SPEC = fake_spec(FakeConfig())
TOK = ChatTok(61)


def choice_spec(**kw):  # noqa: ANN003
    base = dict(mode="choice", format="letters", thinking=False, budget_first=None, budget_retry=None, sampling=None,
                scorer=None)
    return make_spec(**{**base, **kw})


def test_letters_prompt_layout():
    it = item(1)
    p = build_prompt(choice_spec(), it, SPEC, TOK, qonly=False)
    ctx = encode(TOK, it.context)
    tail = encode(TOK, it.question + "\nA. option 0\nB. option 1\nC. option 2\nAnswer:")
    assert list(p.ids) == ctx + tail and p.context_len == len(ctx)
    assert [list(o) for o in p.options] == [encode(TOK, f" {c}") for c in "ABC"]


def test_option_nll_full_split_and_fallback():
    spec = choice_spec(format="option_nll", split="full")
    it = item(2, context="")
    p = build_prompt(spec, it, SPEC, TOK, qonly=False)
    assert list(p.ids) == encode(TOK, it.question + "\nAnswer:") and p.context_len == len(p.ids) - 1
    assert [list(o) for o in p.options] == [encode(TOK, f" option {k}") for k in range(3)]
    tiny = replace(spec, prompt=replace(TEMPLATES, answer_cue=""))
    two = replace(it, question="xy")
    assert list(build_prompt(tiny, two, SPEC, TOK, qonly=False).ids) == encode(TOK, "xy")
    one = replace(it, question="y")
    p1 = build_prompt(tiny, one, SPEC, TOK, qonly=False)
    assert list(p1.ids) == encode(TOK, "Question: y")                  # old _encode: < 2 tokens -> "Question: "
    with pytest.raises(ValueError, match="no context piece"):
        build_prompt(choice_spec(format="option_nll"), it, SPEC, TOK, qonly=False)


def test_seq_prefix_on_raw_prompts_only():
    spec_bos = replace(SPEC, seq_prefix=("<s>",))
    it = item(3)
    p = build_prompt(choice_spec(), it, spec_bos, TOK, qonly=False)
    assert p.ids[0] == 1 and p.ids[1] != 1 and p.context_len == 1 + len(encode(TOK, it.context))
    with pytest.raises(StartTokenError):
        build_prompt(choice_spec(), replace(it, context="\x01" + it.context), replace(SPEC, seq_prefix=("<s>",)),
                     _DoubleStart(61), qonly=False)
    chat = build_prompt(make_spec(), it, spec_bos, TOK, qonly=False)
    assert chat.ids[0] != 1                                             # chat formats own their start tokens


class _DoubleStart(ChatTok):
    def encode(self, text, add_special_tokens=False):  # noqa: ANN001, ANN201
        out = super().encode(text, add_special_tokens)
        return [1 if t == super().encode("\x01")[0] else t for t in out]


def test_qonly():
    it = item(4)
    p = build_prompt(choice_spec(), it, SPEC, TOK, qonly=True)
    assert list(p.ids[:p.context_len]) == encode(TOK, TEMPLATES.qonly_context)
    c = build_prompt(make_spec(), it, SPEC, TOK, qonly=True)
    assert c.context_len == 0 and c.messages == ({"role": "user", "content": chat_question(TEMPLATES, it).strip()},)
    full = build_prompt(make_spec(), it, SPEC, TOK, qonly=False)
    assert full.messages == ({"role": "user", "content": it.context.strip() + "\n\n" + chat_question(TEMPLATES, it).strip()},)
    assert len(c.ids) < len(full.ids) and full.context_len > 0
    with pytest.raises(ValueError, match="qonly needs a context"):
        build_prompt(choice_spec(), replace(it, context=""), SPEC, TOK, qonly=True)


def test_chat_question_strip_rule():
    it = replace(item(5), options=("a ", "b "))
    stripped = chat_question(TEMPLATES, it)
    assert stripped == it.question + "\nA. a \nB. b" + TEMPLATES.chat_instruction
    verbatim = chat_question(replace(TEMPLATES, strip_before_instruction=False), it)
    assert verbatim == it.question + "\nA. a \nB. b " + TEMPLATES.chat_instruction
    rendered = replace(it, question="final question", meta={"rendered": "chat"})
    assert chat_question(TEMPLATES, rendered) == "final question"
    with pytest.raises(ValueError, match="rendered chat question"):
        build_prompt(choice_spec(), rendered, SPEC, TOK, qonly=False)


def test_question_split_maps_question_and_options():
    """split question: the head + question + options + joiner are the mapped prefix; the instruction and the
    assistant opening are native; the API turn is the same user text."""
    spec = make_spec(split="question", thinking=False, sampling="nothink")
    it, fmt = item(7, context=""), for_spec(SPEC)
    body = it.question + "\nA. option 0\nB. option 1\nC. option 2\n\n"
    instr = TEMPLATES.chat_instruction.strip()
    p = build_prompt(spec, it, SPEC, TOK, qonly=False)
    assert list(p.ids[: p.context_len]) == encode(TOK, fmt.head_for(False) + body)
    assert list(p.ids[p.context_len:]) == encode(TOK, instr + fmt.assistant_open(False))
    assert p.messages == ({"role": "user", "content": body + instr},)
    with pytest.raises(ValueError, match="split question"):
        build_prompt(spec, item(7), SPEC, TOK, qonly=False)
    with pytest.raises(ConfigError, match="split question"):
        make_spec(split="question", mode="choice", format="letters", budget_first=None, budget_retry=None,
                  sampling=None, scorer=None)
    arc, chat = load_evals().evals["arc@off"], load_evals().evals["arc_chat@off"]
    assert (chat.bench, chat.order, chat.prompt.question) == (arc.bench, arc.order, arc.prompt.question)
    assert (chat.split, chat.mode, chat.scorer, chat.thinking) == ("question", "generate", "letter", False)


def test_stem_split_maps_only_the_question_stem():
    """split stem: the head + question stem are the mapped prefix; the options, the instruction and the assistant
    opening are native; the API turn is the same user text as split question."""
    spec, qspec = make_spec(split="stem", thinking=False, sampling="nothink"), make_spec(split="question",
                                                                                         thinking=False,
                                                                                         sampling="nothink")
    it, fmt = item(7, context=""), for_spec(SPEC)
    opts = "\nA. option 0\nB. option 1\nC. option 2\n\n"
    p = build_prompt(spec, it, SPEC, TOK, qonly=False)
    assert list(p.ids[: p.context_len]) == encode(TOK, fmt.head_for(False) + it.question)
    assert list(p.ids[p.context_len:]) == encode(TOK, opts + TEMPLATES.chat_instruction.strip()
                                                 + fmt.assistant_open(False))
    assert p.messages == build_prompt(qspec, it, SPEC, TOK, qonly=False).messages
    stem = load_evals().evals["arc_chat_stem@off"]
    chat = load_evals().evals["arc_chat@off"]
    assert (stem.split, stem.bench, stem.prompt, stem.budget_first) == ("stem", chat.bench, chat.prompt,
                                                                        chat.budget_first)


@pytest.mark.parametrize("raw", ["quality", "longbench2"])
def test_long_chat_qa_maps_only_the_document(raw):
    """quality_chat / longbench2_chat: the same bench and prompt pieces as the raw eval; the document is the mapped
    prefix, question + options + instruction + assistant opening native; qonly maps nothing."""
    reg = load_evals()
    old, spec = reg.evals[f"{raw}@off"], reg.evals[f"{raw}_chat@off"]
    assert (spec.bench, spec.order, spec.task_splits, spec.prompt.context, spec.prompt.question) == (
        old.bench, old.order, old.task_splits, old.prompt.context, old.prompt.question)
    assert (spec.split, spec.mode, spec.format, spec.scorer, spec.thinking) == ("ctx", "generate", "chat", "letter",
                                                                                False)
    it, fmt = item(8), for_spec(SPEC)
    body = it.question + "\nA. option 0\nB. option 1\nC. option 2" + spec.prompt.chat_instruction
    p = build_prompt(spec, it, SPEC, TOK, qonly=False)
    assert list(p.ids[: p.context_len]) == encode(TOK, fmt.head_for(False) + it.context.strip() + "\n\n")
    assert list(p.ids[p.context_len:]) == encode(TOK, body + fmt.assistant_open(False))
    q = build_prompt(spec, it, SPEC, TOK, qonly=True)
    assert q.context_len == 0 and q.messages == ({"role": "user", "content": body},)


@pytest.mark.parametrize("model", ["qwen3.5-2b", "qwen3.5-4b", "qwen3.8-27b", "gemma-4-e4b", "gemma-4-31b"])
def test_chat_qa_evals_are_the_templates_render(model):
    """arc_chat / quality_chat / longbench2_chat on the live pairs' tokenizers: prompt ids == ``apply_chat_template``
    of the API messages with thinking off; the mapped prefix = head + the question + options (arc) / the document."""
    from h_evals_util import tokenizer

    from kvt.config.load import load_model
    from kvt.evals.base import BenchItem

    tok, m = tokenizer(model), load_model(model)
    if not getattr(tok, "chat_template", None):
        pytest.skip(f"{model}: no chat template in the local HF cache")
    reg, head = load_evals(), for_spec(m).head_for(False)
    opts = ("Oxygen", "Carbon dioxide", "Nitrogen", "Helium")
    arc = BenchItem(id="a", doc="d", context="", question="Question: Which gas do plants absorb?", options=opts,
                    gold="B")
    doc = BenchItem(id="q", doc="d", context="Plants absorb carbon dioxide.\nThe end.\n\n",
                    question="Question: Which gas do plants absorb?", options=opts, gold="B")
    for ev, it, mapped in (("arc_chat@off", arc, arc.question + "\nA. Oxygen\nB. Carbon dioxide\nC. Nitrogen"
                                                               "\nD. Helium\n\n"),
                           ("quality_chat@off", doc, "Plants absorb carbon dioxide.\nThe end.\n\n"),
                           ("longbench2_chat@off", doc, "Plants absorb carbon dioxide.\nThe end.\n\n")):
        p = build_prompt(reg.evals[ev], it, m, tok, qonly=False)
        want = tok.apply_chat_template([dict(x) for x in p.messages], tokenize=True, add_generation_prompt=True,
                                       enable_thinking=False)
        assert list(p.ids) == list(want["input_ids"] if hasattr(want, "keys") else want) and not p.thinking, ev
        assert list(p.ids[: p.context_len]) == encode(tok, head + mapped), ev


def test_split_ctx_strips_and_refuses_an_empty_context():
    """split ctx: the context is stripped (a leading newline would merge with the head), an empty one is refused."""
    spec = make_spec(thinking=False, sampling="nothink")
    head = head_ids(spec, SPEC, TOK, False)
    clean = build_prompt(spec, item(9, context="Doc text."), SPEC, TOK, qonly=False)
    lead = build_prompt(spec, item(9, context="\n\n Doc text. \n"), SPEC, TOK, qonly=False)
    assert (lead.ids, lead.context_len) == (clean.ids, clean.context_len) and lead.ids[:len(head)] == head
    bare = make_spec(thinking=False, sampling="nothink", prompt=replace(TEMPLATES, chat_instruction=""))
    it = replace(item(9, context="\nDoc text.\n"), question="", options=())
    assert api_messages(bare, it, qonly=False) == ({"role": "user", "content": "Doc text."},)
    for empty in ("", " \n"):
        with pytest.raises(ValueError, match="empty context"):
            build_prompt(spec, item(9, context=empty), SPEC, TOK, qonly=False)


def test_thinking_resolution():
    on, off = make_spec(thinking=True), make_spec(thinking=False)
    with pytest.raises(ThinkingUnsupported):
        build_prompt(on, item(6), replace(SPEC, thinking="never"), TOK, qonly=False)
    with pytest.raises(ThinkingUnsupported):
        build_prompt(off, item(6), replace(SPEC, thinking="always"), TOK, qonly=False)
    p_on = build_prompt(on, item(6), SPEC, TOK, qonly=False)
    p_off = build_prompt(off, item(6), SPEC, TOK, qonly=False)
    assert p_on.thinking and not p_off.thinking
    assert list(p_off.ids[: len(p_on.ids)]) == list(p_on.ids)          # off = on + the empty think block


def test_round_robin_and_eval_order():
    items = [item(0, "a"), item(1, "a"), item(2, "b"), item(3, "a"), item(4, "c")]
    assert [it.id for it in round_robin(items)] == ["it0", "it2", "it4", "it1", "it3"]
    rr = FakeBench(name="fakebench", task="fake", eval_items=items, tasks={"task_train": items})
    got = eval_items(make_spec(order="round_robin"), rr, "eval", rules=RULES)
    assert [it.id for it in got] == ["it0", "it2", "it4", "it1", "it3"]
    assert eval_items(make_spec(), rr, "eval", rules=RULES) == items
    assert eval_items(make_spec(order="round_robin"), rr, "task_train", rules=RULES) == items
    with pytest.raises(ValueError, match="runs bench"):
        eval_items(make_spec(bench="other"), rr, "eval", rules=RULES)
