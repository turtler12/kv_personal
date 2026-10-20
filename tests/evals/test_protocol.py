"""Protocol units on toy items: format assembly, splits, qonly, thinking resolution, eval order, templates."""

from __future__ import annotations

from dataclasses import replace

import pytest
from h_evals_util import TEMPLATES, ChatTok, FakeBench, item, make_spec

from kvt.evals.benches.templates import Templates, load_templates, version
from kvt.evals.protocol import build_prompt, chat_question, eval_items, resolve_thinking, round_robin
from kvt.models.base import StartTokenError
from kvt.models.chat import encode
from tests.fakes.fake_adapter import FakeConfig, fake_spec

SPEC = fake_spec(FakeConfig())
TOK = ChatTok(61)


def choice_spec(**kw):  # noqa: ANN003
    base = dict(mode="choice", format="letters", thinking=False, budget_first=None, budget_retry=None, sampling=None,
                scorer=None)
    return make_spec(**{**base, **kw})


def test_letters_prompt_layout():
    it = item(1)
    p = build_prompt(choice_spec(), it, SPEC, TOK, qonly=False, templates=TEMPLATES)
    ctx = encode(TOK, it.context)
    tail = encode(TOK, it.question + "\nA. option 0\nB. option 1\nC. option 2\nAnswer:")
    assert list(p.ids) == ctx + tail and p.context_len == len(ctx)
    assert [list(o) for o in p.options] == [encode(TOK, f" {c}") for c in "ABC"]


def test_option_nll_full_split_and_fallback():
    spec = choice_spec(format="option_nll", split="full")
    it = item(2, context="")
    p = build_prompt(spec, it, SPEC, TOK, qonly=False, templates=TEMPLATES)
    assert list(p.ids) == encode(TOK, it.question + "\nAnswer:") and p.context_len == len(p.ids) - 1
    assert [list(o) for o in p.options] == [encode(TOK, f" option {k}") for k in range(3)]
    tiny = replace(TEMPLATES, answer_cue="")
    two = replace(it, question="xy")
    assert list(build_prompt(spec, two, SPEC, TOK, qonly=False, templates=tiny).ids) == encode(TOK, "xy")
    one = replace(it, question="y")
    p1 = build_prompt(spec, one, SPEC, TOK, qonly=False, templates=tiny)
    assert list(p1.ids) == encode(TOK, "Question: y")                  # old _encode: < 2 tokens -> "Question: "
    with pytest.raises(ValueError, match="no context piece"):
        build_prompt(choice_spec(format="option_nll"), it, SPEC, TOK, qonly=False, templates=TEMPLATES)


def test_seq_prefix_on_raw_prompts_only():
    spec_bos = replace(SPEC, seq_prefix=("<s>",))
    it = item(3)
    p = build_prompt(choice_spec(), it, spec_bos, TOK, qonly=False, templates=TEMPLATES)
    assert p.ids[0] == 1 and p.ids[1] != 1 and p.context_len == 1 + len(encode(TOK, it.context))
    with pytest.raises(StartTokenError):
        build_prompt(choice_spec(), replace(it, context="\x01" + it.context), replace(SPEC, seq_prefix=("<s>",)),
                     _DoubleStart(61), qonly=False, templates=TEMPLATES)
    chat = build_prompt(make_spec(), it, spec_bos, TOK, qonly=False, templates=TEMPLATES)
    assert chat.ids[0] != 1                                             # chat formats own their start tokens


class _DoubleStart(ChatTok):
    def encode(self, text, add_special_tokens=False):  # noqa: ANN001, ANN201
        out = super().encode(text, add_special_tokens)
        return [1 if t == super().encode("\x01")[0] else t for t in out]


def test_qonly():
    it = item(4)
    p = build_prompt(choice_spec(), it, SPEC, TOK, qonly=True, templates=TEMPLATES)
    assert list(p.ids[:p.context_len]) == encode(TOK, TEMPLATES.qonly_context)
    c = build_prompt(make_spec(), it, SPEC, TOK, qonly=True, templates=TEMPLATES)
    assert c.context_len == 0 and c.user == chat_question(TEMPLATES, it).strip()
    full = build_prompt(make_spec(), it, SPEC, TOK, qonly=False, templates=TEMPLATES)
    assert full.user == it.context.strip() + "\n\n" + chat_question(TEMPLATES, it).strip()
    assert len(c.ids) < len(full.ids) and full.context_len > 0
    with pytest.raises(ValueError, match="qonly needs a context"):
        build_prompt(choice_spec(), replace(it, context=""), SPEC, TOK, qonly=True, templates=TEMPLATES)


def test_chat_question_strip_rule():
    it = replace(item(5), options=("a ", "b "))
    stripped = chat_question(TEMPLATES, it)
    assert stripped == it.question + "\nA. a \nB. b" + TEMPLATES.chat_instruction
    verbatim = chat_question(replace(TEMPLATES, strip_before_instruction=False), it)
    assert verbatim == it.question + "\nA. a \nB. b " + TEMPLATES.chat_instruction
    rendered = replace(it, question="final question", meta={"rendered": "chat"})
    assert chat_question(TEMPLATES, rendered) == "final question"
    with pytest.raises(ValueError, match="rendered chat question"):
        build_prompt(choice_spec(), rendered, SPEC, TOK, qonly=False, templates=TEMPLATES)


def test_thinking_resolution():
    on, off = make_spec(thinking=True), make_spec(thinking=False)
    assert resolve_thinking(on, SPEC) and not resolve_thinking(off, SPEC)
    with pytest.raises(ValueError, match="no thinking mode"):
        resolve_thinking(on, replace(SPEC, thinking="never"))
    with pytest.raises(ValueError, match="always thinks"):
        resolve_thinking(off, replace(SPEC, thinking="always"))
    assert resolve_thinking(off, replace(SPEC, thinking="never")) is False
    p_on = build_prompt(on, item(6), SPEC, TOK, qonly=False, templates=TEMPLATES)
    p_off = build_prompt(off, item(6), SPEC, TOK, qonly=False, templates=TEMPLATES)
    assert p_on.thinking and not p_off.thinking
    assert list(p_off.ids[: len(p_on.ids)]) == list(p_on.ids)          # off = on + the empty think block


def test_round_robin_and_eval_order():
    items = [item(0, "a"), item(1, "a"), item(2, "b"), item(3, "a"), item(4, "c")]
    assert [it.id for it in round_robin(items)] == ["it0", "it2", "it4", "it1", "it3"]
    rr = FakeBench(name="fakebench", kind="letter", task="fake", round_robin_chat=True, eval_items=items)
    assert [it.id for it in eval_items(make_spec(), rr, "eval", None)] == ["it0", "it2", "it4", "it1", "it3"]
    assert [it.id for it in eval_items(choice_spec(), rr, "eval", None)] == [it.id for it in items]
    with pytest.raises(ValueError, match="runs bench"):
        eval_items(make_spec(bench="other"), rr, "eval", None)


def test_templates_versioning(tmp_path):
    t = load_templates("quality_d50q10")
    assert t.context == "{article}\n\n" and t.answer_cue == "\nAnswer:"
    assert version(t) == version(load_templates("quality_d50q10")) and version(t).startswith("v1+")
    assert version(replace(t, chat_instruction="other")) != version(t)
    bad = tmp_path / "t.toml"
    bad.write_text('[defaults]\ncontext = ""\n[x]\nquestion = "q"\nsurprise = "?"\n')
    with pytest.raises(ValueError, match="unknown"):
        load_templates("x", path=bad)
    assert isinstance(t, Templates)
