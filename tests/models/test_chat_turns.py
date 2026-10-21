"""kvt.models.chat assistant turns (DECISIONS #17) on the REAL pinned tokenizers: reasoning markers are single special
tokens, ``split_turn`` / ``strip_think`` / ``join_turn`` / ``think_stats`` per family with thinking on, off and
truncated, compared with the ids ``apply_chat_template`` renders for a whole conversation, and the legacy
``think_closed`` / ``think_tokens`` of migrated result rows reproduced on a sample. Families whose tokenizer files are
not in the local HF cache skip."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from kvt.models import chat
from tests.models.test_chat import MODEL_OF, _need

REASONING = "Let me think.\nThe meeting voted 7-2, so two members were against."
CONTENT = "Two members voted against."
USER = "Some content.\n\nHow many voted against?"
ON = ("qwen3", "qwen3_5", "glm4_flash", "glm5")            # formats with a reasoning block
OFF = ("qwen3", "qwen3_5", "glm4_flash", "glm5", "mistral3", "ernie4_5")
TEMPLATE_KW = {"qwen3": ({"enable_thinking": True}, {"enable_thinking": False}),
               "qwen3_5": ({"enable_thinking": True}, {"enable_thinking": False}),
               "glm4_flash": ({"enable_thinking": True}, {"enable_thinking": False}),
               "glm5": ({"reasoning_effort": "high"}, {"reasoning_effort": "high"}),
               "mistral3": (None, {"reasoning_effort": "none"}),
               "ernie4_5": (None, {})}


def _fmt(name: str):
    tok = _need(MODEL_OF[name])
    opts = {"effort": "high"} if name == "glm5" else {}
    return chat.chat_format(name, opts, tok), tok


def _template_tok(name: str):
    """The tokenizer whose chat template renders the family (GLM-4.7-Flash: its own repo; same vocabulary)."""
    return _need(MODEL_OF[name], own_repo=True) if name == "glm4_flash" else _need(MODEL_OF[name])


def _ids(out) -> list[int]:
    return list(out["input_ids"] if hasattr(out, "keys") else out)


def _template_turn(name: str, *, thinking: bool, reasoning: str | None) -> list[int]:
    """The assistant turn ids the family's template renders after our ``fmt.turn(USER, thinking)`` prompt, cut after
    the first stop id (a generated turn ends there)."""
    fmt, tok = _fmt(name)
    ttok = _template_tok(name)
    msgs = ([{"role": "system", "content": ""}] if name == "mistral3" else []) + [{"role": "user", "content": USER}]
    turn = {"role": "assistant", "content": CONTENT}
    if reasoning is not None:
        turn["reasoning_content"] = reasoning
    kw = TEMPLATE_KW[name][0 if thinking else 1]
    text = ttok.apply_chat_template(msgs + [turn], tokenize=False, **kw)
    prompt_text = fmt.turn(USER, thinking)
    assert text.startswith(prompt_text), f"{name}: template prompt != fmt.turn"
    full = _ids(ttok.apply_chat_template(msgs + [turn], tokenize=True, **kw))
    prompt = chat.encode(tok, prompt_text)
    if full[: len(prompt)] == prompt:
        ids = full[len(prompt):]
    else:   # a tail ending in a space (ERNIE): the whole-text encoding glues it to the answer; a generation does not
        assert fmt.merge_trailing_space and prompt_text.endswith(" "), name
        ids = chat.encode(tok, text[len(prompt_text):])
    stops = chat.stop_ids(fmt, tok)
    cut = next((i + 1 for i, t in enumerate(ids) if t in stops), len(ids))
    return ids[:cut]


def _decode(tok, ids) -> str:
    return tok.decode(list(ids), skip_special_tokens=False)


# ------------------------------------------------------------------------------------------------- markers
@pytest.mark.parametrize("name", OFF)
def test_markers_are_single_special_tokens(name: str) -> None:
    fmt, tok = _fmt(name)
    ids = fmt.think_marker_ids(tok)
    if fmt.think_open is None:
        assert ids is None and fmt.think_ids is None
        return
    assert ids == ((tok.convert_tokens_to_ids(fmt.think_open),), (tok.convert_tokens_to_ids(fmt.think_close),))
    assert fmt.think_ids is not None and (fmt.think_ids.open, fmt.think_ids.close) == (ids[0][0], ids[1][0])
    with pytest.raises(ValueError, match="single"):   # a marker plain text would split is refused
        replace(fmt, think_open="<thinking>").bind(tok)


def test_split_turn_needs_a_bound_format() -> None:
    fmt = chat.chat_format("qwen3", {})
    assert fmt.split_turn([1, 2, 3], thinking=False).answer == slice(0, 3)
    with pytest.raises(ValueError, match="bound"):
        fmt.split_turn([1, 2, 3], thinking=True)


# ------------------------------------------------------------------------------------------------- turns
@pytest.mark.parametrize("name", ON)
def test_thinking_on_turn(name: str) -> None:
    fmt, tok = _fmt(name)
    turn = _template_turn(name, thinking=True, reasoning=REASONING)
    spans = fmt.split_turn(turn, thinking=True)
    assert spans.closed and spans.think.start == 0 and spans.answer == slice(spans.think.stop, len(turn))
    assert turn[spans.think.stop - 1] == fmt.think_ids.close
    assert turn.count(fmt.think_ids.close) == 1
    text, answer = _decode(tok, turn), _decode(tok, turn[spans.answer])
    assert fmt.strip_think(text, thinking=True) == answer
    stop = fmt.strip_stops(answer)
    assert stop.strip() == CONTENT and REASONING in _decode(tok, turn[spans.think])
    # the joined OpenRouter turn is exactly the rendered turn (plus the stop token a finished generation keeps)
    assert fmt.join_turn(REASONING, CONTENT, thinking=True) == fmt.strip_stops(text)
    assert chat.encode(tok, fmt.join_turn(REASONING, CONTENT, thinking=True)) == [
        t for t in turn if t not in chat.stop_ids(fmt, tok)]
    assert fmt.think_stats(turn) == (True, spans.think.stop - 1)


@pytest.mark.parametrize("name", OFF)
def test_thinking_off_turn(name: str) -> None:
    fmt, tok = _fmt(name)
    turn = _template_turn(name, thinking=False, reasoning=None)
    spans = fmt.split_turn(turn, thinking=False)
    assert spans.closed and spans.think == slice(0, 0) and spans.answer == slice(0, len(turn))
    text = _decode(tok, turn)
    assert fmt.strip_think(text, thinking=False) == text == _decode(tok, turn[spans.answer])
    assert fmt.strip_stops(text) == fmt.join_turn("", CONTENT, thinking=False)
    # think_stats is mode-independent: an off turn has no close marker -> (False, every id); no markers -> (False, 0)
    assert fmt.think_stats(turn) == ((False, len(turn)) if fmt.think_open else (False, 0))


@pytest.mark.parametrize("name", ON)
def test_truncated_turn(name: str) -> None:
    """A reasoning block cut by the budget: no close marker, so think = the whole turn, answer empty, not closed."""
    fmt, tok = _fmt(name)
    turn = _template_turn(name, thinking=True, reasoning=REASONING)
    full = fmt.split_turn(turn, thinking=True)
    cut = turn[: full.think.stop // 2]
    spans = fmt.split_turn(cut, thinking=True)
    assert spans == chat.TurnSpans(think=slice(0, len(cut)), answer=slice(len(cut), len(cut)), closed=False)
    assert fmt.strip_think(_decode(tok, cut), thinking=True) == "" == _decode(tok, cut[spans.answer])
    assert fmt.think_stats(cut) == (False, len(cut))
    joined = fmt.join_turn(REASONING[:20], "", thinking=True, closed=False)
    assert fmt.think_close not in joined and fmt.split_turn(chat.encode(tok, joined), thinking=True).closed is False


@pytest.mark.parametrize("name", ["mistral3", "ernie4_5"])
def test_formats_without_reasoning_refuse_thinking(name: str) -> None:
    fmt, _ = _fmt(name)
    for call in (lambda: fmt.split_turn([5, 6], thinking=True), lambda: fmt.strip_think("x", thinking=True),
                 lambda: fmt.join_turn("r", "c", thinking=True)):
        with pytest.raises(ValueError, match="no reasoning block"):
            call()
    assert fmt.join_turn("", " c ", thinking=False) == " c "


def test_join_turn_rules() -> None:
    q = chat.chat_format("qwen3", {})
    g = chat.chat_format("glm5", {"effort": "high"})
    assert q.join_turn(" r \n", "\n c ", thinking=True) == "<think>\nr\n</think>\n\nc"   # stripped, Qwen layout
    assert g.join_turn("\nr\n", "c", thinking=True) == "\nr\n</think>c"                    # verbatim, tail opened it
    assert g.join_turn("partial", "", thinking=True, closed=False) == "partial"
    with pytest.raises(ValueError, match="thinking-off"):
        q.join_turn("r", "c", thinking=False)
    with pytest.raises(ValueError, match="unclosed"):
        g.join_turn("r", "c", thinking=True, closed=False)


def test_first_close_marker_ends_the_block() -> None:
    """One rule everywhere: the FIRST close marker ends the reasoning block (a second one is answer text)."""
    fmt, tok = _fmt("qwen3")
    c, o = fmt.think_ids.close, fmt.think_ids.open
    turn = [o, 10, 11, c, 12, c, 13]
    spans = fmt.split_turn(turn, thinking=True)
    assert spans.think == slice(0, 4) and spans.answer == slice(4, 7)
    assert fmt.strip_think(_decode(tok, turn), thinking=True) == _decode(tok, turn[4:])


# ------------------------------------------------------------------------------------------------- legacy rows
DATA = Path.home() / "kvt_data_ref" / "kvt"
LEGACY = [   # (result file, model whose tokenizer decoded it, format, compare think_tokens)
    ("reason/qmsum/native/8B/full-2bae3b6135.jsonl", "qwen3-8b", "qwen3", True),
    ("reason/bamboo_paperqa_16k_think/1.7B-to-8B/A-_B@rc-559663c46e98-97dd9ba333.jsonl", "qwen3-8b", "qwen3", True),
    ("nonqwen1018/reason/qmsum/native/ernie-21B/full-cf39784a50.jsonl", "ernie-21b", "ernie4_5", True),
    # OpenRouter rows: think_tokens is the provider's reasoning-token count, only think_closed is comparable
    ("glm1018/reason/qmsum_think/native/glm5.3/full-4ee1cdfd65.jsonl", "glm5.3", "glm5", False),
]
N_ROWS = 25


@pytest.mark.parametrize(("rel", "model", "name", "tokens"), LEGACY, ids=[r[0].split("/")[-3] + "/" + r[2]
                                                                           for r in LEGACY])
def test_legacy_think_fields_reproduced(rel: str, model: str, name: str, tokens: bool) -> None:
    path = DATA / rel
    if not path.exists():
        pytest.skip(f"{path} not present")
    tok = _need(model)
    fmt = chat.chat_format(name, {"effort": "high"} if name == "glm5" else {}, tok)
    rows = []
    with path.open() as f:
        next(f)
        for line in f:
            r = json.loads(line)
            if "text" in r and "think_closed" in r:
                rows.append(r)
            if len(rows) == N_ROWS:
                break
    assert rows
    for r in rows:
        closed, n = fmt.think_stats(chat.encode(tok, r["text"]))
        assert closed == r["think_closed"], r["id"]
        if tokens:
            assert n == r["think_tokens"], r["id"]
