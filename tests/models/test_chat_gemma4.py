"""kvt.models.chat Gemma 4 formats (``gemma4`` = the 31B's template, ``gemma4_e2b`` = the E2B's): the thinking-on head
(``<|think|>`` in a system turn BEFORE the user turn, :meth:`ChatFormat.head_for`), the 31B's empty thought block for
thinking off, and, when the pinned tokenizer + chat_template.jinja are in the local HF cache, byte / id equality with
``apply_chat_template(enable_thinking=...)``, the stop ids (generation_config eos [1, 106, 50]) and the reasoning
markers / ``split_turn`` on the real tokenizer (skipped otherwise). The string tests need no tokenizer."""

from __future__ import annotations

import pytest

from kvt.models import chat
from tests.models.test_chat import _need, _pids, _template_ids

CONTENT = "Some content.\n\nWhat is the answer?"
ON_HEAD = "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n"
TAIL = "<turn|>\n<|turn>model\n"
FORMAT_OF = {"gemma-4-31b": "gemma4", "gemma-4-e2b": "gemma4_e2b"}


# ------------------------------------------------------------------------------------------------- strings
@pytest.mark.parametrize("name", ["gemma4", "gemma4_e2b"])
def test_gemma4_strings(name: str) -> None:
    """The pinned templates' one-user-turn generation prompts, written out (chat_template.jinja SETUP + generation
    prompt): off = ``<bos><|turn>user\\n`` .. ``<turn|>\\n<|turn>model\\n`` (+ the 31B's empty thought block); on = the
    same after a system turn holding only ``<|think|>``, and the model opens its own thought channel."""
    fmt = chat.chat_format(name, {})
    off_block = "<|channel>thought\n<channel|>" if name == "gemma4" else ""
    assert fmt.turn(CONTENT, False) == "<bos><|turn>user\n" + CONTENT + TAIL + off_block
    assert fmt.turn(CONTENT, True) == ON_HEAD + CONTENT + TAIL
    assert fmt.head_for(False) == fmt.head and fmt.head_for(True) == ON_HEAD
    with pytest.raises(ValueError, match="depends on the thinking flag"):
        fmt.head_for(None)
    assert fmt.head.startswith("".join(fmt.start)) and ON_HEAD.startswith("".join(fmt.start))
    assert fmt.has_reasoning and (fmt.think_open, fmt.think_close) == ("<|channel>", "<channel|>")
    assert set(fmt.stop) == {"<turn|>", "<eos>", "<|tool_response>"}
    # join_turn = the card's generation layout, verbatim
    assert fmt.join_turn("R", "A", thinking=True) == "<|channel>thought\nR<channel|>A"
    assert fmt.join_turn("", "A", thinking=False) == "A"
    assert fmt.strip_think("<|channel>thought\nR<channel|>A", thinking=True) == "A"


def test_head_for_is_a_noop_for_other_formats() -> None:
    for name in ("qwen3", "qwen3_5", "mistral3", "ernie4_5", "glm4_flash"):
        fmt = chat.chat_format(name, {})
        assert fmt.head_think is None and fmt.head_for(None) == fmt.head_for(True) == fmt.head_for(False) == fmt.head
    glm = chat.chat_format("glm5", {"effort": "high"})
    assert glm.head_for(None) == glm.head


# ------------------------------------------------------------------------------------------------- real tokenizer
def _tok_with_template(model: str):
    tok = _need(model)
    if not getattr(tok, "chat_template", None):
        pytest.skip(f"{model}: chat_template.jinja not in the local HF cache")
    return tok


@pytest.mark.parametrize("model", ["gemma-4-31b", "gemma-4-e2b"])
def test_gemma4_vs_template(model: str) -> None:
    fmt = chat.chat_format(FORMAT_OF[model], {})
    tok = _tok_with_template(model)
    msgs = [{"role": "user", "content": CONTENT}]
    for th in (True, False):
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=th)
        assert text == fmt.turn(CONTENT, th), (model, th)
        want = _template_ids(tok, msgs, enable_thinking=th)
        assert chat.encode(tok, fmt.turn(CONTENT, th)) == want
        ids, split = _pids(fmt, tok, "Some content.", "What is the answer?", th)
        assert ids == want and ids[:split] == chat.encode(tok, fmt.head_for(th) + "Some content.\n\n")
        assert chat.user_ids(fmt, tok, CONTENT, thinking=th) + chat.tail_ids(fmt, tok, th) == want
    # the template's default is thinking off
    assert tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) == fmt.turn(CONTENT, False)
    assert sorted(chat.stop_ids(fmt, tok)) == [1, 50, 106]
    assert chat.start_ids(fmt, tok) == (2,)
    with pytest.raises(ValueError, match="depends on the thinking flag"):
        chat.user_ids(fmt, tok, CONTENT)


@pytest.mark.parametrize("model", ["gemma-4-31b", "gemma-4-e2b"])
def test_gemma4_split_turn(model: str) -> None:
    tok = _need(model)
    fmt = chat.chat_format(FORMAT_OF[model], {}, tok)
    assert fmt.think_ids is not None and (fmt.think_ids.open, fmt.think_ids.close) == (100, 101)
    turn = chat.encode(tok, fmt.join_turn("Let me think.", "Two.", thinking=True) + "<turn|>")
    spans = fmt.split_turn(turn, thinking=True)
    assert spans.closed and turn[spans.think][-1] == 101 and turn[spans.answer][-1] == 106
    assert tok.decode(turn[spans.answer], skip_special_tokens=False) == "Two.<turn|>"
    cut = fmt.split_turn(turn[:4], thinking=True)
    assert not cut.closed and cut.answer == slice(4, 4)
    assert fmt.think_stats(turn) == (True, spans.think.stop - 1)
