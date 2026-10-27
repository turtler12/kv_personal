"""Hy chat formats against their pinned templates (vendored in ``tests/models/data``): ``hy3`` (Hy3) and ``hy1``
(Hunyuan-1.8B-Instruct's own template).

* ``hy1`` is written in Hy3's token strings (the pair shares Hy3's tokenizer): the 1.8B tokenizer names the same ids
  ``<｜hy_User｜>`` / ``<think>`` / ..., so its template text compares after :data:`RENAME`, and its ids compare directly
  (the 1.8B's own tokenizer + template == kvt's ids under Hy3's tokenizer; skipped when the files are missing).
* ``hy3``: the reasoning mode in the system prompt (template default = no_think = kvt's thinking-off head).
* Replies: ``hy1`` answers inside ``<answer>...</answer>``, which the scored text drops.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pytest

from kvt.config.load import load_model
from kvt.models import chat, registry
from kvt.models.chat import Message as M

DATA = Path(__file__).resolve().parent / "data"
RENAME = {"<｜hy_begin▁of▁sentence｜>": "<｜hy_begin_of_sentence:opensource｜>", "<｜hy_User｜>": "<｜hy_User:opensource｜>",
          "<｜hy_Assistant｜>": "<｜hy_Assistant:opensource｜>", "<think>": "<think:opensource>",
          "</think>": "</think:opensource>"}
"""Hunyuan-1.8B token string -> Hy3 token string of the SAME id."""
BOS1, EOS1 = "<｜hy_begin▁of▁sentence｜>", "<｜hy_place▁holder▁no▁2｜>"
CONTENT = "Some content.\n\nWhat is the answer?"
HIST = [M("user", "What is 2 + 2?"), M("assistant", "It is 4.", reasoning="Two plus two."),
        M("user", "write a poem about tea"), M("user", "And 3 + 3?"), M("assistant", "6")]


def _render(stem: str, messages: list[dict[str, str]], *, gen: bool, **kw: object) -> str:
    """A vendored template rendered like ``transformers.utils.chat_template_utils.render_jinja_template``."""
    from jinja2.exceptions import TemplateError
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg: str) -> None:
        raise TemplateError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    src = (DATA / f"{stem}_chat_template.jinja").read_text()
    return env.from_string(src).render(messages=messages, add_generation_prompt=gen, **kw)


def _hy1(messages: list[M], *, gen: bool, thinking: bool | None) -> str:
    """The 1.8B template in Hy3 token strings; ``thinking=None`` passes no ``enable_thinking`` (its default)."""
    kw: dict[str, object] = {"bos_token": BOS1, "eos_token": EOS1}
    if thinking is not None:
        kw["enable_thinking"] = thinking
    text = _render("hy-1.8b", [m.as_api() for m in messages], gen=gen, **kw)
    for old, new in RENAME.items():
        text = text.replace(old, new)
    return text


def test_model_specs() -> None:
    hy3, hy1 = load_model("hy3"), load_model("hy-1.8b")
    assert (hy3.chat, dict(hy3.chat_options), hy3.thinking) == ("hy3", {"reasoning_effort": "high"}, "toggle")
    assert (hy1.chat, dict(hy1.chat_options), hy1.thinking) == ("hy1", {}, "toggle")
    assert (hy1.tokenizer_id, hy1.tokenizer_revision) == (hy3.tokenizer_id, hy3.tokenizer_revision)


@pytest.mark.parametrize("effort", ["high", "low"])
def test_hy3_one_turn(effort: str) -> None:
    fmt, m = chat.chat_format("hy3", {"reasoning_effort": effort}), [{"role": "user", "content": CONTENT}]
    assert _render("hy3", m, gen=True) == _render("hy3", m, gen=True, reasoning_effort="no_think") \
        == fmt.turn(CONTENT, False)
    assert _render("hy3", m, gen=True, reasoning_effort=effort) == fmt.turn(CONTENT, True)
    assert fmt.turn(CONTENT, True).endswith("<｜hy_Assistant:opensource｜><think:opensource>")
    assert fmt.head_for(False) == fmt.head and fmt.opener(True).endswith(f"reasoning_effort:{effort}")


@pytest.mark.parametrize("thinking", [True, False])
def test_hy1_one_turn_and_history(thinking: bool) -> None:
    fmt = chat.chat_format("hy1", {})
    assert _hy1([M("user", CONTENT)], gen=True, thinking=thinking) == fmt.turn(CONTENT, thinking)
    mine = fmt.render(HIST, thinking=thinking, then_user=True) + fmt.user_open + CONTENT + fmt.assistant_open(thinking)
    assert mine == _hy1([*HIST, M("user", CONTENT)], gen=True, thinking=thinking)


def test_hy1_whole_conversation_drops_every_reasoning() -> None:
    fmt = chat.chat_format("hy1", {})
    text = fmt.render(HIST[:2], thinking=False)
    assert text == _hy1(HIST[:2], gen=False, thinking=None) and "Two plus two." not in text


def test_hy1_reply_drops_the_answer_tags() -> None:
    fmt = chat.chat_format("hy1", {})
    reply = "<think:opensource>\nr\n</think:opensource>\n<answer>\nThe answer is 4.\n</answer><｜hy_place▁holder▁no▁2｜>"
    assert fmt.strip_stops(fmt.strip_think(reply, thinking=True)) == "The answer is 4."
    assert fmt.strip_stops("<answer>\nunclosed tail") == "unclosed tail"
    assert fmt.strip_stops("    return x\n") == "    return x\n"            # no wrapper: whitespace kept (DevEval)
    assert fmt.strip_stops("Sure.\n<answer>4</answer>") == "Sure.\n<answer>4</answer>"
    assert chat.chat_format("hy3", {"reasoning_effort": "high"}).strip_stops("<answer>x</answer>") \
        == "<answer>x</answer>"


# ------------------------------------------------------------------------------------------------- ids
@cache
def _tok(model: str, own: bool):
    from huggingface_hub import constants
    from transformers import AutoTokenizer

    spec = load_model(model)
    try:
        if own:
            return AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision, local_files_only=True)
        return registry.load_tokenizer(spec, cache_dir=constants.HF_HUB_CACHE, local_files_only=True)
    except Exception:  # noqa: BLE001
        return None


def _need(model: str, own: bool = False):
    tok = _tok(model, own)
    if tok is None:
        pytest.skip(f"tokenizer files of {model} not in the local HF cache")
    return tok


def test_hy1_ids_own_tokenizer_equal_hy3_tokenizer() -> None:
    """The 1.8B's own tokenizer + template ids == ``hy1`` ids under Hy3's tokenizer (the pair's shared one)."""
    own, hy3 = _need("hy-1.8b", own=True), _need("hy3")
    assert own.chat_template == (DATA / "hy-1.8b_chat_template.jinja").read_text()
    fmt = chat.chat_format("hy1", {})
    for thinking in (True, False):
        want = chat.encode(own, own.apply_chat_template(
            [*(m.as_api() for m in HIST), {"role": "user", "content": CONTENT}], tokenize=False,
            add_generation_prompt=True, enable_thinking=thinking))
        ids, split = chat.conversation_ids(fmt, hy3, HIST, CONTENT, thinking=thinking)
        assert ids == want and 0 < split < len(ids)
    assert chat.stop_ids(fmt, hy3) == frozenset({own.eos_token_id, hy3.eos_token_id})


def test_hy3_ids_and_shared_vocab() -> None:
    hy3, own = _need("hy3"), _need("hy-1.8b", own=True)
    assert hy3.chat_template == (DATA / "hy3_chat_template.jinja").read_text()
    fmt = chat.for_spec(load_model("hy3"))
    for effort, thinking in (("no_think", False), ("high", True)):
        want = hy3.apply_chat_template([{"role": "user", "content": CONTENT}], tokenize=False,
                                       add_generation_prompt=True, reasoning_effort=effort)
        assert chat.encode(hy3, fmt.turn(CONTENT, thinking)) == chat.encode(hy3, want)
    a, b = hy3.get_vocab(), own.get_vocab()
    assert {i for t, i in a.items() if b.get(t) != i} == {i for t, i in b.items() if a.get(t) != i}   # renames only
    assert all(chat.encode(hy3, s) == chat.encode(own, s) for s in (CONTENT, "数学 x = 12345;\n\tdef f(): pass"))
