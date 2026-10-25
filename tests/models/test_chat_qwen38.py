"""Qwen3.8 chat format ``qwen3_8`` against the pinned Qwen3.8-27B ``chat_template.jinja`` (HF pin 1d4bf0f2, vendored in
``tests/models/data``), and the 2B -> Qwen3.8-27B pair's shared ids.

* Text (no tokenizer needed): kvt's one-user-turn rendering == the vendored template, rendered as transformers renders
  it (sandboxed jinja, ``trim_blocks`` / ``lstrip_blocks``), with thinking on (the template default and
  ``enable_thinking=True``) and off, for every ``reasoning_effort``. A system message (kvt never sends one) is pinned
  too: the template PREPENDS the reasoning instruction + ``"\\n\\n"`` to it on a thinking-on turn.
* Ids (pinned tokenizers from the local HF cache; skipped when missing): ``apply_chat_template`` of the real Qwen3.8
  tokenizer == kvt's ids (``turn`` and the piecewise eval ``prompt_ids``); the Qwen3.5-2B tokenizer encodes every
  piece the source prefills to the SAME ids (the source reads the receiver-rendered prefix exactly as its own
  tokenizer would); the two loaded tokenizers share one fingerprint (the pair check, #20): Qwen3.8's tokenizer.json
  lists 7 more added tokens (248070-248076, audio / tts), but Qwen3.5's tokenizer_config.json already declares them.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pytest

from kvt.config.load import load_model
from kvt.models import chat, registry

TEMPLATE = Path(__file__).resolve().parent / "data" / "qwen3.8-27b_chat_template.jinja"
CONTENT = "Some content.\n\nWhat is the answer?"
XHIGH = ("Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
         "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.")


def _render(messages: list[dict[str, str]], **kw: object) -> str:
    """The vendored template rendered like ``transformers.utils.chat_template_utils.render_jinja_template``."""
    from jinja2.exceptions import TemplateError
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg: str) -> None:
        raise TemplateError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    return env.from_string(TEMPLATE.read_text()).render(messages=messages, add_generation_prompt=True, **kw)


def _fmt(effort: str = "xhigh") -> chat.ChatFormat:
    return chat.chat_format("qwen3_8", {"reasoning_effort": effort})


def test_model_spec_uses_qwen3_8_xhigh() -> None:
    spec = load_model("qwen3.8-27b")
    assert (spec.chat, dict(spec.chat_options), spec.thinking) == ("qwen3_8", {"reasoning_effort": "xhigh"}, "toggle")
    assert chat.for_spec(spec) == _fmt("xhigh")


def test_text_equals_template_default_kwargs() -> None:
    fmt, m = _fmt(), [{"role": "user", "content": CONTENT}]
    on = _render(m)                                   # template default = thinking on, reasoning_effort xhigh
    assert on == _render(m, enable_thinking=True) == fmt.turn(CONTENT, True)
    assert on == f"<|im_start|>system\n{XHIGH}<|im_end|>\n<|im_start|>user\n{CONTENT}<|im_end|>\n" \
                 "<|im_start|>assistant\n<think>\n"
    off = _render(m, enable_thinking=False)
    assert off == fmt.turn(CONTENT, False) == chat.chat_format("qwen3_5", {}).turn(CONTENT, False)
    assert fmt.head_for(False) == fmt.head and fmt.head_for(True).endswith(fmt.head)


@pytest.mark.parametrize("effort", ["xhigh", "medium", "low"])
def test_every_reasoning_effort(effort: str) -> None:
    m = [{"role": "user", "content": CONTENT}]
    for th in (True, False):
        assert _render(m, enable_thinking=th, reasoning_effort=effort) == _fmt(effort).turn(CONTENT, th)
    if effort == "medium":   # the template has no medium instruction: no system message
        assert _fmt(effort).head_for(True) == _fmt(effort).head


def test_system_message_gets_the_instruction_prepended() -> None:
    """kvt renders no system message; the template's rule for one is pinned here (thinking on: instruction + blank
    line + the system text; off: the system text alone)."""
    fmt = _fmt()
    m = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": CONTENT}]
    assert _render(m) == f"<|im_start|>system\n{XHIGH}\n\nYou are terse.<|im_end|>\n" + fmt.head + CONTENT \
        + fmt.assistant_open(True)
    assert _render(m, enable_thinking=False) == "<|im_start|>system\nYou are terse.<|im_end|>\n" \
        + fmt.turn(CONTENT, False)


def test_turn_helpers_and_markers() -> None:
    fmt, q35 = _fmt(), chat.chat_format("qwen3_5", {})
    for th in (True, False):
        assert fmt.assistant_open(th) == q35.assistant_open(th)
    assert fmt.join_turn("r", "c", thinking=True) == q35.join_turn("r", "c", thinking=True)
    assert (fmt.think_open, fmt.think_close, fmt.stop) == (q35.think_open, q35.think_close, q35.stop)
    with pytest.raises(ValueError):
        chat.chat_format("qwen3_8", {})
    with pytest.raises(ValueError):
        chat.chat_format("qwen3_8", {"reasoning_effort": "max"})


# ------------------------------------------------------------------------------------------------- ids
@cache
def _tok(model: str):
    from huggingface_hub import constants

    try:
        return registry.load_tokenizer(load_model(model), cache_dir=constants.HF_HUB_CACHE,
                                       local_files_only=True)
    except Exception:  # noqa: BLE001
        return None


def _need(model: str):
    tok = _tok(model)
    if tok is None:
        pytest.skip(f"tokenizer files of {model} not in the local HF cache")
    return tok


def _template_ids(tok, messages, **kw) -> list[int]:
    out = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **kw)
    return list(out["input_ids"] if hasattr(out, "keys") else out)


def test_vendored_template_is_the_pinned_one() -> None:
    tok = _need("qwen3.8-27b")
    assert tok.chat_template == TEMPLATE.read_text()


def test_ids_equal_apply_chat_template() -> None:
    fmt, tok = _fmt(), _need("qwen3.8-27b")
    m = [{"role": "user", "content": CONTENT}]
    assert _template_ids(tok, m) == chat.encode(tok, fmt.turn(CONTENT, True))       # default kwargs = on, xhigh
    for th in (True, False):
        want = _template_ids(tok, m, enable_thinking=th)
        assert chat.encode(tok, fmt.turn(CONTENT, th)) == want
        ids, split = chat.prompt_ids(fmt, tok, first="Some content.\n\n", rest="What is the answer?", thinking=th)
        assert ids == want and ids[:split] == chat.encode(tok, fmt.head_for(th) + "Some content.\n\n")
        assert chat.user_ids(fmt, tok, CONTENT, thinking=th) + chat.tail_ids(fmt, tok, th) == want
    assert sorted(chat.stop_ids(fmt, tok)) == sorted(tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]))
    assert fmt.bind(tok).think_ids == chat.chat_format("qwen3_5", {}).bind(_need("qwen3.5-2b")).think_ids


TEXTS = ("Some content.\n\n", "The committee met on 3 March 2019 in Geneva.\n\nIt voted 7-2.  ", "def f(x):\n    return x\n",
         "数学 ∑ émigré 🙂\t tabs", "")


def test_source_prefills_the_receivers_ids() -> None:
    """Mapped arms render once in the receiver's format with the receiver's tokenizer; the 2B prefills ids[:split].
    The 2B's own tokenizer gives the identical ids for every such prefix (system message, head, context), and every
    id is inside the 2B's vocabulary."""
    t38, t2 = _need("qwen3.8-27b"), _need("qwen3.5-2b")
    fmt = _fmt()
    for th in (True, False):
        for first in TEXTS:
            ids, split = chat.prompt_ids(fmt, t38, first=first, rest="Which option? Answer with a letter.", thinking=th)
            assert ids[:split] == chat.encode(t2, fmt.head_for(th) + first)
            assert ids == chat.encode(t2, fmt.head_for(th) + first) \
                + chat.encode(t2, "Which option? Answer with a letter." + fmt.assistant_open(th))
            assert max(ids) < len(t2)
        assert chat.user_ids(fmt, t38, TEXTS[1], thinking=th) == chat.encode(t2, fmt.head_for(th) + TEXTS[1])


def test_pair_tokenizers_share_a_fingerprint() -> None:
    t38, t2 = _need("qwen3.8-27b"), _need("qwen3.5-2b")
    assert registry.tokenizer_fingerprint(t38) == registry.tokenizer_fingerprint(t2)
    assert t38.convert_tokens_to_ids("<|audio_pad|>") == t2.convert_tokens_to_ids("<|audio_pad|>") == 248076
