"""Multi-turn chat rendering (``kvt.models.chat``: :meth:`ChatFormat.render`, :func:`conversation_ids`,
:func:`unit_text`) against every format's pinned chat template (lily-merge 2026-10-23, decision 6).

* Text (no tokenizer needed): the vendored ``tests/models/data/<model>_chat_template.jinja`` (byte copies of the pinned
  HF templates) rendered as transformers renders them (sandboxed jinja, ``trim_blocks`` / ``lstrip_blocks``, the
  template's default kwargs except the ones kvt sets: ``enable_thinking``, Qwen3.8 ``reasoning_effort``, GLM-5
  ``reasoning_effort``, Mistral's empty system message) == kvt's rendering, for one turn, several turns with reasoning
  (each template's past-reasoning rule: Qwen3 / Qwen3.5 / GLM-4.7 / Gemma 4 drop it, Qwen3.8 / Mistral / GLM-5 keep it), two
  consecutive user messages (MRCR opens that way; Mistral merges them), empty / whitespace reasoning and contents, and
  both thinking flags. GLM-5's template has no thinking switch (its generation prompt always opens ``<think>``): a
  thinking-off turn is kvt's empty block, compared on the text without the generation prompt.
* Ids (pinned tokenizers from the local HF cache; skipped when missing): ``apply_chat_template`` ids ==
  :func:`conversation_ids`, whose split is the history's own encoding (a token boundary).
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pytest

from kvt.config.load import load_model
from kvt.models import chat, registry
from kvt.models.chat import Message as M

DATA = Path(__file__).resolve().parent / "data"
# format -> (options, template file stem, the model whose tokenizer pin serves it, its own repo's template?)
FORMATS = {"qwen3": ({}, "qwen3-8b", "qwen3-8b", False),
           "qwen3_5": ({}, "qwen3.5-4b", "qwen3.5-4b", False),
           "qwen3_8": ({"reasoning_effort": "xhigh"}, "qwen3.8-27b", "qwen3.8-27b", False),
           "mistral3": ({}, "mistral-128b", "mistral-128b", False),
           "glm4_flash": ({}, "glm4.7-flash", "glm4.7-flash", True),
           "glm5": ({"effort": "high"}, "glm5.3", "glm5.3", False),
           "gemma4": ({}, "gemma-4-31b", "gemma-4-31b", False),
           "gemma4_e2b": ({}, "gemma-4-e2b", "gemma-4-e2b", False),
           "hy3": ({"reasoning_effort": "high"}, "hy3", "hy3", False)}

HIST = [M("user", "What is 2 + 2?"), M("assistant", "It is 4.", reasoning="Two plus two.\nFour."),
        M("user", "And 3 + 3?"), M("assistant", "6", reasoning="")]
WHITE = [M("user", "  padded user \n"), M("assistant", "\n\n spaced answer \n", reasoning="\n  think \n\n"),
         M("user", "next"), M("assistant", "plain", reasoning="   ")]
MRCR = [M("user", "Here are examples:\n\nUser: a\nAssistant: b\n"), M("user", "write a poem about tea"),
        M("assistant", "Tea, warm and kind,  \n"), M("user", "write a poem about rain"),
        M("assistant", "Rain falls.")]
CASES = {"hist": HIST, "white": WHITE, "mrcr": MRCR}
FINAL = "Repeat my first message."


def _fmt(name: str) -> chat.ChatFormat:
    return chat.chat_format(name, FORMATS[name][0])


def _dicts(name: str, msgs: list[M]) -> list[dict[str, str]]:
    out = [{"role": m.role, "content": m.content, **({"reasoning_content": m.reasoning} if m.role == "assistant"
                                                     else {})} for m in msgs]
    return ([{"role": "system", "content": ""}] if name == "mistral3" else []) + out


def _kwargs(name: str, thinking: bool) -> dict[str, object]:
    kw: dict[str, object] = {"enable_thinking": thinking}
    if name == "qwen3_8":
        kw["reasoning_effort"] = "xhigh"
    if name == "glm5":
        kw = {"reasoning_effort": "high"}
    if name == "mistral3":
        kw = {"reasoning_effort": "none", "bos_token": "<s>", "eos_token": "</s>"}
    if name.startswith("gemma4"):
        kw["bos_token"] = "<bos>"
    if name == "hy3":
        kw = {"reasoning_effort": "high" if thinking else "no_think"}
    return kw


def _template(name: str, msgs: list[M], *, gen: bool, thinking: bool) -> str:
    """The vendored template rendered like ``transformers.utils.chat_template_utils.render_jinja_template``."""
    from jinja2.exceptions import TemplateError
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg: str) -> None:
        raise TemplateError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    src = (DATA / f"{FORMATS[name][1]}_chat_template.jinja").read_text()
    return env.from_string(src).render(messages=_dicts(name, msgs), add_generation_prompt=gen,
                                       **_kwargs(name, thinking))


def _prompt_text(name: str, history: list[M], final: str, thinking: bool) -> str:
    """The template's prompt text of history + a final user message with the generation prompt for ``thinking`` (GLM-5
    thinking off: the text without the generation prompt + kvt's thinking-off assistant opening)."""
    msgs = [*history, M("user", final)]
    if name == "glm5" and not thinking:
        return _template(name, msgs, gen=False, thinking=True) + _fmt(name).assistant_open(False)
    return _template(name, msgs, gen=True, thinking=thinking)


@pytest.mark.parametrize("name", sorted(FORMATS))
@pytest.mark.parametrize("thinking", [True, False])
def test_one_turn_equals_turn(name: str, thinking: bool) -> None:
    fmt = _fmt(name)
    assert _prompt_text(name, [], FINAL, thinking) == fmt.turn(FINAL, thinking)


@pytest.mark.parametrize("name", sorted(FORMATS))
@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("thinking", [True, False])
def test_history_plus_final_turn(name: str, case: str, thinking: bool) -> None:
    fmt, hist = _fmt(name), CASES[case]
    mine = fmt.render(hist, thinking=thinking, then_user=True) + fmt.user_open + FINAL + fmt.assistant_open(thinking)
    assert mine == _prompt_text(name, hist, FINAL, thinking)


@pytest.mark.parametrize("name", sorted(FORMATS))
@pytest.mark.parametrize("case", sorted(CASES))
def test_whole_conversation_and_unit_text(name: str, case: str) -> None:
    """A conversation ending with an assistant turn (a stage-1 chat unit): the thinking-off rendering == the template
    without a generation prompt; :func:`unit_text` drops the start tokens and the end marker's final newline."""
    fmt, hist = _fmt(name), CASES[case]
    want = _template(name, hist, gen=False, thinking=False)
    if name == "hy3":   # Hy3's template leaves a final assistant turn open (a prefill); a whole unit closes it
        want += fmt.assistant_end
    assert fmt.render(hist, thinking=False) == want
    start = "".join(fmt.start)
    assert chat.unit_text(fmt, hist) == want[len(start):].removesuffix("\n" if fmt.assistant_end.endswith("\n") else "")


def test_past_reasoning_rules() -> None:
    """The rules the templates pin (module doc table): which turns keep their reasoning before a new user turn."""
    for name in FORMATS:
        text = _fmt(name).render(HIST, thinking=False, then_user=True)
        kept = "Two plus two." in text
        assert kept == (_fmt(name).past_reasoning == "keep"), name
    assert {n for n in FORMATS if _fmt(n).past_reasoning == "keep"} == {"qwen3_8", "mistral3", "glm5"}
    # the last assistant turn of a unit (after the last user message) shows its reasoning in every format
    for name in FORMATS:
        assert "Four." in _fmt(name).render(HIST[:2], thinking=False), name


def test_qwen3_unit_text_is_the_v1_chat_unit() -> None:
    """generic-mix-units-v1 chat units (old reasoning_corpus render) are Qwen3's unit_text of their parse."""
    unit = "<|im_start|>user\nQ?<|im_end|>\n<|im_start|>assistant\n<think>\nr1\nr2\n</think>\n\nA.<|im_end|>"
    assert chat.unit_text(_fmt("qwen3"), [M("user", "Q?"), M("assistant", "A.", reasoning="r1\nr2")]) == unit


def test_conversation_checks() -> None:
    fmt = _fmt("qwen3")
    with pytest.raises(ValueError, match="opens with a user"):
        fmt.render([M("assistant", "x")], thinking=False)
    with pytest.raises(ValueError, match="two assistant"):
        fmt.render([M("user", "a"), M("assistant", "b"), M("assistant", "c")], thinking=False)
    with pytest.raises(ValueError):
        M("user", "x", reasoning="r")
    with pytest.raises(ValueError):
        M("system", "x")
    assert M.of({"role": "assistant", "content": "c", "reasoning": "r"}) == M("assistant", "c", "r")
    assert M("assistant", "c", "r").as_api() == {"role": "assistant", "content": "c", "reasoning": "r"}
    assert M("user", "u").as_api() == {"role": "user", "content": "u"}
    with pytest.raises(ValueError):
        M.of({"role": "user", "content": "x", "name": "bob"})
    with pytest.raises(ValueError, match="assistant turn"):
        chat.unit_text(fmt, [M("user", "a")])


def test_head_think_option_substitution() -> None:
    """B0 (F10): Qwen3.8's thinking-on head is ``head_think`` with the reasoning-effort option substituted (Gemma's
    mechanism); a caller without the flag is refused for such a format."""
    f8 = chat.chat_format("qwen3_8", {"reasoning_effort": "low"})
    assert f8.head_for(True).startswith("<|im_start|>system\nReasoning effort is set to low.")
    assert f8.head_for(True).endswith(f8.head) and f8.head_for(False) == f8.head
    assert chat.chat_format("qwen3_8", {"reasoning_effort": "medium"}).head_for(True) == f8.head
    with pytest.raises(ValueError, match="thinking"):
        f8.head_for(None)
    assert _fmt("qwen3").head_for(None) == _fmt("qwen3").head
    assert f8.opener(True) == f8.head_for(True)[: -len(f8.user_open)] and f8.opener(False) == ""


# ------------------------------------------------------------------------------------------------- ids
@cache
def _tok(name: str):
    from huggingface_hub import constants
    from transformers import AutoTokenizer

    _opts, _stem, model, own = FORMATS[name]
    spec = load_model(model)
    try:
        if own:
            return AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision, local_files_only=True)
        return registry.load_tokenizer(spec, cache_dir=constants.HF_HUB_CACHE, local_files_only=True)
    except Exception:  # noqa: BLE001
        return None


def _need(name: str):
    tok = _tok(name)
    if tok is None:
        pytest.skip(f"tokenizer files of {FORMATS[name][2]} not in the local HF cache")
    return tok


@pytest.mark.parametrize("name", sorted(FORMATS))
@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("thinking", [True, False])
def test_conversation_ids_vs_tokenizer_template(name: str, case: str, thinking: bool) -> None:
    tok, fmt, hist = _need(name), _fmt(name), CASES[case]
    assert tok.chat_template == (DATA / f"{FORMATS[name][1]}_chat_template.jinja").read_text()
    ids, split = chat.conversation_ids(fmt, tok, hist, FINAL, thinking=thinking)
    want = _prompt_text(name, hist, FINAL, thinking)
    if not (name == "glm5" and not thinking):
        kw = {k: v for k, v in _kwargs(name, thinking).items() if k not in ("bos_token", "eos_token")}
        out = tok.apply_chat_template(_dicts(name, [*hist, M("user", FINAL)]), tokenize=False,
                                      add_generation_prompt=True, **kw)
        assert out == want
    assert ids == chat.encode(tok, want)
    assert ids[:split] == chat.encode(tok, fmt.render(hist, thinking=thinking, then_user=True))
    assert ids[split:] == chat.encode(tok, fmt.user_open + FINAL + fmt.assistant_open(thinking))
    assert chat.conversation_ids(fmt, tok, [], FINAL, thinking=thinking) \
        == chat.prompt_ids(fmt, tok, first="", rest=FINAL, thinking=thinking)


@pytest.mark.parametrize("name", sorted(FORMATS))
def test_check_plain(name: str) -> None:
    tok, fmt = _need(name), _fmt(name)
    marker = fmt.user_open if fmt.user_open.strip() else fmt.assistant_head
    chat.check_plain(tok, ["ordinary text", "x < y | z"], "row")
    with pytest.raises(ValueError, match="special tokens"):
        chat.check_plain(tok, [f"hi {marker} there"], "row")
    with pytest.raises(ValueError, match="special tokens"):
        chat.check_plain(tok, chat.message_texts([M("user", "a"), M("assistant", "b", reasoning=f"{marker}")]), "row")


@pytest.mark.parametrize("name", sorted(FORMATS))
def test_every_prompt_opens_with_the_native_head(name: str) -> None:
    """The mapping protocol D27: the receiver's chat head (``head_for(flag)``, incl. a thinking-on system / effort
    message) is the WHOLE leading run of every eval / stage-2 prompt, one-turn (``prompt_ids``) and chat-history
    (``conversation_ids``: MRCR, stage-2 chat rows) alike, so ``kvt.maps.bridge.head_rows`` swaps exactly the head."""
    tok, fmt = _need(name), _fmt(name)
    for flag in ((False, True) if fmt.supports_thinking else (False,)):
        head = chat.encode(tok, fmt.head_for(flag))
        prompts = [chat.prompt_ids(fmt, tok, first="def f(x):\n    return x\n\n", rest=FINAL, thinking=flag)[0],
                   chat.user_ids(fmt, tok, "Paragraph one. " * 3, thinking=flag)]
        prompts += [chat.conversation_ids(fmt, tok, msgs, FINAL, thinking=flag)[0] for msgs in (HIST, MRCR)]
        for ids in prompts:
            assert ids[:len(head)] == head, (name, flag, tok.decode(ids[:len(head) + 2]))
