"""kvt.models.chat: format strings and eval-prompt ids equal the old ``kvt.chat`` / ``kvt.reason.build_ids``
(tests/golden/P1-models/chat_tf{4,5}.json), and every family's one-user-turn ids equal the pinned tokenizer's
``apply_chat_template`` with thinking on and off. Tokenizer tests need the pinned tokenizer files in the local HF cache
(``huggingface_hub.hf_hub_download`` of tokenizer files only); a family whose files are missing is skipped."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import pytest

from kvt.models import chat, registry
from kvt.models.base import StartTokenError, exactly_one_start

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "P1-models"
OLD = {**json.loads((GOLDEN / "chat_tf4.json").read_text()), **json.loads((GOLDEN / "chat_tf5.json").read_text())}
# new (format, options) -> old family name
OLD_NAME = {("qwen3", ()): "qwen3", ("ernie4_5", ()): "ernie4_5", ("mistral3", ()): "mistral3",
            ("glm4_flash", ()): "glm4_flash", ("glm5", ("high",)): "glm5_high", ("glm5", ("max",)): "glm5_max",
            ("glm5", ("low",)): "glm5_low"}
# the model whose tokenizer pin serves each format
MODEL_OF = {"qwen3": "qwen3-8b", "ernie4_5": "ernie-0.3b", "mistral3": "mistral-128b", "glm4_flash": "glm4.7-flash",
            "glm5": "glm5.3", "qwen3_5": "qwen3.5-4b"}
ITEMS = {"a": ("The committee met on 3 March 2019 in Geneva.\n\nIt voted 7-2.  ", "  How many members voted against?"),
         "b": ("Ctx text.", "Q?"),
         "c": ("A user turn without a question.", "")}


def _fmt(name: str, opts: tuple[str, ...]):
    return chat.chat_format(name, {"effort": opts[0]} if opts else {})


@cache
def _tok(repo_model: str, own_repo: bool = False):
    """The pinned tokenizer of model ``repo_model`` (``own_repo``: the model's own repo instead of its tokenizer pin)
    from the local HF cache, or None."""
    from huggingface_hub import constants
    from transformers import AutoTokenizer

    spec = registry.model_spec(repo_model)
    try:
        if own_repo:
            return AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision, local_files_only=True)
        return registry.load_tokenizer(spec, cache_dir=constants.HF_HUB_CACHE, local_files_only=True)
    except Exception:  # noqa: BLE001
        return None


def _need(repo_model: str, own_repo: bool = False):
    tok = _tok(repo_model, own_repo)
    if tok is None:
        pytest.skip(f"tokenizer files of {repo_model} not in the local HF cache")
    return tok


@pytest.mark.parametrize(("name", "opts"), sorted(OLD_NAME))
def test_strings_equal_old(name: str, opts: tuple[str, ...]) -> None:
    fmt, old = _fmt(name, opts), OLD[OLD_NAME[(name, opts)]]
    assert fmt.head == old["head"] and fmt.tail == old["tail"]
    assert fmt.supports_thinking == old["supports_thinking"]
    assert fmt.think_open == old["think_open"] and fmt.think_close == old["think_close"]
    for th in (True, False):   # old assistant_open
        old_open = old["tail"] + (old["think_on"] if (th and old["supports_thinking"]) else old["no_think"])
        assert fmt.assistant_open(th) == old_open
    assert set(old["stop_tokens"]) <= set(fmt.stop)
    # start tokens: the old GLM start_tokens / Mistral BOS guard; ERNIE's head start is now guarded too
    assert fmt.head.startswith("".join(fmt.start))
    if old["start_tokens"]:
        assert list(fmt.start) == old["start_tokens"]


@pytest.mark.parametrize(("name", "opts"), sorted(OLD_NAME))
def test_prompt_ids_equal_old_build_ids(name: str, opts: tuple[str, ...]) -> None:
    fmt, old = _fmt(name, opts), OLD[OLD_NAME[(name, opts)]]
    tok = _need(MODEL_OF[name])
    assert sorted(chat.stop_ids(fmt, tok)) == old["stop_ids"]
    for key, want in old["ids"].items():
        item, think, ctx = key.split("|")
        context, question = ITEMS[item]
        ids, split = _pids(fmt, tok, context if ctx == "ctx=True" else None, question, think == "think=True")
        assert (ids, split) == (want["ids"], want["split"]), key


def _pids(fmt, tok, context: str | None, question: str, thinking: bool) -> tuple[list[int], int]:
    """The old ``reason.build_ids`` join (context.strip() + "\\n\\n" + question.strip()) through ``prompt_ids``."""
    first = "" if context is None else (context.strip() + "\n\n" if question.strip() else context)
    return chat.prompt_ids(fmt, tok, first=first, rest=question.strip(), thinking=thinking)


def _template_ids(tok, messages, **kw) -> list[int]:
    out = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **kw)
    return list(out["input_ids"] if hasattr(out, "keys") else out)


CONTENT = "Some content.\n\nWhat is the answer?"


def test_qwen3_vs_template() -> None:
    fmt, tok = chat.chat_format("qwen3", {}), _need("qwen3-8b")
    for th in (True, False):
        want = _template_ids(tok, [{"role": "user", "content": CONTENT}], enable_thinking=th)
        assert chat.encode(tok, fmt.turn(CONTENT, th)) == want
        ids, split = _pids(fmt, tok, "Some content.", "What is the answer?", th)
        assert ids == want and ids[:split] == chat.encode(tok, fmt.head + "Some content.\n\n")


@pytest.mark.parametrize("model", ["qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b"])
def test_qwen3_5_vs_template(model: str) -> None:
    """Every size renders on / off identically from the flag, although their templates default differently (0.8B /
    2B off, 4B / 9B / 27B on: the defaults are asserted so a template change is noticed)."""
    fmt, tok = chat.chat_format("qwen3_5", {}), _need(model)
    m = [{"role": "user", "content": CONTENT}]
    for th in (True, False):
        want = _template_ids(tok, m, enable_thinking=th)
        assert chat.encode(tok, fmt.turn(CONTENT, th)) == want
        ids, split = _pids(fmt, tok, "Some content.", "What is the answer?", th)
        assert ids == want and ids[:split] == chat.encode(tok, fmt.head + "Some content.\n\n")
    default = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    assert default == fmt.turn(CONTENT, model in ("qwen3.5-4b", "qwen3.5-9b", "qwen3.5-27b"))
    assert sorted(chat.stop_ids(fmt, tok)) == sorted(tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]))


def test_ernie_vs_template() -> None:
    fmt, tok = chat.chat_format("ernie4_5", {}), _need("ernie-0.3b")
    want = _template_ids(tok, [{"role": "user", "content": CONTENT}])
    for th in (True, False):   # no toggle: both flags are the plain turn
        assert _pids(fmt, tok, "Some content.", "What is the answer?", th)[0] \
            == want
    q_only = _template_ids(tok, [{"role": "user", "content": "What is the answer?"}])
    ids, split = _pids(fmt, tok, None, "What is the answer?", True)
    assert ids == q_only and ids[:split] == chat.encode(tok, "<|begin_of_sentence|>User:")
    assert chat.start_ids(fmt, tok) == (ids[0],)


def test_mistral3_vs_template() -> None:
    """Both Mistral models use the 128B's template: system "", reasoning_effort "none", <s> exactly once."""
    fmt, tok = chat.chat_format("mistral3", {}), _need("mistral-128b")
    assert _tok("ministral-3b") is None or _tok("ministral-3b").get_vocab() == tok.get_vocab()
    msgs = [{"role": "system", "content": ""}, {"role": "user", "content": CONTENT}]
    want = _template_ids(tok, msgs, reasoning_effort="none")
    for th in (True, False):
        ids, _ = _pids(fmt, tok, "Some content.", "What is the answer?", th)
        assert ids == want
    assert want[0] == tok.bos_token_id == 1 and want.count(1) == 1
    assert chat.stop_ids(fmt, tok) == {tok.eos_token_id}


def test_glm4_flash_vs_own_template() -> None:
    fmt = chat.chat_format("glm4_flash", {})
    own = _need("glm4.7-flash", own_repo=True)   # Flash's own repo carries its template
    tok = _need("glm4.7-flash")                  # the pinned (GLM-5.3) tokenizer: identical vocabulary
    assert own.get_vocab() == tok.get_vocab()
    for th in (True, False):
        text = own.apply_chat_template([{"role": "user", "content": CONTENT}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=th)
        assert text == fmt.turn(CONTENT, th)
        ids, _ = _pids(fmt, tok, "Some content.", "What is the answer?", th)
        assert ids == _template_ids(own, [{"role": "user", "content": CONTENT}], enable_thinking=th)


@pytest.mark.parametrize("effort", ["max", "high", "low"])
def test_glm5_vs_template(effort: str) -> None:
    """Thinking on = the template's generation prompt; off = the empty think block of a rendered non-thinking
    assistant turn."""
    fmt, tok = chat.chat_format("glm5", {"effort": effort}), _need("glm5.3")
    m = [{"role": "user", "content": CONTENT}]
    on = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, reasoning_effort=effort)
    assert on == fmt.turn(CONTENT, True)
    hist = tok.apply_chat_template(m + [{"role": "assistant", "content": "ANS"}], tokenize=False,
                                   reasoning_effort=effort)
    assert hist.startswith(fmt.turn(CONTENT, False) + "ANS")
    ids, _ = _pids(fmt, tok, "Some content.", "What is the answer?", True)
    assert ids == _template_ids(tok, m, reasoning_effort=effort)
    assert ids[:2] == list(chat.start_ids(fmt, tok)) == [154822, 154824]
    assert sorted(chat.stop_ids(fmt, tok)) == [154820, 154827, 154829]


@pytest.mark.parametrize("name", sorted(MODEL_OF))
def test_eos_is_a_stop_token(name: str) -> None:
    """Old stop ids = stop tokens + the tokenizer's eos; every format lists the eos explicitly."""
    tok = _need(MODEL_OF[name])
    fmt = registry.model_spec(MODEL_OF[name])
    assert tok.eos_token_id in chat.stop_ids(chat.for_spec(fmt), tok)


def test_seq_prefix_and_raw_ids() -> None:
    for model, want in (("mistral-128b", (1,)), ("glm5.3", (154822, 154824)), ("qwen3-8b", ()), ("ernie-0.3b", ())):
        spec = registry.model_spec(model)
        tok = _need(model)
        assert chat.seq_prefix_ids(spec, tok) == want
        ids = chat.raw_ids(spec, tok, "Plain document text.")
        assert tuple(ids[: len(want)]) == want and ids[len(want):] == chat.encode(tok, "Plain document text.")
    spec = registry.model_spec("mistral-128b")
    with pytest.raises(StartTokenError):
        chat.raw_ids(spec, _need("mistral-128b"), "<s>doubled")


def test_user_and_tail_ids() -> None:
    fmt, tok = chat.chat_format("mistral3", {}), _need("mistral-128b")
    ids = chat.user_ids(fmt, tok, CONTENT)
    assert ids == chat.encode(tok, fmt.head + CONTENT) and ids[0] == 1
    assert chat.tail_ids(fmt, tok, True) == chat.encode(tok, "[/INST]")
    with pytest.raises(StartTokenError):   # the shared guard refuses a doubled head start
        exactly_one_start(chat.encode(tok, "<s><s>x"), chat.start_ids(fmt, tok))


def test_options_validated() -> None:
    assert set(chat.FORMATS) == {"qwen3", "qwen3_5", "mistral3", "ernie4_5", "glm4_flash", "glm5", "gemma4",
                                 "gemma4_e2b"}
    with pytest.raises(ValueError):
        chat.chat_format("glm5", {})
    with pytest.raises(ValueError):
        chat.chat_format("glm5", {"effort": "medium"})
    with pytest.raises(ValueError):
        chat.chat_format("qwen3", {"effort": "high"})
    with pytest.raises(KeyError):
        chat.chat_format("glm4", {})
    f = chat.chat_format("glm5", {"effort": "high"})
    assert f.chosen == {"effort": "high"} and "{effort}" not in f.head
    assert f.strip_stops("answer<|user|>") == "answer"
