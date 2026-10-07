"""CPU-only tests for tokenizer-derived chat framing."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


SPEC = importlib.util.spec_from_file_location("kv_transfer_chat_protocol", Path(__file__).with_name("chat_protocol.py"))
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

ChatProtocol = MODULE.ChatProtocol
ChatProtocolError = MODULE.ChatProtocolError


class TemplateMock:
    def __init__(self, front, back, token_ids, *, rejects_thinking=False):
        self.front = list(front)
        self.back = list(back)
        self.token_ids = dict(token_ids)
        self.rejects_thinking = rejects_thinking
        self.template_calls = []

    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": self.token_ids[text]}

    def apply_chat_template(self, messages, **kwargs):
        self.template_calls.append((messages, kwargs))
        if self.rejects_thinking and "enable_thinking" in kwargs:
            raise ValueError("Kwargs ['enable_thinking'] are not supported")
        content = messages[0]["content"]
        return self.front + self.token_ids[content] + self.back


def test_build_locates_plain_sentinel_and_disables_qwen_thinking():
    sentinel = "sentinel"
    tokenizer = TemplateMock([151644, 872, 198], [151645, 198, 151644], {sentinel: [91, 92]})

    protocol = ChatProtocol.build(tokenizer, sentinel=sentinel)

    assert protocol.front == (151644, 872, 198)
    assert protocol.back == (151645, 198, 151644)
    assert protocol.thinking_disabled is True
    assert tokenizer.template_calls[0][1]["enable_thinking"] is False
    assert protocol.prefix([7, 8]) == [151644, 872, 198, 7, 8]
    assert protocol.suffix([9]) == [9, 151645, 198, 151644]
    assert protocol.assemble([7, 8], [9]) == [151644, 872, 198, 7, 8, 9, 151645, 198, 151644]


def test_build_retries_mistralcommon_without_unsupported_thinking_kwarg():
    tokenizer = TemplateMock([1, 3], [4], {"sentinel": [55]}, rejects_thinking=True)

    protocol = ChatProtocol.build(tokenizer, sentinel="sentinel")

    assert protocol.front == (1, 3)
    assert protocol.back == (4,)
    assert protocol.thinking_disabled is False
    assert len(tokenizer.template_calls) == 2
    assert "enable_thinking" not in tokenizer.template_calls[1][1]


def test_build_rejects_missing_or_ambiguous_plain_sentinel_span():
    class Ambiguous(TemplateMock):
        def apply_chat_template(self, messages, **kwargs):
            return [1, 9, 9, 2, 9, 9, 3]

    with pytest.raises(ChatProtocolError, match="one un-specialized"):
        ChatProtocol.build(Ambiguous([], [], {"sentinel": [9, 9]}), sentinel="sentinel")


def test_build_rejects_batched_template_result():
    class Batched(TemplateMock):
        def apply_chat_template(self, messages, **kwargs):
            return [[1, 2, 3]]

    with pytest.raises(ChatProtocolError, match="unbatched"):
        ChatProtocol.build(Batched([], [], {"sentinel": [2]}), sentinel="sentinel")
