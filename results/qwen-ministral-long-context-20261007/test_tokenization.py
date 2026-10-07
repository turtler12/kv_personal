"""CPU-only contract tests for strict cross-tokenizer character alignment."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).with_name("tokenization.py")
SPEC = importlib.util.spec_from_file_location("kv_transfer_tokenization", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

OffsetAlignmentError = MODULE.OffsetAlignmentError
boundary_alignment = MODULE.boundary_alignment
encode_with_offsets = MODULE.encode_with_offsets


class FastMock:
    def __init__(self, ids, offsets, decoded):
        self.ids = ids
        self.offsets = offsets
        self.decoded = decoded
        self.calls = []

    def __call__(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return {"input_ids": self.ids, "offset_mapping": self.offsets}

    def decode(self, ids, **kwargs):
        assert ids == self.ids
        return self.decoded


class RawTekkenMock:
    def __init__(self, ids, pieces):
        self.ids = ids
        self.pieces = pieces
        self.encode_calls = []

    def encode(self, text, *, bos, eos):
        self.encode_calls.append((text, bos, eos))
        return self.ids

    def id_to_byte_piece(self, token_id):
        return self.pieces[token_id]


class NestedTokenizer:
    def __init__(self, raw):
        self.tokenizer = type("Outer", (), {"instruct_tokenizer": type("Instruct", (), {"tokenizer": raw})()})()

    def __call__(self, text, **kwargs):
        raise ValueError("MistralCommonBackend does not support return_offsets_mapping")


def test_fast_offsets_are_preferred_and_special_tokens_are_disabled():
    text = "hé🙂!"
    tokenizer = FastMock([4, 5, 6], [(0, 1), (1, 2), (2, 4)], text)

    ids, offsets = encode_with_offsets(tokenizer, text)

    assert ids == [4, 5, 6]
    assert offsets == [(0, 1), (1, 2), (2, 4)]
    assert tokenizer.calls == [(text, {"add_special_tokens": False, "return_offsets_mapping": True})]


def test_fast_tokenizer_must_reproduce_exact_input():
    tokenizer = FastMock([1], [(0, 3)], "changed")

    with pytest.raises(OffsetAlignmentError, match="reproduce"):
        encode_with_offsets(tokenizer, "cat")


def test_tekken_uses_lossless_bytes_and_projects_split_unicode_monotonically():
    # The two bytes of é and four bytes of 🙂 deliberately split across tokens.
    text = "Aé🙂B"
    raw = RawTekkenMock(
        [10, 11, 12, 13, 14, 15],
        {10: b"A", 11: b"\xc3", 12: b"\xa9", 13: b"\xf0\x9f", 14: b"\x99\x82", 15: b"B"},
    )

    ids, offsets = encode_with_offsets(NestedTokenizer(raw), text)

    assert ids == [10, 11, 12, 13, 14, 15]
    assert offsets == [(0, 1), (1, 1), (1, 2), (2, 2), (2, 3), (3, 4)]
    assert raw.encode_calls == [(text, False, False)]


def test_tekken_rejects_nonreproducing_bytes():
    raw = RawTekkenMock([1], {1: b"not input"})

    with pytest.raises(OffsetAlignmentError, match="do not reproduce"):
        encode_with_offsets(NestedTokenizer(raw), "input")


def test_boundary_alignment_uses_latest_preceding_shared_end_and_zero_fallback():
    source = [(0, 3), (3, 6), (6, 10)]
    target = [(0, 1), (1, 3), (3, 5), (5, 10)]

    assert boundary_alignment(source, target) == [0, 0, 0, 2]


def test_boundary_alignment_with_split_unicode_boundaries_is_monotone():
    source = [(0, 1), (1, 1), (1, 2), (2, 2), (2, 3)]
    target = [(0, 1), (1, 2), (2, 3)]

    assert boundary_alignment(source, target) == [1, 3, 4]
