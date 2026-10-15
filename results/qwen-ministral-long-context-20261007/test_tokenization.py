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


class RealFastAdapter:
    """Use a real Rust byte-level backend without downloading any model files."""
    def __init__(self, normalizer=None):
        from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers
        vocabulary = {character: index for index, character in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
        self.backend_tokenizer = Tokenizer(models.BPE(vocab=vocabulary, merges=[]))
        self.backend_tokenizer.normalizer = normalizer if normalizer is not None else normalizers.NFC()
        self.backend_tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        self.backend_tokenizer.decoder = decoders.ByteLevel()

    def __call__(self, text, **kwargs):
        assert kwargs == dict(add_special_tokens=False, return_offsets_mapping=True)
        encoding = self.backend_tokenizer.encode(text, add_special_tokens=False)
        return dict(input_ids=encoding.ids, offset_mapping=encoding.offsets)

    def decode(self, ids, **kwargs):
        assert kwargs == dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return self.backend_tokenizer.decode(ids, skip_special_tokens=False)


@pytest.mark.parametrize('text', ['DEΩ (V)', '🙂Ω K Å'])
def test_declared_nfc_keeps_real_backend_original_character_offsets(text):
    import unicodedata
    tokenizer = RealFastAdapter()
    original = tokenizer.backend_tokenizer.encode(text, add_special_tokens=False)
    ids, offsets = encode_with_offsets(tokenizer, text)
    assert ids == original.ids
    assert offsets == original.offsets
    assert tokenizer.backend_tokenizer.decode(ids) == unicodedata.normalize('NFC', text)
    assert text != unicodedata.normalize('NFC', text)
    assert all(0 <= start <= end <= len(text) for start, end in offsets)


@pytest.mark.parametrize('text', ['e\u0301X', 'a\u0315\u0300Z', '\u1100\u1161Z',
                                  '🙂e\u0301 Ω', '\u0344'])
def test_complex_nfc_only_certifies_fully_consumed_normalization_units(text):
    import unicodedata
    tokenizer = RealFastAdapter()
    ids, offsets = encode_with_offsets(tokenizer, text)
    assert isinstance(offsets, MODULE._NormalizedOffsets)
    original = tokenizer.backend_tokenizer.encode(text, add_special_tokens=False)
    assert list(offsets) == original.offsets
    assert ids == original.ids
    for index, certificate in enumerate(offsets.certified_source_ends):
        if certificate is not None:
            assert tokenizer.backend_tokenizer.decode(ids[:index + 1]) == unicodedata.normalize('NFC', text[:certificate])
        anchor = offsets.completed_original_ends[index]
        assert tokenizer.backend_tokenizer.decode(ids[:index + 1]).startswith(unicodedata.normalize('NFC', text[:anchor]))
    target = [(i, i + 1) for i in range(len(text))]
    aligned = boundary_alignment(offsets, target)
    for selected, (_, end) in zip(aligned, target):
        if selected:  # Explicit source-index-zero fallback is intentionally retained.
            assert offsets.certified_source_ends[selected] is not None
            assert offsets.certified_source_ends[selected] <= end


def test_accepted_pointwise_nfc_preserves_every_original_prefix():
    import unicodedata
    text = 'AΩKÅ🙂Z'
    tokenizer = RealFastAdapter()
    ids, offsets = encode_with_offsets(tokenizer, text)
    pointwise = ''.join(unicodedata.normalize('NFC', character) for character in text)
    for boundary in range(len(text) + 1):
        assert pointwise[:boundary] == unicodedata.normalize('NFC', text[:boundary])
    for index, (_, end) in enumerate(offsets):
        # Byte-level tokens can split a code point; test completed character ends.
        if index + 1 == len(offsets) or offsets[index + 1][1] != end:
            assert tokenizer.backend_tokenizer.decode(ids[:index + 1]) == unicodedata.normalize('NFC', text[:end])


def test_normalized_coordinate_api_offsets_are_rejected_even_with_valid_decode():
    class DriftingAdapter(RealFastAdapter):
        def __call__(self, text, **kwargs):
            encoded = super().__call__(text, **kwargs)
            encoded['offset_mapping'][-1] = (0, 1)
            return encoded
    with pytest.raises(OffsetAlignmentError, match='original-input backend IDs or offsets disagree'):
        encode_with_offsets(DriftingAdapter(), 'ΩX')


def test_fast_api_ids_must_match_backend_even_when_wrapper_decode_claims_nfc():
    class WrongIDs(RealFastAdapter):
        def __call__(self, text, **kwargs):
            encoded = super().__call__(text, **kwargs)
            encoded['input_ids'][0] += 1
            return encoded
        def decode(self, ids, **kwargs):
            return 'Ω'
    with pytest.raises(OffsetAlignmentError, match='original-input backend IDs or offsets disagree'):
        encode_with_offsets(WrongIDs(), 'Ω')


@pytest.mark.parametrize('kind', ['NFKC', 'NFD', 'Sequence'])
def test_other_or_compound_normalizers_do_not_enable_decode_exception(kind):
    from tokenizers import normalizers
    normalizer = normalizers.Sequence([normalizers.NFC()]) if kind == 'Sequence' else getattr(normalizers, kind)()
    text = 'e\u0301' if kind != 'NFD' else 'é'
    with pytest.raises(OffsetAlignmentError, match='explicitly declared NFC'):
        encode_with_offsets(RealFastAdapter(normalizer), text)


def test_arbitrary_decode_change_is_rejected_despite_declared_nfc():
    class WrongDecode(RealFastAdapter):
        def decode(self, ids, **kwargs):
            return 'unrelated'
    with pytest.raises(OffsetAlignmentError, match='declared NFC-normalized input'):
        encode_with_offsets(WrongDecode(), 'Ω')


@pytest.mark.parametrize('offsets', [[(0.5, 1)], [('0', 1)], [(False, 1)], [(1, 0)],
                                   [(0, 2)], [(0, 1), (0, 0)]])
def test_malformed_fast_offsets_remain_hard_failures(offsets):
    tokenizer = FastMock(list(range(len(offsets))), offsets, 'x')
    with pytest.raises(OffsetAlignmentError):
        encode_with_offsets(tokenizer, 'x')


@pytest.mark.parametrize('offsets', [[(0.5, 1)], [('0', 1)], [(False, 1)]])
def test_malformed_boundary_coordinates_are_not_coerced(offsets):
    with pytest.raises(OffsetAlignmentError):
        boundary_alignment(offsets, [(0, 1)])


def test_raw_fast_real_backend_path_remains_unchanged():
    tokenizer = RealFastAdapter()
    text = 'Plain text é🙂'
    expected = tokenizer.backend_tokenizer.encode(text, add_special_tokens=False)
    assert encode_with_offsets(tokenizer, text) == (expected.ids, expected.offsets)


def test_declared_nfc_must_also_match_normalizer_execution():
    from types import SimpleNamespace
    tokenizer = FastMock([1], [(0, 1)], 'Ω')
    tokenizer.backend_tokenizer = SimpleNamespace(normalizer=SimpleNamespace(
        __getstate__=lambda: b'{"type":"NFC"}', normalize_str=lambda text: 'not NFC'))
    with pytest.raises(OffsetAlignmentError, match='declared NFC-normalized input'):
        encode_with_offsets(tokenizer, 'Ω')


def test_backend_decoder_must_agree_with_declared_nfc_and_wrapper():
    from types import SimpleNamespace
    tokenizer = RealFastAdapter()
    backend = tokenizer.backend_tokenizer
    tokenizer.backend_tokenizer = SimpleNamespace(
        normalizer=backend.normalizer, encode=backend.encode,
        decode=lambda ids, **kwargs: 'wrong decoder')
    tokenizer.decode = lambda ids, **kwargs: 'Ω'
    with pytest.raises(OffsetAlignmentError, match='backend IDs do not reproduce'):
        encode_with_offsets(tokenizer, 'Ω')


@pytest.mark.parametrize('ids', [[1.5], ['1'], [True]])
def test_malformed_token_ids_are_not_silently_coerced(ids):
    with pytest.raises(OffsetAlignmentError, match='malformed ids or offsets'):
        encode_with_offsets(FastMock(ids, [(0, 1)], 'x'), 'x')


def crossing_byte_adapter():
    from tokenizers import models, pre_tokenizers
    vocabulary = {character: index for index, character in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocabulary['©X'] = len(vocabulary)
    tokenizer = RealFastAdapter()
    tokenizer.backend_tokenizer.model = models.BPE(vocab=vocabulary, merges=[('©', 'X')])
    return tokenizer


def test_partial_utf8_token_crossing_unit_end_cannot_certify_boundary():
    tokenizer = crossing_byte_adapter()
    ids, offsets = encode_with_offsets(tokenizer, 'Ae\u0301X')
    normalized = tokenizer.backend_tokenizer.encode('AéX', add_special_tokens=False)
    assert normalized.offsets == [(0, 1), (1, 2), (1, 3)]
    assert offsets.certified_source_ends == (1, None, 4)
    assert offsets.completed_original_ends == (1, 1, 4)
    assert boundary_alignment(offsets, [(0, 1), (1, 2), (2, 3), (3, 4)]) == [0, 0, 0, 2]
    # Both bytes of é are not available until the token that also contains X.
    assert tokenizer.backend_tokenizer.decode(ids[:2]) == 'A�'
    assert tokenizer.backend_tokenizer.decode(ids) == 'AéX'


def test_initial_fallback_does_not_invent_a_consumed_combining_unit():
    _, offsets = encode_with_offsets(crossing_byte_adapter(), 'e\u0301X')
    assert offsets.certified_source_ends == (None, 3)
    assert offsets.completed_original_ends == (0, 3)
    assert boundary_alignment(offsets, [(0, 1), (1, 2), (2, 3)]) == [0, 0, 1]


def test_target_complex_metadata_uses_completed_anchors_not_raw_token_ends():
    _, target = encode_with_offsets(RealFastAdapter(), 'Ae\u0301X')
    assert target.certified_source_ends == (1, None, 3, 4)
    assert target.completed_original_ends == (1, 1, 3, 4)
    # The first byte of normalized é cannot claim completed raw boundary2.
    assert boundary_alignment([(0, 1), (1, 2), (2, 3), (3, 4)], target) == [0, 0, 2, 3]


def test_backend_reencoding_normalized_text_must_preserve_ids():
    from types import SimpleNamespace
    tokenizer = RealFastAdapter()
    backend = tokenizer.backend_tokenizer
    original_encode = backend.encode
    def changed_encode(text, **kwargs):
        result = original_encode(text, **kwargs)
        ids = list(result.ids)
        if text == 'éX':
            ids[0] += 1
        return SimpleNamespace(ids=ids, offsets=result.offsets)
    tokenizer.backend_tokenizer = SimpleNamespace(normalizer=backend.normalizer,
                                                   encode=changed_encode, decode=backend.decode)
    with pytest.raises(OffsetAlignmentError, match='identical token IDs'):
        encode_with_offsets(tokenizer, 'e\u0301X')


def test_normalized_coordinate_spans_are_validated_independently():
    from types import SimpleNamespace
    tokenizer = RealFastAdapter()
    backend = tokenizer.backend_tokenizer
    def malformed_encode(text, **kwargs):
        result = backend.encode(text, **kwargs)
        offsets = list(result.offsets)
        if text == 'éX':
            offsets[-1] = (1, 99)
        return SimpleNamespace(ids=result.ids, offsets=offsets)
    tokenizer.backend_tokenizer = SimpleNamespace(normalizer=backend.normalizer,
                                                   encode=malformed_encode, decode=backend.decode)
    with pytest.raises(OffsetAlignmentError, match='invalid character offset'):
        encode_with_offsets(tokenizer, 'e\u0301X')


@pytest.mark.parametrize('mutation', ['spans', 'length', 'boolean', 'backwards', 'certification'])
def test_malformed_consumption_metadata_is_rejected_before_coercion(mutation):
    _, offsets = encode_with_offsets(RealFastAdapter(), 'Ae\u0301X')
    if mutation == 'spans':
        offsets[-1] = (3, 5)
    elif mutation == 'length':
        offsets.completed_original_ends = (1,)
    elif mutation == 'boolean':
        offsets.certified_source_ends = (True, None, 3, 4)
    elif mutation == 'backwards':
        offsets.completed_original_ends = (1, 0, 3, 4)
    else:
        offsets.certified_source_ends = (1, None, 2, 4)
    with pytest.raises(OffsetAlignmentError):
        boundary_alignment(offsets, [(0, 1), (1, 4)])
    with pytest.raises(OffsetAlignmentError):
        boundary_alignment([(0, 1), (1, 4)], offsets)


def test_pointwise_and_ascii_offsets_do_not_gain_complex_metadata():
    for text in ('ASCII unchanged', 'ΩKÅ'):
        _, offsets = encode_with_offsets(RealFastAdapter(), text)
        assert type(offsets) is list
