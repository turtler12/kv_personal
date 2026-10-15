"""Strict token-to-character alignment for text-only KV-cache handoff.

The adapter intentionally refuses to invent offsets.  It supports ordinary
Hugging Face fast tokenizers via their offset mapping and Transformers 5's
``MistralCommonBackend``/Tekken path via Tekken's lossless token-byte API.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from typing import Any
import json
import operator
import unicodedata


class OffsetAlignmentError(ValueError):
    """Raised when a tokenizer cannot prove an exact mapping to the input."""


def encode_with_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Encode plain ``text`` without special tokens and return character spans.

    A tokenizer-provided fast offset mapping is preferred. Fast IDs must decode
    exactly, or prove declared NFC normalization against backend encodings of
    both original and normalized text. Original-character spans stay unchanged;
    complex NFC additionally carries certified fully consumed boundaries.
    ``MistralCommonBackend``
    deliberately rejects that API, so its nested Tekkenizer is encoded with
    ``bos=False, eos=False`` and each token is recovered with
    ``id_to_byte_piece``.  The concatenated bytes must be exactly
    ``text.encode('utf-8')``.

    Tekken tokens can end in the middle of a UTF-8 code point.  Such a byte
    boundary projects to the number of *complete* preceding characters; this
    produces monotone spans without fabricating a character boundary.  For
    example, the first byte of ``é`` has a zero-width span and the final byte
    ends at the character boundary.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")

    fast_error: Exception | None = None
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    except (TypeError, ValueError, NotImplementedError, AttributeError) as exc:
        fast_error = exc
    else:
        # Once a tokenizer claims to support the API, malformed mappings are a
        # hard error.  Do not quietly reinterpret them as a different backend.
        ids, offsets = _fast_ids_and_offsets(encoded)
        _validate_offsets(text, ids, offsets)
        offsets = _require_verified_fast_decode(tokenizer, ids, offsets, text)
        return ids, offsets

    raw = _tekken_raw_tokenizer(tokenizer)
    if raw is None:
        raise OffsetAlignmentError(
            "tokenizer did not provide offsets and is not a supported MistralCommon/Tekken tokenizer"
        ) from fast_error
    return _encode_tekken_with_offsets(raw, text)


def boundary_alignment(
    source_offsets: Sequence[tuple[int, int]], target_offsets: Sequence[tuple[int, int]]
) -> list[int]:
    """Map every target token to the latest preceding *shared* source boundary.

    Boundaries are token end-character offsets.  A target ending at a shared
    boundary maps to the last source token ending there.  A target ending
    between shared boundaries reuses the source token at the latest earlier
    shared boundary.  Before the first shared boundary the required fallback is
    source token ``0``.  This is monotone and follows HeteroFold's shared-end
    boundary rule rather than estimating token overlap. Complex-NFC metadata
    restricts source candidates to certified fully consumed unit ends and uses
    conservative completed-unit anchors for targets; raw spans are not evidence
    of consumption after composition, expansion, or reordering.
    """
    source = _coerce_offsets(source_offsets, "source_offsets")
    target = _coerce_offsets(target_offsets, "target_offsets")
    if not target:
        return []
    if not source:
        raise OffsetAlignmentError("cannot align non-empty target offsets to empty source offsets")

    # Duplicate ends can arise when token bytes split one Unicode code point;
    # use the latest source state at that completed-character boundary.
    source_ends = _alignment_ends(source_offsets, source, source=True)
    target_ends = _alignment_ends(target_offsets, target, source=False)
    source_by_end = {end: index for index, end in enumerate(source_ends) if end is not None}
    shared_ends = sorted(set(source_by_end).intersection(target_ends))

    aligned: list[int] = []
    shared_index = 0
    last_source = 0
    for target_end in target_ends:
        while shared_index < len(shared_ends) and shared_ends[shared_index] <= target_end:
            last_source = source_by_end[shared_ends[shared_index]]
            shared_index += 1
        aligned.append(last_source)
    return aligned


def _fast_ids_and_offsets(encoded: Any) -> tuple[list[int], list[tuple[int, int]]]:
    try:
        ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
    except (TypeError, KeyError) as exc:
        raise OffsetAlignmentError("fast tokenizer result lacks input_ids or offset_mapping") from exc
    if _looks_batched(ids) or _looks_batched(offsets):
        raise OffsetAlignmentError("encode_with_offsets expects one unbatched text input")
    try:
        ids_out = [_integer(token_id) for token_id in ids]
        offsets_out = [(_integer(start), _integer(end)) for start, end in offsets]
    except (TypeError, ValueError) as exc:
        raise OffsetAlignmentError("fast tokenizer returned malformed ids or offsets") from exc
    return ids_out, offsets_out


def _looks_batched(value: Any) -> bool:
    # An unbatched offset entry itself is a tuple.  HF's batched encodings use
    # an outer list, so only that form is accepted as a batch marker here.
    return bool(value) and isinstance(value[0], list)


def _validate_offsets(text: str, ids: Sequence[int], offsets: Sequence[tuple[int, int]]) -> None:
    if len(ids) != len(offsets):
        raise OffsetAlignmentError("token id and offset counts differ")
    previous_start = previous_end = 0
    for index, (start, end) in enumerate(offsets):
        if not 0 <= start <= end <= len(text):
            raise OffsetAlignmentError(f"invalid character offset at token {index}: {(start, end)!r}")
        if start < previous_start or end < previous_end:
            raise OffsetAlignmentError("token offsets are not monotone")
        previous_start, previous_end = start, end


def _require_verified_fast_decode(
    tokenizer: Any, ids: Sequence[int], offsets: Sequence[tuple[int, int]], text: str
) -> list[tuple[int, int]]:
    try:
        decoded = tokenizer.decode(
            list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise OffsetAlignmentError("cannot verify that fast-tokenizer ids reproduce the input") from exc
    if decoded == text:
        return list(offsets)

    # Backend ORIGINAL offsets alone cannot prove consumption: composing e +
    # acute can put the composed token at (0, 1), consuming a future raw mark.
    # Pointwise substitutions preserve coordinates; general NFC needs explicit
    # certified boundaries from a second encoding of the normalized input.
    try:
        backend = tokenizer.backend_tokenizer
        normalizer = backend.normalizer
        declaration = json.loads(normalizer.__getstate__())
        if declaration != {"type": "NFC"}:
            raise OffsetAlignmentError("decode mismatch requires an explicitly declared NFC normalizer")
        normalized = unicodedata.normalize("NFC", text)
        pointwise = [unicodedata.normalize("NFC", character) for character in text]
        if decoded != normalized or normalizer.normalize_str(text) != normalized:
            raise OffsetAlignmentError("fast-tokenizer ids do not reproduce the declared NFC-normalized input")
        encoding = backend.encode(text, add_special_tokens=False)
        backend_ids, backend_offsets = _fast_ids_and_offsets(
            {"input_ids": encoding.ids, "offset_mapping": encoding.offsets}
        )
        _validate_offsets(text, backend_ids, backend_offsets)
        if backend_ids != list(ids) or backend_offsets != list(offsets):
            raise OffsetAlignmentError("fast API and original-input backend IDs or offsets disagree")
        if backend.decode(backend_ids, skip_special_tokens=False) != normalized:
            raise OffsetAlignmentError("backend IDs do not reproduce the declared NFC-normalized input")
        if all(len(character) == 1 for character in pointwise) and "".join(pointwise) == normalized:
            return list(offsets)
        normalized_encoding = backend.encode(normalized, add_special_tokens=False)
        normalized_ids, normalized_offsets = _fast_ids_and_offsets(
            {"input_ids": normalized_encoding.ids, "offset_mapping": normalized_encoding.offsets}
        )
        _validate_offsets(normalized, normalized_ids, normalized_offsets)
        if normalized_ids != list(ids) or backend.decode(normalized_ids, skip_special_tokens=False) != normalized:
            raise OffsetAlignmentError("original and normalized encodings do not prove identical token IDs")
        return _certified_nfc_offsets(text, normalized, offsets, normalized_offsets)
    except OffsetAlignmentError:
        raise
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        raise OffsetAlignmentError(
            "fast-tokenizer ids do not reproduce the input exactly and NFC alignment cannot be verified"
        ) from exc


class _NormalizedOffsets(list[tuple[int, int]]):
    """Original spans plus conservative consumption evidence for complex NFC."""

    def __init__(self, offsets, certified_source_ends, completed_original_ends, original_length):
        super().__init__(offsets)
        self.original_spans = tuple(offsets)
        self.certified_source_ends = tuple(certified_source_ends)
        self.completed_original_ends = tuple(completed_original_ends)
        self.original_length = original_length


def _certified_nfc_offsets(text, normalized, original_offsets, normalized_offsets):
    # ASCII starters are conservative normalization cuts. A unit consists of
    # an ASCII character and the following non-ASCII run, or a leading run.
    # Verify the actual whole-string identity rather than assuming Unicode
    # combining classes or Hangul composition tables define sufficient cuts.
    cuts = [0] + [index for index, character in enumerate(text) if index and ord(character) < 128] + [len(text)]
    units = [unicodedata.normalize("NFC", text[start:end]) for start, end in zip(cuts, cuts[1:])]
    if "".join(units) != normalized or any(not unit for unit in units):
        raise OffsetAlignmentError("NFC units do not reproduce whole-string normalization")
    unit_ends = []
    end = 0
    for unit in units:
        end += len(unit)
        unit_ends.append(end)

    certified, completed = [], []
    unit_index = 0
    for token_index, (_, end) in enumerate(normalized_offsets):
        nonoverlapping = (token_index + 1 == len(normalized_offsets)
                          or normalized_offsets[token_index + 1][0] >= end)
        while unit_index < len(unit_ends) and (
            unit_ends[unit_index] < end or (unit_ends[unit_index] == end and nonoverlapping)
        ):
            unit_index += 1
        anchor = cuts[unit_index] if unit_index else 0
        exact = (unit_index > 0 and unit_ends[unit_index - 1] == end and nonoverlapping)
        completed.append(anchor)
        certified.append(anchor if exact else None)
    return _NormalizedOffsets(original_offsets, certified, completed, len(text))


def _alignment_ends(original, coerced, *, source):
    if not isinstance(original, _NormalizedOffsets):
        return [end for _, end in coerced]
    certified = original.certified_source_ends
    completed = original.completed_original_ends
    if (tuple(coerced) != original.original_spans or len(certified) != len(coerced)
            or len(completed) != len(coerced)):
        raise OffsetAlignmentError("normalized offset metadata no longer matches original spans")
    previous_completed = previous_certified = 0
    try:
        length = _integer(original.original_length)
        if length < 0 or any(end > length for _, end in coerced):
            raise OffsetAlignmentError("normalized original length is inconsistent with spans")
        for certificate, anchor in zip(certified, completed):
            anchor = _integer(anchor)
            if not previous_completed <= anchor <= length:
                raise OffsetAlignmentError("normalized completed boundaries must be monotone and in range")
            if certificate is not None:
                certificate = _integer(certificate)
                if not previous_certified <= certificate == anchor:
                    raise OffsetAlignmentError("normalized certified boundary must equal the completed anchor")
                previous_certified = certificate
            previous_completed = anchor
    except (TypeError, ValueError) as exc:
        raise OffsetAlignmentError("malformed normalized boundary metadata") from exc
    return list(certified if source else completed)


def _integer(value: Any) -> int:
    """Reject truncation/coercion of malformed token IDs and character offsets."""
    if isinstance(value, bool):
        raise TypeError("boolean is not a token ID or character offset")
    return operator.index(value)


def _tekken_raw_tokenizer(tokenizer: Any) -> Any | None:
    """Return the raw MistralCommon tokenizer only when its lossless API exists."""
    try:
        raw = tokenizer.tokenizer.instruct_tokenizer.tokenizer
    except AttributeError:
        return None
    if not callable(getattr(raw, "encode", None)) or not callable(getattr(raw, "id_to_byte_piece", None)):
        return None
    return raw


def _encode_tekken_with_offsets(raw: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    try:
        ids = [int(token_id) for token_id in raw.encode(text, bos=False, eos=False)]
    except (TypeError, ValueError, AttributeError) as exc:
        raise OffsetAlignmentError("Tekken tokenizer failed to encode plain text") from exc

    pieces: list[bytes] = []
    for token_id in ids:
        try:
            piece = raw.id_to_byte_piece(token_id)
        except (TypeError, ValueError, AttributeError) as exc:
            raise OffsetAlignmentError(f"cannot recover lossless bytes for token {token_id}") from exc
        if not isinstance(piece, bytes):
            raise OffsetAlignmentError("Tekken id_to_byte_piece must return bytes")
        pieces.append(piece)

    expected = text.encode("utf-8")
    if b"".join(pieces) != expected:
        raise OffsetAlignmentError("Tekken token bytes do not reproduce the input text exactly")

    byte_ends = _utf8_character_byte_ends(text)
    offsets: list[tuple[int, int]] = []
    byte_start = 0
    for piece in pieces:
        byte_end = byte_start + len(piece)
        offsets.append((_byte_to_complete_char(byte_ends, byte_start), _byte_to_complete_char(byte_ends, byte_end)))
        byte_start = byte_end
    return ids, offsets


def _utf8_character_byte_ends(text: str) -> list[int]:
    ends = [0]
    byte_end = 0
    for character in text:
        byte_end += len(character.encode("utf-8"))
        ends.append(byte_end)
    return ends


def _byte_to_complete_char(character_byte_ends: Sequence[int], byte_offset: int) -> int:
    """Project a byte position to the count of fully complete UTF-8 characters."""
    return bisect_right(character_byte_ends, byte_offset) - 1


def _coerce_offsets(
    offsets: Sequence[tuple[int, int]], name: str
) -> list[tuple[int, int]]:
    try:
        out = [(_integer(start), _integer(end)) for start, end in offsets]
    except (TypeError, ValueError) as exc:
        raise OffsetAlignmentError(f"{name} must contain (start, end) pairs") from exc
    previous_start = previous_end = 0
    for index, (start, end) in enumerate(out):
        if start < 0 or start > end:
            raise OffsetAlignmentError(f"invalid {name}[{index}]={start, end!r}")
        if start < previous_start or end < previous_end:
            raise OffsetAlignmentError(f"{name} must be monotone")
        previous_start, previous_end = start, end
    return out
