"""Strict token-to-character alignment for text-only KV-cache handoff.

The adapter intentionally refuses to invent offsets.  It supports ordinary
Hugging Face fast tokenizers via their offset mapping and Transformers 5's
``MistralCommonBackend``/Tekken path via Tekken's lossless token-byte API.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from typing import Any


class OffsetAlignmentError(ValueError):
    """Raised when a tokenizer cannot prove an exact mapping to the input."""


def encode_with_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Encode plain ``text`` without special tokens and return character spans.

    A tokenizer-provided fast offset mapping is preferred.  ``MistralCommonBackend``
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
        _require_exact_decode(tokenizer, ids, text)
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
    boundary rule rather than estimating token overlap.
    """
    source = _coerce_offsets(source_offsets, "source_offsets")
    target = _coerce_offsets(target_offsets, "target_offsets")
    if not target:
        return []
    if not source:
        raise OffsetAlignmentError("cannot align non-empty target offsets to empty source offsets")

    # Duplicate ends can arise when token bytes split one Unicode code point;
    # use the latest source state at that completed-character boundary.
    source_by_end = {end: index for index, (_, end) in enumerate(source)}
    shared_ends = sorted(set(source_by_end).intersection(end for _, end in target))

    aligned: list[int] = []
    shared_index = 0
    last_source = 0
    for _, target_end in target:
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
        ids_out = [int(token_id) for token_id in ids]
        offsets_out = [(int(start), int(end)) for start, end in offsets]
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


def _require_exact_decode(tokenizer: Any, ids: Sequence[int], text: str) -> None:
    try:
        decoded = tokenizer.decode(
            list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise OffsetAlignmentError("cannot verify that fast-tokenizer ids reproduce the input") from exc
    if decoded != text:
        raise OffsetAlignmentError("fast-tokenizer ids do not reproduce the input text exactly")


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
        out = [(int(start), int(end)) for start, end in offsets]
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
