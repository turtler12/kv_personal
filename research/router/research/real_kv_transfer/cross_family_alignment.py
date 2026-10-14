"""Token alignment utilities for cross-family cache transfer.

Fast Hugging Face tokenizers report offsets in Unicode character units.  These
helpers use those intervals to move per-token features between two tokenizations
of the same text without depending on either tokenizer or on PyTorch at import
time.
"""

from __future__ import annotations

from collections.abc import Sequence


Offset = tuple[int, int]


def _validate_offsets(
    offsets: Sequence[Offset], *, text_length: int, name: str
) -> tuple[list[Offset], list[int], list[int]]:
    """Validate offsets and return normalized offsets plus regular/special indices."""
    normalized: list[Offset] = []
    regular: list[int] = []
    special: list[int] = []
    previous: Offset | None = None

    for index, offset in enumerate(offsets):
        if not isinstance(offset, (tuple, list)) or len(offset) != 2:
            raise ValueError(f"{name}[{index}] must be a (start, end) pair")
        start, end = offset
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
        ):
            raise ValueError(f"{name}[{index}] bounds must be integers")
        if not 0 <= start <= end <= text_length:
            raise ValueError(
                f"{name}[{index}]={offset!r} is outside [0, {text_length}]"
            )

        pair = (start, end)
        normalized.append(pair)
        if start == end:
            special.append(index)
            continue

        if previous is not None:
            # Byte pieces may cover the same Unicode character, including
            # unequal spans such as (space + character), (character).
            if start < previous[0] or end < previous[1]:
                raise ValueError(f"{name} must be monotonic")
        previous = pair
        regular.append(index)

    return normalized, regular, special


def _source_segments(
    source: Sequence[Offset], source_regular: Sequence[int]
) -> list[tuple[Offset, tuple[int, ...]]]:
    """Partition source coverage at endpoints, preserving each character's mass.

    Each segment lists all source tokens covering it, in token order. Sharing
    its length among those tokens generalizes duplicate-span weighting without
    overcounting partial overlaps. Character offsets do not reveal which bytes
    within a character belong to which token; this is character-mass pooling,
    not an assertion of byte-exact alignment. No per-character array is built.
    """
    events: dict[int, tuple[list[int], list[int]]] = {}
    for index in source_regular:
        start, end = source[index]
        events.setdefault(start, ([], []))[0].append(index)
        events.setdefault(end, ([], []))[1].append(index)
    active: dict[int, None] = {}
    segments: list[tuple[Offset, tuple[int, ...]]] = []
    previous = 0
    for position, (starting, ending) in sorted(events.items()):
        if active:
            segments.append(((previous, position), tuple(active)))
        for index in ending:
            del active[index]
        for index in starting:
            active[index] = None
        previous = position
    return segments


def _covered_length(start: int, end: int, source_spans: Sequence[Offset]) -> int:
    """Return unique source coverage inside ``[start, end)``."""
    covered = 0
    cursor = start
    for source_start, source_end in source_spans:
        overlap_start = max(start, source_start)
        overlap_end = min(end, source_end)
        if overlap_end <= overlap_start or overlap_end <= cursor:
            continue
        if overlap_start > cursor:
            return covered
        covered += overlap_end - max(cursor, overlap_start)
        cursor = overlap_end
        if cursor == end:
            break
    return covered


def token_overlap_weights(
    source_offsets: Sequence[Offset],
    target_offsets: Sequence[Offset],
    *,
    text_length: int,
) -> list[list[float]]:
    """Build a row-normalized ``[target, source]`` interval-overlap matrix.

    Non-empty target spans must be completely covered by source spans.  This is
    intentionally strict: without the original text, a gap cannot safely be
    classified as ignorable whitespace. Each character's overlap mass is split
    equally among the source tokens covering it, including partial overlaps
    from Unicode byte pieces, before the row is normalized.

    Zero-width offsets are treated as special tokens.  They align by ordinal and
    therefore require the source and target to contain the same number of them.
    """
    if isinstance(text_length, bool) or not isinstance(text_length, int):
        raise ValueError("text_length must be an integer")
    if text_length < 0:
        raise ValueError("text_length must be non-negative")

    source, source_regular, source_special = _validate_offsets(
        source_offsets, text_length=text_length, name="source_offsets"
    )
    target, target_regular, target_special = _validate_offsets(
        target_offsets, text_length=text_length, name="target_offsets"
    )
    if len(source_special) != len(target_special):
        raise ValueError(
            "source and target must contain the same number of zero-width "
            "special-token offsets"
        )
    if text_length > 0 and (not source_regular or not target_regular):
        raise ValueError("non-empty text requires non-empty source and target spans")

    special_source_by_target = dict(zip(target_special, source_special, strict=True))
    unique_source_spans = list(dict.fromkeys(source[index] for index in source_regular))
    segments = _source_segments(source, source_regular)
    weights: list[list[float]] = []

    for target_index, (target_start, target_end) in enumerate(target):
        row = [0.0] * len(source)
        if target_start == target_end:
            row[special_source_by_target[target_index]] = 1.0
            weights.append(row)
            continue

        target_length = target_end - target_start
        if _covered_length(target_start, target_end, unique_source_spans) != target_length:
            raise ValueError(
                f"target_offsets[{target_index}] is not completely covered by "
                "source token spans"
            )

        for (source_start, source_end), source_indices in segments:
            overlap = float(
                max(0, min(target_end, source_end) - max(target_start, source_start))
            )
            if overlap:
                share = overlap / len(source_indices)
                for source_index in source_indices:
                    row[source_index] += share
        total = sum(row)
        if total <= 0:
            raise ValueError(f"target_offsets[{target_index}] has no source overlap")
        weights.append([value / total for value in row])

    return weights


def token_right_edge_weights(
    source_offsets: Sequence[Offset],
    target_offsets: Sequence[Offset],
    *,
    text_length: int,
) -> list[list[float]]:
    """Build a one-hot ``[target, source]`` causal right-edge alignment matrix.

    Each non-empty target token selects the last source token that overlaps it.
    This preserves the furthest causal source state when one target token covers
    several source pieces.  If several source tokens have an identical terminal
    span, the last source index wins.  Validation and zero-width special-token
    alignment are identical to :func:`token_overlap_weights`.
    """
    if isinstance(text_length, bool) or not isinstance(text_length, int):
        raise ValueError("text_length must be an integer")
    if text_length < 0:
        raise ValueError("text_length must be non-negative")

    source, source_regular, source_special = _validate_offsets(
        source_offsets, text_length=text_length, name="source_offsets"
    )
    target, target_regular, target_special = _validate_offsets(
        target_offsets, text_length=text_length, name="target_offsets"
    )
    if len(source_special) != len(target_special):
        raise ValueError(
            "source and target must contain the same number of zero-width "
            "special-token offsets"
        )
    if text_length > 0 and (not source_regular or not target_regular):
        raise ValueError("non-empty text requires non-empty source and target spans")

    special_source_by_target = dict(zip(target_special, source_special, strict=True))
    unique_source_spans = list(dict.fromkeys(source[index] for index in source_regular))
    weights: list[list[float]] = []
    for target_index, (target_start, target_end) in enumerate(target):
        row = [0.0] * len(source)
        if target_start == target_end:
            row[special_source_by_target[target_index]] = 1.0
            weights.append(row)
            continue

        target_length = target_end - target_start
        if _covered_length(target_start, target_end, unique_source_spans) != target_length:
            raise ValueError(
                f"target_offsets[{target_index}] is not completely covered by "
                "source token spans"
            )
        overlapping = [
            source_index
            for source_index in source_regular
            if min(target_end, source[source_index][1])
            > max(target_start, source[source_index][0])
        ]
        if not overlapping:
            raise ValueError(f"target_offsets[{target_index}] has no source overlap")
        row[overlapping[-1]] = 1.0
        weights.append(row)

    return weights


def align_token_features(features, weights: Sequence[Sequence[float]]):
    """Apply overlap weights to ``[source_seq, features]`` tensor features.

    The weight tensor is constructed through ``features.new_tensor`` so the
    result stays on the same device and uses the same dtype.  Matrix
    multiplication preserves autograd connectivity to ``features``.
    """
    if getattr(features, "ndim", None) != 2:
        raise ValueError("features must have shape [source_seq, features]")
    if not weights:
        return features[:0]

    source_length = len(weights[0])
    if any(len(row) != source_length for row in weights):
        raise ValueError("weights must be a rectangular matrix")
    if source_length != features.shape[0]:
        raise ValueError("weights source dimension must match features.shape[0]")

    weight_tensor = features.new_tensor(weights)
    return weight_tensor @ features


__all__ = [
    "align_token_features",
    "token_overlap_weights",
    "token_right_edge_weights",
]
