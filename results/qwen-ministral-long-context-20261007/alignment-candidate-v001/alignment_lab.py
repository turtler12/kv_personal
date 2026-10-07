"""Sparse character-span alignment for the isolated tokenizer ablation candidate.

This unpublished snapshot adapts the repository's established sparse overlap
implementation for candidate calibration, training and evaluation while retaining
token row identities from the unfiltered tokenizer outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import Tensor

from router.research.real_kv_transfer import cross_family_alignment_fast as sparse_alignment
from tokenization import boundary_alignment


SparseTokenAlignment = sparse_alignment.SparseTokenAlignment

Offset = tuple[int, int]

SEMANTIC_IDENTITY: dict[str, Any] = {
    "name": "weighted-character-span-overlap",
    "version": 1,
    "offset_unit": "unicode-codepoint",
    "base_implementation": (
        "router.research.real_kv_transfer.cross_family_alignment_fast:"
        "token_overlap_plan/apply_alignment"
    ),
    "ordinary_source_zero_width_policy": "excluded",
    "zero_width_target_policy": "preceding-shared-end-boundary-fallback",
    "crossing_source_state_policy": "allowed-and-diagnosed",
    "weighting": "row-normalized-character-overlap",
    "scope": "prefix-only-candidate",
}

BOUNDARY_SEMANTIC_IDENTITY: dict[str, Any] = {
    "name": "preceding-shared-end-boundary",
    "version": 1,
    "offset_unit": "unicode-codepoint",
    "before_first_shared_boundary": "source-row-zero",
    "duplicate_end_policy": "latest-source-row",
    "scope": "prefix-only",
}


def semantic_identity(mode: str) -> dict[str, Any]:
    if mode == "boundary-v1":
        return dict(BOUNDARY_SEMANTIC_IDENTITY)
    if mode == "overlap-v1":
        return dict(SEMANTIC_IDENTITY)
    raise ValueError(f"unknown alignment mode: {mode}")


def sparse_helper_file() -> str:
    """Return the reused implementation path for provenance hashing."""

    return str(sparse_alignment.__file__)


@dataclass(frozen=True, slots=True)
class AlignmentDiagnostics:
    edge_count: int
    max_degree: int
    zero_width_fallback_rows: tuple[int, ...]
    crossing_right_boundary_rows: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class LabAlignment:
    sparse: SparseTokenAlignment
    diagnostics: AlignmentDiagnostics
    semantic_identity: dict[str, Any]
    row_offsets: tuple[int, ...]


def _validated_offsets(
    offsets: Sequence[Offset], *, text_length: int, name: str
) -> tuple[tuple[Offset, ...], tuple[int, ...], tuple[int, ...]]:
    """Validate the original rows before zero-width fragments are filtered."""

    normalized: list[Offset] = []
    positive: list[int] = []
    zero: list[int] = []
    previous_start = previous_end = 0
    previous_positive: Offset | None = None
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
            raise ValueError(f"{name}[{index}]={offset!r} is outside [0, {text_length}]")
        if index and (start < previous_start or end < previous_end):
            raise ValueError(f"{name} must be monotonic")

        pair = (start, end)
        normalized.append(pair)
        if start == end:
            zero.append(index)
        else:
            if (
                previous_positive is not None
                and pair != previous_positive
                and start < previous_positive[1]
            ):
                raise ValueError(
                    f"{name} must be non-overlapping; only identical duplicate spans may overlap"
                )
            positive.append(index)
            previous_positive = pair
        previous_start, previous_end = pair

    cursor = 0
    previous_span: Offset | None = None
    for index in positive:
        span = normalized[index]
        if span == previous_span:
            continue
        if span[0] != cursor:
            raise ValueError(f"{name} ordinary spans contain an unsupported gap at {cursor}")
        cursor = span[1]
        previous_span = span
    if cursor != text_length:
        raise ValueError(f"{name} ordinary spans do not cover [0, {text_length}]")
    return tuple(normalized), tuple(positive), tuple(zero)


def _remapped_overlap(
    source: tuple[Offset, ...],
    target: tuple[Offset, ...],
    source_positive: tuple[int, ...],
    target_positive: tuple[int, ...],
    *,
    text_length: int,
) -> list[tuple[int, int, float]]:
    if not target_positive:
        return []
    filtered = sparse_alignment.token_overlap_plan(
        [source[index] for index in source_positive],
        [target[index] for index in target_positive],
        text_length=text_length,
    )
    return [
        (
            target_positive[int(target_index)],
            source_positive[int(source_index)],
            float(weight),
        )
        for target_index, source_index, weight in zip(
            filtered.target_index.tolist(),
            filtered.source_index.tolist(),
            filtered.weight.tolist(),
            strict=True,
        )
    ]


def build_alignment(
    source_offsets: Sequence[Offset],
    target_offsets: Sequence[Offset],
    *,
    text_length: int,
) -> LabAlignment:
    """Build sparse overlap edges while retaining the original row IDs.

    Positive-width target rows receive ordinary character-overlap weights.
    Zero-width target rows explicitly use the campaign's preceding shared-end
    boundary rule.  Zero-width source rows never receive ordinary overlap mass.
    """

    if isinstance(text_length, bool) or not isinstance(text_length, int):
        raise ValueError("text_length must be an integer")
    if text_length < 0:
        raise ValueError("text_length must be non-negative")
    source, source_positive, _ = _validated_offsets(
        source_offsets, text_length=text_length, name="source_offsets"
    )
    target, target_positive, target_zero = _validated_offsets(
        target_offsets, text_length=text_length, name="target_offsets"
    )
    if target and not source:
        raise ValueError("cannot align non-empty target offsets to empty source offsets")

    edges = _remapped_overlap(
        source,
        target,
        source_positive,
        target_positive,
        text_length=text_length,
    )
    if target_zero:
        fallback = boundary_alignment(source, target)
        edges.extend((row, fallback[row], 1.0) for row in target_zero)
    edges.sort(key=lambda edge: (edge[0], edge[1]))

    target_index = torch.tensor([edge[0] for edge in edges], dtype=torch.long)
    source_index = torch.tensor([edge[1] for edge in edges], dtype=torch.long)
    weight = torch.tensor([edge[2] for edge in edges], dtype=torch.float32)
    row_counts = [0] * len(target)
    for target_row, _, _ in edges:
        row_counts[target_row] += 1
    sparse = SparseTokenAlignment(
        target_index,
        source_index,
        weight,
        len(target),
        len(source),
        tuple(row_counts),
    )
    row_offsets = [0]
    for count in row_counts:
        row_offsets.append(row_offsets[-1] + count)
    crossing_rows = sorted(
        {
            target_row
            for target_row, source_row, _ in edges
            if target[target_row][0] < target[target_row][1]
            and source[source_row][1] > target[target_row][1]
        }
    )
    diagnostics = AlignmentDiagnostics(
        edge_count=len(edges),
        max_degree=max(row_counts, default=0),
        zero_width_fallback_rows=target_zero,
        crossing_right_boundary_rows=tuple(crossing_rows),
    )
    return LabAlignment(sparse, diagnostics, dict(SEMANTIC_IDENTITY), tuple(row_offsets))


def _sparse(plan: LabAlignment | SparseTokenAlignment) -> SparseTokenAlignment:
    return plan.sparse if isinstance(plan, LabAlignment) else plan


def _row_offsets(plan: LabAlignment | SparseTokenAlignment) -> tuple[int, ...]:
    if isinstance(plan, LabAlignment):
        return plan.row_offsets
    counts = plan._row_edge_counts
    if counts is None:  # Guaranteed by SparseTokenAlignment.__post_init__.
        raise RuntimeError("sparse alignment row metadata is missing")
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    return tuple(offsets)


def select_alignment_rows(
    plan: LabAlignment | SparseTokenAlignment, rows: Sequence[int]
) -> SparseTokenAlignment:
    """Select, reorder, or repeat target rows and renumber the result densely."""

    sparse = _sparse(plan)
    selected: list[int] = []
    for position, row in enumerate(rows):
        if isinstance(row, bool) or not isinstance(row, int):
            raise ValueError(f"rows[{position}] must be an integer")
        if not 0 <= row < sparse.target_tokens:
            raise ValueError(f"rows[{position}]={row} is outside target rows")
        selected.append(row)

    offsets = _row_offsets(plan)
    source_pieces: list[Tensor] = []
    weight_pieces: list[Tensor] = []
    new_targets: list[Tensor] = []
    device = sparse.target_index.device
    for new_row, old_row in enumerate(selected):
        start, stop = offsets[old_row], offsets[old_row + 1]
        source_pieces.append(sparse.source_index[start:stop])
        weight_pieces.append(sparse.weight[start:stop])
        new_targets.append(torch.full((stop - start,), new_row, dtype=torch.long, device=device))
    if source_pieces:
        target_index = torch.cat(new_targets)
        source_index = torch.cat(source_pieces)
        weight = torch.cat(weight_pieces)
    else:
        target_index = torch.empty(0, dtype=torch.long, device=device)
        source_index = torch.empty(0, dtype=torch.long, device=device)
        weight = torch.empty(0, dtype=torch.float32, device=device)
    return SparseTokenAlignment(
        target_index,
        source_index,
        weight,
        len(selected),
        sparse.source_tokens,
        tuple(offsets[row + 1] - offsets[row] for row in selected),
    )


def select_alignment_range(
    plan: LabAlignment | SparseTokenAlignment, start: int, stop: int
) -> SparseTokenAlignment:
    """Select a half-open target-row range for bounded translation chunks."""

    sparse = _sparse(plan)
    if (
        isinstance(start, bool)
        or isinstance(stop, bool)
        or not isinstance(start, int)
        or not isinstance(stop, int)
        or not 0 <= start <= stop <= sparse.target_tokens
    ):
        raise ValueError("alignment range must satisfy 0 <= start <= stop <= target_tokens")
    offsets = _row_offsets(plan)
    edge_start, edge_stop = offsets[start], offsets[stop]
    return SparseTokenAlignment(
        sparse.target_index[edge_start:edge_stop] - start,
        sparse.source_index[edge_start:edge_stop],
        sparse.weight[edge_start:edge_stop],
        stop - start,
        sparse.source_tokens,
        tuple(offsets[row + 1] - offsets[row] for row in range(start, stop)),
    )


def apply_lab_alignment(
    features: Tensor,
    plan: LabAlignment | SparseTokenAlignment,
    *,
    edge_chunk_size: int = 1024,
) -> Tensor:
    """Apply a laboratory plan through the established sparse helper."""

    return sparse_alignment.apply_alignment(
        features, _sparse(plan), edge_chunk_size=edge_chunk_size
    )


__all__ = [
    "AlignmentDiagnostics",
    "LabAlignment",
    "SEMANTIC_IDENTITY",
    "apply_lab_alignment",
    "build_alignment",
    "select_alignment_range",
    "select_alignment_rows",
    "semantic_identity",
    "sparse_helper_file",
]
