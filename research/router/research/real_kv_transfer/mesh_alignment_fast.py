"""Direct sparse construction for mesh token alignment plans.

The reference implementation first materializes a target-by-source matrix.  This
module emits the same row-major nonzero edges directly.  Monotone, disjoint token
pieces enumerate overlaps in ``O(S + T + E)`` work; other valid orderings use a
balanced interval index. Full construction also sorts/coalesces edges, computes
geometry features, and retains the reference's nearest-token fallback scans.
Those additional steps do not have a universal linear-time guarantee. Storage is
``O(S + T + E)`` with no dense target-by-source allocation.
"""

from __future__ import annotations

import ctypes
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from .cross_family_alignment_fast import SparseTokenAlignment, apply_alignment
from .mesh_adapter import DirectedAdapter, PositionAwareAdapter
from .mesh_rendering import (
    POSITION_FEATURE_WIDTH,
    AlignmentPlan,
    _coordinates,
    _edge_occurrences,
    _nearest_global_token,
    _nearest_piece,
    _token_occurrences,
    _unit_interval,
    _validate_geometry,
)


@dataclass(frozen=True, slots=True)
class _Piece:
    token: int
    start: float
    end: float
    ordinal: int


@dataclass(slots=True)
class _IntervalNode:
    piece: _Piece
    max_end: float
    left: _IntervalNode | None = None
    right: _IntervalNode | None = None


def _pieces(
    region: Mapping[str, Any], token_count: int, *, source: bool
) -> list[_Piece]:
    result: list[_Piece] = []
    label = "source" if source else "target"
    for ordinal, piece in enumerate(region.get("token_pieces", [])):
        token = int(piece["token"])
        if not 0 <= token < token_count:
            raise ValueError(f"{label} token piece index is out of range")
        start, end = _coordinates(region, piece)
        result.append(_Piece(token, start, end, ordinal))
    return result


def _build_interval_index(pieces: Sequence[_Piece]) -> _IntervalNode | None:
    if not pieces:
        return None
    middle = len(pieces) // 2
    left = _build_interval_index(pieces[:middle])
    right = _build_interval_index(pieces[middle + 1 :])
    piece = pieces[middle]
    return _IntervalNode(
        piece,
        max(
            piece.end,
            left.max_end if left is not None else piece.end,
            right.max_end if right is not None else piece.end,
        ),
        left,
        right,
    )


def _query_intervals(
    node: _IntervalNode | None, start: float, end: float, result: list[_Piece]
) -> None:
    if node is None or node.max_end <= start:
        return
    _query_intervals(node.left, start, end, result)
    if node.piece.start < end and node.piece.end > start:
        result.append(node.piece)
    if node.piece.start < end:
        _query_intervals(node.right, start, end, result)


def _is_monotone_disjoint(pieces: Sequence[_Piece]) -> bool:
    return all(
        left.start <= right.start and left.end <= right.start
        for left, right in zip(pieces, pieces[1:])
    )


def _overlap_groups(
    source_pieces: Sequence[_Piece], target_pieces: Sequence[_Piece]
) -> list[tuple[_Piece, list[tuple[int, float]]]]:
    """Return overlaps in reference source-piece order for every target piece."""

    if _is_monotone_disjoint(source_pieces) and all(
        left.start <= right.start for left, right in zip(target_pieces, target_pieces[1:])
    ):
        groups: list[tuple[_Piece, list[tuple[int, float]]]] = []
        first = 0
        for target in target_pieces:
            while first < len(source_pieces) and source_pieces[first].end <= target.start:
                first += 1
            overlaps: list[tuple[int, float]] = []
            cursor = first
            while cursor < len(source_pieces) and source_pieces[cursor].start < target.end:
                source = source_pieces[cursor]
                overlap = min(target.end, source.end) - max(target.start, source.start)
                if overlap > 0:
                    overlaps.append((source.token, overlap))
                cursor += 1
            groups.append((target, overlaps))
        return groups

    ordered = sorted(source_pieces, key=lambda piece: (piece.start, piece.ordinal))
    index = _build_interval_index(ordered)
    groups = []
    for target in target_pieces:
        hits: list[_Piece] = []
        _query_intervals(index, target.start, target.end, hits)
        hits.sort(key=lambda piece: piece.ordinal)
        groups.append(
            (
                target,
                [
                    (
                        source.token,
                        min(target.end, source.end) - max(target.start, source.start),
                    )
                    for source in hits
                ],
            )
        )
    return groups


def _rank_positions(
    primary: Sequence[int], secondary: Sequence[int]
) -> dict[tuple[int, int], float]:
    grouped: dict[int, list[int]] = defaultdict(list)
    for group, member in zip(primary, secondary, strict=True):
        grouped[group].append(member)
    positions: dict[tuple[int, int], float] = {}
    for group, members in grouped.items():
        ordered = sorted(set(members))
        for rank, member in enumerate(ordered):
            positions[(group, member)] = (rank + 0.5) / len(ordered)
    return positions


def _accumulate_fp32(
    edges: dict[tuple[int, int], float], edge: tuple[int, int], value: float
) -> None:
    """Match the dense tensor's input-order FP32 coalescing for one edge."""

    edges[edge] = ctypes.c_float(edges[edge] + value).value


def sparse_alignment_plan(
    source_geometry: Mapping[str, Any],
    target_geometry: Mapping[str, Any],
    device: torch.device | str = "cpu",
) -> AlignmentPlan:
    """Build the frozen mesh :class:`AlignmentPlan` without a dense alignment."""

    source_count, source_regions = _validate_geometry(source_geometry, "source_geometry")
    target_count, target_regions = _validate_geometry(target_geometry, "target_geometry")
    source_by_name = {str(region["name"]): region for region in source_regions}
    target_names = [str(region["name"]) for region in target_regions]
    if set(source_by_name) != set(target_names):
        raise ValueError("source and target must expose the same named rendering regions")

    for target_region in target_regions:
        source_region = source_by_name[str(target_region["name"])]
        if source_region.get("kind") != target_region.get("kind"):
            raise ValueError("matching rendering regions must have the same kind")
        if target_region.get("kind") == "semantic":
            source_length = int(source_region["char_end"]) - int(source_region["char_start"])
            target_length = int(target_region["char_end"]) - int(target_region["char_start"])
            if source_length != target_length:
                raise ValueError("semantic region character lengths differ")

    edge_mass: dict[tuple[int, int], float] = defaultdict(float)
    target_mass = [0.0] * target_count
    for target_region_index, target_region in enumerate(target_regions):
        source_region = source_by_name[str(target_region["name"])]
        source_pieces = _pieces(source_region, source_count, source=True)
        target_pieces = _pieces(target_region, target_count, source=False)
        for target_piece, overlaps in _overlap_groups(source_pieces, target_pieces):
            piece_mass = target_piece.end - target_piece.start
            if overlaps:
                total = sum(overlap for _, overlap in overlaps)
                for source_token, overlap in overlaps:
                    _accumulate_fp32(
                        edge_mass,
                        (target_piece.token, source_token),
                        piece_mass * overlap / total,
                    )
            else:
                interval = (target_piece.start, target_piece.end)
                source_token = _nearest_piece(source_region, interval)
                if source_token is None:
                    source_token = _nearest_global_token(source_regions, target_region_index)
                if source_token is None:
                    raise ValueError("source geometry has no alignable tokens")
                _accumulate_fp32(
                    edge_mass, (target_piece.token, source_token), piece_mass
                )
            target_mass[target_piece.token] += piece_mass

        source_points = list(source_region.get("added_points", []))
        for target_point in target_region.get("added_points", []):
            target_token = int(target_point["token"])
            if not 0 <= target_token < target_count:
                raise ValueError("target added-token index is out of range")
            if source_points:
                anchor = float(target_point["anchor"])
                position = float(target_point["group_position"])
                nearest_point = min(
                    source_points,
                    key=lambda point: (
                        abs(float(point["anchor"]) - anchor),
                        abs(float(point["group_position"]) - position),
                    ),
                )
                source_token = int(nearest_point["token"])
            else:
                anchor = float(target_point["anchor"])
                source_token = _nearest_piece(source_region, (anchor, anchor + 1e-12))
                if source_token is None:
                    source_token = _nearest_global_token(source_regions, target_region_index)
            if source_token is None or not 0 <= source_token < source_count:
                raise ValueError("target added token has no named source anchor")
            _accumulate_fp32(edge_mass, (target_token, source_token), 1.0)
            target_mass[target_token] += 1.0

    missing = [token for token, mass in enumerate(target_mass) if mass <= 0]
    if missing:
        raise ValueError(f"target tokens lack semantic geometry: {missing}")

    edges = sorted(edge_mass)
    target_values = [target for target, _ in edges]
    source_values = [source for _, source in edges]
    raw_weight = torch.tensor([edge_mass[edge] for edge in edges], dtype=torch.float32)
    target_index = torch.tensor(target_values, dtype=torch.long)
    source_index = torch.tensor(source_values, dtype=torch.long)
    row_mass = torch.zeros(target_count, dtype=torch.float32)
    row_mass.scatter_add_(0, target_index, raw_weight)
    weights = raw_weight / row_mass[target_index]
    if not bool(torch.isfinite(weights).all()) or not bool((row_mass > 0).all()):
        raise ValueError("alignment matrix is not finite and row-normalized")

    target_occurrences = _token_occurrences(target_regions, target_count)
    source_occurrences = _token_occurrences(source_regions, source_count)
    target_collision = _rank_positions(source_values, target_values)
    source_group = _rank_positions(target_values, source_values)
    rows: list[list[float]] = []
    for target_token, source_token in edges:
        try:
            target_options = target_occurrences[target_token]
            source_options = source_occurrences[source_token]
        except KeyError as exc:
            raise ValueError("alignment edge token lacks geometry occurrences") from exc
        target_occurrence, source_occurrence = _edge_occurrences(
            target_options, source_options
        )
        source_width = source_occurrence.width
        target_width = target_occurrence.width
        if source_width > 0:
            target_in_source = _unit_interval(
                (target_occurrence.center - source_occurrence.start) / source_width,
                "target center in source span",
            )
            width_ratio = min(target_width / source_width, 4.0) / 4.0
        else:
            target_in_source = 0.5
            width_ratio = 0.25 if target_width == 0 else 1.0
        rows.append(
            [
                target_occurrence.center,
                target_width,
                source_occurrence.center,
                source_width,
                target_in_source,
                width_ratio,
                target_occurrence.group_position
                if target_occurrence.group_position is not None
                else target_collision[(source_token, target_token)],
                source_occurrence.group_position
                if source_occurrence.group_position is not None
                else source_group[(target_token, source_token)],
            ]
        )
    edge_geometry = torch.tensor(rows, dtype=torch.float32)
    if edge_geometry.shape != (len(rows), POSITION_FEATURE_WIDTH):
        raise AssertionError("position feature width differs from its schema")
    if not bool(torch.isfinite(edge_geometry).all()):
        raise ValueError("alignment edge geometry must be finite")
    return AlignmentPlan(
        target_index,
        source_index,
        weights,
        edge_geometry,
        target_count,
        source_count,
    ).to(device)


def _token_alignment(plan: AlignmentPlan) -> SparseTokenAlignment:
    row_edge_counts = tuple(
        torch.bincount(
            plan.target_index.detach().to("cpu"), minlength=plan.target_tokens
        ).tolist()
    )
    return SparseTokenAlignment(
        plan.target_index,
        plan.source_index,
        plan.weight,
        plan.target_tokens,
        plan.source_tokens,
        row_edge_counts,
    )


def sparse_map_content(
    adapter: DirectedAdapter,
    source: torch.Tensor,
    plan: AlignmentPlan,
    *,
    edge_chunk_size: int = 1024,
) -> torch.Tensor:
    """Map content without densifying a v1 mesh alignment plan."""

    if isinstance(adapter, PositionAwareAdapter):
        return adapter(source, plan)
    aligned = apply_alignment(
        source, _token_alignment(plan), edge_chunk_size=edge_chunk_size
    )
    return adapter(aligned)


def sparse_map_content_layers(
    adapter: DirectedAdapter,
    source: torch.Tensor,
    plan: AlignmentPlan,
    *,
    edge_chunk_size: int = 1024,
) -> tuple[torch.Tensor, ...]:
    """Map and decode independent layers without a dense token alignment."""

    if type(adapter) is PositionAwareAdapter:
        latent = adapter.align_latent(adapter.encode(source), plan)
    elif type(adapter) is DirectedAdapter:
        aligned = apply_alignment(
            source, _token_alignment(plan), edge_chunk_size=edge_chunk_size
        )
        latent = adapter.encode(aligned)
    else:
        raise TypeError("layerwise mapping supports linear and position adapters")
    return adapter.decode_layers(latent)


__all__ = [
    "sparse_alignment_plan",
    "sparse_map_content",
    "sparse_map_content_layers",
]
