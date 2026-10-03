"""Sparse token alignment for cross-family cache transfer.

The constructor sweeps sorted character intervals and emits only nonzero edges.
Dense reconstruction is available for tests and diagnostics, but is not used by
construction or application.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor


Offset = tuple[int, int]


@dataclass(frozen=True, slots=True)
class _DegreeBucket:
    """Rows of one degree plus their positions in the canonical edge arrays."""

    degree: int
    target_index: Tensor
    edge_index: Tensor

    def to(self, device: torch.device | str) -> _DegreeBucket:
        return _DegreeBucket(
            self.degree, self.target_index.to(device), self.edge_index.to(device)
        )


def _build_degree_buckets(row_edge_counts: tuple[int, ...]) -> tuple[_DegreeBucket, ...]:
    rows_by_degree: dict[int, list[int]] = {}
    edges_by_degree: dict[int, list[int]] = {}
    edge_offset = 0
    for target_index, degree in enumerate(row_edge_counts):
        if degree > 0:
            rows_by_degree.setdefault(degree, []).append(target_index)
            edges_by_degree.setdefault(degree, []).extend(
                range(edge_offset, edge_offset + degree)
            )
        edge_offset += degree
    return tuple(
        _DegreeBucket(
            degree,
            torch.tensor(rows_by_degree[degree], dtype=torch.long),
            torch.tensor(edges_by_degree[degree], dtype=torch.long).reshape(-1, degree),
        )
        for degree in sorted(rows_by_degree)
    )


@dataclass(frozen=True, slots=True)
class SparseTokenAlignment:
    """Sparse row-stochastic ``[target, source]`` token alignment."""

    target_index: Tensor
    source_index: Tensor
    weight: Tensor
    target_tokens: int
    source_tokens: int
    _row_edge_counts: tuple[int, ...] | None = field(
        default=None, repr=False, compare=False
    )
    _degree_buckets: tuple[_DegreeBucket, ...] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        edges = int(self.weight.numel())
        if self.target_index.dtype != torch.long or self.source_index.dtype != torch.long:
            raise TypeError("alignment indices must use torch.long")
        if self.weight.dtype != torch.float32:
            raise TypeError("alignment weights must use torch.float32")
        if any(t.shape != (edges,) for t in (self.target_index, self.source_index, self.weight)):
            raise ValueError("alignment plan tensor shapes are inconsistent")
        if len({self.target_index.device, self.source_index.device, self.weight.device}) != 1:
            raise ValueError("alignment plan tensors must share one device")
        if (
            isinstance(self.target_tokens, bool)
            or isinstance(self.source_tokens, bool)
            or not isinstance(self.target_tokens, int)
            or not isinstance(self.source_tokens, int)
            or self.target_tokens < 0
            or self.source_tokens < 0
        ):
            raise ValueError("alignment token counts must be non-negative integers")
        if self._row_edge_counts is None:
            row_edge_counts = tuple(
                torch.bincount(
                    self.target_index.detach().to("cpu"), minlength=self.target_tokens
                ).tolist()
            )
            object.__setattr__(self, "_row_edge_counts", row_edge_counts)
        elif (
            len(self._row_edge_counts) != self.target_tokens
            or sum(self._row_edge_counts) != edges
            or any(count < 0 for count in self._row_edge_counts)
        ):
            raise ValueError("alignment row metadata is inconsistent")
        if self._degree_buckets is None:
            if self._row_edge_counts is None:
                raise RuntimeError("alignment row metadata is missing")
            object.__setattr__(
                self, "_degree_buckets", tuple(
                    bucket.to(self.weight.device)
                    for bucket in _build_degree_buckets(self._row_edge_counts)
                )
            )
        for bucket in self._degree_buckets or ():
            if any(t.device != self.weight.device for t in (bucket.target_index, bucket.edge_index)):
                raise ValueError("alignment degree buckets must share the plan device")
            if (bucket.degree <= 0 or bucket.target_index.ndim != 1
                    or bucket.edge_index.shape != (bucket.target_index.numel(), bucket.degree)
                    or bucket.target_index.dtype != torch.long or bucket.edge_index.dtype != torch.long):
                raise ValueError("alignment degree bucket metadata is inconsistent")
        if edges:
            if self.weight.device.type == "cpu":
                if (
                    int(self.target_index.min()) < 0
                    or int(self.target_index.max()) >= self.target_tokens
                    or int(self.source_index.min()) < 0
                    or int(self.source_index.max()) >= self.source_tokens
                ):
                    raise ValueError("alignment plan contains out-of-range indices")
                if not torch.isfinite(self.weight).all() or bool(
                    (self.weight <= 0).any()
                ):
                    raise ValueError("alignment weights must be finite and positive")
                order_key = self.target_index * max(self.source_tokens, 1)
                order_key = order_key + self.source_index
                if edges > 1 and bool((order_key[1:] <= order_key[:-1]).any()):
                    raise ValueError(
                        "alignment edges must be unique and sorted by target then source"
                    )

    def to(self, device: torch.device | str) -> SparseTokenAlignment:
        """Move sparse tensors to ``device`` without changing their dtypes."""

        return SparseTokenAlignment(
            self.target_index.to(device),
            self.source_index.to(device),
            self.weight.to(device),
            self.target_tokens,
            self.source_tokens,
            self._row_edge_counts,
            None
            if self._degree_buckets is None
            else tuple(bucket.to(device) for bucket in self._degree_buckets),
        )

    def to_dense(self) -> Tensor:
        """Reconstruct the reference ``[target, source]`` matrix for diagnostics."""

        result = torch.zeros(
            (self.target_tokens, self.source_tokens),
            dtype=torch.float32,
            device=self.weight.device,
        )
        result.index_put_(
            (self.target_index, self.source_index), self.weight, accumulate=True
        )
        return result

    def clone(self) -> SparseTokenAlignment:
        """Copy buffers while reusing the already computed grouping structure."""
        return SparseTokenAlignment(
            self.target_index.clone(), self.source_index.clone(), self.weight.clone(),
            self.target_tokens, self.source_tokens, self._row_edge_counts,
            tuple(_DegreeBucket(bucket.degree, bucket.target_index.clone(), bucket.edge_index.clone())
                  for bucket in self._degree_buckets or ()),
        )


def _validate_offsets(
    offsets: Sequence[Offset], *, text_length: int, name: str
) -> tuple[list[Offset], list[int], list[int]]:
    """Match the frozen dense helper's offset validation."""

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
            is_duplicate = pair == previous
            if not is_duplicate and start < previous[1]:
                raise ValueError(
                    f"{name} must be monotonic and non-overlapping; "
                    "only identical duplicate spans may overlap"
                )
            if start < previous[0] or end < previous[1]:
                raise ValueError(f"{name} must be monotonic")
        previous = pair
        regular.append(index)
    return normalized, regular, special


def _source_groups(
    source: Sequence[Offset], source_regular: Sequence[int]
) -> list[tuple[Offset, list[int]]]:
    groups: list[tuple[Offset, list[int]]] = []
    for source_index in source_regular:
        span = source[source_index]
        if groups and groups[-1][0] == span:
            groups[-1][1].append(source_index)
        else:
            groups.append((span, [source_index]))
    return groups


def token_overlap_plan(
    source_offsets: Sequence[Offset],
    target_offsets: Sequence[Offset],
    *,
    text_length: int,
) -> SparseTokenAlignment:
    """Build sparse row-normalized edges with a sorted interval sweep."""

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
    groups = _source_groups(source, source_regular)
    edge_targets: list[int] = []
    edge_sources: list[int] = []
    edge_weights: list[float] = []
    first_group = 0

    for target_index, (target_start, target_end) in enumerate(target):
        if target_start == target_end:
            edge_targets.append(target_index)
            edge_sources.append(special_source_by_target[target_index])
            edge_weights.append(1.0)
            continue

        while first_group < len(groups) and groups[first_group][0][1] <= target_start:
            first_group += 1

        cursor = target_start
        raw_sources: list[int] = []
        raw_weights: list[float] = []
        group_index = first_group
        while group_index < len(groups):
            (source_start, source_end), duplicate_indices = groups[group_index]
            if source_start >= target_end:
                break
            overlap_start = max(target_start, source_start)
            overlap_end = min(target_end, source_end)
            if overlap_end > overlap_start:
                if overlap_start > cursor:
                    break
                shared_overlap = float(overlap_end - overlap_start) / len(
                    duplicate_indices
                )
                for source_index in duplicate_indices:
                    raw_sources.append(source_index)
                    raw_weights.append(shared_overlap)
                cursor = max(cursor, overlap_end)
            group_index += 1

        if cursor != target_end:
            raise ValueError(
                f"target_offsets[{target_index}] is not completely covered by "
                "source token spans"
            )
        total = sum(raw_weights)
        if total <= 0:
            raise ValueError(f"target_offsets[{target_index}] has no source overlap")
        edge_targets.extend([target_index] * len(raw_sources))
        edge_sources.extend(raw_sources)
        edge_weights.extend(value / total for value in raw_weights)

    return SparseTokenAlignment(
        torch.tensor(edge_targets, dtype=torch.long),
        torch.tensor(edge_sources, dtype=torch.long),
        torch.tensor(edge_weights, dtype=torch.float32),
        len(target),
        len(source),
    )


def _gather_edge_chunk(features: Tensor, source_index: Tensor) -> Tensor:
    """Gather one bounded edge chunk; split out for structural verification."""

    return features.index_select(-2, source_index)


def apply_alignment(
    features: Tensor,
    plan: SparseTokenAlignment,
    *,
    edge_chunk_size: int = 1024,
) -> Tensor:
    """Apply sparse alignment to ``[..., source_seq, feature]`` in edge chunks."""

    if features.ndim < 2:
        raise ValueError("features must have at least two dimensions")
    if features.shape[-2] != plan.source_tokens:
        raise ValueError("alignment source dimension must match features.shape[-2]")
    if (
        isinstance(edge_chunk_size, bool)
        or not isinstance(edge_chunk_size, int)
        or edge_chunk_size <= 0
    ):
        raise ValueError("edge_chunk_size must be a positive integer")
    if plan.target_tokens == 0:
        return features[..., :0, :]

    device_plan = plan if plan.weight.device == features.device else plan.to(features.device)
    degree_buckets = device_plan._degree_buckets
    if degree_buckets is None:  # Established by SparseTokenAlignment.__post_init__.
        raise RuntimeError("alignment degree metadata is missing")
    output = features.new_zeros(
        (*features.shape[:-2], plan.target_tokens, features.shape[-1])
    )
    prefix_shape = features.shape[:-2]
    feature_count = features.shape[-1]
    for bucket in degree_buckets:
        degree = bucket.degree
        if degree <= edge_chunk_size:
            rows_per_chunk = max(1, edge_chunk_size // degree)
            for row_start in range(0, bucket.target_index.numel(), rows_per_chunk):
                row_stop = min(
                    row_start + rows_per_chunk, bucket.target_index.numel()
                )
                target_index = bucket.target_index[row_start:row_stop]
                edge_index = bucket.edge_index[row_start:row_stop].reshape(-1)
                source_index = device_plan.source_index.index_select(0, edge_index)
                messages = _gather_edge_chunk(features, source_index)
                row_count = row_stop - row_start
                weights = device_plan.weight.index_select(0, edge_index).to(
                    dtype=features.dtype
                )
                if degree == 1:
                    weight_shape = (1,) * len(prefix_shape) + (row_count, 1)
                    row_values = messages * weights.reshape(weight_shape)
                else:
                    messages = messages.reshape(
                        *prefix_shape, row_count, degree, feature_count
                    )
                    weight_shape = (1,) * len(prefix_shape) + (row_count, degree, 1)
                    row_values = (messages * weights.reshape(weight_shape)).sum(dim=-2)
                output.index_copy_(-2, target_index, row_values)
            continue

        for row_offset in range(bucket.target_index.numel()):
            row_value: Tensor | None = None
            row_edges = bucket.edge_index[row_offset]
            for start in range(0, degree, edge_chunk_size):
                edge_index = row_edges[start : start + edge_chunk_size]
                source_index = device_plan.source_index.index_select(0, edge_index)
                messages = _gather_edge_chunk(features, source_index)
                weights = device_plan.weight.index_select(0, edge_index).to(
                    dtype=features.dtype
                )
                weight_shape = (1,) * len(prefix_shape) + (edge_index.numel(), 1)
                partial = (messages * weights.reshape(weight_shape)).sum(dim=-2)
                row_value = partial if row_value is None else row_value + partial
            if row_value is not None:
                target_index = bucket.target_index[row_offset : row_offset + 1]
                output.index_copy_(-2, target_index, row_value.unsqueeze(-2))
    return output


__all__ = ["SparseTokenAlignment", "apply_alignment", "token_overlap_plan"]
