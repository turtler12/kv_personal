"""Opt-in compact batched-matmul application for frozen sparse alignments."""

from __future__ import annotations

import torch
from torch import Tensor

from router.research.real_kv_transfer.cross_family_alignment_fast import (
    SparseTokenAlignment,
)


def _gather_edge_chunk(features: Tensor, source_index: Tensor) -> Tensor:
    """Gather one bounded canonical edge chunk."""

    return features.index_select(-2, source_index)


def _weighted_bmm(messages: Tensor, weights: Tensor, prefix_dims: int) -> Tensor:
    """Reduce canonical edge messages through a compact batched matmul."""

    weight_shape = (1,) * prefix_dims + (*weights.shape[:-1], 1, weights.shape[-1])
    return torch.matmul(weights.reshape(weight_shape), messages).squeeze(-2)


def apply_alignment_bmm(
    features: Tensor,
    plan: SparseTokenAlignment,
    *,
    edge_chunk_size: int = 1024,
) -> Tensor:
    """Apply ``plan`` to ``[..., source_seq, feature]`` with bounded compact BMMs.

    Rows remain grouped by exact degree. Within every row, edges retain the
    frozen plan's canonical source order. At most ``edge_chunk_size`` messages
    are gathered by any reduction call. Rows whose degree exceeds the bound are
    reduced in canonical consecutive chunks and accumulated deterministically.
    """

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
    if degree_buckets is None:
        raise RuntimeError("alignment degree metadata is missing")

    output = features.new_zeros(
        (*features.shape[:-2], plan.target_tokens, features.shape[-1])
    )
    prefix_shape = features.shape[:-2]
    feature_count = features.shape[-1]
    prefix_dims = len(prefix_shape)

    for bucket in degree_buckets:
        degree = bucket.degree
        if degree <= edge_chunk_size:
            rows_per_chunk = max(1, edge_chunk_size // degree)
            for row_start in range(0, bucket.target_index.numel(), rows_per_chunk):
                row_stop = min(row_start + rows_per_chunk, bucket.target_index.numel())
                target_index = bucket.target_index[row_start:row_stop]
                edge_index = bucket.edge_index[row_start:row_stop].reshape(-1)
                source_index = device_plan.source_index.index_select(0, edge_index)
                row_count = row_stop - row_start
                messages = _gather_edge_chunk(features, source_index).reshape(
                    *prefix_shape, row_count, degree, feature_count
                )
                weights = device_plan.weight.index_select(0, edge_index).to(
                    dtype=features.dtype
                ).reshape(row_count, degree)
                row_values = _weighted_bmm(messages, weights, prefix_dims)
                output.index_copy_(-2, target_index, row_values)
            continue

        for row_offset in range(bucket.target_index.numel()):
            row_value: Tensor | None = None
            row_edges = bucket.edge_index[row_offset]
            for start in range(0, degree, edge_chunk_size):
                edge_index = row_edges[start : start + edge_chunk_size]
                source_index = device_plan.source_index.index_select(0, edge_index)
                messages = _gather_edge_chunk(features, source_index).reshape(
                    *prefix_shape, 1, edge_index.numel(), feature_count
                )
                weights = device_plan.weight.index_select(0, edge_index).to(
                    dtype=features.dtype
                ).reshape(1, edge_index.numel())
                partial = _weighted_bmm(messages, weights, prefix_dims)
                row_value = partial if row_value is None else row_value + partial
            if row_value is not None:
                target_index = bucket.target_index[row_offset : row_offset + 1]
                output.index_copy_(-2, target_index, row_value)

    return output


__all__ = ["apply_alignment_bmm"]
