"""vLLM worker extension (``vllm serve --worker-extension-cls``, DeepSeek-V4 servers): importing it in each worker,
before the model's KV specs are built, makes a bf16 FlashInfer-sparse SWA cache ask for block strides that are whole
SWA rows. FlashInfer addresses the packed blocks in rows; an odd number of 8704-B indexer pages per block (V4-Flash)
leaves the stride half a row off. Only the block stride grows (padding); every page's bytes and offsets stay."""

from __future__ import annotations

import dataclasses
import math

import torch
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekV4SWACache

BACKEND = "FLASHINFER_MLA_SPARSE_DSV4"


def row_aligned(spec, backend: str | None):  # noqa: ANN001, ANN201 - a vLLM KVCacheSpec
    """``spec`` with its block stride a multiple of one token row on a bf16 cache of ``backend``; else ``spec``."""
    if backend != BACKEND or spec.dtype != torch.bfloat16:
        return spec
    row = spec.num_kv_heads * spec.head_size * spec.dtype.itemsize
    return dataclasses.replace(spec, block_stride_alignment=math.lcm(spec.get_block_stride_alignment(), row))


_spec = DeepseekV4SWACache.get_kv_cache_spec


def _row_aligned_spec(self, vllm_config):  # noqa: ANN001, ANN202
    backend = vllm_config.attention_config.backend
    return row_aligned(_spec(self, vllm_config), backend.name if backend is not None else None)


DeepseekV4SWACache.get_kv_cache_spec = _row_aligned_spec


class KvtWorkerExtension:
    """No worker methods: the import is the extension."""
