"""Optional exact CPU specialization for a frozen, zero key correction.

This helper is not installed in the reference service or any frozen speed ticket.
Its caller must still gate complete receiver states before associating quality.
"""

import torch

from kvt_vllm.inkling_grid_memory import features
from kvt_vllm.inkling_worker import _require


class ValueOnlyMap:
    def __init__(self, key, value):
        _require(key.device.type == value.device.type == "cpu", "CPU-only correction")
        _require(
            key.dtype == value.dtype == torch.float32 and key.shape == value.shape == (385, 128),
            "unexpected correction weights",
        )
        _require(
            bool(torch.isfinite(value).all()) and not bool(torch.count_nonzero(key)),
            "requires an identically zero key map",
        )
        self.value = value
        self.zero = torch.zeros_like(value[:, 0])

    @torch.inference_mode()
    def apply(self, tokens, kv, head):
        _require(
            tokens.device.type == kv.device.type == "cpu"
            and tokens.dtype == torch.float32
            and kv.dtype == torch.bfloat16,
            "reference CPU feature/cache dtypes required",
        )
        _require(
            tokens.shape == (len(kv), 128)
            and kv.shape == (len(tokens), 2, 128)
            and type(head) is int
            and 0 <= head <= len(kv),
            "invalid correction geometry",
        )
        x = features(tokens, kv)
        out = kv.float().clone()
        # One zero dot product per row replaces 128 identical zero columns.
        # Retain add-zero sign behavior and nonfinite propagation; simply leaving
        # K unchanged would not reproduce the reference operation.
        out[head:, 0] += (x[head:] @ self.zero)[:, None]
        out[head:, 1] += x[head:] @ self.value
        return out.bfloat16()
