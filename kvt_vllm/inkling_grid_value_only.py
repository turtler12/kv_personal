"""Optional exact CPU specialization for a frozen, positive-zero key correction.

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
            bool(torch.isfinite(value).all())
            and not bool(torch.count_nonzero(key))
            and not bool(torch.signbit(key).any()),
            "requires an identically positive-zero key map",
        )
        self.value = value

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
        _require(bool(torch.isfinite(x).all()), "zero-product specialization requires finite inputs")
        out = kv.float().clone()
        # Reference adds the zero GEMM result, canonicalizing negative zeros on
        # non-opening keys. Simply leaving K unchanged would not be byte-identical.
        out[head:, 0].add_(0.0)
        out[head:, 1] += x[head:] @ self.value
        return out.bfloat16()
