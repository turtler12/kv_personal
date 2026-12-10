"""Rank-16 corrections for the compact Mini-to-Small cache mapper.

Each global layer owns one key and one value correction. Its eight KV heads
share these factors and retain their distinct frozen base matrices. Features
have the serving order [pooled Mini64, anchor Mini64, native K128, V128, one].
Only the eight global K/V banks enter this module. Small's local attention and
convolution state remain with the caller's native compact-prefix computation.
"""

from pathlib import Path

import torch
from torch import nn

from kvt_vllm.inkling_grid_memory import apply_weights
from kvt_vllm.inkling_grid_reference import load_weights
from kvt_vllm.inkling_transfer import atomic_write, file_digest

GLOBAL_VISITS = tuple(range(5, 48, 6))
FEATURES = 385
HEAD_DIM = 128
HEADS = 8


class FullAnswerMapper(nn.Module):
    """Learn 16 AB corrections, shared over the KV heads within each layer.

The forward uses the folded FP32 matrices and the existing BF16 cache cast.
Export preserves those FP32 matrices, so deployment adds no factorized GEMM
or learned scalar. Autograd propagates through the normal BF16 cast.
"""

    def __init__(self, weights, *, rank=16, seed=0, parent_index_sha256=None):
        super().__init__()
        if rank != 16:
            raise ValueError("the full-answer adapter uses rank 16")
        shapes = {"projection": (6656, 64), "key": (64, FEATURES, HEAD_DIM), "value": (64, FEATURES, HEAD_DIM)}
        for name, shape in shapes.items():
            tensor = weights[name]
            if tensor.shape != shape or not tensor.is_floating_point() or not torch.isfinite(tensor).all():
                raise ValueError(f"invalid compact parent tensor {name}")
        if weights["projection"].dtype != torch.bfloat16:
            raise ValueError("the frozen source projection must retain BF16 arithmetic")
        self.parent_index_sha256 = parent_index_sha256
        self.register_buffer("projection", weights["projection"].detach().cpu().clone())
        for state in ("key", "value"):
            tensor = weights[state].detach().float().cpu().reshape(8, HEADS, FEATURES, HEAD_DIM).clone()
            self.register_buffer(f"base_{state}", tensor)
        generator = torch.Generator().manual_seed(seed)
        self.a = nn.Parameter(torch.randn(8, 2, FEATURES, rank, generator=generator) * 0.02)
        self.b = nn.Parameter(torch.zeros(8, 2, rank, HEAD_DIM))

    @classmethod
    def from_checkpoint(cls, root, *, seed=0):
        root = Path(root)
        weights, metadata = load_weights(root)
        if metadata.get("source_student_index_sha256"):
            raise ValueError("full-answer training requires contextual Mini features")
        return cls(weights, seed=seed, parent_index_sha256=file_digest(root / "index.json"))

    def folded_weights(self):
        """Return the existing projection/key/value serving ABI with autograd."""
        delta = torch.stack([self.a[bank] @ self.b[bank] for bank in range(8)])
        return {
            "projection": self.projection,
            "key": (self.base_key + delta[:, 0, None]).reshape(64, FEATURES, HEAD_DIM),
            "value": (self.base_value + delta[:, 1, None]).reshape(64, FEATURES, HEAD_DIM),
        }

    def forward_bank(self, bank, tokens, native_kv, head):
        """Map one global bank [tokens, K/V, eight heads, 128 channels]."""
        if type(bank) is not int or not 0 <= bank < 8:
            raise ValueError("global bank must be an integer from zero through seven")
        if tokens.ndim != 2 or tokens.shape[1] != 128:
            raise ValueError("pooled and anchor Mini features must have 128 columns")
        if native_kv.shape != (len(tokens), 2, HEADS, HEAD_DIM) or native_kv.dtype != torch.bfloat16:
            raise ValueError("native compact global cache must be BF16 [tokens, 2, 8, 128]")
        if type(head) is not int or not 0 <= head <= len(tokens):
            raise ValueError("native opening length is outside the compact prefix")
        if native_kv.device != tokens.device or tokens.device != self.a.device:
            raise ValueError("mapper, features, and native global bank must share a device")
        delta = self.a[bank] @ self.b[bank]
        key = self.base_key[bank] + delta[0]
        value = self.base_value[bank] + delta[1]
        return torch.stack(
            [apply_weights(tokens, native_kv[:, :, h], head, key[h], value[h]) for h in range(HEADS)],
            dim=2,
        )

    def forward(self, tokens, native_kv, head):
        """Map eight global banks in logical visit order 5, 11, ..., 47."""
        if native_kv.ndim != 5 or native_kv.shape[0] != 8:
            raise ValueError("expected all eight global banks")
        return torch.stack([self.forward_bank(bank, tokens, native_kv[bank], head) for bank in range(8)])

    @torch.no_grad()
    def export(self, root, *, training):
        """Publish folded serving weights and provenance, with index written last.

        The caller also saves optimizer/factor state for resuming training.
        This export certifies the weight representation, not receiver accuracy.
        """
        weights = {name: tensor.detach().cpu().contiguous() for name, tensor in self.folded_weights().items()}
        if not all(torch.isfinite(tensor).all() for tensor in weights.values()):
            raise ValueError("cannot export nonfinite adapter weights")
        root = Path(root)
        root.mkdir(parents=True, exist_ok=False)
        atomic_write(root / "weights.pt", weights, tensor=True)
        metadata = {
            "format": "inkling-compact-full-answer-rank16-v1",
            "complete": True,
            "weights_sha256": file_digest(root / "weights.pt"),
            "parent_index_sha256": self.parent_index_sha256,
            "rank": 16,
            "factor_pairs": 16,
            "shared_across_kv_heads": True,
            "trainable_parameters": sum(p.numel() for p in self.parameters()),
            "global_visits": list(GLOBAL_VISITS),
            "source": "contextual-mini",
            "selector": False,
            "weight_dtype": "float32",
            "cache_dtype": "bfloat16",
            "training": training,
        }
        atomic_write(root / "index.json", metadata)
        return metadata
