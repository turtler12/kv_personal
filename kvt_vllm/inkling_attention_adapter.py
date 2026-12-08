"""Small per-KV-head corrections trained against Small's sampled attention reads."""

from pathlib import Path

import torch

from scripts.inkling_lexical_adapter import read
from scripts.inkling_ridge_fit import file_digest


def apply_head_correction(values, weights):
    # Leading dimensions cover any number of documents, positions and heads.
    return (
        values * weights["gain"].exp()
        + torch.einsum("...hr,hrd->...hd", torch.einsum("...hd,hdr->...hr", values, weights["down"]), weights["up"])
        + weights["bias"]
    )


class ResidentAttention:
    def __init__(self, root, base):
        root = Path(root)
        index = read(root / "index.json")
        assert index["complete"] and index["base_adapter"] == base.adapter_sha256
        self.base = base
        self.format = "inkling-attention-distilled-v1"
        self.adapter_sha256 = file_digest(root / "index.json")
        self.weights = {}
        for key, reference in index["weights"].items():
            path = root / reference["path"]
            assert file_digest(path) == reference["sha256"]
            self.weights[key] = {k: v.to(base.table.device) for k, v in torch.load(path, weights_only=True).items()}

    def bind(self, ids):
        self.base.bind(ids)

    def apply(self, key, x, base, start, stop):
        value = self.base.apply(key, x, base, start, stop)
        if key not in self.weights:
            return value
        return apply_head_correction(
            value.bfloat16().float().reshape(len(value), 8, 128), self.weights[key]
        ).reshape_as(value)

    def close(self):
        self.base.close()
        self.weights.clear()
