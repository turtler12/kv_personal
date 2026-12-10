"""Pointwise interactions between native early Small K/V and static Mini embeddings."""

import json
from pathlib import Path

import torch

from kvt_vllm.inkling_small_aux_map import AuxMapper as BaseMapper
from kvt_vllm.inkling_small_aux_map import AuxWeights as BaseWeights
from kvt_vllm.inkling_transfer import file_digest


def interactions(x, state):
    """Use every row. The two feature streams interact at the same position."""
    split = state["small"].shape[0]
    left, right = x[:, :split], x[:, split:]
    assert x.dtype == torch.bfloat16 and right.shape[1] == state["mini"].shape[0]
    u = (left @ state["small"] + state["small_bias"]).float()
    v = (right @ state["mini"] + state["mini_bias"]).float()
    return torch.cat([torch.tanh(u) * torch.tanh(v), torch.relu((u + v) * 0.70710678)], -1).bfloat16()


class AuxWeights(BaseWeights):
    def __init__(self, directory, device, temporal=None, global_conv_policy="mapped"):
        super().__init__(directory, device, global_conv_policy=global_conv_policy)
        extra = Path(temporal) if temporal else directory / "interaction"
        self.residual_recipe = json.loads((extra / "index.json").read_text())
        assert self.residual_recipe["base_sha256"] == self.sha256 and self.residual_recipe["anchor"] == self.anchor
        path = extra / "weights.pt"
        self.residual_sha256 = file_digest(path)
        assert self.residual_sha256 == self.residual_recipe["sha256"]
        self.state = {
            k: t.to(device=device, dtype=torch.bfloat16)
            for k, t in torch.load(path, weights_only=True, mmap=True).items()
        }
        assert self.state["out"].shape == (2 * self.state["mini"].shape[1], len(self.order) * 1024)


def corrected(x, prior, state):
    delta = interactions(x, state) @ state["out"] + state["out_bias"]
    return (prior.float() + delta.float()).bfloat16()


@torch.inference_mode()
def apply_interaction(arena, w, head):
    # The affine base has already populated these tensors. Retain the true opening.
    cols = [
        arena.tensor(f"target/{r}/{v}/{s}").flatten(1)
        for v in w.exact
        for s in ("cached_k", "cached_v")
        for r in range(8)
    ] + [arena.tensor("embeddings").flatten(1)]
    dest = [
        arena.tensor(f"target/{r}/{k.split('.')[0]}/{k.split('.')[1]}").flatten(1) for k in w.order for r in range(8)
    ]
    n = arena.config["length"]
    for i in range(head, n, 512):
        end = min(i + 512, n)
        x = torch.cat([c[i:end].to(w.w.device) for c in cols], 1)
        prior = torch.cat([c[i:end].to(w.w.device) for c in dest], 1)
        result = corrected(x, prior, w.state)
        assert torch.isfinite(result).all()
        for j, col in enumerate(dest):
            col[i:end].copy_(result[:, j * 128 : (j + 1) * 128])
    return dict(interaction_sha256=w.residual_sha256, mapped_rows=n - head, native_opening=head)


class AuxMapper(BaseMapper):
    def replace_globals(self, head_length):
        result = super().replace_globals(head_length)
        result.update(apply_interaction(self.arena, self.auxiliary, head_length))
        return result
