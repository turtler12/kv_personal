"""Decode all original token positions from fixed-stride Small features and lexical features."""

import json

import torch

from kvt_vllm.inkling_periodic_aux import match_previous
from kvt_vllm.inkling_transfer import file_digest


class PeriodicWeights:
    def __init__(self, path, device):
        m = json.loads((path / "index.json").read_text())
        assert m["format"] == "inkling-periodic-global-v1" and m["complete"]
        file = path / "weights.pt"
        assert file_digest(file) == m["weights_sha256"]
        self.sha256 = file_digest(path / "index.json")
        self.w = {
            k: t.to(device=device, dtype=torch.bfloat16)
            for k, t in torch.load(file, weights_only=True, mmap=True).items()
        }
        self.device = device
        self.local_mini = m.get("include_local_mini", False)
        assert self.w["word"].shape == (6656 if self.local_mini else 4608, 16384)
        assert self.w["coarse"].shape == (8, 2, 2048, 2048)


def local_inputs(embedding, key_slices, value_slices):
    """Concatenate rank-ordered Mini K5, V5, then both embedding streams."""
    assert len(key_slices) == len(value_slices) == 8
    return torch.cat([*key_slices, *value_slices, embedding], dim=1)


def predict(emb, actual, anchors, coarse, w, mode):
    """Use the current exact compressed token when retained; otherwise the preceding retained token."""
    prev = match_previous(anchors, actual)
    is_kept = anchors[prev] == actual
    base = (emb @ w["word"] + w["word_bias"]).reshape(len(emb), 8, 2048)
    if mode == "word":
        return base
    selected = coarse[prev].reshape(len(prev), 8, 2048)
    if mode == "scatter":
        return torch.where(is_kept[:, None, None], selected, base)
    assert mode == "conditioned"
    for b, mask in enumerate((~is_kept, is_kept)):
        idx = mask.nonzero().flatten()
        if len(idx):
            src = selected[idx].transpose(0, 1).contiguous()
            delta = torch.bmm(src, w["coarse"][:, b]) + w["coarse_bias"][:, b, None]
            base[idx] = (base[idx].float() + delta.transpose(0, 1).float()).bfloat16()
    return base


def replace(arena, w, compressed, head, mode="conditioned"):
    assert compressed["head_length"] == head
    n = arena.config["length"]
    assert compressed["original_length"] == n and compressed["original_prefix_sha256"] == arena.config["prefix_sha256"]
    pos = compressed["positions"].to(w.device)
    y = compressed["y"].to(w.device)
    assert y.shape == (len(pos), 16, 1024)
    for i in range(head, n, 512):
        end = min(i + 512, n)
        emb = arena.tensor("embeddings")[i:end].flatten(1).to(w.device)
        if w.local_mini:
            pieces = [
                [arena.tensor(f"source/{r}/5/{s}")[i:end].flatten(1).to(w.device) for r in range(8)]
                for s in ("cached_k", "cached_v")
            ]
            emb = local_inputs(emb, *pieces)
        out = predict(emb, torch.arange(i, end, device=w.device), pos, y, w.w, mode).view(end - i, 8, 2, 8, 128)
        assert torch.isfinite(out).all()
        for group in range(8):
            for col, key in enumerate(("cached_k", "cached_v")):
                for rank in range(8):
                    target = arena.tensor(f"target/{rank}/{6 * group + 5}/{key}").flatten(1)
                    target[i:end].copy_(out[:, group, col, rank])
    return dict(
        periodic_index_sha256=w.sha256, mode=mode, original_tokens=n, compressed_tokens=len(pos), selector=False
    )
