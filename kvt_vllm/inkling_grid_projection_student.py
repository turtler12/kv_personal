"""Distilled Mini K/V projection from token lookups and deterministic causal averages."""

import json

import torch

from kvt_vllm.inkling_transfer import file_digest

WINDOWS = (4, 16, 64, 256)


def history(probes):
    n = len(probes)
    idx = torch.arange(n, device=probes.device)
    sums = torch.cat([torch.zeros_like(probes[:1]).float(), probes.float().cumsum(0)])
    return torch.cat(
        [(sums[idx] - sums[(idx - w).clamp_min(0)]) / idx.clamp(min=1, max=w)[:, None] for w in WINDOWS], 1
    )


def entries(emb, w):
    return torch.cat([emb @ w["current"], emb @ w["previous"], emb @ w["probe"]], 1)


def from_entries(looked_up, w):
    current, previous, probe = looked_up.split(64, 1)
    out = current.float() + w["bias"].float()
    out[1:] += previous[:-1].float()
    out += (history(probe).bfloat16() @ w["history"]).float()
    return out.bfloat16()


def load_student(root):
    meta = json.loads((root / "index.json").read_text())
    path = root / "weights.pt"
    assert meta["complete"] and meta["format"] == "inkling-grid-projection-student-v1"
    assert meta["weights_sha256"] == file_digest(path)
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu")
