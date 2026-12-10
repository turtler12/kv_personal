"""Shrink token and adjacent-token residuals in a native Small KV subspace."""

import torch

VOCAB = 201024


def transition(ids):
    assert ids.ndim == 1 and ids.min() >= 0 and ids.max() < VOCAB
    previous = torch.cat([torch.full_like(ids[:1], VOCAB), ids[:-1]])
    return previous * VOCAB + ids


def table(keys, coordinates, shrink, min_count):
    ids, inv, counts = keys.long().unique(sorted=True, return_inverse=True, return_counts=True)
    summed = torch.zeros((len(ids), coordinates.shape[1]), dtype=torch.float32)
    summed.index_add_(0, inv, coordinates.float())
    keep = counts >= min_count
    return dict(keys=ids[keep], means=(summed[keep] / (counts[keep, None] + shrink)).bfloat16(), counts=counts[keep])


def lookup(key, store):
    if not len(store["keys"]):
        return store["means"].new_zeros((len(key), store["means"].shape[-1]), dtype=torch.float32)
    i = torch.searchsorted(store["keys"], key.contiguous()).clamp_max(len(store["keys"]) - 1)
    return store["means"][i].float() * (store["keys"][i] == key)[:, None]


def project(residual, basis):
    x = residual.float().reshape(-1, 16, 1024).transpose(0, 1)
    return torch.bmm(x, basis.float()).transpose(0, 1).flatten(1)


def restore(coords, basis):
    x = coords.float().reshape(-1, 16, basis.shape[-1]).transpose(0, 1)
    return torch.bmm(x, basis.transpose(1, 2).float()).transpose(0, 1).flatten(1)


def tweak(parent, correction, gains):
    n = len(parent)
    return (
        (parent.float().reshape(n, 8, 2, 1024) + correction.reshape(n, 8, 2, 1024) * gains.reshape(1, 1, 2, 1))
        .bfloat16()
        .reshape(n, 16384)
    )
