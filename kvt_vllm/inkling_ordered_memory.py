"""Fixed within-slot feature moments for Small's compressed global KV memory."""

import torch

from kvt_vllm.inkling_grid_memory import pool


def slot_features(z, groups, nslots):
    """Return order-sensitive and permutation-invariant arms with the same width."""
    assert z.ndim == 2 and z.shape[1] == 64 and len(z) == len(groups)
    counts = torch.bincount(groups, minlength=nslots)
    assert int(counts.min()) > 0 and torch.all(groups[1:] >= groups[:-1])
    start = counts.cumsum(0) - counts
    index = torch.arange(len(z), device=z.device) - start[groups]
    first = index < (counts[groups] + 1) // 2
    halves = 2 * groups + (~first).long()
    split = pool(z, halves, 2 * nslots).reshape(nslots, 2, 64)
    early, late = split.unbind(1)
    late = torch.where((counts == 1)[:, None], early, late)
    ordered = torch.cat([late - early, early * late.roll(1, dims=-1)], 1)
    unordered = torch.cat([pool(z, groups, nslots), pool(z.float().square(), groups, nslots)], 1)
    return ordered.bfloat16(), unordered.bfloat16()


def apply_residual(native, features, h, key, value):
    assert native.shape == (len(features), 2, 128) and 0 < h < len(features)
    out = native.clone()
    for i, weight in enumerate((key, value)):
        out[h:, i] = (native[h:, i].float() + features[h:].float() @ weight.float()).bfloat16()
    return out
