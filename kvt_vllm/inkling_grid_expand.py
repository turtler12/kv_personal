"""Repeat a fixed compact memory in original position space for the unchanged Small receiver."""

import torch

from kvt_vllm.inkling_transfer import digest


def grouped_position_bias(original_bias, groups, slots):
    """Exact log-sum-exp of original position bias for tokens sharing the identical K/V."""
    prefix = original_bias[..., : len(groups)]
    indices = groups.expand_as(prefix)
    maximum = prefix.new_full((*prefix.shape[:-1], slots), -torch.inf)
    maximum.scatter_reduce_(-1, indices, prefix, reduce="amax", include_self=True)
    shifted = (prefix - maximum.gather(-1, indices)).masked_fill(~torch.isfinite(prefix), -torch.inf)
    total = torch.zeros_like(maximum).scatter_add_(-1, indices, shifted.exp())
    return torch.cat([maximum + total.clamp_min(1e-30).log(), original_bias[..., len(groups) :]], -1)


def expand_envelope(envelope, original_ids, compact_ids, groups, request_id):
    snap = envelope["snapshot"]
    n, m = len(original_ids), len(compact_ids)
    assert envelope["prefix_sha256"] == digest(compact_ids) and snap["prefix_length"] == m and len(groups) == n
    assert n > m and groups.min() == 0 and groups.max() == m - 1
    out = []
    for spec, before in zip(snap["signature"], snap["states"], strict=True):
        w = spec["window"]
        start = 0 if w is None else max(0, n - w + 1)
        old_start = before["kv_start"]
        assert old_start == (0 if w is None else max(0, m - w + 1))
        rows = groups[start:] - old_start
        assert rows.min() >= 0 and rows.max() < m - old_start
        conv_start = max(0, n - spec["kernel_size"] + 1)
        assert m - before["conv_start"] == n - conv_start, "prefix too short to retain all convolution streams"
        data = {k: v.index_select(0, rows) if k in ("cached_k", "cached_v") else v for k, v in before["groups"].items()}
        out.append(dict(kv_start=start, conv_start=conv_start, groups=data))
    return dict(
        identity=envelope["identity"],
        prefix_sha256=digest(original_ids),
        snapshot=dict(snap, request_id=request_id, prefix_length=n, states=out),
    )
