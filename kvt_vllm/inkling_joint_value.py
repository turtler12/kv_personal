"""Refit values under the serving keys, matching both full and passage-only readouts."""

import torch


def extra_features(z, states, mean, basis, scale):
    low = ((states - mean) @ basis) / scale
    low = low.clamp(-6, 6)
    # All features come from the same original token. The nonlinear terms couple Mini
    # content to the head's current K/V rather than adding another model forward.
    return torch.cat([z, low, low[:, :16] * z[:, :16], torch.tanh(low[:, :16])], 1)


def paired_normal(x, target, norm):
    w = norm.square().sum(-1).clamp_min(0.05 * norm.square().sum(-1).mean().clamp_min(1e-6)).rsqrt()
    a = x * w[:, None]
    b = target * w[:, None]
    return a.T @ a / len(x), a.T @ b / len(x)


def equations(x, native_doc, mapped_doc, lp, native_readout, full_parent, native_v, parent_v, h, n):
    cond = native_doc.softmax(-1)
    hat = mapped_doc.softmax(-1)
    expected = cond @ native_v
    gc, cc = paired_normal(hat @ x, expected - hat @ parent_v, expected)
    # Fixed opening, suffix and sink remain present here. A token cannot acquire the
    # native full-softmax probability merely by matching its conditional rank.
    attention = lp.flatten(0, 1).exp()[:, h:n]
    full = native_readout.flatten(0, 1)
    rest = full_parent.flatten(0, 1)
    gf, cf = paired_normal(attention @ x, full - rest, full)
    return (gc + gf) * 0.5, (cc + cf) * 0.5
