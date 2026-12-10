"""Fit prefix-conditional key logits and the value readout at genuine Small queries."""

import math

import torch


def key_stats(z, q, logits_target, logits_parent, basis, absolute=0.15):
    # Each row is one query and one GQA head. z spans every translated position.
    p = logits_target.softmax(-1)
    direction = q @ basis * (q.shape[-1] ** -0.5)
    target = logits_target - logits_parent
    centers = p @ z
    zz = (z[:, :, None] * z[:, None, :]).flatten(1)
    second = (p @ zz).reshape(-1, z.shape[1], z.shape[1])
    cov = second - (1 - absolute) * centers[:, :, None] * centers[:, None, :]
    centered = target - (1 - absolute) * (p * target).sum(-1, keepdim=True)
    cross = (p * centered) @ z
    gram = torch.einsum("qij,qa,qb->iajb", cov, direction, direction).reshape(
        z.shape[1] * basis.shape[1], z.shape[1] * basis.shape[1]
    )
    return gram / len(q), ((cross.T @ direction) / len(q)).flatten()


def value_stats(z, native_logits, student_logits, native_v, parent_v):
    # Learn the portion of the output carried by the document, conditional on entering it.
    p, s = native_logits.softmax(-1), student_logits.softmax(-1)
    x = s @ z
    expected = p @ native_v - s @ parent_v
    return x.T @ x / len(x), x.T @ expected / len(x)


def solve(gram, cross, ridge):
    g = gram.double()
    g = (g + g.T) * 0.5
    scales = g.diagonal().clamp_min(g.diagonal().mean().clamp_min(1e-6) * 1e-4)
    g.diagonal().add_(ridge * scales + 1e-8)
    w = torch.linalg.solve(g, cross.double())
    assert torch.isfinite(w).all()
    return w.float()


def features(projection, scale):
    z = (projection.float() / scale.float().clamp_min(1e-4)).clamp(-8, 8)
    # Include an intercept in the key shift so prefix mass relative to native suffix can change.
    one = torch.ones_like(z[:, :1])
    return torch.cat([z[:, ::4], one], 1), torch.cat([z, one], 1)


def logits(q, k, bias):
    return q @ k.T / math.sqrt(k.shape[-1]) + bias


def prefix_metrics(native_logits, student_logits, native_values, student_values):
    logp = native_logits.log_softmax(-1)
    loghat = student_logits.log_softmax(-1)
    p = logp.exp()
    target = p @ native_values
    actual = loghat.exp() @ student_values
    delta = (actual - target).square().sum(-1) / target.square().sum(-1).clamp_min(1e-4)
    top = min(8, p.shape[-1])
    overlap = p.gather(1, loghat.topk(top, dim=-1).indices).sum(-1)
    oracle = p.topk(top, dim=-1).values.sum(-1)
    return [delta.mean().item(), (p * (logp - loghat)).sum(-1).mean().item(), (overlap / oracle).mean().item()]
