"""Distill virtual slots in competition with sampled keys from verbatim evidence."""

import math

import torch

from scripts.inkling_attention_distill import read_attention


def split_prefix(positions, uid):
    """Keep half the source in ordered replay spans. Vary span fragmentation by document."""
    from kvt_vllm.inkling_transfer import digest

    n = len(positions)
    if n < 64 or n % 64 or not torch.all(positions.diff() == positions[1] - positions[0]):
        raise ValueError("expected uniformly spaced, complete groups of 64 training keys")
    seed = int(digest(uid)[:8], 16)
    blocks = (4, 8, 16, 32)[seed % 4]
    index = torch.arange(n, device=positions.device)
    replay = ((index // (n // blocks) + seed // 4) % 2).bool()
    return index[~replay], index[replay]


def with_replay(states, q, relative, bases, sinks, positions, qp, end, uid):
    from scripts.inkling_distilled_pool import relative_bias

    donor, replay = split_prefix(positions, uid)
    stride = int(positions[1] - positions[0])
    native_k = states.pop("true_cached_k")
    native_v = states.pop("true_cached_v")
    # Each sampled ordinary key stands in for stride original positions. One
    # virtual slot and the native attention sink each occur once at inference.
    native_bias = relative_bias(relative, bases, qp[:, None] - positions) + math.log(stride)
    truth, target = read_attention(q, native_k[None], native_v[None], native_bias, sinks)
    prob = truth.exp()
    grouped = prob[..., donor].unflatten(-1, (32, -1)).sum(-1)
    mass = torch.cat((grouped, prob[..., replay], prob[..., -1:]), -1)
    # Replay is formed from complete stride-sized intervals. Queries keep their
    # original distance from the suffix boundary. No separators in this proxy.
    virtual = torch.arange(32, device=positions.device)
    replay_positions = 32 + stride * torch.arange(len(replay), device=positions.device)
    student_pos = torch.cat((virtual, replay_positions))
    student_qp = 32 + len(replay) * stride + qp - end
    bias = relative_bias(relative, bases, student_qp[:, None] - student_pos)
    bias = bias + torch.cat(
        (torch.zeros_like(virtual).float(), torch.full_like(replay_positions, math.log(stride), dtype=bias.dtype))
    )
    return dict(
        **{k: v[donor] for k, v in states.items()},
        evidence_k=native_k[replay][None],
        evidence_v=native_v[replay][None],
        q=q,
        bias=bias,
        sinks=sinks,
        target=target,
        mass=mass,
    )
