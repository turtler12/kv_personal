"""Calibrate every Mini global cache row from fixed, native Small observations of the same document."""

import torch

from kvt_vllm.inkling_prefix_adapt import correction, design


def cells(values):
    return values.reshape(len(values), 8, 2, 8, 128).permute(1, 3, 0, 2, 4).reshape(64, len(values), 256)


def rows(values):
    return values.reshape(8, 8, -1, 2, 128).permute(2, 0, 3, 1, 4).reshape(values.shape[1], 16384)


def subset(length, count):
    if length <= 0:
        raise ValueError("empty observation set")
    return torch.linspace(0, length - 1, min(length, count)).round().long().unique()


def inputs(compact, mini):
    a, b = cells(compact).float(), cells(mini).float()
    return torch.cat([a - b, b, torch.ones_like(b[..., :1])], -1)


def estimate(compact, mini, weight):
    return rows(torch.bmm(inputs(compact, mini), weight))


def propagate(ids, z, pos, delta, targets, scale, ridge):
    # The same fixed anchors supervise every target token. The fit uses no question or gold answer.
    phi = design(z, scale)
    affine, lex = correction(ids[pos], phi[pos], delta, ids[targets], phi[targets], ridge)
    return affine + lex


def update(initial, delta, gains):
    return (
        (
            initial.float().reshape(len(initial), 8, 2, 1024)
            + delta.reshape(len(delta), 8, 2, 1024) * gains.reshape(1, 1, 2, 1)
        )
        .bfloat16()
        .reshape(len(delta), -1)
    )
