"""Align mapped global keys and fit their effect on Small attention probabilities."""

import torch


def rotate(cross):
    # Row-vector orthogonal Procrustes. Reflections are allowed by this alignment.
    u, _, v = torch.linalg.svd(cross.double(), full_matrices=False)
    return (u @ v).float()


def directions(k, projected_delta, mean, shift, rotation):
    centered = k.float() - mean
    return (centered, centered @ rotation - centered, projected_delta, shift.expand_as(k))


def apply(k, directions_, weights):
    out = k.float()
    for coefficient, d in zip(weights, directions_, strict=True):
        out = out + coefficient * d
    return out.bfloat16()


def moments(old, gold, x, outside, theta):
    """Two softmax objectives with fixed native mass outside the translated region."""
    trial = old + (x @ theta)
    p0 = gold.softmax(-1)
    p = trial.softmax(-1)
    mass0 = torch.sigmoid(gold.logsumexp(-1) - outside)
    mass = torch.sigmoid(trial.logsumexp(-1) - outside)
    xm = torch.einsum("qt,qtf->qf", p, x)
    xm0 = torch.einsum("qt,qtf->qf", p0, x)
    second = torch.einsum("qt,qtf,qtg->qfg", p, x, x)
    g = 0.5 * ((xm - xm0) + (mass[:, None] * xm - mass0[:, None] * xm0))
    outer = xm[:, :, None] * xm[:, None, :]
    h = 0.5 * ((second - outer) + mass[:, None, None] * second - mass.square()[:, None, None] * outer)
    return g.mean(0), h.mean(0)
