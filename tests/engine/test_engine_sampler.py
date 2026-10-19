"""Sampler primitives vs golden draws of the old ``kvt/reason.py`` (``item_seed``, ``_uniforms``, ``_pick``; dumped by
``tests/golden/P1-maps/capture.py`` in a separate process)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.engine.base import SAMPLER, Sampling, UniformStream, item_seed, pick, uniforms

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "P1-maps" / "sampler.pt"


@pytest.fixture(scope="module")
def gd() -> dict:
    return torch.load(GOLDEN, weights_only=True)


def test_sampler_tag(gd):
    assert SAMPLER == gd["sampler_tag"]


def test_item_seed_golden(gd):
    for seed, item, salt, want in gd["item_seed"]:
        assert item_seed(seed, item, salt) == want
    assert item_seed(0, "q17") == item_seed(0, "q17", "") != item_seed(0, "q17", "retry_of_max_new=4096")


def test_uniforms_golden_and_prefix_stable(gd):
    for key, want in gd["uniforms"].items():
        seed, n = (int(v) for v in key.split(":"))
        assert uniforms(seed, n) == want.tolist(), key
    longest = {int(k.split(":")[0]): v.tolist() for k, v in gd["uniforms"].items() if k.endswith(":8192")}
    for seed, want in longest.items():
        s = UniformStream(seed)
        for i in (300, 0, 255, 256, 257, 4095, 8191, 1):     # out of order, across regrowth boundaries
            assert s.u(i) == want[i], (seed, i)
    with pytest.raises(IndexError):
        UniformStream(0).u(-1)


@pytest.mark.parametrize("dt", ["fp32", "bf16"])
def test_pick_golden(gd, dt):
    logits, u = gd[f"logits_{dt}"], gd["u"]
    assert torch.equal(pick(logits, None, None), gd[f"greedy_{dt}"])
    for j, sp in enumerate(gd["samplings"]):
        got = pick(logits, u, Sampling(**sp))
        assert got.shape == (logits.shape[0], 1) and torch.equal(got, gd[f"pick_{dt}_{j}"]), sp


def test_pick_rows_independent_of_batch(gd):
    logits, u = gd["logits_fp32"], gd["u"]
    sp = Sampling(**gd["samplings"][0])
    full = pick(logits, u, sp)
    for b in (0, 5, 17):
        assert torch.equal(pick(logits[b:b + 1], u[b:b + 1], sp), full[b:b + 1])
    assert torch.equal(pick(logits.flip(0), u.flip(0), sp), full.flip(0))


def test_pick_needs_explicit_sampling(gd):
    with pytest.raises(ValueError, match="explicit Sampling"):
        pick(gd["logits_fp32"], gd["u"], None)
