"""Sampler primitives vs golden draws of the old ``kvt/reason.py`` (``item_seed``, ``_uniforms``, ``_pick``; dumped by
``tests/golden/P1-maps/capture.py`` in a separate process)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.engine.base import SAMPLER, Sampling, item_seed, sample, uniforms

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
        assert uniforms(seed, n).tolist() == want.tolist(), key
    longest = {int(k.split(":")[0]): v.tolist() for k, v in gd["uniforms"].items() if k.endswith(":8192")}
    for seed, want in longest.items():
        for n in (1, 257, 4096):                   # a shorter stream is a prefix of a longer one
            assert uniforms(seed, n).tolist() == want[:n], (seed, n)


def pick(logits: torch.Tensor, u: torch.Tensor | None, sp: Sampling | None, k_max: int | None = None) -> torch.Tensor:
    """The old ``reason._pick`` call shape on ``sample`` (one profile for every row)."""
    if u is None:
        return logits.float().argmax(-1, keepdim=True)
    b = logits.shape[0]
    full = lambda v, dt: torch.full((b,), v, dtype=dt)   # noqa: E731
    return sample(logits, u, full(sp.temperature, torch.float32), full(sp.top_p, torch.float32),
                  full(sp.top_k, torch.long), k_max or sp.top_k)[:, None]


@pytest.mark.parametrize("dt", ["fp32", "bf16"])
def test_pick_golden(gd, dt):
    logits, u = gd[f"logits_{dt}"], gd["u"]
    assert torch.equal(pick(logits, None, None), gd[f"greedy_{dt}"])
    for j, sp in enumerate(gd["samplings"]):
        got = pick(logits, u, Sampling(**sp))
        assert got.shape == (logits.shape[0], 1) and torch.equal(got, gd[f"pick_{dt}_{j}"]), sp
        if dt == "bf16":
            continue   # bf16 logits tie in every row's top-k
        # a larger shared k (rows of several profiles in one call) draws the same tokens, except that exactly tied
        # logits may leave topk in another order at another k
        wide = pick(logits, u, Sampling(**sp), k_max=sp["top_k"] + 7)
        top = torch.topk(logits.float(), sp["top_k"] + 8).values
        untied = (top[:, 1:] != top[:, :-1]).all(-1)
        assert untied.sum() > logits.shape[0] // 2 and torch.equal(wide[untied], gd[f"pick_{dt}_{j}"][untied]), sp


def test_pick_rows_independent_of_batch(gd):
    logits, u = gd["logits_fp32"], gd["u"]
    sp = Sampling(**gd["samplings"][0])
    full = pick(logits, u, sp)
    for b in (0, 5, 17):
        assert torch.equal(pick(logits[b:b + 1], u[b:b + 1], sp), full[b:b + 1])
    assert torch.equal(pick(logits.flip(0), u.flip(0), sp), full.flip(0))


def test_rows_of_different_profiles_share_one_call(gd):
    logits, u = gd["logits_fp32"], gd["u"]
    sps = [Sampling(**sp) for sp in gd["samplings"]]
    b = logits.shape[0]
    prof = [sps[i % len(sps)] for i in range(b)]
    got = sample(logits, u, torch.tensor([p.temperature for p in prof]), torch.tensor([p.top_p for p in prof]),
                 torch.tensor([p.top_k for p in prof]), max(p.top_k for p in prof))
    for i, p in enumerate(prof):
        assert int(got[i]) == int(pick(logits[i:i + 1], u[i:i + 1], p)[0, 0]), i
