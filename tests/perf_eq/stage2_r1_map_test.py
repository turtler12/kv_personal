"""Stage-2 round 1: the TrainableMap's frozen base product as a split bf16 GEMM (no autograd, no fp32 input copy kept
for backward) equals the fp32 product (the previous implementation) up to float noise, in outputs and gradients."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from kvt.gemm import mm32, split_bf16
from kvt.maps.trainable import TrainableMap, _blocked
from tests.stage2.conftest import distill_cfg, toy_map, toy_pair


class Fp32Map(TrainableMap):
    """The reference: the previous fp32 base product ``x_c @ W0`` (autograd-free here too: W0 is a buffer)."""

    def _base(self, t: int, s: str, x: torch.Tensor) -> torch.Tensor:
        return _blocked(self._centered(t, s, x)[0], self._get(t, s, "W0"))


def _src(src, n: int = 7):  # noqa: ANN001, ANN202
    ids = torch.randint(4, 61, (2, n), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        return src.to_slots(src.prefill(ids).cache)


def _run(cls: type[TrainableMap], base, cfg, slots, x):  # noqa: ANN001, ANN202
    torch.manual_seed(0)
    tm = cls(base, cfg, slots)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.1)
    out = tm(x)
    loss = sum((t * torch.linspace(-1, 1, t.shape[-1])).square().sum() for per in out.values() for t in per
               if t is not None)
    loss.backward()
    with torch.no_grad():
        nograd = tm(x)
    return out, nograd, {n: p.grad for n, p in tm.named_parameters()}


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().double() - b.detach().double()).norm() / b.detach().double().norm().clamp_min(1e-30))


@pytest.mark.parametrize("family", ["gqa", "mla_dsa"])
@pytest.mark.parametrize("adapter", ["lowrank", "mlp", "full"])
@pytest.mark.parametrize("groups", [0, 1, 2])            # 0 = uncentered; 2 = per-head x_mean (blocked product)
def test_split_map_equals_fp32(family: str, adapter: str, groups: int) -> None:
    src, tgt = toy_pair(family)
    if groups == 2 and family != "gqa":
        pytest.skip("per-head means are GQA-only")
    base = toy_map(src, tgt, centered=groups > 0, groups=max(groups, 1))
    cfg = replace(distill_cfg(adapter=adapter).adapter, train_means=groups == 2)
    slots = [s.name for s in tgt.cache.slots if s.trainable]
    x = _src(src)
    new, new_ng, g_new = _run(TrainableMap, base, cfg, slots, x)
    ref, ref_ng, g_ref = _run(Fp32Map, base, cfg, slots, x)
    for s in ref:
        for a, b, c, d in zip(new[s], ref[s], new_ng[s], ref_ng[s], strict=True):
            assert (a is None) == (b is None)
            if a is not None:
                assert _rel(a, b) < 2e-5 and _rel(c, d) < 2e-5 and _rel(a, c) < 1e-6
    for n, g in g_ref.items():
        assert _rel(g_new[n], g) < 1e-4, n


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_split_product_vs_fp64_at_recipe_width(dtype: torch.dtype) -> None:
    """d_in = nu * 1024 = 8192 (the 1.7B -> 8B sup1k map): the split is ~1e-5 relative to the exact product, far below
    the bf16 rounding (~2e-3) of the receiver cache it feeds."""
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(1, 64, 8192, generator=g) * 3 + 1).to(dtype)
    w = torch.randn(8192, 256, generator=g) / 90
    (x_hi, x_lo), (w_hi, w_lo) = split_bf16(x), split_bf16(w)
    assert (x_lo is None) == (dtype == torch.bfloat16)
    y = _blocked(x_hi, w_hi, mm32) + (_blocked(x_hi, w_lo, mm32) + (0 if x_lo is None else _blocked(x_lo, w_hi, mm32)))
    exact = x.double() @ w.double()
    assert _rel(y, exact) < 2e-5
    assert _rel(y.to(torch.bfloat16), exact) > 10 * _rel(y, exact)          # the cache's own rounding dominates
