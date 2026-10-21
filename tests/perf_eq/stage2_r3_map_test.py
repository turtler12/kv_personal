"""Stage-2 round 3: the TrainableMap as ONE fused product of the source features with ``[W0 | P]`` (bf16 hi / lo
split, strided views of the stacked source buffer, linear centering, a custom backward for P only) equals the float64
map in outputs and in every parameter gradient, for every adapter x family x centering, on stacked and unstacked
sources and on bands in nearest-first (non-ascending) order."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from kvt.maps import bridge
from kvt.maps.adapters import ADAPTERS
from kvt.maps.artifact import SlotLayerMap
from kvt.maps.trainable import TrainableMap, _blocks, _plan, _runs
from tests.stage2.conftest import distill_cfg, toy_map, toy_pair


def _src(src, n: int = 7, stack: bool = True):  # noqa: ANN001, ANN202
    ids = torch.randint(4, 61, (2, n), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        slots = src.to_slots(src.prefill(ids).cache)
    return bridge.stacked(slots) if stack else slots


def _nearest_first(base, src):  # noqa: ANN001, ANN202
    """Every map's inputs in reversed (non-ascending) order, W0 / x_mean rows permuted to match."""
    layers = []
    for m in base.layers:
        widths = [src.cache.slot(s).width for _, s in m.inputs]
        starts = [sum(widths[:i]) for i in range(len(widths))]
        rev = list(reversed(range(len(m.inputs))))
        rows = torch.cat([torch.arange(starts[i], starts[i] + widths[i]) for i in rev])
        layers.append(replace(m, inputs=tuple(m.inputs[i] for i in rev), W=m.W[rows],
                              x_mean=None if m.x_mean is None else m.x_mean[:, rows]))
    return replace(base, layers=tuple(layers))


def _ref_layer(m: SlotLayerMap, p: dict[str, torch.Tensor], kind: str, cfg, x: torch.Tensor,  # noqa: ANN001
               ym: torch.Tensor | None) -> torch.Tensor:
    """float64 reference of one trainable map on concatenated inputs ``x`` [B, T, d_in] (module doc of trainable)."""
    x = x.double()
    W0 = m.W.double()
    H = m.heads
    xm = None if m.x_mean is None else m.x_mean.double()

    def centred_blocks(w: torch.Tensor) -> torch.Tensor:     # x_c @ w, out block g centred on x_mean[g]
        if xm is None:
            return x @ w
        if xm.shape[0] == 1:
            return (x - xm[0]) @ w
        d = w.shape[1] // H
        return torch.cat([(x - xm[g]) @ w[:, g * d:(g + 1) * d] for g in range(H)], dim=-1)

    x0 = x if xm is None else x - xm[0]
    if kind == "full":
        y = centred_blocks(p["W"])
    else:
        y = centred_blocks(W0)
    if ym is not None:
        y = y + ym
    if kind == "lowrank":
        s = ADAPTERS["lowrank"].scale(cfg)
        y = y + s * centred_blocks(p["A"] @ p["B"])
    elif kind == "mlp":
        y = y + torch.nn.functional.gelu(x0 @ p["U"] + p["b1"]) @ p["V"]
    return y


def _loss(out) -> torch.Tensor:  # noqa: ANN001
    return sum((t * torch.linspace(-1, 1, t.shape[-1], dtype=t.dtype)).square().sum() for per in out.values()
               for t in per if t is not None)


@pytest.mark.parametrize("family", ["gqa", "mla_dsa"])
@pytest.mark.parametrize("adapter", ["lowrank", "mlp", "full"])
@pytest.mark.parametrize("groups", [0, 1, 2])            # 0 = uncentered; 2 = per-head x_mean
@pytest.mark.parametrize("layout", ["stacked", "separate", "nearest_first"])
def test_fused_map_equals_fp64(family: str, adapter: str, groups: int, layout: str) -> None:
    src, tgt = toy_pair(family)
    if groups == 2 and family != "gqa":
        pytest.skip("per-head means are GQA-only")
    base = toy_map(src, tgt, centered=groups > 0, groups=max(groups, 1))
    if layout == "nearest_first":
        base = _nearest_first(base, src)
    cfg = replace(distill_cfg(adapter=adapter).adapter, train_means=groups == 2)
    slots = [s.name for s in tgt.cache.slots if s.trainable]
    x = _src(src, stack=layout != "separate")
    torch.manual_seed(0)
    tm = TrainableMap(base, cfg, slots)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.1)
    out = tm(x)
    _loss(out).backward()
    with torch.no_grad():
        again = tm(x)
    # the float64 reference with float64 copies of the same parameters
    ref_params = {n: p.detach().double().requires_grad_(True) for n, p in tm.named_parameters()}
    ref_out = {s: [None] * base.n_target_layers for s in base.target_slots()}
    for m in base.layers:
        t, s = m.target_layer, m.target_slot
        xin = torch.cat(_blocks(m, x), dim=-1)
        if not tm.trainable(t, s):
            ref_out[s][t] = m.apply(xin, dtype=torch.float64)
            continue
        p = {k: ref_params[f"L{t}__{s}__{k}"] for k in tm._parts}
        ym = ref_params.get(f"L{t}__{s}__y_mean")
        if ym is None and m.y_mean is not None:
            ym = m.y_mean.double()
        ref_out[s][t] = _ref_layer(m, p, adapter, cfg, xin, ym)
    _loss(ref_out).backward()

    def rel(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a.detach().double() - b.detach().double()).norm() / b.detach().double().norm().clamp_min(1e-30))

    for s in ref_out:
        for a, b, c in zip(out[s], ref_out[s], again[s], strict=True):
            assert (a is None) == (b is None)
            if a is not None:
                assert rel(a, b) < 2e-5 and rel(c, a) == 0.0
    for n, p in tm.named_parameters():
        assert rel(p.grad, ref_params[n].grad) < 1e-4, n


def test_stacked_band_is_one_strided_run() -> None:
    """A band of consecutive stacked source layers is one view of the source buffer (no copy), in sorted order."""
    src, tgt = toy_pair("gqa")
    base = _nearest_first(toy_map(src, tgt), src)
    x = _src(src)
    m = next(m for m in base.layers if len(m.inputs) == 2 and m.inputs[0][0] == m.inputs[1][0] + 1)
    blocks = _blocks(m, x)
    plan = _plan(m, [b.shape[-1] for b in blocks], torch.device("cpu"))
    assert plan.order == (1, 0) and plan.perm is not None
    runs = _runs([blocks[i] for i in plan.order], plan.rows, torch.device("cpu"))
    assert len(runs) == 1 and runs[0][1:] == (0, m.d_in)
    assert runs[0][0].untyped_storage().data_ptr() == blocks[0].untyped_storage().data_ptr()
    assert torch.equal(runs[0][0], torch.cat([blocks[1], blocks[0]], dim=-1).reshape(-1, m.d_in))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_split_product_vs_fp64_at_recipe_width(dtype: torch.dtype) -> None:
    """d_in = nu * 1024 = 8192 (the 1.7B -> 8B sup1k map), a large shared mean: the fused product with linear
    centering stays ~1e-5 relative to the exact centred product, far below the bf16 rounding of the receiver cache."""
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(1, 64, 8192, generator=g) * 3 + 1).to(dtype)
    w = torch.randn(8192, 256, generator=g) / 90
    xm = torch.full((1, 8192), 1.0) + 0.1 * torch.randn(1, 8192, generator=g)
    m = SlotLayerMap(target_layer=0, target_slot="k", inputs=tuple((i, "k") for i in range(8)), heads=2, W=w,
                     x_mean=xm, y_mean=None)
    from kvt.maps.artifact import SlotMap
    from kvt.config.schema import LowRankAdapter

    base = SlotMap(source={}, receiver={}, n_target_layers=1, layers=(m,), meta={})
    tm = TrainableMap(base, LowRankAdapter(rank=4, init_std=0.05, alpha=None, train_means=False), ["k"])
    src = bridge.stacked({"k": list(x.reshape(1, 64, 8, 1024).unbind(2))})
    with torch.no_grad():
        y = tm(src)["k"][0]
    exact = (x.double() - xm.double()) @ w.double()
    err = float((y.double() - exact).norm() / exact.norm())
    assert err < 3e-5
    assert float((y.to(torch.bfloat16).double() - exact).norm() / exact.norm()) > 10 * err
