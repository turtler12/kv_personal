"""Stage-1 round 2 equivalence (CPU): (1) the tensor-core moments (bf16 features, fp32 partial products per chunk,
float64 sums) equal a float64 accumulation of the same bf16 features, and the ridge solves read off them equal the
float64 full-tensor fits; (2) the held-out NRMSE as one split GEMM per map layer with device-side sums equals the
per-head fp32 ``SlotLayerMap.apply`` it replaced. On CPU ``mm32`` runs the same products in fp32, the tensor cores'
accumulation precision."""

from __future__ import annotations

import pytest
import torch

from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.methods import nrmse
from kvt.methods.ridge import ridge_from_moments
from kvt.models.base import CacheSpec, Slot, feature_groups, input_order, routing
from kvt.stats import moments as mom
from kvt.stats.moments import MomentAccumulator

W_SLOT, HEADS = 16, 4
SRC = CacheSpec(n_layers=3, slots=(Slot("k", W_SLOT, HEADS, None, (0, 1, 2)), Slot("v", W_SLOT, HEADS, None, (0, 1, 2))))
TGT = CacheSpec(n_layers=2, slots=(Slot("k", W_SLOT, HEADS, None, (0, 1)), Slot("v", W_SLOT, HEADS, None, (0, 1))))
ROUTE = routing("gqa", "gqa", SRC, TGT)
GROUPS = feature_groups(ROUTE, SRC)


def bf16_docs(n_docs: int = 4, t: int = 300, seed: int = 0) -> list[tuple[dict, dict]]:
    """Slots of bf16 values (as captured) with a mean offset and a linear source -> target relation."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_docs):
        src = {s: [(torch.randn(1, t, W_SLOT, generator=g) * 2 + 1).to(torch.bfloat16) for _ in range(3)]
               for s in ("k", "v")}
        x = torch.cat(src["k"], -1).float()
        tgt = {s: [(x @ torch.randn(3 * W_SLOT, W_SLOT, generator=g) * 0.3 + 0.5
                    + 0.1 * torch.randn(1, t, W_SLOT, generator=g)).to(torch.bfloat16) for _ in range(2)]
               for s in ("k", "v")}
        out.append((src, tgt))
    return out


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm())


@pytest.fixture
def small_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mom, "CHUNK_ROWS", 128)          # several partial products per doc, and a ragged last one


def test_moments_equal_float64_accumulation(small_chunks: None) -> None:
    data = bf16_docs()
    acc = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, device=torch.device("cpu"))
    for s, t in data:
        acc.add(s, t)
    for g in GROUPS:
        x = torch.cat([torch.cat([s[sl][li][0] for sl in g.slots for li in g.layers], -1) for s, _ in data]).double()
        assert acc.n[g.name] == x.shape[0]
        assert rel(acc.G[g.name], x.T @ x) < 1e-6
        torch.testing.assert_close(acc.xs[g.name], x.sum(0), rtol=1e-12, atol=0)
        for s in acc.fed[g.name]:
            y = torch.cat([torch.cat([t[s][li][0] for li in range(2)], -1) for _, t in data]).double()
            assert rel(acc.C[g.name][s], x.T @ y) < 1e-6
            torch.testing.assert_close(acc.ys[g.name][s], y.sum(0), rtol=1e-12, atol=0)
            torch.testing.assert_close(acc.yy_diag[g.name][s], (y * y).sum(0), rtol=1e-12, atol=0)
            yb = y.view(-1, 2, W_SLOT).permute(1, 2, 0)
            assert rel(acc.yy_block[g.name][s], yb @ yb.transpose(1, 2)) < 1e-6


@pytest.mark.parametrize("mode", ["centered", "uncentered", "intercept"])
def test_solves_from_tensor_core_moments(small_chunks: None, mode: str) -> None:
    data = bf16_docs()
    acc = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=False, device=torch.device("cpu"))
    for s, t in data:
        acc.add(s, t)
    m = acc.result(docs_sha="x", stride=1, n_docs=len(data))
    inputs = input_order(("k",), (2, 0))
    x = torch.cat([torch.cat([s[sl][li][0] for li, sl in inputs], -1) for s, _ in data]).double()
    y = torch.cat([t["k"][1][0] for _, t in data]).double()
    lam = 0.01
    W, _, ym = ridge_from_moments(m.groups["k"], GROUPS[0].index(inputs), "k", 1, width=W_SLOT, lam=lam,
                                  center=mode == "centered", intercept=mode == "intercept", solve_dtype="float32")
    if mode == "centered":
        xc, yc = x - x.mean(0), y - y.mean(0)
        ref = torch.linalg.solve(xc.T @ xc + lam * torch.eye(x.shape[1], dtype=torch.float64), xc.T @ yc)
    elif mode == "intercept":
        xa = torch.cat([x, torch.ones(x.shape[0], 1, dtype=torch.float64)], 1)
        full = torch.linalg.solve(xa.T @ xa + lam * torch.eye(xa.shape[1], dtype=torch.float64), xa.T @ y)
        ref = full[:-1]
        assert rel(ym, full[-1]) < 1e-4
    else:
        ref = torch.linalg.solve(x.T @ x + lam * torch.eye(x.shape[1], dtype=torch.float64), x.T @ y)
    assert rel(W, ref) < 1e-4


@pytest.mark.parametrize(("side", "value"), [("src", float("nan")), ("tgt", float("inf"))])
def test_non_finite_features_raise(side: str, value: float) -> None:
    s, t = bf16_docs(1)[0]
    (s if side == "src" else t)["v"][1][0, 7, 3] = value
    acc = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=False, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="source features .group v" if side == "src" else "target features .slot v"):
        acc.add(s, t)


# ------------------------------------------------------------------------------------------------- held-out NRMSE
def _old_accumulate(m: SlotMap, src: dict, tgt: dict, sums: dict[str, list[float]]) -> None:
    """The replaced round-1 ``_accumulate``: per layer ``SlotLayerMap.apply`` in fp32 (per-head einsum), float64."""
    for lm in m.layers:
        x = torch.cat([src[slot][layer] for layer, slot in lm.inputs], dim=-1)
        pred = lm.apply(x, dtype=torch.float32)
        ref = tgt[lm.target_slot][lm.target_layer].double()
        acc = sums.setdefault(lm.target_slot, [0.0, 0.0])
        acc[0] += float(((pred.double() - ref) ** 2).sum())
        acc[1] += float((ref * ref).sum())


def tiny_map(kind: str, seed: int = 0) -> SlotMap:
    """Per (target layer, slot) a map over the (2, 0) band with ``heads`` > 1: uncentered, intercept-only, centered
    with one shared mean, or centered with per-head means."""
    g = torch.Generator().manual_seed(seed)
    layers = []
    for t in range(2):
        for s in ("k", "v"):
            inputs = input_order((s,), (2, 0))
            d_in = len(inputs) * W_SLOT
            W = torch.randn(d_in, W_SLOT, generator=g) * 0.2
            xm = {"uncentered": None, "intercept": None, "centered": torch.randn(1, d_in, generator=g) + 1,
                  "per_head": torch.randn(HEADS, d_in, generator=g) + 1}[kind]
            ym = None if kind == "uncentered" else torch.randn(W_SLOT, generator=g)
            layers.append(SlotLayerMap(target_layer=t, target_slot=s, inputs=inputs, heads=HEADS, W=W, x_mean=xm,
                                       y_mean=ym))
    return SlotMap(source={"name": "a"}, receiver={"name": "b"}, n_target_layers=2, layers=tuple(layers), meta={})


@pytest.mark.parametrize("kind", ["uncentered", "intercept", "centered", "per_head"])
def test_heldout_sums_equal_per_head_apply(kind: str) -> None:
    m = tiny_map(kind)
    new, old = nrmse.Heldout(), nrmse.Heldout()
    for s, t in bf16_docs(3, t=257, seed=1):
        doc: dict[str, torch.Tensor] = {}
        nrmse._accumulate(m, s, t, doc, torch.device("cpu"))
        for slot, part in doc.items():
            acc = new.sums.setdefault(slot, [0.0, 0.0])
            acc[0] += float(part[0])
            acc[1] += float(part[1])
        _old_accumulate(m, s, t, old.sums)
    assert set(new.sums) == set(old.sums) == {"k", "v"}
    for slot in old.sums:
        assert new.sums[slot] == pytest.approx(old.sums[slot], rel=1e-5)
    got, want = new.nrmse(), old.nrmse()
    assert set(got) == set(want)
    for k in want:
        assert got[k] == pytest.approx(want[k], rel=1e-6)
