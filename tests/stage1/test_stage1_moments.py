"""MomentAccumulator and the moment solves: fp64 solves equal full-tensor fits (1e-8), single-source R^2 equals a direct
per-head computation, state / stats-file round trips, row chunking."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.methods.ridge import Fallbacks, ridge_from_moments, single_source_r2, solve_spd
from kvt.models.base import CacheSpec, Slot, feature_groups, input_order, routing
from kvt.stats import moments as mom
from kvt.stats.moments import MomentAccumulator, load_moments, save_moments

SRC = CacheSpec(n_layers=3, slots=(Slot("k", 6, 2, None, (0, 1, 2)), Slot("v", 6, 2, None, (0, 1, 2))))
TGT = CacheSpec(n_layers=2, slots=(Slot("k", 6, 2, None, (0, 1)), Slot("v", 6, 2, None, (0, 1))))
ROUTE = routing("gqa", "gqa", SRC, TGT)
GROUPS = feature_groups(ROUTE, SRC)


def docs(n_docs: int = 3, t: int = 50, seed: int = 0) -> list[tuple[dict, dict]]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_docs):
        src = {s: [torch.randn(1, t, 6, generator=g) * 2 + 1 for _ in range(3)] for s in ("k", "v")}
        x = torch.cat([src["k"][i] for i in range(3)], -1)
        tgt = {s: [x @ torch.randn(18, 6, generator=g) * 0.3 + 0.5 + 0.1 * torch.randn(1, t, 6, generator=g)
                   for _ in range(2)] for s in ("k", "v")}
        out.append((src, tgt))
    return out


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


def accumulate(data: list[tuple[dict, dict]], *, target_cov: bool = True) -> MomentAccumulator:
    acc = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=target_cov, device=torch.device("cpu"))
    for s, t in data:
        acc.add(s, t)
    return acc


def full(data: list[tuple[dict, dict]], inputs: tuple[tuple[int, str], ...], slot: str, layer: int
         ) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.cat([torch.cat([s[sl][li][0].to(torch.bfloat16).double() for li, sl in inputs], -1) for s, _ in data])
    y = torch.cat([t[slot][layer][0].to(torch.bfloat16).double() for _, t in data])
    return x, y


@pytest.mark.parametrize("mode", ["centered", "uncentered", "intercept"])
def test_fp64_moment_solve_equals_full_tensor_fit(mode: str) -> None:
    data = docs()
    m = accumulate(data).result(docs_sha="x", stride=1, n_docs=3)
    inputs = input_order(("k",), (2, 0))
    x, y = full(data, inputs, "k", 1)
    lam = 0.01
    W, xm, ym = ridge_from_moments(m.groups["k"], GROUPS[0].index(inputs), "k", 1, width=6, lam=lam,
                                   center=mode == "centered", intercept=mode == "intercept", solve_dtype="float64")
    if mode == "centered":
        mx, my = x.mean(0), y.mean(0)
        xc, yc = x - mx, y - my
        ref = torch.linalg.solve(xc.T @ xc + lam * torch.eye(12, dtype=torch.float64), xc.T @ yc)
        torch.testing.assert_close(xm[0].double(), mx.float().double(), rtol=0, atol=0)
        torch.testing.assert_close(ym.double(), my.float().double(), rtol=0, atol=0)
    elif mode == "uncentered":
        ref = torch.linalg.solve(x.T @ x + lam * torch.eye(12, dtype=torch.float64), x.T @ y)
        assert xm is None and ym is None
    else:
        xa = torch.cat([x, torch.ones(x.shape[0], 1, dtype=torch.float64)], 1)
        sol = torch.linalg.solve(xa.T @ xa + lam * torch.eye(13, dtype=torch.float64), xa.T @ y)
        ref = sol[:-1]
        assert xm is None
        torch.testing.assert_close(ym.double(), sol[-1].float().double(), rtol=0, atol=1e-6)
    # the returned map is fp32; compare the fp64 solve itself at 1e-8
    if mode != "intercept":
        g = x.T @ x if mode == "uncentered" else (x - x.mean(0)).T @ (x - x.mean(0))
        c = x.T @ y if mode == "uncentered" else (x - x.mean(0)).T @ (y - y.mean(0))
        sol = solve_spd(g, c, lam, dtype="float64")
        torch.testing.assert_close(sol, ref, rtol=1e-8, atol=1e-10)
    torch.testing.assert_close(W.double(), ref.float().double(), rtol=1e-6, atol=1e-6)


def test_moment_sums_equal_full_tensor_sums() -> None:
    data = docs()
    m = accumulate(data).result(docs_sha="x", stride=1, n_docs=3)
    inputs = input_order(("v",), (0, 1, 2))
    x, _ = full(data, inputs, "v", 0)
    gm = m.groups["v"]
    # products: fp32-accumulated tensor-core partials (norm-relative); vector sums: float64 of the exact values
    assert rel(gm.G, x.T @ x) < 1e-6
    torch.testing.assert_close(gm.xs, x.sum(0), rtol=1e-12, atol=1e-9)
    y = torch.cat([torch.cat([t["v"][li][0].to(torch.bfloat16).double() for li in (0, 1)], -1) for _, t in data])
    assert rel(gm.C["v"], x.T @ y) < 1e-6
    torch.testing.assert_close(gm.yy_diag["v"], (y * y).sum(0), rtol=1e-12, atol=1e-9)
    assert rel(gm.yy_block["v"][1], y[:, 6:].T @ y[:, 6:]) < 1e-6
    assert gm.n == 150


def test_single_source_r2_equals_direct_probes() -> None:
    data = docs()
    m = accumulate(data).result(docs_sha="x", stride=1, n_docs=3)
    r2 = single_source_r2(m.groups["k"], "k", source_slot="k", heads=2, lam=1e-6)
    assert r2.shape == (2, 3)
    for t in range(2):
        for s in range(3):
            x, y = full(data, ((s, "k"),), "k", t)
            scores = []
            for h in range(2):
                xh, yh = x[:, 3 * h:3 * h + 3], y[:, 3 * h:3 * h + 3]
                xc, yc = xh - xh.mean(0), yh - yh.mean(0)
                b = torch.linalg.solve(xc.T @ xc + 1e-6 * torch.eye(3, dtype=torch.float64), xc.T @ yc)
                sse = ((yc - xc @ b) ** 2).sum(0)
                scores.append(1 - sse / (yc * yc).sum(0))
            assert float(r2[t, s]) == pytest.approx(float(torch.stack(scores).mean()), abs=1e-5)


def test_row_chunking_does_not_change_sums(monkeypatch: pytest.MonkeyPatch) -> None:
    data = docs()
    a = accumulate(data).result(docs_sha="x", stride=1, n_docs=3)
    monkeypatch.setattr(mom, "CHUNK_ROWS", 7)
    b = accumulate(data).result(docs_sha="x", stride=1, n_docs=3)
    for g in ("k", "v"):
        assert rel(b.groups[g].G, a.groups[g].G) < 1e-6           # other fp32 partial sums, same float64 total
        assert rel(b.groups[g].C[g], a.groups[g].C[g]) < 1e-6


def test_column_blocked_products_equal_whole_products() -> None:
    """``cols`` (the blocked products when the whole ones do not fit beside the sums): the same float64 sums."""
    data = docs()
    a = accumulate(data).result(docs_sha="x", stride=1, n_docs=3)
    acc = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, device=torch.device("cpu"), cols=5)
    for s, t in data:
        acc.add(s, t)
    b = acc.result(docs_sha="x", stride=1, n_docs=3)
    for g in ("k", "v"):
        assert rel(b.groups[g].G, a.groups[g].G) < 1e-12
        assert rel(b.groups[g].C[g], a.groups[g].C[g]) < 1e-12


def test_product_columns_only_when_the_whole_products_do_not_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    cpu, gpu = torch.device("cpu"), torch.device("cuda:0")
    assert mom.product_columns(cpu, 10**15, 10**15, 26624) is None                 # host sums: products as always
    monkeypatch.setattr(mom, "free_bytes", lambda _d: 100 * 2**30)
    assert mom.product_columns(gpu, 50 * 2**30, 9 * 2**30, 26624) is None          # 59 GiB <= 0.8 x 100 GiB
    cols = mom.product_columns(gpu, 75 * 2**30, 9 * 2**30, 26624)
    assert cols is not None and cols % 1024 == 0 and 4 * 26624 * cols <= mom.PRODUCT_BLOCK_BYTES
    assert mom.product_bytes(GROUPS, ROUTE, TGT) == 4 * 18 * 18                       # G (18 x 18) > C (18 x 12)


def test_state_round_trip_continues_bitwise() -> None:
    data = docs(4)
    whole = accumulate(data)
    first = accumulate(data[:2])
    tensors, state = first.state()
    resumed = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, device=torch.device("cpu"))
    resumed.load_state({k: v.clone() for k, v in tensors.items()}, state)
    for s, t in data[2:]:
        resumed.add(s, t)
    for name, t in whole.state()[0].items():
        assert torch.equal(t, resumed.state()[0][name]), name
    assert resumed.n == whole.n


def test_stats_file_round_trip(tmp_path: Path) -> None:
    from kvt.config.load import load_globals
    from tests.fakes.fake_adapter import FakeConfig, fake_spec

    m = accumulate(docs()).result(docs_sha="abc", stride=4, n_docs=3)
    a, b = fake_spec(FakeConfig(family="gqa", seed=1)), fake_spec(FakeConfig(family="gqa", seed=2))
    schemes = {"source": "s1", "receiver": "s1"}
    path = tmp_path / "moments.safetensors"
    key = save_moments(path, m, source=a, receiver=b, context_len=50, slot_schemes=schemes, rules=load_globals(),
                       tgt=TGT)
    assert key == mom.moments_key(m, source=a, receiver=b, context_len=50, slot_schemes=schemes, rules=load_globals())
    assert key != mom.moments_key(m, source=a, receiver=b, context_len=51, slot_schemes=schemes, rules=load_globals())
    back = load_moments(path)
    assert (back.docs_sha, back.stride, back.n_docs, back.target_cov, back.scheme) == ("abc", 4, 3, True,
                                                                                        m.scheme)
    for g, gm in m.groups.items():
        bm = back.groups[g]
        assert bm.group == gm.group and bm.n == gm.n
        assert torch.equal(bm.G, gm.G) and torch.equal(bm.C[g], gm.C[g]) and torch.equal(bm.yy_block[g],
                                                                                          gm.yy_block[g])


def test_non_finite_features_raise() -> None:
    (s, t), = docs(1)
    s["k"][1][0, 3, 2] = float("nan")
    acc = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=False, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="non-finite"):
        acc.add(s, t)


def test_float32_solve_of_a_singular_gram_falls_back_to_float64() -> None:
    """A rank-deficient Gram (a duplicated feature) with lam tiny next to its diagonal does not factor in float32;
    the solve re-solves in float64 instead of a float32 direct solve (Ministral-3B -> Mistral-128B, module doc)."""
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(4096, 24, generator=gen, dtype=torch.float64) * 300
    x = torch.cat([x, x[:, :8]], 1)                         # 8 duplicated columns: G singular
    y = torch.randn(4096, 6, generator=gen, dtype=torch.float64)
    g, c, lam = x.T @ x, x.T @ y, 0.01
    ref = solve_spd(g, c, lam, dtype="float64")
    fallbacks = Fallbacks()
    got = solve_spd(g, c, lam, dtype="float32", fallbacks=fallbacks)
    assert got.dtype == torch.float32 and fallbacks["float64"] == 1
    torch.testing.assert_close(got.double(), ref, rtol=1e-5, atol=1e-7)
