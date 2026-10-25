"""Stage-1 nu-sweep solves reused across runs (CPU; ``kvt.methods.reldepth_ridge`` module doc "Reuse across runs"):

* a sweep of 1, 2 then a sweep of 1, 2, 3 in the same units (GQA toy: 1 then 1, 2) solves and scores only the new
  nu, and its table (maps, records,
  held-out sums, NLLs, invalid reasons, digests) is bitwise a fresh 1, 2, 3 sweep's; a repeat sweep solves and scores
  nothing;
* a sweep killed at a solve, or inside the held-out passes, reruns only the nus it had not finished;
* a single-nu :meth:`ReldepthRidge.fit` whose unit holds a sweep's solve of its recipe restores it (no solve), bitwise
  the fresh fit's map and record; a unit holding another recipe's solve is not trusted.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kvt.config.schema import DocSetConfig, ReldepthRidgeConfig
from kvt.methods import reldepth_ridge as rr
from kvt.store.checkpoint import Checkpoint
from tests.stage1.stage1_helpers import context, docset, gqa_pair, mla_pair

DOCS = DocSetConfig(source="pool", name="test", families={}, n_train=4, n_select=2, context_len=44, stride=2,
                    scan_limit=10, token_cap=0)
CASES = [("gqa", {"*": "none"}), ("gqa", {"*": "auto"}), ("mla", {"*": "none", "index": "auto"})]
NUS = {"gqa": (1, 2), "mla": (1, 2, 3)}    # every nu of the source's layers


def _cfg(intercept: dict, nu: int = 1) -> ReldepthRidgeConfig:
    return ReldepthRidgeConfig(docs=DOCS, nu=nu, lam=0.01, center=False, intercept=intercept)


def _run(root: Path, family: str, intercept: dict, nus: tuple[int, ...], monkeypatch: pytest.MonkeyPatch, *,
         room: int | None = None, units=None):  # noqa: ANN001, ANN202
    """The sweep under ``root`` and (nus solved, map names scored)."""
    src, tgt = gqa_pair() if family == "gqa" else mla_pair()
    solves: list[int] = []
    scored: list[str] = []
    real_solve, real_pass = rr._solve, rr.heldout_pass

    def solve(cfg, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        solves.append(cfg.nu)
        return real_solve(cfg, *a, **k)

    def heldout(maps, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        scored.extend(maps)
        return real_pass(maps, *a, **k)

    with monkeypatch.context() as mp:
        mp.setattr(rr, "_solve", solve)
        mp.setattr(rr, "heldout_pass", heldout)
        if room is not None:
            mp.setattr(rr, "_map_room", lambda ctx: room)
        got = rr.sweep(_cfg(intercept), nus, context(src, tgt, docset(4, 2), root), units=units)
    return got, solves, scored


def _table(rows):  # noqa: ANN001, ANN202
    return [(r.nu, r.rec, r.solve_s, r.heldout.sums, r.heldout.nlls, r.heldout.invalid, r.heldout.digest)
            for r in rows]


def _same(got, ref) -> None:  # noqa: ANN001
    assert [x[:1] + x[3:] for x in _table(got)] == [x[:1] + x[3:] for x in _table(ref)]
    for a, b in zip(got, ref, strict=True):
        for x, y in zip(a.map.layers, b.map.layers, strict=True):
            assert (x.target_layer, x.target_slot, x.inputs) == (y.target_layer, y.target_slot, y.inputs)
            for t, u in zip(x.tensors().values(), y.tensors().values(), strict=True):
                assert torch.equal(t, u)


@pytest.mark.parametrize(("family", "intercept"), CASES)
def test_adding_a_nu_solves_and_scores_only_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str,
                                               intercept: dict) -> None:
    nus, last = NUS[family], NUS[family][-1]
    ref, _, _ = _run(tmp_path / "fresh", family, intercept, nus, monkeypatch)
    first, solves, _ = _run(tmp_path / "run", family, intercept, nus[:-1], monkeypatch)
    assert solves == list(nus[:-1])
    got, solves, scored = _run(tmp_path / "run", family, intercept, nus, monkeypatch)
    assert solves == [last] and scored == _names(last, intercept, family)          # one solve + one scoring
    _same(got, ref)
    assert _table(got)[:-1] == _table(first)             # the restored nus: the first run's results, solve seconds too
    again, solves, scored = _run(tmp_path / "run", family, intercept, (last, 1), monkeypatch)
    assert solves == [] and scored == []
    _same(again, [ref[-1], ref[0]])


@pytest.mark.parametrize(("family", "intercept"), CASES)
def test_killed_sweep_reruns_only_unfinished_nus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str,
                                                 intercept: dict) -> None:
    nus = NUS[family]
    ref, _, _ = _run(tmp_path / "fresh", family, intercept, nus, monkeypatch)
    real_solve = rr._solve

    def dying(cfg, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        if cfg.nu == nus[-1]:
            raise RuntimeError("killed")
        return real_solve(cfg, *a, **k)

    with monkeypatch.context() as mp:                    # killed at the last solve
        mp.setattr(rr, "_solve", dying)
        with pytest.raises(RuntimeError, match="killed"):
            _run(tmp_path / "solve", family, intercept, nus, monkeypatch)
    got, solves, _ = _run(tmp_path / "solve", family, intercept, nus, monkeypatch)
    assert solves == [nus[-1]]
    _same(got, ref)

    real_pass, calls = rr.heldout_pass, []

    def dying_pass(maps, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        calls.append(list(maps))
        if len(calls) == 2:
            raise RuntimeError("killed")
        return real_pass(maps, *a, **k)

    with monkeypatch.context() as mp:                    # killed in the second held-out pass (one map per pass)
        mp.setattr(rr, "heldout_pass", dying_pass)
        with pytest.raises(RuntimeError, match="killed"):
            _run(tmp_path / "pass", family, intercept, nus, monkeypatch, room=0)
    got, solves, scored = _run(tmp_path / "pass", family, intercept, nus, monkeypatch, room=0)
    assert solves == []
    names = [k for r in ref for k in _names(r.nu, intercept, family)]
    finished = names[:1] if len(_names(1, intercept, family)) == 1 else []   # nu 1 complete after one pass (else
    # its first map's pass is resumed from its per-doc checkpoint, nu 1 kept no scores)
    assert scored == [k for k in names if k not in finished]
    _same(got, ref)


def _names(nu: int, intercept: dict, family: str) -> list[str]:
    """The candidate map names of one nu (every mixed intercept choice in a sweep)."""
    if intercept == {"*": "none"}:
        return [f"nu{nu}:none"]
    if family == "mla":
        return [f"nu{nu}:none", f"nu{nu}:index"]
    return [f"nu{nu}:none", f"nu{nu}:k", f"nu{nu}:v", f"nu{nu}:k+v"]


@pytest.mark.parametrize(("family", "intercept"), CASES)
def test_single_fit_restores_a_sweep_solve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str,
                                           intercept: dict) -> None:
    src, tgt = gqa_pair() if family == "gqa" else mla_pair()
    unit = lambda nu: Checkpoint("stage1", {"t": 1}, root=tmp_path / "units" / f"nu{nu}")  # noqa: E731
    _run(tmp_path / "sweep", family, intercept, (2, 1), monkeypatch, units=unit)
    fresh, rec = rr.ReldepthRidge().fit(_cfg(intercept, 2), context(src, tgt, docset(4, 2), tmp_path / "fresh"))
    ctx = context(src, tgt, docset(4, 2), tmp_path / "fit")
    ctx = replace(ctx, ckpt=unit(2))          # the fit's stage-1 unit = the sweep's nu-2 unit
    solves: list[int] = []
    real = rr._solve
    monkeypatch.setattr(rr, "_solve", lambda cfg, *a, **k: (solves.append(cfg.nu), real(cfg, *a, **k))[1])
    m, got = rr.ReldepthRidge().fit(_cfg(intercept, 2), ctx)
    assert solves == []
    assert m.digest() == fresh.digest() and got == rec
    other = replace(ctx, ckpt=unit(1))        # nu 1's unit holds another recipe: solved afresh
    rr.ReldepthRidge().fit(_cfg(intercept, 2), other)
    assert solves == [2]
