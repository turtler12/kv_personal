"""Round-3 stage-1 nu sweep (CPU): ``kvt fit --pair P --map M --stage1-only --nu ...`` equals separate single-nu
stage-1 fits.

* plug-in level (:func:`kvt.methods.reldepth_ridge.sweep`, fake GQA / MLA adapters): every nu's map is
  ``torch.equal`` to a single-nu :meth:`ReldepthRidge.fit` from its own moments, with the same intercept choice and
  held-out NRMSE, and its boundary NLL equals a held-out pass of that map alone; covers intercept ``none``, one
  ``auto`` slot (MLA index) and two ``auto`` slots (every mixed choice scored);
* pipeline level (:func:`kvt.fit.nu_sweep` on the tiny e2e Qwen3 and GLM pairs): the table, markdown and knee plot
  are written, each row equals a from-scratch stage-1 fit of that nu's recipe (map, NRMSE, NLL), and the stage-1
  resume unit of that recipe is written so its fit restores it; it also keeps the nu's solve and scores, so a later
  sweep of a subset of the nus solves nothing and gives the same rows; a nu outside the source's layers is refused.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from kvt.config.schema import DocSetConfig, ReldepthRidgeConfig
from kvt.evals import benches
from kvt.methods import reldepth_ridge as rr
from kvt.methods.nrmse import heldout_pass
from kvt.methods.reldepth_ridge import ReldepthRidge, sweep
from tests.e2e import e2e_util as E
from tests.stage1.stage1_helpers import context, docset, gqa_pair, mla_pair

DOCS = DocSetConfig(source="pool", name="test", families={}, n_train=4, n_select=2, context_len=44, stride=2,
                    scan_limit=10, token_cap=0)


def _tensors(m) -> list[torch.Tensor]:  # noqa: ANN001
    return [t for lm in m.layers for t in lm.tensors().values()]


def _same_map(a, b) -> None:  # noqa: ANN001
    assert [(lm.target_layer, lm.target_slot, lm.inputs) for lm in a.layers] == \
        [(lm.target_layer, lm.target_slot, lm.inputs) for lm in b.layers]
    for x, y in zip(_tensors(a), _tensors(b), strict=True):
        assert torch.equal(x, y)


@pytest.mark.parametrize(("family", "intercept", "nus"), [
    ("gqa", {"*": "none"}, (2, 1)),
    ("gqa", {"*": "auto"}, (1, 2)),                       # two auto slots: every mixed choice is scored
    ("mla", {"*": "none", "index": "auto"}, (1, 2, 3)),
])
def test_sweep_equals_single_nu_fits(tmp_path: Path, family: str, intercept: dict, nus: tuple[int, ...]) -> None:
    src, tgt = gqa_pair() if family == "gqa" else mla_pair()
    docs = docset(4, 2)
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=nus[0], lam=0.01, center=False, intercept=intercept)
    released: list[int] = []
    got = sweep(cfg, nus, context(src, tgt, docs, tmp_path / "sweep"), release=lambda: released.append(1))
    assert released == [1] and [r.nu for r in got] == list(nus)
    for r in got:
        ctx = context(src, tgt, docs, tmp_path / f"single{r.nu}")
        one = ReldepthRidgeConfig(docs=DOCS, nu=r.nu, lam=0.01, center=False, intercept=intercept)
        m, rec = ReldepthRidge().fit(one, ctx)
        _same_map(r.map, m)
        assert r.rec["intercept"] == rec["intercept"] and r.rec["bands"] == rec["bands"]
        for s, v in rec["nrmse"].items():
            assert r.rec["nrmse"][s] == pytest.approx(v, rel=1e-9)
            assert r.heldout.nrmse()[s] == pytest.approx(v, rel=1e-9)
        alone = heldout_pass({"m": m}, ctx, tag="alone", nll=True)["m"]
        assert r.heldout.invalid == alone.invalid and r.heldout.digest == alone.digest
        assert r.heldout.nlls == pytest.approx(alone.nlls, rel=1e-9)
        assert r.solve_s > 0


def test_sweep_refuses_repeats_and_needs_select_docs(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=1, lam=0.01, center=False, intercept={"*": "none"})
    with pytest.raises(ValueError, match="repeats"):
        sweep(cfg, (1, 1), context(src, tgt, docset(4, 2), tmp_path / "a"))
    with pytest.raises(ValueError, match="select"):
        sweep(cfg, (1,), context(src, tgt, docset(4, 0), tmp_path / "b"))


# ------------------------------------------------------------------------------------------------- pipeline level
@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("tiny")


def _tree(root: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN202
    """The e2e tree under ``root``: per pair a ``kvl_nu1`` map (= ``kvl`` with nu 1); the GLM maps' index slot takes
    intercept ``auto``. Weights in place."""
    from kvt.pipeline.dag import load_context, plan

    monkeypatch.setenv("KVT_HOT", str(root / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(root / "durable"))
    monkeypatch.setitem(benches.BENCHES, "tinybench", E.FakeBench(name="tinybench", eval_items=E.bench_items()))
    E.fake_openrouter(monkeypatch)
    pipe = E.build_tree(root, tiny)
    icpt = {"stage1.intercept": {"*": "none", "index": "auto"}}
    mla = pipe.parent.parent / "pairs" / f"{E.PAIRS['mla']}.toml"
    mla.write_text(f"map_override = {E._toml_value(icpt)}\n" + mla.read_text())   # the GLM rule, every map
    recipes = pipe.parent.parent / "recipes.toml"
    recipes.write_text(recipes.read_text() + f'\n[maps.kvl_nu1]\npreset = "kvlingo"\nevals = "selection"\noverride = '
                                             f'{E._toml_value({**E.MAP_OVERRIDE, "stage1.nu": 1})}\n')
    pipe.write_text(pipe.read_text().replace('maps = ["kvl"]', 'maps = ["kvl", "kvl_nu1"]'))
    ctx = load_context(pipe, root=pipe.parent.parent)
    E.run_all(plan(ctx), [], kinds=("weights",))
    return ctx


def _single(ctx, pair: str, name: str):  # noqa: ANN001, ANN202
    """A from-scratch stage-1 fit of ``pair:name`` (its own moments) and the boundary NLLs of its map."""
    from kvt.config.keys import job_key
    from kvt.fit import Models, _stage1_context, fit_inputs
    from kvt.store.checkpoint import Checkpoint

    fi = fit_inputs(ctx, pair, name)
    ckpt = Checkpoint(job_key("stage1", fi.stage1_key, {}), {"docs": fi.docs.sha}, owner=fi.stage1_key)
    s1ctx, _ = _stage1_context(fi, Models(fi, E.SPEED, train=False, devices=("cpu",)), ckpt, speed=E.SPEED,
                               log=lambda s: None)
    m, rec = ReldepthRidge().fit(fi.method.stage1, s1ctx)
    return fi, m, rec, heldout_pass({"m": m}, s1ctx, tag="alone", nll=True)["m"]


@pytest.mark.parametrize("kind", ["gqa", "mla"])
def test_nu_sweep_command_equals_single_fits(tmp_path: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch,
                                             kind: str) -> None:
    from kvt.config.keys import job_key
    from kvt.fit import BASE_MAP, BASE_RECORD, fit_inputs, nu_sweep
    from kvt.maps.artifact import SlotMap
    from kvt.store.checkpoint import Checkpoint

    pair = E.PAIRS[kind]
    ctx_a = _tree(tmp_path / "a", tiny, monkeypatch)
    logs: list[str] = []
    out = nu_sweep(fit_inputs(ctx_a, pair, "kvl"), (2, 1), speed=E.SPEED, log=logs.append, devices=("cpu",))
    table = json.loads((out / "table.json").read_text())
    assert [r["nu"] for r in table["rows"]] == [2, 1] and (out / "knee.png").stat().st_size > 0
    assert "| nu | held-out NLL | NRMSE | solve s |" in (out / "table.md").read_text()
    assert any("fixed" in s and '"lam": 0.01' in s for s in logs)               # every fixed field printed
    with pytest.raises(ValueError, match="each in"):
        nu_sweep(fit_inputs(ctx_a, pair, "kvl"), (1, 99), speed=E.SPEED, log=logs.append, devices=("cpu",))

    saved = {}
    for row in table["rows"]:
        name = "kvl" if row["nu"] == 2 else "kvl_nu1"
        fi = fit_inputs(ctx_a, pair, name)
        assert row["stage1_key"] == fi.stage1_key
        root = Checkpoint(job_key("stage1", fi.stage1_key, {}), {}, owner=fi.stage1_key).root
        base = SlotMap.load(root / BASE_MAP)
        assert json.loads((root / BASE_RECORD).read_text())["digest"] == base.digest() == row["digest"]  # restorable
        assert (root / rr.PARK_DIR / rr.PARK_BASE).is_file()                    # the solve kept for later runs
        saved[name] = (row, base)

    solves: list[int] = []                    # a later sweep of a subset (the user's cut list): nothing solved again
    real = rr._solve
    monkeypatch.setattr(rr, "_solve", lambda cfg, *a, **k: (solves.append(cfg.nu), real(cfg, *a, **k))[1])
    again = nu_sweep(fit_inputs(ctx_a, pair, "kvl"), (1,), speed=E.SPEED, log=logs.append, devices=("cpu",))
    assert solves == [] and json.loads((again / "table.json").read_text())["rows"] == table["rows"][1:]
    monkeypatch.setattr(rr, "_solve", real)

    ctx_b = _tree(tmp_path / "b", tiny, monkeypatch)
    for name, (row, base) in saved.items():
        _, m, rec, alone = _single(ctx_b, pair, name)
        _same_map(base, m)
        assert row["intercept"] == rec["intercept"]
        assert row["nrmse"] == pytest.approx(rec["nrmse"]["pooled"], rel=1e-9)
        assert row["heldout_nll"] == pytest.approx(sum(alone.nlls) / len(alone.nlls), rel=1e-9)


def test_cli_shapes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt import cli

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))     # main() sets it; restored at teardown

    p = cli.build_parser()
    a = p.parse_args(["fit", "--pair", "P", "--map", "M", "--stage1-only", "--nu", "2,4,8"])
    assert (a.pair, a.map, a.stage1_only, a.nu, a.pipeline) == ("P", "M", True, "2,4,8", None)
    assert p.parse_args(["fit", "pipe.toml", "--match", "x/*"]).pipeline == Path("pipe.toml")
    for bad in (["fit", "--pair", "P", "--map", "M", "--stage1-only"], ["fit", "--pair", "P", "--nu", "2"],
                ["fit", "pipe.toml", "--stage1-only", "--pair", "P", "--map", "M", "--nu", "2"], ["fit"]):
        with pytest.raises(SystemExit):
            cli.main(bad)
