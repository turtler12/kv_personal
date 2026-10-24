"""Host-RAM bounds of stage 1 (CPU; 2026-10-24, E4B -> 31B: a same-process fit held every rank's gathered sums and
every nu's maps): (1) at TP 1 the durable write of whole host sums the caller does not keep (``capture_moments(
keep=False)``, what ``kvt.fit.moments`` captures with) is the sums themselves, no second host copy (``keep`` still
snapshots); (2) a nu sweep holds one nu's maps at a time: before each solve no earlier map is alive, each held-out
pass sees only its own group's maps, the results hold none (read back from disk on access), ``release()`` comes after
the last solve; the maps and selection equal single-nu fits (``iteration_r3_nu_sweep_test``) and the parked
candidates read back bitwise. TP (sharded sums, gemma4_kv, solved from the mapped file): ``tests/tp/
test_moments_ram_tp.py``."""

from __future__ import annotations

import gc
from pathlib import Path

import pytest
import torch

from kvt.config.schema import DocSetConfig, ReldepthRidgeConfig
from kvt.maps.artifact import SlotLayerMap
from kvt.methods import reldepth_ridge as rr
from kvt.methods.reldepth_ridge import ReldepthRidge, sweep
from kvt.stats.capture import capture_moments, join_writes
from kvt.stats.moments import moment_tensors
from kvt.store.checkpoint import Checkpoint
from tests.stage1.stage1_helpers import SPEED, context, docset, gqa_pair, groups_of

DOCS = DocSetConfig(source="pool", name="test", families={}, n_train=4, n_select=2, context_len=44, stride=2,
                    scan_limit=10, token_cap=0)


def test_tp1_host_save_without_keep_is_no_copy(tmp_path: Path) -> None:
    src, tgt = gqa_pair()
    for keep in (False, True):
        saved: list = []
        m = capture_moments(src, tgt, docset(5, 0), *groups_of(src, tgt), stride=2, target_cov=True,
                            ckpt=Checkpoint("mom", {"k": int(keep)}, root=tmp_path / str(keep)), speed=SPEED,
                            log=lambda s: None, save=saved.append, keep=keep)
        join_writes()
        (host,) = saved
        want = moment_tensors(m.groups)
        for name, t in moment_tensors(host.groups).items():
            assert torch.equal(t, want[name]), name
            assert (t.data_ptr() == want[name].data_ptr()) == (not keep), name   # keep: a snapshot


def _live() -> set[int]:
    gc.collect()
    return {id(o) for o in gc.get_objects() if type(o) is SlotLayerMap}


@pytest.mark.parametrize("intercept", [{"*": "none"}, {"*": "auto"}])
def test_sweep_holds_one_nu_of_maps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, intercept: dict) -> None:
    src, tgt = gqa_pair()
    docs = docset(4, 2)
    nus = (2, 1)
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=1, lam=0.01, center=False, intercept=intercept)
    ctx = context(src, tgt, docs, tmp_path / "sweep")
    ctx.moments()
    base = _live()
    events: list[str] = []
    real_solve, real_pass = rr._solve, rr.heldout_pass

    def solve(*a, **k):  # noqa: ANN002, ANN003, ANN202
        assert _live() == base, "an earlier nu's maps are alive at a solve"
        events.append("solve")
        return real_solve(*a, **k)

    def heldout(maps, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        mine = {id(lm) for m in maps.values() for lm in m.layers}
        assert _live() - base == mine, "maps of other groups are alive at a held-out pass"
        events.append("pass")
        return real_pass(maps, *a, **k)

    monkeypatch.setattr(rr, "_solve", solve)
    monkeypatch.setattr(rr, "heldout_pass", heldout)
    monkeypatch.setattr(rr, "_map_room", lambda c: 1)            # one candidate map per held-out pass
    got = sweep(cfg, nus, ctx, release=lambda: events.append("release"))
    assert events[:3] == ["solve"] * 2 + ["release"] and set(events[3:]) == {"pass"}
    assert events.count("pass") == len(nus) * (4 if intercept["*"] == "auto" else 1)   # one per map (k, v auto)
    assert _live() == base                                         # the results hold no map
    monkeypatch.setattr(rr, "_solve", real_solve)
    monkeypatch.setattr(rr, "heldout_pass", real_pass)
    for r in got:                                                  # read back == a single-nu fit (bitwise)
        one = ReldepthRidgeConfig(docs=DOCS, nu=r.nu, lam=0.01, center=False, intercept=intercept)
        m, rec = ReldepthRidge().fit(one, context(src, tgt, docs, tmp_path / f"single{r.nu}"))
        assert r.map.digest() == m.digest() and r.rec["intercept"] == rec["intercept"]
    assert sorted(p.name for p in (ctx.ckpt.root / rr.PARK_DIR).iterdir()) == sorted(f"nu{nu}" for nu in nus)
