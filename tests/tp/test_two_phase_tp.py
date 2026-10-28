"""Two-phase steps under tensor parallelism on the CPU (gloo, spawned ranks): a tiny Qwen3 pair with a head-sharded
receiver and a replicated source. Moments of the receiver-alone targets (rank 0 writes the gathered slots) + the
source-alone capture (prefills split over the ranks) equal the joint TP capture bit for bit; source slots written by
every rank for its share of the items give the live source's stage-2 losses and held-out KLs exactly."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from tests.tp.launch import spawn
from tests.tp.test_train_capture import _base_map, _check, _examples, _pair


@pytest.fixture(scope="module", autouse=True)
def kvt_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    base = tmp_path_factory.mktemp("kvt_roots_tp_two")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.fixtures.tiny_models import build

    root = tmp_path_factory.mktemp("tiny_tp_two")
    build("qwen3", root)
    return root


def _moments(rank: int, root: str, tmp: str) -> dict[str, float]:
    from kvt.config.schema import SpeedConfig
    from kvt.data.base import Doc, DocSet
    from kvt.dist import tp
    from kvt.models.base import feature_groups, routing
    from kvt.stats.capture import capture_moments, fed_slots, join_writes, store_targets, target_store
    from kvt.stats.gather import full_cache
    from kvt.store.checkpoint import Checkpoint

    fx, src, _ref, sh = _pair(root)
    route = routing(type(src), type(sh), src.cache, sh.cache)
    groups = feature_groups(route, src.cache)
    docs = tuple(Doc(id=f"d{i}", ids=tuple(fx.ids(24, seed=10 + i).tolist()), family=None) for i in range(5))
    ds = DocSet(spec="tiny", train=docs, select=(), sha="tinydocs")
    speed = SpeedConfig(moments_device="cpu", moments_checkpoint_docs=2)
    os.environ["KVT_HOT"] = str(Path(tmp) / "hot")

    def run(tgt, store, job: str):  # noqa: ANN001, ANN202
        m = capture_moments(src, tgt, ds, route, groups, stride=2, target_cov=True, speed=speed, log=lambda s: None,
                            ckpt=Checkpoint(job, {"docs": ds.sha}, root=Path(tmp) / f"{job}{rank}"), save=None,
                            targets=store, tgt_cache=None if store is None else full_cache(sh))
        join_writes()
        tp.agree_min(0)
        return m

    joint = run(sh, None, "joint")
    store = target_store(Path(tmp) / "scratch", sh, ds, route, groups, stride=2)
    store_targets(sh, ds, store, fed_slots(route, groups), stride=2, start=0, speed=speed, log=lambda s: None)
    errs = {"rank 0 wrote": float(rank == 0 and store.written == 0), "others did not": float(rank > 0 and
                                                                                           store.written > 0)}
    two = run(None, store, "two")
    for name, g in joint.groups.items():
        h = two.groups[name]
        same = torch.equal(h.G, g.G) and torch.equal(h.xs, g.xs) and all(
            torch.equal(getattr(h, part)[s], t) for part in ("C", "ys", "yy_diag", "yy_block")
            for s, t in getattr(g, part).items())
        errs[f"{name} bitwise"] = float(not same)
    return errs


def _stage2(rank: int, root: str, tmp: str) -> dict[str, float]:
    from kvt.config.schema import KLTerm, LossConfig, LowRankAdapter
    from kvt.fit import fill_source, read_stored_source
    from kvt.maps.stored import SlotStore, example_key, receiver_rows
    from kvt.maps.trainable import TrainableMap
    from kvt.models.base import routing
    from kvt.train.batching import PairObjective, Stage2Speed
    from kvt.train.teacher import TeacherCache

    _fx, src, ref, sh = _pair(root)
    base = _base_map(src, ref)
    held = _examples(5, seed=4, tag="s")
    route = routing(type(src), type(sh), src.cache, sh.cache)
    store = SlotStore(Path(tmp) / "scratch", "fit-source", {"t": 1})
    items = [(example_key(e.source_ids), tuple(e.source_ids), None) for e in held]
    fill_source(src, store, items, list(range(len(items))), lambda n: receiver_rows(route, sh.slot_rows, n),
                lambda s: None)
    stored = read_stored_source(store, src.spec, src.cache, "none").on("cpu")
    speed = Stage2Speed(recompute=False, src_cache_bytes=0)
    m = TrainableMap(base, LowRankAdapter(rank=2, init_std=0.05, alpha=None, train_means=True), ("k", "v"),
                     device="cpu", tp=sh.tp)
    loss = LossConfig(terms={"kl": KLTerm(weight=1.0, divergence="forward", teacher_topk=None)}, reduce="example_mean")
    objs = [PairObjective(s, sh, TeacherCache(gpu_gb=0.0, host_gb=1.0, disk_dir=None), teacher_topk=None,
                          speed=speed, device="cpu", memo_train=True) for s in (src, stored)]
    errs = {"split writes": float(store.written == 0)}     # 5 items over the ranks: every rank wrote its share
    errs["heldout kls"] = float(objs[0].heldout_kls(held, m) != objs[1].heldout_kls(held, m))
    for i in range(2):
        errs[f"loss {i}"] = float(not torch.equal(objs[0].losses(held[i:i + 1], m, loss),
                                                  objs[1].losses(held[i:i + 1], m, loss)))
    return errs


@pytest.mark.parametrize("world", [2])
def test_two_phase_moments_tp_equal_joint(tiny_root: Path, tmp_path: Path, world: int) -> None:
    _check(spawn(_moments, world, "gloo", str(tiny_root), str(tmp_path), threads=8 // world))


def test_two_phase_stage2_tp_split_writes(tiny_root: Path, tmp_path: Path) -> None:
    _check(spawn(_stage2, 2, "gloo", str(tiny_root), str(tmp_path), threads=4))
