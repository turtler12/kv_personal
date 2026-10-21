"""Stage-2 round 3: the hidden-state teacher memo and the step-0 held-out KL cache are exact.

* a memo entry (the teacher's final hidden states) gives the forward's own logits at every row (``torch.equal``),
  exact and top-K, any supervised rows, from memory and from disk, train and held-out;
* one entry serves every loss over the same tokens (no top-K / rows in the key); other tokens or another split are
  other entries;
* the step-0 held-out KL read from the hot-disk cache equals the recomputed one, and a stage-2 run that changes only
  the learning rate reads it (no step-0 check) and ends with the result of a run that recomputed it.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kvt.config.schema import SpeedConfig
from kvt.methods.kl_distill import KLDistill
from kvt.train.batching import PairObjective, Stage2Speed, mask_rows
from kvt.train.teacher import TeacherCache
from tests.stage2.conftest import distill_cfg, make_ctx, toy_examples, toy_map, toy_pair, with_rows

SPEED = Stage2Speed(recompute=False, src_cache_bytes=0)


def _forward_logits(tgt, e) -> torch.Tensor:  # noqa: ANN001
    ids = torch.tensor([list(e.prefix) + list(e.cont)])
    with torch.no_grad():
        return tgt.prefill(ids, logits_to_keep=len(e.cont)).logits[0]


@pytest.mark.parametrize("family", ["gqa", "mla_dsa"])
@pytest.mark.parametrize("topk", [None, 5])
def test_memo_entry_gives_the_forward_logits(family: str, topk: int | None, tmp_path: Path) -> None:
    src, tgt = toy_pair(family)
    ex = [with_rows(e, 1, 4) if i % 2 else e for i, e in enumerate(toy_examples(4, seed=5))]
    obj = PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=tmp_path / "t"), teacher_topk=topk,
                        speed=SPEED, device="cpu", memo_train=True)
    fresh = PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=0, disk_dir=tmp_path / "t"), teacher_topk=topk,
                          speed=SPEED, device="cpu", memo_train=True)
    for i, e in enumerate(ex):
        want = _forward_logits(tgt, e)
        miss = obj._pack_teacher(e, obj.teacher_hidden(e, heldout=i < 2))      # train and held-out entries
        hit = obj._pack_teacher(e, obj.teacher_hidden(e, heldout=i < 2))
        obj.teacher.flush()
        disk = fresh._pack_teacher(e, fresh.teacher_hidden(e, heldout=False))
        rows = want[mask_rows(e)]
        for got in (miss, hit, disk):
            if topk is None:
                assert torch.equal(got.logits, rows)
            else:
                p, i_ = torch.topk(torch.softmax(rows.float(), -1), topk, -1)
                assert torch.equal(got.topk_indices, i_) and torch.equal(got.topk_values, p / p.sum(-1, keepdim=True))
    assert obj.teacher.misses == 4 and obj.teacher.hits == 4 and fresh.teacher.disk_hits == 4
    assert len(list((tmp_path / "t").iterdir())) == 4                             # every teacher persisted


def test_one_entry_per_tokens() -> None:
    src, tgt = toy_pair("gqa")
    e = toy_examples(1, seed=5)[0]
    exact = PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=None), teacher_topk=None, speed=SPEED,
                          device="cpu", memo_train=True)
    topk = PairObjective(src, tgt, exact.teacher, teacher_topk=7, speed=SPEED, device="cpu", memo_train=True)
    keys = {exact.teacher_key(e), exact.teacher_key(with_rows(e, 2)), topk.teacher_key(e)}
    assert len(keys) == 1
    moved = replace(e, prefix=e.prefix[:-1], cont=(e.prefix[-1], *e.cont))           # same tokens, other split
    assert exact.teacher_key(moved) not in keys and exact.teacher_key(replace(e, id="other")) not in keys


def test_step0_kl_cache(tmp_path: Path) -> None:
    src, tgt = toy_pair("gqa")
    base = toy_map(src, tgt)
    train, held = toy_examples(6, seed=1), toy_examples(3, seed=2, tag="h")
    speed = SpeedConfig(heldout_src_cache_gb=0.0, recompute=False)
    cfg = distill_cfg(steps=4, eff_batch=2, eval_every=2)
    runs = []
    for i, lr in enumerate((2e-2, 2e-2, 1e-2)):
        ctx = make_ctx(src, tgt, train, held, root=tmp_path, speed=speed, job=f"job{i}")
        _, rec = KLDistill().train(replace(cfg, optim=replace(cfg.optim, lr=lr)), base, ctx)
        runs.append((rec, ctx.log.lines))
    first, again, other_lr = runs
    assert not any("from step0-" in line for line in first[1])
    assert any("from step0-" in line for line in again[1]) and any("from step0-" in line for line in other_lr[1])
    assert again[0]["curve"] == first[0]["curve"]                     # the cached step 0 is the recomputed one
    assert other_lr[0]["curve"][0] == first[0]["curve"][0]
    files = list((tmp_path / "hot").rglob("step0-*.json"))
    assert len(files) == 1
    nodisk = make_ctx(src, tgt, train, held, root=tmp_path, speed=replace(speed, heldout_teacher_disk=False),
                      job="job9")
    _, rec = KLDistill().train(cfg, base, nodisk)
    assert not any("from step0-" in line for line in nodisk.log.lines) and rec["curve"] == first[0]["curve"]
