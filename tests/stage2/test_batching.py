"""Per-example stage-2 forwards: the eval path equals the training path, the teacher memo and held-out source cache
are exact, a memo pack equals the row gather, recompute off == on, and the resolved speed knobs."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kvt.config.schema import SpeedConfig
from kvt.maps.trainable import TrainableMap
from kvt.train.batching import PairObjective, Stage2Speed, mask_rows, resolve_speed
from kvt.train.loss_terms import teacher_topk
from kvt.train.teacher import TeacherCache
from tests.stage2.conftest import distill_cfg, loss_cfg, toy_examples, toy_map, toy_pair, with_rows

SPEED = Stage2Speed(recompute=False, src_cache_bytes=0)


def _setup(family: str, speed: Stage2Speed = SPEED, **loss: object):  # noqa: ANN202
    src, tgt = toy_pair(family)
    base = toy_map(src, tgt)
    torch.manual_seed(0)
    tm = TrainableMap(base, distill_cfg().adapter, [s.name for s in tgt.cache.slots if s.trainable])
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
    cfg = loss_cfg(**loss)
    obj = PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=None), teacher_topk=teacher_topk(cfg),
                        speed=speed, device="cpu", memo_train=True)
    return src, tgt, cfg, tm, obj


@pytest.mark.parametrize("family", ["gqa", "mla_dsa"])
def test_heldout_eval_path_equals_training_path(family: str) -> None:
    _src, _tgt, _cfg, tm, obj = _setup(family)
    ex = list(toy_examples(5, seed=4))
    one = obj.heldout_kls(ex, tm)
    assert one == pytest.approx([obj.heldout_kls([e], tm)[0] for e in ex], abs=1e-7)
    assert obj.heldout_kls(ex, tm.fold(), map_dtype=torch.float32) == pytest.approx(one, abs=1e-5)  # fp32 fakes


def test_teacher_memo_and_source_cache_exact(tmp_path: Path) -> None:
    src, tgt, _cfg, tm, _ = _setup("gqa")
    memo = TeacherCache(gpu_gb=0, host_gb=1, disk_dir=tmp_path / "t")
    obj = PairObjective(src, tgt, memo, teacher_topk=None, speed=replace(SPEED, src_cache_bytes=10 ** 9), device="cpu",
                        memo_train=True)
    ex = list(toy_examples(4, seed=5))
    first = obj.heldout_kls(ex, tm)
    memo.flush()                                                          # disk writes run on the writer thread
    assert memo.misses == 4 and len(list((tmp_path / "t").iterdir())) == 4 and obj.src_cache_bytes > 0
    again = obj.heldout_kls(ex, tm)
    assert again == first and memo.hits >= 4
    fresh = PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=0, disk_dir=tmp_path / "t"), teacher_topk=None,
                          speed=SPEED, device="cpu", memo_train=True)
    assert fresh.heldout_kls(ex, tm) == pytest.approx(first, abs=1e-7)   # held-out teachers read back from disk
    assert fresh.teacher.disk_hits == 4
    narrow = [with_rows(e, 1) for e in ex]                                # other supervised rows: the same entries
    assert {fresh.teacher_key(e) for e in narrow} == {fresh.teacher_key(e) for e in ex}
    fresh.heldout_kls(narrow, tm)
    assert fresh.teacher.misses == 0


def test_memo_pack_equals_row_gather() -> None:
    _src, _tgt, _cfg, _tm, obj = _setup("gqa")
    ex = [with_rows(e, 1, 4) if i % 2 else e for i, e in enumerate(toy_examples(4, seed=5))]
    outs = [obj.teacher_out(e, heldout=True) for e in ex]                    # fresh forwards (and memo puts)
    hits = [obj.teacher_hidden(e, heldout=True) for e in ex]                 # memo hits
    assert obj.teacher.hits == len(ex)
    for e, o, h in zip(ex, outs, hits, strict=True):
        assert torch.allclose(obj._pack_teacher(e, h).logits, o.logits[mask_rows(e)], atol=1e-6, rtol=1e-6)


def test_recompute_off_equals_on() -> None:
    res = []
    for rec in (False, True):
        _src, _tgt, cfg, tm, obj = _setup("gqa", replace(SPEED, recompute=rec))
        loss = sum(obj.loss(e, tm, cfg) for e in toy_examples(3, seed=7))
        loss.backward()
        res.append((loss.detach(), [p.grad.clone() for p in tm.parameters()]))
    assert torch.allclose(res[0][0], res[1][0], atol=1e-6)
    for a, b in zip(res[0][1], res[1][1], strict=True):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-5)


def test_resolve_speed_explicit_and_auto() -> None:
    src, tgt = toy_pair("gqa")
    ex = toy_examples(6, seed=7)
    explicit = resolve_speed(SpeedConfig(heldout_src_cache_gb=0.0, recompute=True), src=src, tgt=tgt, train=ex,
                             heldout=ex[:2], device="cpu", free=10 ** 9)
    assert (explicit.recompute, explicit.src_cache_bytes) == (True, 0)
    roomy = resolve_speed(SpeedConfig(), src=src, tgt=tgt, train=ex, heldout=ex[:2], device="cpu", free=10 ** 12)
    assert not roomy.recompute and roomy.src_cache_bytes > 0 and roomy.pack_bytes > 0
    tight = resolve_speed(SpeedConfig(), src=src, tgt=tgt, train=ex, heldout=ex[:2], device="cpu", free=10 ** 4)
    assert tight.recompute and tight.pack_bytes == 0          # recompute re-runs layers outside a packed feed
