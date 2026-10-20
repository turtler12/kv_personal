"""Stage-2 round 1: teachers run one unpadded example at a time (== the left-padded batch), memo entries pack on the
train device (== ``v[mask_rows]``), and receiver recompute off == on (loss and grads)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from kvt.maps.trainable import TrainableMap
from kvt.train.batching import PairObjective, Stage2Speed, mask_rows
from kvt.train.loss_terms import teacher_topk
from kvt.train.teacher import TeacherCache
from tests.stage2.conftest import distill_cfg, loss_cfg, toy_examples, toy_map, toy_pair, with_rows

SPEED = Stage2Speed(train_batch=8, heldout_batch=8, train_tokens=10 ** 9, heldout_tokens=10 ** 9, recompute=False,
                    src_cache_bytes=0)


def _obj(src, tgt, speed: Stage2Speed = SPEED, **loss: object):  # noqa: ANN001, ANN202
    cfg = loss_cfg(**loss)
    return PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=None), teacher_topk=teacher_topk(cfg),
                         speed=speed, device="cpu", memo_train=True), cfg


@pytest.mark.parametrize("family", ["gqa", "mla_dsa"])
@pytest.mark.parametrize("topk", [None, 5])
def test_unpadded_teachers_equal_padded_batch(family: str, topk: int | None) -> None:
    src, tgt = toy_pair(family)
    ex = toy_examples(4, seed=3)
    obj, _ = _obj(src, tgt, teacher_topk=topk)
    padded, _ = obj._teacher_forward(ex)                       # the old path: one left-padded forward, 2-D mask
    for a, b in zip(obj.teachers(ex, heldout=False), padded, strict=True):
        for name in ("logits", "topk_values"):
            x, y = getattr(a, name), getattr(b, name)
            assert (x is None) == (y is None)
            if x is not None:
                assert torch.allclose(x.float(), y.float(), atol=1e-5, rtol=1e-4)


def test_memo_pack_equals_row_gather() -> None:
    src, tgt = toy_pair("gqa")
    ex = [with_rows(e, 1, 4) if i % 2 else e for i, e in enumerate(toy_examples(4, seed=5))]
    obj, _ = _obj(src, tgt)
    outs = obj.teachers(ex, heldout=True)                      # fresh forwards (and memo puts)
    hit = obj.teachers(ex, heldout=True)                       # host-tier memo hits
    assert obj.teacher.hits == len(ex)
    want = torch.cat([o.logits[mask_rows(e)] for e, o in zip(ex, outs, strict=True)])
    assert torch.equal(obj._pack_teacher(ex, hit).logits, want)


def test_recompute_off_equals_on() -> None:
    src, tgt = toy_pair("gqa")
    base = toy_map(src, tgt)
    ex = toy_examples(3, seed=7)
    res = []
    for rec in (False, True):
        torch.manual_seed(0)
        tm = TrainableMap(base, distill_cfg().adapter, ["k", "v"])
        with torch.no_grad():
            for p in tm.parameters():
                p.add_(0.05)
        obj, cfg = _obj(src, tgt, replace(SPEED, recompute=rec))
        loss = obj.loss(ex, tm, cfg)
        loss.sum().backward()
        res.append((loss.detach(), [p.grad.clone() for p in tm.parameters()]))
    assert torch.allclose(res[0][0], res[1][0], atol=1e-6)
    for a, b in zip(res[0][1], res[1][1], strict=True):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-5)
