"""Padded batches: layout, deterministic plans, and batched == one example at a time (loss, grads, held-out KL)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.config.schema import SpeedConfig
from kvt.maps.trainable import TrainableMap
from kvt.train.batching import PairObjective, Stage2Speed, make_batch, plan_batches, resolve_speed
from kvt.train.loss_terms import teacher_topk
from kvt.train.teacher import TeacherCache
from tests.stage2.conftest import distill_cfg, loss_cfg, toy_examples, toy_map, toy_pair, with_rows

SPEED = Stage2Speed(train_batch=8, heldout_batch=8, train_tokens=10 ** 9, heldout_tokens=10 ** 9, recompute=False,
                    src_cache_bytes=0)


def _setup(family: str, **loss: object):  # noqa: ANN202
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
                        speed=SPEED, device="cpu", memo_train=True)
    return src, tgt, cfg, tm, obj


def _grads(tm: TrainableMap) -> list[torch.Tensor]:
    out = [p.grad.clone() for p in tm.parameters()]
    tm.zero_grad(set_to_none=True)
    return out


def test_make_batch_layout() -> None:
    ex = toy_examples(3, seed=1)
    b = make_batch(ex, pad_id=0)
    P = max(len(e.prefix) for e in ex)
    for i, e in enumerate(ex):
        p, c = len(e.prefix), len(e.cont)
        assert b.ids[i, P - p:P].tolist() == list(e.prefix) and b.ids[i, P:P + c].tolist() == list(e.cont)
        assert b.attention_mask[i].sum() == p + c and not b.attention_mask[i, :P - p].any()
        assert b.position_ids[i, P - p:P + c].tolist() == list(range(p + c))
        assert b.loss_mask[i].sum() == c and int(b.mapped_len[i]) == p
    r = make_batch([with_rows(ex[0], 1, 3)], pad_id=0)
    assert r.loss_mask[0, len(ex[0].prefix):].tolist() == [False, True, True] + [False] * (len(ex[0].cont) - 3)


def test_plan_batches_deterministic_and_bounded() -> None:
    ex = toy_examples(9, seed=2)
    a = plan_batches(ex, max_batch=3, max_tokens=60)
    assert a == plan_batches(ex, max_batch=3, max_tokens=60)
    assert sorted(i for g in a for i in g) == list(range(9))
    for g in a:
        assert len(g) <= 3
        if len(g) > 1:
            assert len(g) * (max(len(ex[i].prefix) for i in g) + max(len(ex[i].cont) for i in g)) <= 60


CASES = [("gqa", {}), ("mla_dsa", {}), ("gqa", {"divergence": "reverse"}), ("gqa", {"teacher_topk": 5}),
         ("gqa", {"attn_out": 0.5, "hidden": 0.25, "attn_map": 0.3, "layer_every": 2})]


@pytest.mark.parametrize(("family", "loss"), CASES)
def test_batched_equals_unbatched(family: str, loss: dict) -> None:
    _src, _tgt, cfg, tm, obj = _setup(family, **loss)
    ex = toy_examples(4, seed=3)
    ex = (*ex[:2], with_rows(ex[2], 1), ex[3])
    one = torch.cat([obj.loss([e], tm, cfg) for e in ex])
    one.mean().backward()
    g_one = _grads(tm)
    batched = obj.loss(list(ex), tm, cfg)
    batched.mean().backward()
    g_b = _grads(tm)
    assert torch.allclose(batched.detach(), one.detach(), atol=1e-5)
    for a, b in zip(g_one, g_b, strict=True):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("family", ["gqa", "mla_dsa"])
def test_heldout_batched_equals_unbatched_and_eval_path(family: str) -> None:
    _src, tgt, _cfg, tm, obj = _setup(family)
    ex = toy_examples(5, seed=4)
    one = [obj.heldout_kls([e], tm)[0] for e in ex]
    assert obj.heldout_kls(list(ex), tm) == pytest.approx(one, abs=1e-5)
    ev = obj.heldout_kls(list(ex), tm.fold(), map_dtype=torch.float32)
    assert ev == pytest.approx(one, abs=1e-5)       # fp32 fake models: the eval path equals the training path


def test_teacher_memo_and_source_cache_exact(tmp_path: Path) -> None:
    src, tgt, _cfg, tm, _ = _setup("gqa")
    memo = TeacherCache(gpu_gb=0, host_gb=1, disk_dir=tmp_path / "t")
    speed = Stage2Speed(**{**SPEED.__dict__, "src_cache_bytes": 10 ** 9})
    obj = PairObjective(src, tgt, memo, teacher_topk=None, speed=speed, device="cpu", memo_train=True)
    ex = list(toy_examples(4, seed=5))
    first = obj.heldout_kls(ex, tm)
    assert memo.misses == 4 and len(list((tmp_path / "t").iterdir())) == 4 and obj.src_cache_bytes > 0
    again = obj.heldout_kls(ex, tm)
    assert again == first and memo.hits >= 4
    fresh = PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=0, disk_dir=tmp_path / "t"), teacher_topk=None,
                          speed=SPEED, device="cpu", memo_train=True)
    assert fresh.heldout_kls(ex, tm) == pytest.approx(first, abs=1e-7)   # held-out teachers read back from disk
    assert fresh.teacher.disk_hits == 4
    narrow = [with_rows(e, 1) for e in ex]                                # other supervised rows: other entries
    assert len({fresh.teacher_key(e) for e in (*ex, *narrow)}) == 8
    fresh.heldout_kls(narrow, tm)
    assert fresh.teacher.misses == 4


def test_tiny_qwen3_batched_equals_unbatched(tmp_path: Path) -> None:
    """The real GqaAdapter (tiny tf5 Qwen3, fp32) as source and receiver: padded batch == per example."""
    from kvt.models.base import Placement
    from kvt.models.gqa import GqaAdapter
    from tests.fixtures.tiny_models import build

    tiny = build("qwen3", tmp_path / "tiny")
    model = tiny.reference(torch.float32)
    dmap = {"": "cpu"}
    src = GqaAdapter.from_model(tiny.spec, model, dmap, Placement(("cpu",)))
    tgt = GqaAdapter.from_model(tiny.spec, tiny.reference(torch.float32), dmap, Placement(("cpu",)), train=True)
    base = toy_map(src, tgt)
    torch.manual_seed(0)
    tm = TrainableMap(base, distill_cfg().adapter, ["k", "v"])
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape) * 0.05)
    obj = PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=None), teacher_topk=None, speed=SPEED,
                        device="cpu", memo_train=True)
    cfg = loss_cfg()
    ex = toy_examples(3, seed=6, vocab=97, prefix=(5, 12), cont=(3, 8))
    ex = tuple(type(e)(**{**e.__dict__, "prefix": tuple(max(t, 16) for t in e.prefix),
                          "cont": tuple(max(t, 16) for t in e.cont)}) for e in ex)
    one = torch.cat([obj.loss([e], tm, cfg) for e in ex])
    one.mean().backward()
    g_one = _grads(tm)
    b = obj.loss(list(ex), tm, cfg)
    b.mean().backward()
    assert torch.allclose(b.detach(), one.detach(), atol=1e-5)
    for x, y in zip(g_one, _grads(tm), strict=True):
        assert torch.allclose(x, y, atol=1e-5, rtol=1e-4)
    assert obj.heldout_kls(list(ex), tm) == pytest.approx([obj.heldout_kls([e], tm)[0] for e in ex], abs=1e-5)


def test_resolve_speed_explicit_and_auto() -> None:
    src, tgt = toy_pair("gqa")
    ex = toy_examples(6, seed=7)
    explicit = resolve_speed(SpeedConfig(train_batch=3, heldout_batch=2, heldout_src_cache_gb=0.0, recompute=True),
                             src=src, tgt=tgt, train=ex, heldout=ex[:2], eff_batch=4, device="cpu", free=10 ** 9)
    assert (explicit.train_batch, explicit.heldout_batch, explicit.recompute, explicit.src_cache_bytes) == (3, 2, True, 0)
    roomy = resolve_speed(SpeedConfig(), src=src, tgt=tgt, train=ex, heldout=ex[:2], eff_batch=4, device="cpu",
                          free=10 ** 12)
    assert roomy.train_batch == 4 and roomy.heldout_batch == 2 and not roomy.recompute and roomy.src_cache_bytes > 0
    tight = resolve_speed(SpeedConfig(), src=src, tgt=tgt, train=ex, heldout=ex[:2], eff_batch=4, device="cpu",
                          free=10 ** 4)
    assert tight.train_batch == 1 and tight.heldout_batch == 1 and tight.recompute
