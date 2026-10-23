"""The mapping protocol D27 in stage 2 (``Example.head``, ``SelfStudyData.mapped = "context_only"``): the student's
mapped prefix holds the receiver's OWN chat-head rows (``kvt.maps.bridge.HeadRows``) in front of the mapped context,
on the tiny fp32 Qwen3 pair on CPU (the real ``GqaAdapter``, packable).

* exactness: the slots ``from_slots`` receives hold, on every head position of every packed sequence, exactly the
  receiver's native slots of its own prefill of the head ids (an independent ``prefill`` + ``to_slots``), and the
  map's rows (bitwise those of the head-less run) everywhere else;
* packed == one example per forward with heads (losses, gradients, held-out KLs), and the head changes the losses;
* the head's receiver KV is computed ONCE per receiver and head ids, reused by every example / pack / step.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kvt.maps import bridge
from kvt.maps.trainable import TrainableMap
from kvt.train.batching import PairObjective, Stage2Speed
from kvt.train.teacher import TeacherCache
from tests.perf_eq.stage2_r2_unpadded_test import _tiny_qwen3
from tests.stage2.conftest import distill_cfg, loss_cfg, toy_examples, toy_map, with_rows

ONE = Stage2Speed(recompute=False, src_cache_bytes=0)
PACKED = replace(ONE, pack_bytes=10 ** 15)
HEAD = (7, 11, 13)                       # the receiver's constant chat head in these tests (3 ids)


def _examples(head: bool = True):  # noqa: ANN202
    ex = toy_examples(4, seed=6, vocab=97, prefix=(6, 20), cont=(4, 16))
    out = [replace(e, prefix=(*HEAD, *e.prefix), head=len(HEAD) if head else 0) for e in ex]
    out[1] = replace(out[1], prefix=(5, *out[1].prefix[1:]), head=1 if head else 0)   # another head (1 id)
    out[2] = with_rows(out[2], 1)
    return out


def _setup(tmp: Path, speed: Stage2Speed):  # noqa: ANN202
    src, tgt = _tiny_qwen3(tmp)
    torch.manual_seed(0)
    tm = TrainableMap(toy_map(src, tgt), distill_cfg().adapter, [s.name for s in tgt.cache.slots if s.trainable])
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
    obj = PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=None), teacher_topk=None, speed=speed,
                        device="cpu", memo_train=True)
    return src, tgt, tm, obj


def _spy(monkeypatch: pytest.MonkeyPatch, a) -> list[dict]:  # noqa: ANN001
    seen: list[dict] = []
    real = a.from_slots

    def spy(slots, *, positions, **kw):  # noqa: ANN001, ANN003, ANN202
        seen.append({"slots": {k: [None if x is None else x.detach().clone() for x in v] for k, v in slots.items()},
                     "positions": torch.as_tensor(positions).cpu().clone()})
        return real(slots, positions=positions, **kw)

    monkeypatch.setattr(a, "from_slots", spy)
    return seen


def test_head_rows_are_the_receivers_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _src, tgt, tm, obj = _setup(tmp_path, PACKED)
    ex, plain = _examples(), _examples(head=False)
    seen = _spy(monkeypatch, tgt)
    cfg = loss_cfg()
    with torch.no_grad():
        obj.losses(ex, tm, cfg)
        obj.losses(plain, tm, cfg)
        native = {h: tgt.to_slots(tgt.prefill(torch.tensor([list(h)])).cache) for h in (HEAD, (5,))}
    got, ref = seen
    pos = got["positions"]
    starts = torch.nonzero(pos == 0).flatten().tolist()
    assert len(starts) == len(ex)
    names = [s.name for s in tgt.cache.slots]
    for k, (e, a) in enumerate(zip(ex, starts, strict=True)):
        h = tuple(e.prefix[:e.head])
        for name in names:
            for i, x in enumerate(got["slots"][name]):
                if x is None:
                    continue
                want = native[h][name][i][0].to(x.dtype)
                assert torch.equal(x[0, a:a + e.head], want), (k, name, i)               # the receiver's own rows
                rest = slice(a + e.head, a + len(e.prefix))
                assert torch.equal(x[0, rest], ref["slots"][name][i][0, rest]), (k, name, i)   # the map's rows
                assert not torch.equal(ref["slots"][name][i][0, a:a + e.head], want)       # the swap did act


def test_packed_equals_one_per_forward_with_heads(tmp_path: Path) -> None:
    res = []
    for speed in (ONE, PACKED):
        _src, _tgt, tm, obj = _setup(tmp_path, speed)
        ex = _examples()
        packs = obj.packs(ex)
        assert len(packs) == (len(ex) if speed is ONE else 1)
        vals = torch.cat([obj.losses([ex[i] for i in p], tm, loss_cfg()) for p in packs])
        vals.mean().backward()
        res.append((vals.detach(), [p.grad.clone() for p in tm.parameters()], obj.heldout_kls(ex, tm),
                    obj.heldout_kls(ex, tm.fold(), map_dtype=torch.float32)))
    (v1, g1, h1, e1), (v2, g2, h2, e2) = res
    assert torch.allclose(v1, v2, atol=1e-5, rtol=1e-5)
    for a, b in zip(g1, g2, strict=True):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-4)
    assert h2 == pytest.approx(h1, abs=1e-5, rel=1e-5) and e2 == pytest.approx(e1, abs=1e-5, rel=1e-5)
    _src, _tgt, tm, obj = _setup(tmp_path, PACKED)
    with torch.no_grad():
        plain = obj.losses(_examples(head=False), tm, loss_cfg())
    assert not torch.allclose(plain, v2, atol=1e-4)                                    # the head is not a no-op


def test_head_kv_computed_once_and_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _src, tgt, tm, obj = _setup(tmp_path, ONE)
    calls: list[tuple[int, ...]] = []
    real = tgt.prefill

    def prefill(ids, **kw):  # noqa: ANN001, ANN003, ANN202
        calls.append(tuple(int(i) for i in ids[0]))
        return real(ids, **kw)

    monkeypatch.setattr(tgt, "prefill", prefill)
    ex = _examples()
    with torch.no_grad():
        for _ in range(2):                                     # two "steps" over every example, one per forward
            for e in ex:
                obj.losses([e], tm, loss_cfg())
            obj.heldout_kls(ex, tm)
    assert calls.count(HEAD) == 1 and calls.count((5,)) == 1                      # once per receiver and head
    assert bridge.native_head_slots(tgt, HEAD) is bridge.native_head_slots(tgt, list(HEAD))
