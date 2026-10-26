"""Stage-2 round 4: memory-bounded long context and one memory plan.

* The map applied in token chunks (``bridge.map_chunked``, ``Stage2Speed.map_chunk``) gives the same losses, adapter
  gradients and held-out KLs (training fp32 path and eval path) as one application, for GQA (tiny fp32 Qwen3, packed
  and one example per forward, chunk boundaries inside examples) and MLA (fake adapter; its RoPE slot stays fp32 into
  ``from_slots``).
* ``saved_bytes_per_token`` counts what autograd really keeps (0 under ``no_grad``, linear in tokens).
* ``resolve_speed``: recompute only when the longest example cannot fit, the map chunked only when the longest prefix
  cannot be mapped in one piece, the source cache and packs from what the forwards leave."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kvt.config.schema import SpeedConfig
from kvt.data.base import Example
from kvt.maps import bridge
from kvt.maps.trainable import TrainableMap
from kvt.train.batching import (
    MIN_MAP_CHUNK,
    PairObjective,
    Stage2Speed,
    device_shares,
    footprint,
    resolve_speed,
    saved_bytes_per_token,
)
from kvt.train.loss_terms import teacher_topk
from kvt.train.teacher import TeacherCache
from tests.perf_eq.stage2_r2_unpadded_test import _tiny_qwen3
from tests.stage2.conftest import distill_cfg, loss_cfg, toy_examples, toy_map, toy_pair, with_rows

ONE = Stage2Speed(recompute=False, src_cache_bytes=0)


def _pair(family: str, tmp: Path):  # noqa: ANN202
    return _tiny_qwen3(tmp) if family == "qwen3" else toy_pair(family)


def _map(src, tgt, adapter: str = "lowrank") -> TrainableMap:  # noqa: ANN001
    torch.manual_seed(0)
    tm = TrainableMap(toy_map(src, tgt), distill_cfg(adapter=adapter).adapter,
                      [s.name for s in tgt.cache.slots if s.trainable])
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
    return tm


def _examples(family: str) -> list[Example]:
    ex = (toy_examples(4, seed=6, vocab=97, prefix=(16, 30), cont=(8, 16)) if family == "qwen3"
          else toy_examples(4, seed=3, prefix=(9, 14)))
    return [ex[0], with_rows(ex[1], 2), ex[2], ex[3]]


@pytest.mark.parametrize("chunk", [1, 5, 7])
@pytest.mark.parametrize("adapter", ["lowrank", "mlp", "full"])
def test_map_chunked_equals_one_application(adapter: str, chunk: int) -> None:
    src, tgt = toy_pair("gqa")
    tm = _map(src, tgt, adapter)
    ids = torch.randint(0, 61, (1, 17), generator=torch.Generator().manual_seed(1))
    slots = bridge.source_slots(src, ids)
    whole = bridge.map_slots(slots, tm, map_dtype=None)
    parts = bridge.map_chunked(slots, tm, map_dtype=None, chunk=chunk)
    for s, per in whole.items():
        for a, b in zip(per, parts[s], strict=True):
            assert (a is None) == (b is None)
            if a is not None:
                assert torch.allclose(a, b, atol=1e-6, rtol=1e-5)
    folded = tm.fold()
    for s, per in bridge.map_slots(slots, folded, map_dtype=torch.float32).items():
        got = bridge.map_chunked(slots, folded, map_dtype=torch.float32, chunk=chunk)[s]
        for a, b in zip(per, got, strict=True):
            assert a is None or torch.allclose(a, b, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("family", ["qwen3", "gqa", "mla_dsa"])
@pytest.mark.parametrize("packed", [False, True])
def test_chunked_map_losses_grads_and_heldout_equal_one_chunk(family: str, packed: bool, tmp_path: Path) -> None:
    if packed and family != "qwen3":
        pytest.skip("only the GQA adapter packs")
    src, tgt = _pair(family, tmp_path)
    ex = _examples(family)
    cfg = loss_cfg()
    res = []
    for chunk in (None, 7):
        tm = _map(src, tgt)
        speed = replace(ONE, map_chunk=chunk, pack_bytes=10 ** 15 if packed else 0)
        obj = PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=None), teacher_topk=teacher_topk(cfg),
                            speed=speed, device="cpu", memo_train=True)
        packs = obj.packs(ex)
        assert len(packs) == (1 if packed else len(ex))
        with tgt.grad_context():
            vals = torch.cat([obj.losses([ex[i] for i in p], tm, cfg) for p in packs])
            vals.mean().backward()
        res.append((vals.detach(), [p.grad.clone() for p in tm.parameters()], obj.heldout_kls(ex, tm),
                    obj.heldout_kls(ex, tm.fold(), map_dtype=torch.float32)))
    (v1, g1, h1, e1), (v2, g2, h2, e2) = res
    assert torch.allclose(v1, v2, atol=1e-6, rtol=1e-5)
    for a, b in zip(g1, g2, strict=True):
        assert torch.allclose(a, b, atol=1e-7, rtol=1e-4)
    assert h2 == pytest.approx(h1, abs=1e-6, rel=1e-5) and e2 == pytest.approx(e1, abs=1e-6, rel=1e-5)


def test_saved_bytes_per_token_counts_autograd(tmp_path: Path) -> None:
    src, tgt = _tiny_qwen3(tmp_path)
    act = saved_bytes_per_token(tgt, tokens=8)
    t = tgt.cache.bytes_per_token(4)                         # the continuation's keys and values (fp32 model)
    assert act > t                  # CPU attention also saves its probabilities (flash on CUDA does not)
    assert saved_bytes_per_token(src, tokens=8) == 0         # an eval-mode adapter runs under no_grad: nothing kept
    fp = footprint(src, tgt, probe=True)
    assert fp.cont > fp.cont_recompute > 0 and fp.prefix > fp.source > 0


def _long(p: int, c: int = 1024, tag: str = "x") -> Example:
    return Example(id=f"{tag}{p}", prefix=tuple([1] * p), cont=tuple([1] * c), thinking=None, group=tag)


def test_device_shares_split_pair(tmp_path: Path) -> None:
    """A pair on one device plans with share 1; split over two devices, each holds its layers' share of a forward
    (the logits on the training device), so a split pair is planned with more room than one device has."""
    src, tgt = _tiny_qwen3(tmp_path)
    fp = footprint(src, tgt, probe=True)
    cpu = torch.device("cpu")
    assert device_shares(src, tgt, fp, cpu) == {cpu: 1.0}
    d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
    n = len(tgt.layer_devices)
    src.layer_devices = (d0,) * len(src.layer_devices)
    tgt.layer_devices = (d0,) * (n // 2) + (d1,) * (n - n // 2)
    sh = device_shares(src, tgt, fp, d0)
    assert set(sh) == {d0, d1} and all(0 < v < 1 for v in sh.values()) and sum(sh.values()) >= 1


def test_resolve_speed_plan(tmp_path: Path) -> None:
    src, tgt = _tiny_qwen3(tmp_path)
    fp = footprint(src, tgt, probe=True)
    train, held = [_long(200_000), _long(500)], [_long(300, tag="h"), _long(400, tag="h")]
    assert all(fp.example(e, recompute=False, grad=False) == fp.example(e, recompute=False) for e in held)   # GQA
    teacher = sum(len(e.cont) for e in (*train, *held)) * fp.teacher_row
    whole = fp.example(train[0], recompute=False) + fp.map_token * 200_000
    roomy = resolve_speed(SpeedConfig(), src=src, tgt=tgt, train=train, heldout=held, device="cpu",
                          free=int((whole + teacher) / 0.9) + 10 ** 9)
    assert not roomy.recompute and roomy.map_chunk is None and roomy.src_cache_bytes == 700 * fp.source
    assert roomy.pack_bytes >= fp.example(train[0], recompute=False)
    chunked = resolve_speed(SpeedConfig(), src=src, tgt=tgt, train=train, heldout=held, device="cpu",
                            free=int((whole + teacher) / 0.9) - fp.map_token * 100_000)
    assert not chunked.recompute and MIN_MAP_CHUNK <= chunked.map_chunk < 200_000
    assert chunked.src_cache_bytes < fp.map_token             # the forwards come first
    tight = resolve_speed(SpeedConfig(), src=src, tgt=tgt, train=train, heldout=held, device="cpu", free=10 ** 6)
    assert tight.recompute and tight.pack_bytes == 0 and tight.map_chunk == MIN_MAP_CHUNK
    explicit = resolve_speed(SpeedConfig(recompute=False, heldout_src_cache_gb=1.0), src=src, tgt=tgt, train=train,
                             heldout=held, device="cpu", free=10 ** 6)
    assert not explicit.recompute and explicit.src_cache_bytes == 2 ** 30
