"""Stage-2 round 3: several examples packed into ONE forward (source prefill, map, student; ``GqaAdapter.pack``) give
each example's own losses, gradients and held-out KLs (tiny fp32 Qwen3 on CPU: the per-segment attention fallback;
the flash varlen path is checked on the GPU by ``stage2_r3_gpu_check.py``)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kvt.maps import bridge
from kvt.maps.trainable import TrainableMap
from kvt.train.batching import PairObjective, Stage2Speed
from kvt.train.loss_terms import teacher_topk
from kvt.train.teacher import TeacherCache
from tests.perf_eq.stage2_r2_unpadded_test import _tiny_qwen3
from tests.stage2.conftest import distill_cfg, loss_cfg, toy_examples, toy_map, with_rows

ONE = Stage2Speed(recompute=False, src_cache_bytes=0)
PACKED = replace(ONE, pack_bytes=10 ** 15)


def _examples():  # noqa: ANN202
    ex = toy_examples(5, seed=6, vocab=97, prefix=(5, 30), cont=(4, 24))
    return [with_rows(ex[0], 2), ex[1], with_rows(ex[2], 1, 3), ex[3], ex[4]]


def _setup(tmp: Path, speed: Stage2Speed, adapter: str = "lowrank", copy: tuple[float, int] = (0.0, 2),
           **loss: object):  # noqa: ANN202
    src, tgt = _tiny_qwen3(tmp)
    torch.manual_seed(0)
    tm = TrainableMap(toy_map(src, tgt), distill_cfg(adapter=adapter).adapter,
                      [s.name for s in tgt.cache.slots if s.trainable])
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
    cfg = loss_cfg(**loss)
    if copy[0] > 0:  # copy-weighted KL: the loss term and the objective (flags, held-out weights) carry the knob
        kl = replace(cfg.terms["kl"], copy_weight=copy[0], copy_ngram=copy[1])
        cfg = replace(cfg, terms={**cfg.terms, "kl": kl})
    obj = PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=None), teacher_topk=teacher_topk(cfg),
                        speed=speed, device="cpu", memo_train=True, copy_weight=copy[0], copy_ngram=copy[1])
    return src, tgt, tm, cfg, obj


def test_packed_source_slots_equal_each_sequence(tmp_path: Path) -> None:
    src, _ = _tiny_qwen3(tmp_path)
    ids = [e.source_ids for e in _examples()]
    with torch.no_grad():
        packed = bridge.packed_source_slots(src, ids)
        alone = [bridge.source_slots(src, torch.tensor([list(i)])) for i in ids]
    for s, per in packed.items():
        for layer, t in enumerate(per):
            want = torch.cat([a[s][layer] for a in alone], dim=1)
            assert torch.allclose(t, want, atol=1e-5, rtol=1e-5), (s, layer)


@pytest.mark.parametrize("case", [("lowrank", {}), ("mlp", {}), ("lowrank", {"teacher_topk": 5}),
                                  ("lowrank", {"divergence": "reverse"}), ("lowrank", {"copy": (20.0, 1)})])
def test_packed_forward_equals_one_example_per_forward(case: tuple[str, dict], tmp_path: Path) -> None:
    adapter, loss = case
    ex = _examples()
    res = []
    for speed in (ONE, PACKED):
        _src, _tgt, tm, cfg, obj = _setup(tmp_path, speed, adapter, **loss)
        packs = obj.packs(ex)
        assert len(packs) == (len(ex) if speed is ONE else 1)
        if obj.copy_weight > 0:  # the copy flags are non-trivial on these examples (some rows, not all)
            flags = torch.cat([torch.as_tensor(obj.copy_flags(e)) for e in ex])
            assert 0 < int(flags.sum()) < flags.numel()
        vals = torch.cat([obj.losses([ex[i] for i in p], tm, cfg) for p in packs])
        vals.mean().backward()
        held = obj.heldout_kls(ex, tm)
        evals = obj.heldout_kls(ex, tm.fold(), map_dtype=torch.float32)
        res.append((vals.detach(), [p.grad.clone() for p in tm.parameters()], held, evals))
    (v1, g1, h1, e1), (v2, g2, h2, e2) = res
    assert torch.allclose(v1, v2, atol=1e-5, rtol=1e-5)
    for a, b in zip(g1, g2, strict=True):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-4)
    assert h2 == pytest.approx(h1, abs=1e-5, rel=1e-5) and e2 == pytest.approx(e1, abs=1e-5, rel=1e-5)


def test_packs_first_fit_within_the_budget(tmp_path: Path) -> None:
    _src, _tgt, _tm, _cfg, obj = _setup(tmp_path, ONE)
    ex = _examples()
    sized = replace(PACKED, prefix_bytes=3, cont_bytes=5)
    sizes = [sized.example_bytes(e) for e in ex]
    budget = sizes[0] + sizes[1]
    obj.speed, obj.packable = replace(sized, pack_bytes=budget), True
    packs = obj.packs(ex)
    assert sorted(i for p in packs for i in p) == list(range(len(ex)))
    assert all(sum(sizes[i] for i in p) <= budget or len(p) == 1 for p in packs)
    assert packs[0][:2] == [0, 1]
    obj.speed, obj.packable = replace(ONE, recompute=True, pack_bytes=budget), False
    assert obj.packs(ex) == [[i] for i in range(len(ex))]
