"""Stage-2 round 2: one unpadded example per forward (lower-right causal attention, no mask) == the round-1 padded
batch, and the CUDA teacher memo (pinned arena, async copies, writer thread) round-trips bitwise.

``tests/golden/stage2_r2/padded.pt`` holds the round-1 PADDED path on these cases: every example in one left/right
padded forward with HF sdpa and its boolean mask (the tiny Qwen3 forced to the plain ``sdpa`` impl), written by the
round-1 ``kvt/train/batching.py`` before it was replaced: the per-example losses, the grads of their mean, and the
held-out KLs on the training and eval paths."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.maps.trainable import TrainableMap
from kvt.train.base import TeacherOut
from kvt.train.batching import PairObjective, Stage2Speed
from kvt.train.loss_terms import teacher_topk
from kvt.train.teacher import TeacherCache
from tests.stage2.conftest import distill_cfg, loss_cfg, toy_examples, toy_map, toy_pair, with_rows

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "stage2_r2" / "padded.pt"
CASES = [("gqa", {}), ("mla_dsa", {}), ("gqa", {"divergence": "reverse"}), ("gqa", {"teacher_topk": 5}),
         ("gqa", {"attn_out": 0.5, "hidden": 0.25, "attn_map": 0.3, "layer_every": 2}),
         ("qwen3", {}), ("qwen3", {"attn_out": 0.5, "hidden": 0.25, "attn_map": 0.3, "layer_every": 1})]


def _tiny_qwen3(tmp: Path):  # noqa: ANN202
    from kvt.models.base import Placement
    from kvt.models.gqa import GqaAdapter
    from tests.fixtures.tiny_models import build

    tiny = build("qwen3", tmp / "tiny")
    cpu = Placement(("cpu",))
    return (GqaAdapter.from_model(tiny.spec, tiny.reference(torch.float32), {"": "cpu"}, cpu),
            GqaAdapter.from_model(tiny.spec, tiny.reference(torch.float32), {"": "cpu"}, cpu, train=True))


def _examples(family: str):  # noqa: ANN202
    ex = (toy_examples(4, seed=3) if family != "qwen3" else
          toy_examples(4, seed=6, vocab=97, prefix=(16, 30), cont=(16, 24)))
    return (*ex[:2], with_rows(ex[2], 1), ex[3])


@pytest.mark.parametrize("case", range(len(CASES)))
def test_unpadded_equals_round1_padded_batch(case: int, tmp_path: Path) -> None:
    family, loss = CASES[case]
    want = torch.load(GOLDEN)[case]
    src, tgt = toy_pair(family) if family != "qwen3" else _tiny_qwen3(tmp_path)
    if family == "qwen3":
        assert tgt.model.config._attn_implementation == "kvt_causal"
    torch.manual_seed(0)
    tm = TrainableMap(toy_map(src, tgt), distill_cfg().adapter, [s.name for s in tgt.cache.slots if s.trainable])
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
    cfg = loss_cfg(**loss)
    obj = PairObjective(src, tgt, TeacherCache(gpu_gb=0, host_gb=1, disk_dir=None), teacher_topk=teacher_topk(cfg),
                        speed=Stage2Speed(recompute=False, src_cache_bytes=0), device="cpu", memo_train=True)
    ex = _examples(family)
    values = torch.stack([obj.loss(e, tm, cfg) for e in ex])
    values.mean().backward()
    assert torch.allclose(values.detach(), want["loss"], atol=1e-5, rtol=1e-5)
    for p, w in zip(tm.parameters(), want["grads"], strict=True):
        assert torch.allclose(p.grad, w, atol=1e-5, rtol=1e-4)
    with torch.no_grad():
        assert obj.heldout_kls(list(ex), tm) == pytest.approx(want["heldout"], abs=1e-5, rel=1e-5)
        assert obj.heldout_kls(list(ex), tm.fold(), map_dtype=torch.float32) == pytest.approx(want["eval"], abs=1e-5,
                                                                                               rel=1e-5)


def test_causal_impl_keeps_masks_where_needed(tmp_path: Path) -> None:
    """A padded feed still builds sdpa's mask (and equals plain sdpa); a cached unpadded feed equals the masked one."""
    from kvt.models.gqa import CAUSAL_IMPL, _causal_mask

    assert _causal_mask(batch_size=1, q_length=3, kv_length=10, q_offset=7, kv_offset=0, attention_mask=None) is None
    pad = torch.ones(1, 10, dtype=torch.bool)
    pad[0, 0] = False
    assert _causal_mask(batch_size=1, q_length=3, kv_length=10, q_offset=7, kv_offset=0, attention_mask=pad) is not None
    assert _causal_mask(batch_size=1, q_length=3, kv_length=12, q_offset=7, kv_offset=0, attention_mask=None) is not None
    src, _ = _tiny_qwen3(tmp_path)
    ids = torch.randint(4, 97, (2, 20), generator=torch.Generator().manual_seed(0))
    mask = torch.ones(2, 20, dtype=torch.bool)
    mask[1, :5] = False
    pos = (mask.long().cumsum(-1) - 1).clamp(min=0)
    cfg = src.model.config
    outs = {}
    for impl in (CAUSAL_IMPL, "sdpa"):
        cfg._attn_implementation = impl
        with torch.no_grad():
            padded = src.prefill(ids, attention_mask=mask, position_ids=pos, logits_to_keep=20).logits
            pre = src.prefill(ids[:, :12], logits_to_keep=1).cache                 # cached feed, no mask
            cached = src.forward(ids[:, 12:], pre, position_ids=torch.arange(12, 20)[None].expand(2, -1),
                                 logits_to_keep=8).logits
        outs[impl] = (padded, cached)
    cfg._attn_implementation = CAUSAL_IMPL
    for a, b in zip(outs[CAUSAL_IMPL], outs["sdpa"], strict=True):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the pinned arena and async copies need CUDA")
def test_cuda_memo_round_trips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.train import teacher as tmod

    monkeypatch.setattr(tmod, "SLAB_BYTES", 2 ** 16)
    arena = tmod.PinnedArena(3 * 2 ** 16)                       # three slabs, each allocated ahead of its use
    assert not arena._slabs                                     # nothing pinned before the first take
    views = [arena.take(40_000) for _ in range(4)]
    assert all(v.is_pinned() and v.numel() == 40_000 for v in views[:3]) and views[3] is None
    assert len({v.untyped_storage().data_ptr() for v in views[:3]}) == 3       # one entry per 64 KiB slab
    monkeypatch.setattr(tmod, "SLAB_BYTES", 2 ** 20)
    dev = torch.device("cuda")
    outs = [TeacherOut(logits=torch.randn(37 + i, 1000, device=dev).to(torch.bfloat16), topk_values=None,
                       topk_indices=None, trace=None) for i in range(6)]
    one = outs[0].logits.numel() * 2
    host = sum(o.logits.numel() * 2 for o in outs[1:5])
    memo = TeacherCache(gpu_gb=(one + 16) / tmod.GiB, host_gb=(host + 4 * tmod.ALIGN) / tmod.GiB,
                        disk_dir=tmp_path / "t", device=dev)
    for i, o in enumerate(outs):
        memo.put(f"k{i}", o, heldout=i % 2 == 0)
    memo.flush()
    assert set(memo._gpu) == {"k0"} and set(memo._host) == {"k1", "k2", "k3", "k4"}     # k5: no tier left
    for i, o in enumerate(outs[:5]):
        got = memo.get(f"k{i}")
        assert got is not None and torch.equal(got.logits.to(dev), o.logits)
        assert got.logits.is_cuda == (i == 0) and (i == 0 or got.logits.is_pinned())
    assert memo.get("k5") is None
    fresh = TeacherCache(gpu_gb=0, host_gb=0, disk_dir=tmp_path / "t", device=dev)
    for i in (0, 2, 4):
        assert torch.equal(fresh.get(f"k{i}").logits.to(dev), outs[i].logits)
