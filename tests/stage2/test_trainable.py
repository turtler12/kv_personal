"""TrainableMap: starts at the base, trains only adapter parameters on trainable slots, fold() round trip."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.maps.artifact import SlotMap
from kvt.maps.trainable import TrainableMap
from tests.stage2.conftest import distill_cfg, toy_map, toy_pair


def _src_slots(src, n: int = 5, seed: int = 0):  # noqa: ANN001, ANN202
    ids = torch.randint(4, 61, (2, n), generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        return src.to_slots(src.prefill(ids).cache)


def _perturb(tm: TrainableMap, seed: int = 1) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.1)


def _close(a, b, tol: float = 1e-5) -> None:  # noqa: ANN001
    for slot in a:
        for x, y in zip(a[slot], b[slot], strict=True):
            assert (x is None) == (y is None)
            if x is not None:
                assert torch.allclose(x.float(), y.float(), atol=tol, rtol=tol), slot


@pytest.mark.parametrize("family", ["gqa", "mla_dsa"])
@pytest.mark.parametrize("adapter", ["lowrank", "mlp", "full"])
def test_init_is_base_and_fold_round_trip(family: str, adapter: str, tmp_path: Path) -> None:
    src, tgt = toy_pair(family)
    base = toy_map(src, tgt)
    slots = [s.name for s in tgt.cache.slots if s.trainable]
    tm = TrainableMap(base, distill_cfg(adapter=adapter).adapter, slots)
    x = _src_slots(src)
    _close(tm(x), base.apply(x, dtype=torch.float32))                      # exactly at the base before training
    _perturb(tm)
    want = tm(x)
    folded = tm.fold()
    _close(folded.apply(x, dtype=torch.float32), want, 1e-5)
    folded.save(tmp_path / "m.safetensors")
    _close(SlotMap.load(tmp_path / "m.safetensors").apply(x, dtype=torch.float32), want, 1e-5)
    if adapter == "mlp":
        assert all(m.mlp is not None for m in folded.layers if m.target_slot in slots)
        assert all(m.mlp.activation == "gelu_erf" for m in folded.layers if m.mlp is not None)
    assert folded.digest() != base.digest()


def test_index_slot_frozen_and_state_dict_trainable_only() -> None:
    src, tgt = toy_pair("mla_dsa")
    base = toy_map(src, tgt)
    slots = [s.name for s in tgt.cache.slots if s.trainable]
    assert "index" not in slots and "index" in base.target_slots()
    tm = TrainableMap(base, distill_cfg().adapter, slots)
    names = set(tm.state_dict())
    assert names == {n for n, _ in tm.named_parameters()}
    assert not any("index" in n for n in names)
    x = _src_slots(src)
    out = tm(x)
    loss = sum(t.square().sum() for per in out.values() for t in per if t is not None)
    loss.backward()
    assert all(p.grad is not None for n, p in tm.named_parameters() if n.endswith("__B"))
    _perturb(tm)
    folded = tm.fold()
    for m in folded.layers:
        if m.target_slot == "index":
            assert torch.equal(m.W, base.layer(m.target_layer, "index").W)


def test_per_head_means_and_train_means() -> None:
    src, tgt = toy_pair("gqa")
    base = toy_map(src, tgt, groups=2)
    assert any(m.x_mean is not None and m.x_mean.shape[0] == 2 for m in base.layers)
    cfg = distill_cfg().adapter
    from dataclasses import replace

    tm = TrainableMap(base, replace(cfg, train_means=True), ["k", "v"])
    assert any(n.endswith("__y_mean") for n, _ in tm.named_parameters())
    x = _src_slots(src)
    _close(tm(x), base.apply(x, dtype=torch.float32))
    _perturb(tm)
    _close(tm.fold().apply(x, dtype=torch.float32), tm(x), 1e-5)


def test_seeded_init_order() -> None:
    src, tgt = toy_pair("gqa")
    base = toy_map(src, tgt)
    cfg = distill_cfg().adapter
    torch.manual_seed(5)
    a = TrainableMap(base, cfg, ["k", "v"])
    torch.manual_seed(5)
    draws = [torch.randn(m.d_in, cfg.rank) * cfg.init_std
             for t in range(tgt.cache.n_layers) for m in (base.layer(t, "k"), base.layer(t, "v"))]
    got = [p for n, p in a.named_parameters() if n.endswith("__A")]
    assert len(got) == len(draws)
    for x, y in zip(got, draws, strict=True):
        assert torch.equal(x.detach(), y)


def test_recompute_same_grads() -> None:
    src, tgt = toy_pair("gqa")
    base = toy_map(src, tgt)
    x = _src_slots(src)
    grads = []
    for rec in (False, True):
        torch.manual_seed(0)
        tm = TrainableMap(base, distill_cfg().adapter, ["k", "v"])
        _perturb(tm)
        tm.recompute = rec
        sum(t.square().sum() for per in tm(x).values() for t in per if t is not None).backward()
        grads.append([p.grad.clone() for p in tm.parameters()])
    for a, b in zip(*grads, strict=True):
        assert torch.allclose(a, b, atol=1e-6)
