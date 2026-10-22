"""Round-4 adversarial checks of the stage-2 changes (CPU).

* ``saved_bytes_per_token`` (the activation probe every auto plan runs) works on every adapter family as stage 2
  loads it (train-mode GQA: Qwen3, Ministral-3, ERNIE, ERNIE-MoE; MLA: GLM-4.7-Flash, GLM-5.3 DSA), leaves no trace
  (RNG state, parameter grads, the next forward's logits) and ``resolve_speed`` plans with it.
* ``mapped_cache`` now casts the RoPE-free slots to the cache dtype inside ``map_chunked``: on a bf16 receiver (GQA
  and MLA with the indexer) the cache and the map's gradients equal the previous code (``map_slots`` then
  ``from_slots``) bitwise for one chunk, and at float tolerance for ragged chunks over a packed prefix.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.config.schema import SpeedConfig
from kvt.data.base import Example
from kvt.maps import bridge
from kvt.maps.trainable import TrainableMap
from kvt.models import registry
from kvt.models.base import Placement
from kvt.train.batching import resolve_speed, saved_bytes_per_token
from tests.fixtures.tiny_models import build
from tests.stage2.conftest import distill_cfg, toy_map

CPU = Placement(devices=("cpu",))
FAMILIES = ("qwen3", "mistral3", "ernie4_5", "ernie4_5_moe", "glm4_moe_lite", "glm_moe_dsa")


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("attack_r4b_s2")


def _logits(a, ids: torch.Tensor) -> torch.Tensor:  # noqa: ANN001
    with torch.no_grad():
        return a.forward(ids, a.new_cache(1), position_ids=torch.arange(ids.shape[1])[None], logits_to_keep=4
                         ).logits.float()


@pytest.mark.parametrize("name", FAMILIES)
def test_activation_probe_every_family(name: str, tiny_root: Path) -> None:
    fx = build(name, tiny_root)
    a = registry.adapter_class(fx.spec.adapter).load(fx.spec, CPU, train=True)
    ids = fx.ids(12, 4)[None]
    before = _logits(a, ids)
    rng = torch.get_rng_state()
    assert saved_bytes_per_token(a, tokens=8) > 0
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(p.grad is None for p in a.model.parameters())
    assert torch.equal(_logits(a, ids), before)
    ex = [Example(id=f"e{i}", prefix=tuple(int(v) for v in fx.ids(20 + i, i)), cont=tuple(int(v) for v in fx.ids(9, 9)),
                  thinking=None, group=f"g{i}") for i in range(3)]
    plan = resolve_speed(SpeedConfig(), src=a, tgt=a, train=ex[:2], heldout=ex[2:], device="cpu", free=10 ** 10)
    assert not plan.recompute and plan.map_chunk is None and plan.pack_bytes > 0


def _cache_tensors(cache) -> list[torch.Tensor]:  # noqa: ANN001
    out = []
    for layer in cache.layers:
        for name in ("keys", "values", "indexer_keys"):
            t = getattr(layer, name, None)
            if isinstance(t, torch.Tensor):
                out.append(t)
    return out


@pytest.mark.parametrize("name", ["qwen3", "glm_moe_dsa"])
def test_mapped_cache_cast_equals_previous_code_on_bf16(name: str, tiny_root: Path) -> None:
    fx = build(name, tiny_root)
    cls = registry.adapter_class(fx.spec.adapter)
    src, tgt = cls.load(fx.spec, CPU), cls.load(fx.spec, CPU, train=True)     # A -> A, bf16 as loaded
    assert tgt.dtype == torch.bfloat16
    torch.manual_seed(0)
    tm = TrainableMap(toy_map(src, tgt), distill_cfg().adapter, [s.name for s in tgt.cache.slots if s.trainable])
    g = torch.Generator().manual_seed(4)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
    lens = (9, 14)                                          # a packed prefix of two examples
    ids = torch.randint(30, 60, (1, sum(lens)), generator=g)
    slots = bridge.source_slots(src, ids)
    positions = torch.cat([torch.arange(n) for n in lens])

    def run(make) -> tuple[list[torch.Tensor], list[torch.Tensor]]:  # noqa: ANN001
        for p in tm.parameters():
            p.grad = None
        with tgt.grad_context():
            ts = _cache_tensors(make())
            sum((t.float() * (k + 1)).sum() for k, t in enumerate(ts)).backward()
        return [t.detach().clone() for t in ts], [p.grad.clone() for p in tm.parameters()]

    def previous():  # noqa: ANN202 - the round-3 mapped_cache
        mapped = bridge.map_slots(slots, tm, map_dtype=None)
        return tgt.from_slots(mapped, positions=positions, dtype=tgt.dtype, frozen=True)

    ref_c, ref_g = run(previous)
    one_c, one_g = run(lambda: bridge.mapped_cache(slots, tm, tgt, positions=positions, map_dtype=None, frozen=True))
    assert len(ref_c) == len(one_c) > 0
    for a, b in zip(ref_c, one_c, strict=True):
        assert a.dtype == b.dtype and torch.equal(a, b)
    for a, b in zip(ref_g, one_g, strict=True):
        assert torch.equal(a, b)
    for chunk in (4, 5):
        c, gr = run(lambda chunk=chunk: bridge.mapped_cache(slots, tm, tgt, positions=positions, map_dtype=None,
                                                            frozen=True, chunk=chunk))
        for a, b in zip(ref_c, c, strict=True):
            torch.testing.assert_close(b.float(), a.float(), rtol=1e-2, atol=1e-2)   # bf16 cache rounding
        for a, b in zip(ref_g, gr, strict=True):
            torch.testing.assert_close(b, a, rtol=1e-3, atol=1e-4)
