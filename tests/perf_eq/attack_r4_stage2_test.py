"""Round-4 adversarial checks of the stage-2 memory plan and long-context changes (CPU).

* ``saved_bytes_per_token`` (the activation probe every ``resolve_speed`` with train examples runs) works on every
  receiver family (GQA Qwen3 / Ministral-3 / ERNIE / ERNIE-MoE, MLA GLM-4.7-Flash / GLM-5.3 with the DSA indexer) and
  is about linear in tokens.
* The chunked map (``bridge.mapped_cache(chunk=...)``) on real MLA receivers (latent cast as made, RoPE slots in
  fp32 into ``from_slots``) equals one application, including under autograd.
* The teacher memo and the forward plan share the room: an "auto" memo never takes the memory the plan then needs for
  the longest example's forward (``memo_for`` + ``resolve_speed`` with a teacher larger than the device).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt.config.schema import SpeedConfig
from kvt.data.base import Example
from kvt.maps import bridge
from kvt.models import registry
from kvt.models.base import Placement
from kvt.train.batching import (MIN_MAP_CHUNK, PairObjective, footprint, resolve_speed, room_bytes,
                                saved_bytes_per_token)
from kvt.train.teacher import memo_for
from tests.fixtures.tiny_models import build
from tests.perf_eq.stage2_r2_unpadded_test import _tiny_qwen3

CPU = Placement(devices=("cpu",))
FAMILIES = ("qwen3", "mistral3", "ernie4_5", "ernie4_5_moe", "glm4_moe_lite", "glm_moe_dsa")
_LOADED: dict[str, object] = {}


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("attack_r4_s2")


def _train_adapter(name: str, root: Path):  # noqa: ANN202
    if name not in _LOADED:
        fx = build(name, root)
        _LOADED[name] = (registry.adapter_class(fx.spec.adapter).load(fx.spec, CPU, train=True), fx)
    return _LOADED[name]


@pytest.mark.parametrize("name", FAMILIES)
def test_activation_probe_runs_on_every_family(name: str, tiny_root: Path) -> None:
    a, _fx = _train_adapter(name, tiny_root)
    small, big = saved_bytes_per_token(a, tokens=8), saved_bytes_per_token(a, tokens=16)
    assert small > 0, name
    assert 0.5 * small <= big <= 2 * small, (name, small, big)       # per token: about constant


@pytest.mark.parametrize("name", ["glm4_moe_lite", "glm_moe_dsa"])
def test_chunked_map_on_real_mla_receiver(name: str, tiny_root: Path) -> None:
    a, fx = _train_adapter(name, tiny_root)
    ids = fx.ids(23, 4)[None]
    with torch.no_grad():
        slots = bridge.source_slots(a, ids)
    m = identity_map(a)
    pos = torch.arange(23)
    for chunk in (None, 5):
        cache = bridge.mapped_cache(slots, m, a, positions=pos, map_dtype=torch.float32, frozen=False, chunk=chunk)
        lay = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
        if chunk is None:
            ref = lay
        else:
            for (k, v), (rk, rv) in zip(lay, ref, strict=True):
                assert torch.equal(k, rk) and torch.equal(v, rv)


def identity_map(a):  # noqa: ANN001, ANN201
    from kvt.maps.artifact import SlotLayerMap, SlotMap

    layers = [SlotLayerMap(target_layer=t, target_slot=s.name, inputs=((t, s.name),), heads=s.heads,
                           W=torch.eye(s.width), x_mean=None, y_mean=None) for s in a.cache.slots for t in s.layers]
    ident = a.spec.identity()
    return SlotMap(source=ident, receiver=ident, n_target_layers=a.cache.n_layers, layers=tuple(layers), meta={})


def _ex(p: int, c: int, tag: str) -> Example:
    return Example(id=tag, prefix=tuple([5] * p), cont=tuple([5] * c), thinking=None, group=tag)


def test_auto_teacher_memo_leaves_room_for_the_forward(tmp_path: Path) -> None:
    """A teacher larger than the device: the memo may keep what the plan leaves, never the whole room (the old plan
    capped it at 15%; the round-4 memo takes min(need, room) and the plan then has nothing for the forward)."""
    src, tgt = _tiny_qwen3(tmp_path)
    fp = footprint(src, tgt, probe=True)
    train = [_ex(400, 64, f"t{i}") for i in range(4)]
    held = [_ex(300, 64, f"h{i}") for i in range(2)]
    longest = fp.example(train[0], recompute=True) + fp.map_token * MIN_MAP_CHUNK
    free = 20 * longest
    need = 10 * free                                                   # every teacher row: more than the device
    memo = memo_for(SpeedConfig(), device="cpu", receiver="r", need_bytes=need, free=free)
    plan = resolve_speed(SpeedConfig(), src=src, tgt=tgt, train=train, heldout=held, device="cpu", free=free)
    PairObjective(src, tgt, memo, teacher_topk=None, speed=plan, device="cpu", memo_train=True)   # caps the memo
    fwd = fp.example(train[0], recompute=plan.recompute) + fp.map_token * min(400, plan.map_chunk or 400)
    assert memo.budget + fwd <= room_bytes("cpu", free), (memo.budget, fwd, room_bytes("cpu", free))
