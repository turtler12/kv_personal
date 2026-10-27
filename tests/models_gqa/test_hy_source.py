"""Hunyuan-1.8B as a source (tiny ``hunyuan_v1_dense``, CPU): ``ModelSpec.input_id_remap`` (embedding pre-hook + token
features), its key identity, the post-RoPE-norm strip with key-norm weights at 0, and a RoPE self-check that fails on
NaN."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from kvt.maps import tokfeat
from kvt.models import rope
from kvt.models.gqa import GqaAdapter, load_text_model
from tests.models_gqa.conftest import CPU

REMAP = {"20": 30, "21": 31}


def _pair(tiny):  # noqa: ANN001, ANN202
    fx = tiny("hunyuan_v1_dense")
    spec = dataclasses.replace(fx.spec, input_id_remap=REMAP)
    return fx, GqaAdapter.load(spec, CPU), GqaAdapter.load(fx.spec, CPU)


def _ids(fx):  # noqa: ANN001, ANN202
    ids = fx.ids(24, 0)[None].clone()
    ids[0, 3], ids[0, 9], ids[0, 10] = 20, 21, 20
    sub = ids.clone()
    for a, b in REMAP.items():
        sub[ids == int(a)] = b
    return ids, sub


def test_remap_equals_substituted_ids(tiny) -> None:  # noqa: ANN001
    fx, a, b = _pair(tiny)
    ids, sub = _ids(fx)
    with torch.no_grad():
        got, want = a.prefill(ids, logits_to_keep=0), b.prefill(sub, logits_to_keep=0)
    assert torch.equal(got.logits, want.logits)
    sa, sb = a.to_slots(got.cache), b.to_slots(want.cache)
    assert all(torch.equal(x, y) for s in sa for x, y in zip(sa[s], sb[s], strict=True))
    tokfeat.enable(a, "embed_t_tm1")
    tokfeat.enable(b, "embed_t_tm1")
    fa, fb = tokfeat.attach(sa, a, ids), tokfeat.attach(sb, b, sub)
    slot = tokfeat.KINDS["embed_t_tm1"]
    assert torch.equal(fa[slot][tokfeat.SHARED_LAYER], fb[slot][tokfeat.SHARED_LAYER])


def test_remap_keys_and_checks(tiny) -> None:  # noqa: ANN001
    fx = tiny("hunyuan_v1_dense")
    spec = dataclasses.replace(fx.spec, input_id_remap=REMAP)
    assert spec.identity()["input_id_remap"] == REMAP and "input_id_remap" not in fx.spec.identity()
    with pytest.raises(Exception, match="input_id_remap"):
        dataclasses.replace(fx.spec, input_id_remap={"x": 1})
    with pytest.raises(Exception, match="input_id_remap"):
        dataclasses.replace(fx.spec, adapter="mla_dsa", input_id_remap=REMAP)
    with pytest.raises(ValueError, match="outside the embedding"):
        GqaAdapter.load(dataclasses.replace(fx.spec, input_id_remap={"20": 10_000}), CPU)


def test_zero_key_norm_weights_round_trip(tiny) -> None:  # noqa: ANN001
    """Key-norm weights at 0: the slot stays finite (those dims carry 0) and the round trip is exact in fp32."""
    fx = tiny("hunyuan_v1_dense")
    model, dmap = load_text_model(fx.spec, CPU, dtype=torch.float32)
    a = GqaAdapter.from_model(fx.spec, model, dmap, CPU)
    with torch.no_grad():
        w = model.model.layers[0].self_attn.key_layernorm.weight
        w[:3] = 0.0
        w[8] = 1e-30
        cache = a.prefill(fx.ids(20, 1)[None]).cache
        slots = a.to_slots(cache)
        assert all(torch.isfinite(t).all() for per in slots.values() for t in per)
        back = a.from_slots(slots, positions=torch.arange(20)[None], dtype=torch.float32, frozen=False)
    for got, want in zip(back.layers, cache.layers, strict=True):
        assert torch.allclose(got.keys, want.keys, atol=1e-5, rtol=1e-5)


def test_selfcheck_fails_on_nan(tiny, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    fx = tiny("hunyuan_v1_dense")
    monkeypatch.setattr(rope, "_rel", lambda a, b: float("nan"))
    with pytest.raises(rope.RopeSelfCheckError):
        GqaAdapter.load(fx.spec, CPU)
