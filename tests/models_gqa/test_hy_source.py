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


def test_zero_key_norm_weights_drop_their_rope_pair(tiny) -> None:  # noqa: ANN001
    """Key-norm weights ~0 (dims 0-2 at 0, dim 8 at 1e-30): their RoPE pairs (i, i + 8) are 0 in the slot, the slot is
    shift-invariant again, and every other key dim round-trips exactly in fp32."""
    fx = tiny("hunyuan_v1_dense")
    model, dmap = load_text_model(fx.spec, CPU, dtype=torch.float32)
    a = GqaAdapter.from_model(fx.spec, model, dmap, CPU)
    dead = torch.zeros(16, dtype=torch.bool)
    dead[[0, 1, 2, 8, 9, 10]] = True                      # dims 0-2 and their partners 8-10 (8 is ~0 itself)
    ids = fx.ids(20, 1)[None]
    with torch.no_grad():
        w = model.model.layers[0].self_attn.key_layernorm.weight
        w[:3] = 0.0
        w[8] = 1e-30
        cache = a.prefill(ids).cache
        slots = a.to_slots(cache)
        shifted = a.to_slots(a.prefill(ids, position_ids=torch.arange(100, 120)[None]).cache,
                             positions=torch.arange(100, 120)[None])
        back = a.from_slots(slots, positions=torch.arange(20)[None], dtype=torch.float32, frozen=False)
    k0 = slots["k"][0].reshape(1, 20, -1, 16)
    assert torch.isfinite(k0).all() and k0[..., dead].abs().max() == 0
    assert torch.allclose(slots["k"][0], shifted["k"][0], atol=1e-4)      # shift-invariant with the pairs dropped
    got, want = back.layers[0].keys, cache.layers[0].keys
    assert torch.allclose(got[..., ~dead], want[..., ~dead], atol=1e-5) and got[..., dead].abs().max() == 0
    for g, n in zip(back.layers[1:], cache.layers[1:], strict=True):
        assert torch.allclose(g.keys, n.keys, atol=1e-5, rtol=1e-5)


def test_selfcheck_fails_on_nan(tiny, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    fx = tiny("hunyuan_v1_dense")
    monkeypatch.setattr(rope, "_rel", lambda a, b: float("nan"))
    with pytest.raises(rope.RopeSelfCheckError):
        GqaAdapter.load(fx.spec, CPU)
