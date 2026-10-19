"""FakeAdapter specifics (the contract itself runs in test_adapter_contract.py): specs rebuild the model in any
process, toy pairs route and map like real pairs, the bf16 fakes are as position-sensitive as the tiny models, and
the decode state refuses what it cannot hold."""

from __future__ import annotations

import pytest
import torch

from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.models.base import Capability, Placement, feature_groups, input_order, routing
from tests.fakes.fake_adapter import (
    FakeAdapter,
    FakeConfig,
    FakeMlaAdapter,
    FakeTokenizer,
    fake_pair,
    fake_spec,
)
from tests.fixtures.tiny_models import REL_TOL, rel_err

CPU = Placement(devices=("cpu",))


@pytest.mark.parametrize("cfg", [FakeConfig(), FakeConfig(family="mla_dsa", index=0, dtype_bits=16),
                                 FakeConfig(convention="interleaved", seed=5, theta=500)])
def test_spec_round_trip(cfg: FakeConfig) -> None:
    spec = fake_spec(cfg, "x")
    assert FakeConfig.from_spec(spec) == cfg
    assert fake_spec(FakeConfig(seed=cfg.seed + 1, family=cfg.family), "x").identity() != spec.identity()
    cls = FakeAdapter if cfg.family == "gqa" else FakeMlaAdapter
    a, b = cls.build(cfg), cls.load(spec, CPU)
    for (n1, p1), (n2, p2) in zip(a.model.state_dict().items(), b.model.state_dict().items(), strict=True):
        assert n1 == n2 and torch.equal(p1, p2), n1


def test_kinds_and_capabilities() -> None:
    assert FakeAdapter.kind == "gqa" and FakeMlaAdapter.kind == "mla_dsa"
    assert all(FakeAdapter.has(c) for c in Capability if c is not Capability.NONE)
    assert FakeMlaAdapter.has(Capability.ATTENTION_SCORES)
    assert not FakeMlaAdapter.has(Capability.ATTENTION_OUTPUT) and not FakeMlaAdapter.has(Capability.ATTENTION_PROBS)
    with pytest.raises(ValueError, match="serves mla_dsa"):
        FakeMlaAdapter.load(fake_spec(FakeConfig()), CPU)


def test_tokenizer() -> None:
    tok = FakeTokenizer(61)
    ids = tok.encode("hi there")
    assert all(4 <= i < 61 for i in ids) and len(ids) == 8
    assert tok.convert_tokens_to_ids(["<s>", "</s>"]) == [1, 2]
    with pytest.raises(ValueError):
        tok.encode("x", add_special_tokens=True)


@pytest.mark.parametrize("family", ["gqa", "mla_dsa"])
def test_pair_routes_and_maps(family: str) -> None:
    """A toy pair through routing -> feature groups -> a random SlotMap -> from_slots -> forward."""
    src_cfg, tgt_cfg = fake_pair(family)
    cls = FakeAdapter if family == "gqa" else FakeMlaAdapter
    src, tgt = cls.build(src_cfg, name="src"), cls.build(tgt_cfg, name="tgt")
    route = routing(family, family, src.cache, tgt.cache)
    groups = feature_groups(route, src.cache)
    assert [g.name for g in groups] == (["k", "v"] if family == "gqa" else ["rope_k+latent"])
    g = torch.Generator().manual_seed(0)
    layers = []
    for s in tgt.cache.slots:
        for t_layer in s.layers:
            inputs = input_order(route[s.name], (0, src.cache.n_layers - 1))
            d_in = sum(src.cache.slot(slot).width for _, slot in inputs)
            layers.append(SlotLayerMap(target_layer=t_layer, target_slot=s.name, inputs=inputs, heads=s.heads,
                                       W=torch.randn(d_in, s.width, generator=g) * 0.1,
                                       x_mean=torch.randn(1, d_in, generator=g), y_mean=torch.randn(s.width,
                                                                                                     generator=g)))
    smap = SlotMap(source=src.spec.identity(), receiver=tgt.spec.identity(), n_target_layers=tgt.cache.n_layers,
                   layers=tuple(layers), meta={})
    ids = torch.randint(4, 61, (2, 9), generator=g)
    with torch.no_grad():
        mapped = smap.apply(src.to_slots(src.prefill(ids).cache), dtype=torch.float32)
        cache = tgt.from_slots(mapped, positions=torch.arange(9), dtype=tgt.dtype, frozen=False)
        out = tgt.forward(ids[:, -1:], cache, position_ids=torch.full((2, 1), 9))
    assert out.logits.shape == (2, 1, 61) and torch.isfinite(out.logits).all()
    if family == "mla_dsa":
        assert "index" in tgt.cache.slot_names and "index" not in src.cache.slot_names


@pytest.mark.parametrize("cfg", [FakeConfig(convention="interleaved", dtype_bits=16, seed=1),
                                 FakeConfig(family="mla_dsa", index=0, dtype_bits=16, seed=3)])
def test_bf16_fakes_are_position_sensitive(cfg: FakeConfig) -> None:
    a = (FakeAdapter if cfg.family == "gqa" else FakeMlaAdapter).build(cfg)
    ids = torch.randint(4, cfg.vocab, (1, 30), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        full = a.prefill(ids, logits_to_keep=6).logits[0]
        pre = a.prefill(ids[:, :-6])
        late = a.forward(ids[:, -6:], pre.cache, position_ids=torch.arange(25, 31)[None], logits_to_keep=6).logits[0]
    assert rel_err(late, full) > 2 * REL_TOL[torch.bfloat16]


def test_decode_state_refusals() -> None:
    a = FakeAdapter.build()
    ds = a.new_decode_state(2, 8)
    ids = torch.randint(4, 61, (1, 6), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        pre = a.prefill(ids)
        ds.insert(0, pre.cache, 6)
        with pytest.raises(ValueError, match="capacity"):
            ds.extend(0, ids[0, :3])
        shifted = a.from_slots(a.to_slots(pre.cache), positions=torch.arange(1, 7), dtype=a.dtype, frozen=False)
        with pytest.raises(ValueError, match="positions 0"):
            ds.insert(1, shifted, 6)
