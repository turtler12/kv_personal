"""``stage1.nu_slot``: a per target-slot band width (:func:`kvt.methods.reldepth_ridge.reldepth_bands`). On the
Qwen3.5-4B -> Qwen3.8-27B layout ``{k = 8, v = 8}`` widens only the attention slots to all 8 source attention layers;
the DeltaNet slots keep their ``nu`` bands; unset is key-neutral (``sup1k_s1_tok``'s keys are unchanged)."""

from __future__ import annotations

import pytest

from kvt.config.keys import h16
from kvt.config.load import load_pair
from kvt.config.schema import ConfigError, ReldepthRidgeConfig
from kvt.methods.reldepth_ridge import _nu_tag, band_record, reldepth_bands, type_abs_depth_bands
from kvt.models.base import CacheSpec, Slot, feature_groups, routing

PAIR = "qwen3.5-4b__qwen3.8-27b"
DELTA = ("q_pre", "k_pre", "v_pre", "a", "b")


def _qwen35(layers: int, kv: int, hv: int, hidden: int) -> CacheSpec:
    attn = tuple(i for i in range(layers) if i % 4 == 3)
    delta = tuple(i for i in range(layers) if i % 4 != 3)
    return CacheSpec(layers, (Slot("k", kv * 256, kv, None, attn), Slot("v", kv * 256, kv, None, attn),
                              Slot("q_pre", 2048, 16, None, delta), Slot("k_pre", 2048, 16, None, delta),
                              Slot("v_pre", hv * 128, hv, None, delta), Slot("a", hv, hv, None, delta),
                              Slot("b", hv, hv, None, delta),
                              Slot("h", hidden, 1, None, delta, trainable=False, mapped=False)))


def _layout() -> tuple[CacheSpec, CacheSpec, dict, tuple]:
    src, tgt = _qwen35(32, 4, 32, 2560), _qwen35(64, 4, 48, 5120)   # Qwen3.5-4B -> Qwen3.8-27B
    route = routing("qwen3_5", "qwen3_5", src, tgt)
    return src, tgt, route, feature_groups(route, src)


def test_attention_slots_read_every_source_attention_layer() -> None:
    src, tgt, route, groups = _layout()
    base = reldepth_bands(src, tgt, route, groups, 2)
    wide = reldepth_bands(src, tgt, route, groups, 2, {"k": 8, "v": 8})
    for s in DELTA:
        assert wide[s] == base[s]
    assert all(len(b) == 2 for b in base["k"].values())
    rec = band_record(wide, route, groups, tgt)
    attn_src = list(range(3, 32, 4))
    for t in tgt.slot("k").layers:
        assert sorted(rec[str(t)]) == attn_src and wide["k"][t] == wide["v"][t]
        assert wide["k"][t][:2] == base["k"][t]           # nearest first: the nu 2 band leads
    for t in tgt.slot("a").layers:
        assert rec[str(t)] == band_record(base, route, groups, tgt)[str(t)]
    assert reldepth_bands(src, tgt, route, groups, 2, None) == base
    with pytest.raises(ValueError, match="nu = 9 blocks"):
        reldepth_bands(src, tgt, route, groups, 2, {"k": 9, "v": 9})


def test_unknown_slots_rejected() -> None:
    src, tgt, route, groups = _layout()
    with pytest.raises(ValueError, match="nu_slot names slots"):
        reldepth_bands(src, tgt, route, groups, 2, {"kk": 8})
    with pytest.raises(ValueError, match="nu_slot names slots"):
        type_abs_depth_bands(src, tgt, route, groups, 2, {"h": 8})


def test_config_and_keys() -> None:
    p = load_pair(PAIR, maps=["sup1k_s1_tok", "sup1k_s1_tok_attnnu8"])
    s1, wide = p.maps["sup1k_s1_tok"].method, p.maps["sup1k_s1_tok_attnnu8"].method
    assert s1.stage1.nu_slot is None and dict(wide.stage1.nu_slot) == {"k": 8, "v": 8}
    assert wide.stage1.nu == s1.stage1.nu == 2 and h16(wide) != h16(s1)
    from dataclasses import replace
    assert replace(wide, stage1=replace(wide.stage1, nu_slot=None)) == s1
    assert _nu_tag(s1.stage1) == "nu2" and _nu_tag(wide.stage1) == "nu2+k8_v8"
    with pytest.raises(ConfigError, match="nu_slot"):
        replace(s1.stage1, nu_slot={"k": 0})
    with pytest.raises(ConfigError, match="nu_slot"):
        replace(s1.stage1, nu_slot={})
    assert ReldepthRidgeConfig is type(s1.stage1)
