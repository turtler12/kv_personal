"""``stage1.route``: a per target-slot source route override (:func:`kvt.models.base.routing`). On the Qwen3.5-4B ->
Qwen3.8-27B layout ``{k = ["h"], v = ["h"]}`` regresses the attention slots on the source DeltaNet feature h; the
DeltaNet slots' routes and bands are unchanged; unset is key-neutral (``sup1k_s1_tok``'s keys are unchanged)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kvt.config.keys import h16
from kvt.config.load import load_pair
from kvt.config.schema import ConfigError
from kvt.methods.reldepth_ridge import reldepth_bands
from kvt.models.base import CacheSpec, Slot, feature_groups, routing

PAIR = "qwen3.5-4b__qwen3.8-27b"
DELTA = ("q_pre", "k_pre", "v_pre", "a", "b")
OVERRIDE = {"k": ("h",), "v": ("h",)}


def _qwen35(layers: int, kv: int, hv: int, hidden: int) -> CacheSpec:
    attn = tuple(i for i in range(layers) if i % 4 == 3)
    delta = tuple(i for i in range(layers) if i % 4 != 3)
    return CacheSpec(layers, (Slot("k", kv * 256, kv, None, attn), Slot("v", kv * 256, kv, None, attn),
                              Slot("q_pre", 2048, 16, None, delta), Slot("k_pre", 2048, 16, None, delta),
                              Slot("v_pre", hv * 128, hv, None, delta), Slot("a", hv, hv, None, delta),
                              Slot("b", hv, hv, None, delta),
                              Slot("h", hidden, 1, None, delta, trainable=False, mapped=False)))


def test_override_routes_attention_from_h() -> None:
    src, tgt = _qwen35(32, 4, 32, 2560), _qwen35(64, 4, 48, 5120)
    base = routing("qwen3_5", "qwen3_5", src, tgt)
    new = routing("qwen3_5", "qwen3_5", src, tgt, OVERRIDE)
    assert base["k"] == ("k",) and base["v"] == ("v",)
    assert new["k"] == ("h",) and new["v"] == ("h",)
    assert all(new[s] == base[s] for s in DELTA)
    assert routing("qwen3_5", "qwen3_5", src, tgt, None) == base
    with pytest.raises(ValueError, match="stage1.route names"):
        routing("qwen3_5", "qwen3_5", src, tgt, {"kk": ("h",)})
    groups = feature_groups(new, src)
    assert [g.name for g in groups] == ["h"]          # nobody reads source k / v any more
    bands = reldepth_bands(src, tgt, new, groups, 2)
    ref = reldepth_bands(src, tgt, base, feature_groups(base, src), 2)
    for s in DELTA:
        assert bands[s] == ref[s]
    attn_src = list(range(3, 32, 4))
    for t in tgt.slot("k").layers:
        b = bands["k"][t]
        assert len(b) == 6 and bands["v"][t] == b
        # the same 2 source BLOCKS as s1's k band (source attention layer 4a+3 <-> h layers 4a, 4a+1, 4a+2)
        blocks = sorted({groups[0].layers[i] // 4 for i in b})
        assert blocks == sorted(attn_src[i] // 4 for i in ref["k"][t])


def test_config_and_keys() -> None:
    p = load_pair(PAIR, maps=["sup1k_s1_tok", "sup1k_s1_tok_attnh"])
    s1, new = p.maps["sup1k_s1_tok"].method, p.maps["sup1k_s1_tok_attnh"].method
    assert s1.stage1.route is None and dict(new.stage1.route) == OVERRIDE
    assert h16(new) != h16(s1)
    assert replace(new, stage1=replace(new.stage1, route=None)) == s1
    with pytest.raises(ConfigError, match="route"):
        replace(s1.stage1, route={})
    with pytest.raises(ConfigError, match="route"):
        replace(s1.stage1, route={"k": ()})


def test_run_keys() -> None:
    """s1 / natkv / s1 eval keys unchanged, attnh distinct (needs the stage-1 doc pins: skipped off the pod)."""
    from kvt.fit import config_context, fit_inputs

    ctx = config_context((PAIR,), ("sup1k_s1_tok", "sup1k_s1_tok_attnh"))
    try:
        s1 = fit_inputs(ctx, PAIR, "sup1k_s1_tok")
    except (FileNotFoundError, OSError, KeyError) as e:   # pragma: no cover - CPU VM without the doc cache
        pytest.skip(f"stage-1 docs unavailable: {e}")
    new = fit_inputs(ctx, PAIR, "sup1k_s1_tok_attnh")
    assert s1.run_key == "8c0caac26d6ecfb6" and s1.stats_key == "c2192dbc41db1a5c"
    assert new.run_key != s1.run_key and new.docs.sha == s1.docs.sha
    assert new.route["k"] == ("h",) and [g.name for g in new.groups] == ["h+tok"]
