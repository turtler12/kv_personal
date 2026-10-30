"""Joint stage 2 on new attention-slot capacity (toy GQA pair): context-tapped stage-1 maps as the frozen base and a
per-slot adapter override (``stage2.adapter_overrides``, e.g. a wide MLP on k only).

* the trainable map starts at the tapped base; fold / save / load round trip keeps ``proj``; chunked == unchunked;
* kl_distill trains it (held-out KL falls) and the folded map applies through the eval paths with taps;
* key neutrality: unset knobs serialise as before; the existing recipes' keys equal golden_keys.json; the new recipes
  load and the tapped stage-2 recipes share their stage-1 config with the stage-1-only tap recipes.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from kvt.config.keys import plain
from kvt.config.schema import AdapterOverride, ConfigError, MlpAdapter
from kvt.maps import bridge, taps
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.maps.trainable import TrainableMap
from kvt.methods.kl_distill import KLDistill
from kvt.methods.reldepth_ridge import with_tap_inputs
from kvt.train.parallel import sliced_parts
from tests.stage2.conftest import adapter_cfg, distill_cfg, make_ctx, toy_examples, toy_map, toy_pair

LAGS = (1, 2)
WIDE = MlpAdapter(hidden=12, activation="gelu_erf", init_std=0.05, train_means=False)
DEEP = MlpAdapter(hidden=6, activation="gelu_erf", init_std=0.05, train_means=False, depth=2)


def tap(lm: SlotLayerMap, rank: int, g: torch.Generator) -> SlotLayerMap:
    """``lm`` reading its inputs at ``LAGS`` too, each tap block projected onto ``rank`` random directions."""
    d_x, extra = lm.d_in, len(LAGS) * rank
    W = torch.cat([lm.W, torch.randn(extra, lm.d_out, generator=g) * (0.5 / rank ** 0.5)])
    xm = None if lm.x_mean is None else torch.cat([lm.x_mean, torch.randn(lm.x_mean.shape[0], extra, generator=g) * 0.1],
                                                  -1)
    return with_tap_inputs(replace(lm, W=W, x_mean=xm), LAGS, torch.randn(d_x, rank, generator=g) / d_x ** 0.5)


def tapped_pair(slots: tuple[str, ...] = ("k",), rank: int = 3):  # noqa: ANN201
    """A toy pair whose map taps ``slots`` (source switched on) and that map."""
    src, tgt = toy_pair("gqa")
    g = torch.Generator().manual_seed(5)
    base = toy_map(src, tgt)
    m = replace(base, layers=tuple(tap(lm, rank, g) if lm.target_slot in slots else lm for lm in base.layers))
    taps.enable(src, *taps.of_map(m))
    return src, tgt, m


def _x(src, n: int = 9, seed: int = 0):  # noqa: ANN001, ANN202
    ids = torch.randint(4, 61, (1, n), generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        return bridge.source_slots(src, ids)


def _close(a, b, tol: float = 1e-4) -> None:  # noqa: ANN001
    for slot in b:
        for x, y in zip(a[slot], b[slot], strict=True):
            assert (x is None) == (y is None)
            if x is not None:
                assert float((x.float() - y.float()).abs().max()) <= tol * max(1.0, float(y.abs().max())), slot


@pytest.mark.parametrize(("adapter", "override"), [("lowrank", None), ("lowrank", WIDE), ("mlp", None),
                                                    ("lowrank", DEEP), ("full", WIDE)])
def test_starts_at_base_and_fold_round_trip(adapter: str, override: MlpAdapter | None, tmp_path: Path) -> None:
    src, tgt, base = tapped_pair()
    assert taps.of_map(base) == (LAGS, frozenset({"k"}))
    ov = {} if override is None else {"k": override}
    tm = TrainableMap(base, adapter_cfg(adapter), ("k", "v"), overrides=ov)
    x = _x(src)
    with torch.no_grad():
        _close(tm(x), base.apply(x, dtype=torch.float32))                       # the untrained adapter is the base
        g = torch.Generator().manual_seed(1)
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.1)
        want = tm(x)
    folded = tm.fold()
    _close(folded.apply(x, dtype=torch.float32), want)
    folded.save(tmp_path / "m.safetensors")
    back = SlotMap.load(tmp_path / "m.safetensors")
    assert back.digest() == folded.digest() != base.digest()
    _close(back.apply(x, dtype=torch.float32), want)
    for lm in back.layers:
        b = base.layer(lm.target_layer, lm.target_slot)
        assert lm.inputs == b.inputs and (lm.proj is None) == (b.proj is None)
        if lm.proj is not None:
            assert torch.equal(lm.proj, b.proj)                                  # proj frozen
        cfg = tm.cfgs[lm.target_slot]
        assert (lm.mlp is not None) == (cfg.kind == "mlp")
        if lm.mlp is not None:
            assert lm.mlp.hidden == cfg.hidden and lm.mlp.depth == cfg.depth
    # chunked application (map rows in pieces, as stage 2 / evals do) == one application, trainable and folded
    with torch.no_grad():
        _close(bridge.map_chunked(x, tm, map_dtype=None, chunk=4), want, tol=1e-5)
    _close(bridge.map_chunked(x, back, map_dtype=torch.float32, chunk=4), back.apply(x, dtype=torch.float32), tol=1e-5)
    # the streamed eval build (source in 4-token ranges, taps carried over) == the one-prefill build
    ids = torch.randint(4, 61, (1, 11), generator=torch.Generator().manual_seed(2))
    whole = tgt.to_slots(bridge.mapped_prefix(src, tgt, back, ids, map_dtype=torch.float32))
    streamed = tgt.to_slots(bridge.mapped_prefix(src, tgt, back, ids, map_dtype=torch.float32, source_chunk=4))
    _close(streamed, whole, tol=1e-5)


def test_gradients_reach_every_adapter_and_parts_are_classified() -> None:
    src, _tgt, base = tapped_pair()
    tm = TrainableMap(base, adapter_cfg("lowrank"), ("k", "v"), overrides={"k": DEEP})
    assert {n.split("__")[2] for n in tm.state_dict() if "__k__" in n} == {"U", "b1", "M", "b2", "V"}
    assert {n.split("__")[2] for n in tm.state_dict() if "__v__" in n} == {"A", "B"}
    assert sliced_parts(tm) == {"B", "V", "y_mean"}
    out = tm(_x(src))
    sum(t.square().sum() for per in out.values() for t in per if t is not None).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for n, p in tm.named_parameters()
               if n.endswith(("__B", "__V")))
    with pytest.raises(ValueError, match="not trainable slots"):
        TrainableMap(base, adapter_cfg("lowrank"), ("v",), overrides={"k": WIDE})


@pytest.mark.parametrize("slots", [("k",), ("k", "v")])
def test_kl_distill_trains_tapped_and_overridden_maps(slots: tuple[str, ...], tmp_path: Path) -> None:
    src, tgt, base = tapped_pair(slots)
    train, held = toy_examples(6, seed=11), toy_examples(3, seed=12, tag="h")
    cfg = replace(distill_cfg(steps=6, rule="early_stop", patience=3, lr=5e-2),
                  adapter_overrides=AdapterOverride(slots=("k",), adapter=WIDE))
    out, rec = KLDistill().train(cfg, base, make_ctx(src, tgt, train, held, root=tmp_path))
    curve = dict(rec["curve"])
    assert rec["best_step"] > 0 and curve[rec["best_step"]] < curve[0]        # training lowers the held-out KL
    for lm in out.layers:
        b = base.layer(lm.target_layer, lm.target_slot)
        assert lm.taps == b.taps and (lm.mlp is not None) == (lm.target_slot == "k")
        if lm.proj is not None:
            assert torch.equal(lm.proj, b.proj)
    out.save(tmp_path / "out.safetensors")
    back = SlotMap.load(tmp_path / "out.safetensors")
    assert taps.of_map(back) == taps.of_map(base)
    ids = torch.tensor([list(held[0].prefix)])
    whole = tgt.to_slots(bridge.mapped_prefix(src, tgt, back, ids, map_dtype=torch.float32))
    streamed = tgt.to_slots(bridge.mapped_prefix(src, tgt, back, ids, map_dtype=torch.float32, source_chunk=3))
    _close(streamed, whole, tol=1e-5)
    with pytest.raises(ValueError, match="adapter_overrides slots"):
        KLDistill().train(replace(cfg, adapter_overrides=AdapterOverride(slots=("q",), adapter=WIDE)), base,
                          make_ctx(src, tgt, train, held, root=tmp_path / "bad"))


# ------------------------------------------------------------------------------------------------- keys / recipes
QWEN, GEMMA = "qwen3.5-4b__qwen3.8-27b", "gemma-4-e4b__gemma-4-31b"
NEW = {QWEN: ("sup1k_s2_tok", ["sup1k_s2_tok_ctx124_r512", "sup1k_s2_tok_mlpattn", "sup1k_s2_tok_ctx124_r512_mlpattn"],
              "sup1k_s1_tok_ctx124_r512", ("k", "v")),
       GEMMA: ("sup1k_tad_nu4_p128_tok", ["sup1k_tad_nu4_p128_tok_ctx124_r512", "sup1k_tad_nu4_p128_tok_mlpkg",
                                          "sup1k_tad_nu4_p128_tok_ctx124_r512_mlpkg"],
               "sup1k_s1_tad_nu4_tok_ctx124_r512", ("k_g",))}


def test_unset_knobs_are_key_neutral() -> None:
    cfg = distill_cfg(adapter="mlp")
    assert "adapter_overrides" not in plain(cfg) and "depth" not in plain(cfg)["adapter"]   # type: ignore[index]
    assert plain(DEEP)["depth"] == 2 and "depth" not in plain(WIDE)                      # type: ignore[index]
    on = plain(replace(cfg, adapter_overrides=AdapterOverride(slots=("k",), adapter=WIDE)))
    assert on["adapter_overrides"] == {"slots": ["k"], "adapter": plain(WIDE)}          # type: ignore[index]
    for bad in ((), ("k", "k"), ("",)):
        with pytest.raises(ConfigError, match="slots"):
            AdapterOverride(slots=bad, adapter=WIDE)
    with pytest.raises(ConfigError, match="depth"):
        MlpAdapter(hidden=4, activation="gelu_erf", init_std=0.1, train_means=False, depth=3)


def test_existing_keys_match_golden_and_new_recipes_load() -> None:
    from kvt.config.load import load_globals, load_models, load_pair
    from tests.config.test_golden_keys import GOLDEN, _maps

    golden = json.loads(GOLDEN.read_text())["maps"]
    rules, models = load_globals(), load_models()
    for pair, (base, new, s1_only, slots) in NEW.items():
        old = sorted(k for k, v in golden[pair].items() if isinstance(v, dict))
        assert base in old
        got = json.loads(json.dumps(_maps(pair, old, models, rules)))
        assert got == {k: golden[pair][k] for k in old}, pair                   # every golden recipe of the pair
        p = load_pair(pair, maps=[base, s1_only, *new])
        keys = json.loads(json.dumps(_maps(pair, new, models, rules)))
        assert len({v["run_key"] for v in keys.values()} | {golden[pair][base]["run_key"]}) == 4
        b2 = p.maps[base].method.stage2
        for name in new:
            m = p.maps[name].method
            assert plain(m.stage2.data) == plain(b2.data) and plain(m.stage2.optim) == plain(b2.optim)
            assert plain(m.stage2.stop) == plain(b2.stop) and plain(m.stage2.adapter) == plain(b2.adapter)
            ov = m.stage2.adapter_overrides
            assert (ov is not None) == name.endswith(("mlpattn", "mlpkg"))
            if ov is not None:
                assert ov.slots == slots and ov.adapter.kind == "mlp" and ov.adapter.hidden == 2048
            tapped = "ctx124" in name
            assert plain(m.stage1) == plain((p.maps[s1_only] if tapped else p.maps[base]).method.stage1)
