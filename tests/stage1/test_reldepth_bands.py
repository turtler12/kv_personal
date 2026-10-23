"""reldepth_ridge bands (:func:`kvt.methods.reldepth_ridge.reldepth_bands`): every existing pair's cache layout (every
``configs/pairs`` pair, synthetic CacheSpecs of the pinned layer counts; GLM-5.3 with its 21-layer index slot) gets
exactly the bands and the band record of the rule before hybrid layer types (frozen copy below), at every nu; the
Qwen3.5 0.8B -> 4B layout gets type-matched bands with nu in blocks (attention nu layers, DeltaNet 3 nu)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from kvt.methods.reldepth_ridge import band_record, per_block, reldepth_bands
from kvt.methods.ridge import relative_depth_band
from kvt.models import registry
from kvt.models.base import CacheSpec, Slot, feature_groups, routing

PAIRS = sorted((d["source"], d["receiver"]) for d in (tomllib.loads(p.read_text()) for p in
                                                      (Path(__file__).resolve().parents[2] / "configs" / "pairs")
                                                      .glob("*.toml"))
               if registry.model_spec(d["receiver"]).adapter in ("gqa", "mla_dsa"))
"""The pairs of the pre-hybrid adapters (GQA, MLA)."""


def _spec(model: str) -> tuple[str, CacheSpec]:
    """(adapter kind, a synthetic CacheSpec with the model's slots on its pinned layers)."""
    s = registry.model_spec(model)
    n = int(s.geometry["layers"])
    every = tuple(range(n))
    if s.adapter == "gqa":
        return "gqa", CacheSpec(n, (Slot("k", 8, 2, None, every), Slot("v", 8, 2, None, every)))
    slots = [Slot("rope_k", 4, 1, None, every), Slot("latent", 8, 1, None, every)]
    if "index" in s.geometry:
        m = int(s.geometry["index_layers"])
        slots.append(Slot("index", 6, 1, None, tuple(round(i * (n - 1) / (m - 1)) for i in range(m)), trainable=False))
    return "mla_dsa", CacheSpec(n, tuple(slots))


def _old_bands(groups, tgt: CacheSpec, nu: int) -> dict[int, tuple[int, ...]]:  # noqa: ANN001
    """The rule before hybrid layer types (frozen): every target layer t reads relative_depth_band(t, S, T, nu),
    S = the (equal) source layer count of every feature group."""
    n_src = len(groups[0].layers)
    assert all(len(g.layers) == n_src for g in groups)
    return {t: relative_depth_band(t, n_src, tgt.n_layers, nu) for t in range(tgt.n_layers)}


def test_pairs_are_listed() -> None:
    assert len(PAIRS) >= 11 and ("glm4.7-flash", "glm5.3") in PAIRS and ("ernie-0.3b", "ernie-21b") in PAIRS
    assert ("ministral-3b", "mistral-128b") in PAIRS and ("qwen3-1.7b", "qwen3-8b") in PAIRS


@pytest.mark.parametrize(("source", "receiver"), PAIRS)
def test_existing_pairs_keep_their_bands(source: str, receiver: str) -> None:
    (sk, src), (tk, tgt) = _spec(source), _spec(receiver)
    route = routing(sk, tk, src, tgt)
    groups = feature_groups(route, src)
    for nu in range(1, src.n_layers + 1):
        old = _old_bands(groups, tgt, nu)
        new = reldepth_bands(src, tgt, route, groups, nu)
        assert set(new) == set(tgt.slot_names)
        for slot in tgt.slots:
            assert new[slot.name] == {t: old[t] for t in slot.layers}, (slot.name, nu)
        assert band_record(new, route, groups, tgt) == {str(t): list(old[t]) for t in range(tgt.n_layers)}


def _qwen35(layers: int, kv: int, hv: int, hidden: int) -> CacheSpec:
    attn = tuple(i for i in range(layers) if i % 4 == 3)
    delta = tuple(i for i in range(layers) if i % 4 != 3)
    return CacheSpec(layers, (Slot("k", kv * 256, kv, None, attn), Slot("v", kv * 256, kv, None, attn),
                              Slot("q_pre", 2048, 16, None, delta), Slot("k_pre", 2048, 16, None, delta),
                              Slot("v_pre", hv * 128, hv, None, delta), Slot("a", hv, hv, None, delta),
                              Slot("b", hv, hv, None, delta),
                              Slot("h", hidden, 1, None, delta, trainable=False, mapped=False)))


def test_qwen35_type_matched_bands() -> None:
    src, tgt = _qwen35(24, 2, 16, 1024), _qwen35(32, 4, 32, 2560)
    route = routing("qwen3_5", "qwen3_5", src, tgt)
    groups = feature_groups(route, src)
    assert per_block(src.slot("k").layers, 24) == 1 and per_block(src.slot("a").layers, 24) == 3
    assert per_block(tgt.slot("a").layers, 32) == 3 and per_block(tuple(range(36)), 36) == 1
    assert route == {"k": ("k",), "v": ("v",), **{s: ("h",) for s in ("q_pre", "k_pre", "v_pre", "a", "b")}}
    for nu in range(1, 7):
        bands = reldepth_bands(src, tgt, route, groups, nu)
        assert set(bands) == {s.name for s in tgt.mapped_slots}
        for slot in tgt.mapped_slots:
            grp = next(g for g in groups if route[slot.name][0] in g.slots)
            assert grp.layers == src.slot(slot.name).layers
            per = 1 if slot.name in ("k", "v") else 3
            for p, t in enumerate(slot.layers):
                c = p * (len(grp.layers) - 1) / (len(slot.layers) - 1)
                want = sorted(range(len(grp.layers)), key=lambda s: (abs(s - c), s))[: nu * per]
                assert bands[slot.name][t] == tuple(want)
        rec = band_record(bands, route, groups, tgt)
        assert sorted(rec, key=int) == [str(t) for t in range(32)]
    nu1 = band_record(reldepth_bands(src, tgt, route, groups, 1), route, groups, tgt)
    assert nu1["3"] == [3] and nu1["31"] == [23]              # first / last attention layers
    assert nu1["0"] == [0, 1, 2] and nu1["30"] == [22, 21, 20]  # first / last DeltaNet layers, nearest first
    with pytest.raises(ValueError, match="nu = 7 blocks"):
        reldepth_bands(src, tgt, route, groups, 7)


def test_hybrid_band_refusals() -> None:
    src = _qwen35(24, 2, 16, 1024)
    every = CacheSpec(24, tuple(Slot(s.name, s.width, s.heads, None, tuple(range(24)), mapped=s.mapped)
                                for s in src.slots))
    route = routing("qwen3_5", "qwen3_5", src, every)
    with pytest.raises(ValueError, match="no band rule"):
        reldepth_bands(src, every, route, feature_groups(route, src), 1)
    odd = CacheSpec(24, tuple(Slot(s.name, s.width, s.heads, None,
                                   s.layers if s.name in ("k", "v") else tuple(i for i in range(24) if i % 2),
                                   mapped=s.mapped)
                              for s in src.slots))
    route = routing("qwen3_5", "qwen3_5", src, odd)
    with pytest.raises(ValueError, match="per target block"):
        reldepth_bands(src, odd, route, feature_groups(route, src), 1)


def test_capture_chunk_counts_piecewise_slots_per_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    """A receiver whose slots the held-out pass consumes piece by piece (held=False) costs per chunk token, not per
    doc token: a 32k doc whose whole-doc slots exceed the budget still runs in large pieces, not stride-sized ones."""
    from types import SimpleNamespace

    import kvt.stats.capture as cap

    def fake(kv: int, act: int, cache: int) -> SimpleNamespace:
        return SimpleNamespace(capture_bytes=lambda: (kv, act), cache_bytes=lambda t: cache, layer_devices=("cpu",),
                               prefill_chunk=None)

    monkeypatch.setattr(cap, "available_bytes", lambda d: 60 * 2**30)
    monkeypatch.setattr(cap, "plan_of", lambda a: None)
    src, tgt = fake(30_000, 50_000, 2**30), fake(1_500_000, 200_000, 4 * 2**30)
    whole = cap.capture_chunk([src, tgt], (1, 32768), 1)                     # receiver slots for all 32768 rows
    piece = cap.capture_chunk([src, tgt], (1, 32768), 1, held=[True, False])
    assert whole == 1 and piece >= 32768 // 2
    assert cap.capture_chunk([src, tgt], (1, 4096), 1) == 4096             # fits whole: unchanged default
