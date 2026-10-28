"""Layout-only GQA receivers and the ``gqa`` vLLM cache plugin (CPU): a weightless Qwen3 packs a mapped prefix into the
same cache rows as the full-weight receiver; the plugin's file fills vLLM-shaped caches (TP 2, each rank its own kv
heads) and dumps them back unchanged."""

from __future__ import annotations

import types

import pytest
import torch

from kvt.evals.arms import MappedPrefix
from kvt.maps import bridge
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.models.gqa import GqaAdapter, GqaLayout
from kvt_vllm import arch
from kvt_vllm import gqa as G
from kvt_vllm import layout as L
from tests.models_gqa.conftest import CPU


def scaled_map(a: GqaAdapter, scale: float = 0.9) -> SlotMap:
    """A non-trivial same-layer map of ``a`` onto itself."""
    g = torch.Generator().manual_seed(0)
    layers = [SlotLayerMap(target_layer=t, target_slot=s.name, inputs=((t, s.name),), heads=s.heads,
                           W=scale * torch.eye(s.width) + 0.01 * torch.randn(s.width, s.width, generator=g),
                           x_mean=None, y_mean=None)
              for s in a.cache.slots for t in s.layers]
    ident = a.spec.identity()
    return SlotMap(source=ident, receiver=ident, n_target_layers=a.cache.n_layers, layers=tuple(layers), meta={})


def _build(source, receiver, slot_map, ids, head, chunk):  # noqa: ANN001, ANN202
    p = MappedPrefix(key="k", ids=tuple(ids), source=source, slot_map=slot_map, map_dtype="fp32", head=tuple(head))
    with torch.inference_mode():
        return p.build(receiver, chunk)


@pytest.fixture(scope="module")
def qwen3(tiny):  # noqa: ANN001, ANN201
    fx = tiny("qwen3")
    return fx, GqaAdapter.load(fx.spec, CPU)


@pytest.mark.parametrize("chunk", [None, 6])
def test_layout_only_packs_like_the_full_receiver(qwen3, chunk) -> None:  # noqa: ANN001
    fx, full = qwen3
    light = GqaAdapter.layout_only(fx.spec)
    assert isinstance(light, GqaLayout) and light.weightless and light.model is None and light.tp is None
    assert light.cache == full.cache and light.dtype == full.dtype == torch.bfloat16
    assert light.capture_bytes() == full.capture_bytes()
    ids = torch.randint(4, 60, (23,), generator=torch.Generator().manual_seed(1)).tolist()
    head = ids[:3]
    sm = scaled_map(full)
    bridge.save_head_slots(full, head)
    ref = full.cache_rows(_build(full, full, sm, ids, head, chunk), len(ids))
    got = light.cache_rows(_build(full, light, sm, ids, head, chunk), len(ids))
    assert ref.keys() == got.keys() == {"k", "v"}
    for name in ref:
        for x, y in zip(ref[name], got[name], strict=True):
            assert x.shape == (2, len(ids), 16) and x.dtype == y.dtype and torch.equal(x, y)
    with pytest.raises(RuntimeError, match="no weights"):
        light.prefill(torch.tensor([ids]))


def test_layout_only_refuses_a_key_norm_after_rope(qwen3, monkeypatch) -> None:  # noqa: ANN001
    from dataclasses import replace

    from kvt.models import gqa

    monkeypatch.setitem(gqa.FAMILIES, "qwen3", replace(gqa.FAMILIES["qwen3"], norm_after_rope=True))
    with pytest.raises(ValueError, match="after RoPE"):
        GqaAdapter.layout_only(qwen3[0].spec)


def _vllm_caches(n_layers: int, local: int, d: int) -> dict[str, torch.Tensor]:
    """One rank's per-layer caches, logically [blocks, local kv heads, block size, K | V]."""
    return {f"model.layers.{i}.self_attn.attn": torch.zeros(7, local, 4, 2 * d, dtype=torch.bfloat16)
            for i in range(n_layers)}


def test_gqa_plugin_fills_and_dumps_vllm_caches(qwen3, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    fx, full = qwen3
    ids = torch.randint(4, 60, (1, 10), generator=torch.Generator().manual_seed(3))
    rows = full.cache_rows(full.prefill(ids).cache, 10)
    plug = arch.for_kind("gqa")
    assert plug is not None and arch.for_model_type("qwen3").name == arch.for_model_type("hy_v3").name == "gqa"
    path = tmp_path / "f.safetensors"
    assert plug.save(path, rows, extra={"prefix": "k"}) == path.stat().st_size
    assert G.GqaFile(path).meta.n_ctx == 10
    with open(path, "rb") as f:   # file_bytes = the file without its safetensors header
        assert plug.file_bytes(full, 10) == path.stat().st_size - 8 - int.from_bytes(f.read(8), "little")
    cfg = types.SimpleNamespace(num_hidden_layers=3, num_key_value_heads=2, head_dim=16, hidden_size=64,
                                num_attention_heads=4)
    with pytest.raises(ValueError, match="bf16"):
        plug.cache(cfg, "fp8")
    slots = L.slots_for([5, 2, 0], 4, 0, 10)
    dumped = []
    for rank in (0, 1):   # TP 2: one kv head per rank
        monkeypatch.setattr(G, "tp_rank_world", lambda r=rank: (r, 2))
        lay = plug.cache(cfg, "bfloat16")
        caches = _vllm_caches(3, 1, 16)
        lay.register(caches, {n: 0 for n in caches})
        assert lay.heads == slice(rank, rank + 1)
        lay.fill(caches, str(path), 0, 10, [slots])
        kv = caches["model.layers.1.self_attn.attn"]
        assert torch.equal(kv[2, 0, 2, :16], rows["k"][1][rank, 6])     # position 6: block id 2, offset 2
        assert torch.equal(kv[2, 0, 2, 16:], rows["v"][1][rank, 6])
        out = tmp_path / "d.safetensors"
        lay.dump(caches, str(out), [slots])
        dumped.append(G.GqaFile(f"{out}.tp{rank}"))
        assert dumped[-1].meta.head0 == rank
        with pytest.raises(ValueError, match="TP 2"):
            lay.register(_vllm_caches(3, 2, 16), {n: 0 for n in caches})
    for i in range(3):
        k = torch.cat([f.kv(i, slice(None), 0, 10)[0] for f in dumped])
        v = torch.cat([f.kv(i, slice(None), 0, 10)[1] for f in dumped])
        assert torch.equal(k, rows["k"][i]) and torch.equal(v, rows["v"][i])
    with pytest.raises(ValueError, match="cache layers"):
        lay.register({"model.layers.0.self_attn.attn": torch.zeros(1)}, {"model.layers.0.self_attn.attn": 0})

