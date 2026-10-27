"""Layout-only receivers (CPU): a mapped prefix packed by a weightless receiver (config + slot geometry + RoPE codecs,
head rows from the head store) writes the same cache tensors as the full-weight receiver, on the fake MLA adapter
and on a tiny GLM-5.3 (where it also equals the old ``export_cache`` file byte for byte)."""

from __future__ import annotations

import pytest
import torch
from mla_helpers import load, tiny

from kvt.evals.arms import MappedPrefix
from kvt.gen.vllm_slots import cache_tensors
from kvt.maps import bridge
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.models.mla_dsa import MlaDsaAdapter, index_layers
from kvt_vllm import arch
from kvt_vllm import layout as L
from tests.fakes.fake_adapter import FakeConfig, FakeMlaAdapter, fake_spec


@pytest.fixture(autouse=True)
def roots(tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))


def scaled_map(a, scale: float = 0.9) -> SlotMap:  # noqa: ANN001
    """A non-trivial same-layer map (every slot, index included) of ``a`` onto itself."""
    g = torch.Generator().manual_seed(0)
    layers = [SlotLayerMap(target_layer=t, target_slot=s.name, inputs=((t, s.name),), heads=s.heads,
                           W=scale * torch.eye(s.width) + 0.01 * torch.randn(s.width, s.width, generator=g),
                           x_mean=None, y_mean=None)
              for s in a.cache.slots for t in s.layers]
    ident = a.spec.identity()
    return SlotMap(source=ident, receiver=ident, n_target_layers=a.cache.n_layers, layers=tuple(layers), meta={})


def _rows_equal(a, b) -> None:  # noqa: ANN001
    assert a.keys() == b.keys()
    for k in a:
        for i, (x, y) in enumerate(zip(a[k], b[k], strict=True)):
            assert (x is None) == (y is None), (k, i)
            if x is not None:
                assert x.dtype == y.dtype and torch.equal(x, y), (k, i)


def _files_equal(p, q) -> None:  # noqa: ANN001
    from safetensors import safe_open

    with safe_open(str(p), "pt") as f, safe_open(str(q), "pt") as g:
        assert set(f.keys()) == set(g.keys()) and f.metadata() == g.metadata()
        for k in f.keys():
            assert torch.equal(f.get_tensor(k), g.get_tensor(k)), k


def _build(source, receiver, slot_map, ids, head, chunk):  # noqa: ANN001, ANN202
    p = MappedPrefix(key="k", ids=tuple(ids), source=source, slot_map=slot_map, map_dtype="fp32", head=tuple(head))
    with torch.inference_mode():
        return p.build(receiver, chunk)


@pytest.mark.parametrize("chunk", [None, 4])
def test_fake_layout_only_packs_like_the_full_receiver(tmp_path, chunk) -> None:  # noqa: ANN001
    spec = fake_spec(FakeConfig(family="mla_dsa"))
    full = FakeMlaAdapter.build(FakeConfig(family="mla_dsa"))
    light = FakeMlaAdapter.layout_only(spec)
    assert light.weightless and light.model is None
    ids = torch.randint(4, 60, (19,), generator=torch.Generator().manual_seed(1)).tolist()
    head = ids[:3]
    sm = scaled_map(full)
    with pytest.raises(FileNotFoundError, match="kvt.gen.vllm heads"):
        _build(full, light, sm, ids, head, chunk)
    bridge.save_head_slots(full, head)
    ref = full.cache_rows(_build(full, full, sm, ids, head, chunk), len(ids))
    got = light.cache_rows(_build(full, light, sm, ids, head, chunk), len(ids))
    _rows_equal(ref, got)
    plug = arch.for_kind(light.kind)
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    plug.save(a, ref, extra={"prefix": "k"})
    plug.save(b, got, extra={"prefix": "k"})
    _files_equal(a, b)
    f = L.KvFile(a)
    assert f.meta.n_ctx == len(ids) and f.meta.index_layers == full.cache.slot("index").layers


@pytest.fixture(scope="module")
def glm(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    return tiny("glm_moe_dsa", tmp_path_factory.mktemp("tiny"))


def test_glm_layout_only_writes_the_export_file(glm, tmp_path) -> None:  # noqa: ANN001
    full = load(glm)
    light = MlaDsaAdapter.layout_only(glm.spec)
    assert light.weightless and light.model is None and light.dtype == full.dtype == torch.bfloat16
    assert light.cache == full.cache and light.tp is None
    ids = [*glm.start_ids, *torch.randint(16, 97, (21,), generator=torch.Generator().manual_seed(2)).tolist()]
    head = list(glm.start_ids)
    sm = scaled_map(full)
    bridge.save_head_slots(full, head)
    for chunk in (None, 6):
        cache_full = _build(full, full, sm, ids, head, chunk)
        cache_light = _build(full, light, sm, ids, head, chunk)
        ref, got = full.cache_rows(cache_full, len(ids)), light.cache_rows(cache_light, len(ids))
        _rows_equal(ref, got)
        plug = arch.for_kind("mla_dsa")
        assert "glm_moe_dsa" in plug.model_types and arch.for_model_type("glm_moe_dsa").name == "mla_dsa"
        a, b = tmp_path / f"new{chunk}.safetensors", tmp_path / f"old{chunk}.safetensors"
        plug.save(a, got, extra={"prefix": "k"})
        from kvt.gen.vllm_slots import export_cache

        layers = index_layers(full.model.config)
        export_cache(cache_full, b, length=len(ids), index_layers=layers, rope=full.cache.slot("rope_k").width,
                     extra={"prefix": "k"})
        _files_equal(a, b)                       # the generic plugin writes the old export path's file
        lat, kpe, ix = cache_tensors(cache_light, len(ids), layers, full.cache.slot("rope_k").width)
        assert torch.equal(L.KvFile(a).mla(3, 0, len(ids))[0], lat[3])


def test_layout_only_receiver_never_runs_a_forward(glm) -> None:  # noqa: ANN001
    light = MlaDsaAdapter.layout_only(glm.spec)
    with pytest.raises(RuntimeError, match="no weights"):
        light.prefill(torch.tensor([[1, 2, 3]]))
