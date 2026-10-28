"""Layout-only Qwen3.5 receivers and the ``qwen3_5`` vLLM cache plugin (CPU, torch reference kernels): a weightless
tiny Qwen3.5 packs a mapped prefix into the same cache rows as the full-weight bf16 receiver (chunked and one-shot);
the plugin's file fills vLLM-shaped caches and state pages (TP 1 / 2, both conv layouts) and dumps them back
unchanged."""

from __future__ import annotations

import argparse
import json
import types
from pathlib import Path

import pytest
import torch

from kvt.evals.arms import MappedPrefix
from kvt.maps import bridge
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.models import gated_delta
from kvt.models.base import Placement
from kvt.models.qwen3_5 import Qwen35Adapter, Qwen35Layout
from kvt_vllm import arch
from kvt_vllm import gdn as G
from kvt_vllm import layout as L
from tests.models_qwen35 import q35_tiny

N = 14   # prefix positions


@pytest.fixture(scope="module")
def cpu_kernels():  # noqa: ANN201
    """transformers' torch conv / gated delta rule on CPU (the venv's causal_conv1d / fla kernels are CUDA only)."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    mp = pytest.MonkeyPatch()
    for name in ("causal_conv1d_fn", "causal_conv1d_update"):
        mp.setattr(M, name, gated_delta.reference(getattr(M, name)))
    mp.setattr(q35_tiny, "device", lambda: "cpu")
    with gated_delta.kernel("reference"):
        yield
    mp.undo()


@pytest.fixture(scope="module")
def full(cpu_kernels, tmp_path_factory) -> Qwen35Adapter:  # noqa: ANN001
    """The tiny Qwen3.5 saved as a checkpoint and loaded as the real receivers are (bf16, from_pretrained)."""
    a = q35_tiny.tiny_adapter(tmp_path_factory.mktemp("q35"))
    a.model.save_pretrained(str(a.spec.hf_id))
    return Qwen35Adapter.load(a.spec, Placement(("cpu",)))


def scaled_map(a: Qwen35Adapter, scale: float = 0.9) -> SlotMap:
    """A non-trivial same-layer map of ``a``'s mapped slots onto themselves."""
    g = torch.Generator().manual_seed(0)
    layers = [SlotLayerMap(target_layer=t, target_slot=s.name, inputs=((t, s.name),), heads=s.heads,
                           W=scale * torch.eye(s.width) + 0.01 * torch.randn(s.width, s.width, generator=g),
                           x_mean=None, y_mean=None)
              for s in a.cache.mapped_slots for t in s.layers]
    ident = a.spec.identity()
    return SlotMap(source=ident, receiver=ident, n_target_layers=a.cache.n_layers, layers=tuple(layers), meta={})


def _ids(seed: int, n: int = N) -> list[int]:
    return torch.randint(16, 90, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def _build(source, receiver, slot_map, ids, head, chunk):  # noqa: ANN001, ANN202
    p = MappedPrefix(key="k", ids=tuple(ids), source=source, slot_map=slot_map, map_dtype="fp32", head=tuple(head))
    with torch.inference_mode():
        return p.build(receiver, chunk)


@pytest.mark.parametrize("chunk", [None, 1])
def test_layout_only_packs_like_the_full_receiver(full, chunk) -> None:  # noqa: ANN001
    light = Qwen35Adapter.layout_only(full.spec)
    assert isinstance(light, Qwen35Layout) and light.weightless and light.tp is None and light.layout_folds
    assert light.cache == full.cache and light.dtype == full.dtype == torch.bfloat16
    assert light.capture_bytes() == full.capture_bytes() and light.prefill_chunk == full.prefill_chunk
    ids, sm = _ids(1), scaled_map(full)
    head = ids[:3]
    bridge.save_head_slots(full, head)
    if chunk is not None:   # several source ranges: the streamed build (from_slot_stream)
        p = MappedPrefix(key="k", ids=tuple(ids), source=full, slot_map=sm, map_dtype="fp32", head=tuple(head))
        assert p.build_range(light, chunk) < len(ids)
    ref = full.cache_rows(_build(full, full, sm, ids, head, chunk), len(ids))
    got = light.cache_rows(_build(full, light, sm, ids, head, chunk), len(ids))
    assert ref.keys() == got.keys() == {"k", "v", "conv", "ssm"}
    for name in ref:
        live = [i for i, x in enumerate(ref[name]) if x is not None]
        assert live == [i for i, x in enumerate(got[name]) if x is not None]
        assert live == list(full.attn_layers if name in ("k", "v") else full.delta_layers)
        for i in live:
            x, y = ref[name][i], got[name][i]
            assert x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y), (name, i)
    assert got["ssm"][0].dtype == torch.float32 and got["conv"][0].shape == (2 * 2 * 16 + 4 * 16, 3)
    assert light.prefix_bytes(len(ids)) == sum(x.numel() * x.element_size() for per in got.values() for x in per
                                               if x is not None)
    with pytest.raises(RuntimeError, match="no weights"):
        light.prefill(torch.tensor([ids]))


def test_cache_rows_are_the_last_conv_columns_and_s(full) -> None:  # noqa: ANN001
    ids = torch.tensor([_ids(2)])
    with torch.no_grad():
        cache = full.prefill(ids).cache
    rows = full.cache_rows(cache, N)
    rec = full._inputs(cache)
    for i in full.delta_layers:
        qkv = rec.get("in_proj_qkv", i)[0]                       # [T, conv dim] pre-conv inputs
        assert torch.equal(rows["conv"][i], qkv[-3:].t())        # the last kernel - 1 columns, oldest first
        assert torch.equal(rows["ssm"][i], cache.layers[i].recurrent_states[0][0])
    for i in full.attn_layers:
        assert torch.equal(rows["k"][i], cache.layers[i].keys[0])
    with pytest.raises(ValueError, match="positions"):
        full.cache_rows(cache, N - 1)


def _specs(geo: G.Geometry, world: int, layout: str, block: int, *,  # noqa: ANN202
           ssm: torch.dtype = torch.float32, mode: str = "none"):
    conv = (geo.kernel - 1, geo.conv_dim // world) if layout == "SD" else (geo.conv_dim // world, geo.kernel - 1)
    return types.SimpleNamespace(shapes=(conv, (geo.v_heads // world, geo.dv, geo.dk)), dtypes=(torch.bfloat16, ssm),
                                 block_size=block, mamba_cache_mode=mode, num_speculative_blocks=0)


def _vllm_caches(geo: G.Geometry, world: int, spec, blocks: int = 7, bs: int = 4):  # noqa: ANN001, ANN202
    """One rank's caches: attention [blocks, local kv heads, bs, K | V] bf16; DeltaNet raw int8 state pages
    [blocks, 1, 1, bytes] with a padded page stride (as vLLM's hybrid page alignment leaves them)."""
    out: dict[str, torch.Tensor] = {}
    for i in geo.attn:
        out[f"model.language_model.layers.{i}.self_attn.attn"] = torch.zeros(
            blocks, max(1, geo.n_kv // world), bs, 2 * geo.head_dim, dtype=torch.bfloat16)
    content = sum(torch.Size(s).numel() * torch.empty((), dtype=d).element_size()
                  for s, d in zip(spec.shapes, spec.dtypes, strict=True))
    page = content + 64
    for i in geo.delta:
        raw = torch.zeros(blocks * page, dtype=torch.int8)
        out[f"model.language_model.layers.{i}.linear_attn"] = raw.as_strided((blocks, 1, 1, content), (page, 1, 1, 1))
    return out


@pytest.mark.parametrize("layout", ["SD", "DS"])
def test_gdn_plugin_fills_and_dumps_vllm_caches(full, tmp_path, monkeypatch, layout) -> None:  # noqa: ANN001
    ids = torch.tensor([_ids(3, 10)])
    with torch.no_grad():
        rows = full.cache_rows(full.prefill(ids).cache, 10)
    plug = arch.for_kind("qwen3_5")
    assert plug.name == arch.for_model_type("qwen3_5").name == arch.for_model_type("qwen3_5_text").name == "qwen3_5"
    path = tmp_path / "f.safetensors"
    assert plug.save(path, rows, extra={"prefix": "k"}) == path.stat().st_size
    f = G.GdnFile(path)
    geo = G.Geometry.of(full.model.config)
    assert f.geo == geo and f.n_ctx == 10
    with pytest.raises(ValueError, match="bf16"):
        plug.cache(full.model.config, "fp8")
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", layout)
    attn_slots, state_block, msize = L.slots_for([5, 2, 0], 4, 0, 10), 3, 64
    slots = [attn_slots, L.slots_for([state_block], msize, 0, 10)]
    dumped = []
    for rank in (0, 1):   # TP 2: one kv head, half the key / value heads per rank
        monkeypatch.setattr(G, "tp_rank_world", lambda r=rank: (r, 2))
        lay = plug.cache(full.model.config, "bfloat16")
        assert lay.layout == layout
        spec = _specs(geo, 2, layout, msize)
        caches = _vllm_caches(geo, 2, spec)
        group_of = {n: int("linear_attn" in n) for n in caches}
        specs = {n: spec for n in caches if "linear_attn" in n}
        with pytest.raises(ValueError, match="bind"):
            lay.register(caches, group_of)
        lay.bind(specs, {})
        lay.register(caches, group_of)
        assert lay.share.kv_heads == slice(rank, rank + 1) and lay.share.v_heads == slice(2 * rank, 2 * rank + 2)
        lay.fill(caches, str(path), 0, 10, slots)
        kv = caches["model.language_model.layers.3.self_attn.attn"]
        assert torch.equal(kv[2, 0, 2, :32], rows["k"][3][rank, 6])     # position 6: block id 2, offset 2
        conv, ssm = lay.states["model.language_model.layers.1.linear_attn"]
        q = rows["conv"][1][rank * 16:(rank + 1) * 16]                    # this rank's query channels
        assert torch.equal(conv[state_block][:, :16] if layout == "SD" else conv[state_block][:16].t(), q.t())
        assert torch.equal(ssm[state_block], rows["ssm"][1][2 * rank:2 * rank + 2].transpose(-1, -2))
        assert not conv[0].any() and not ssm[0].any()                    # other blocks untouched
        out = tmp_path / "d.safetensors"
        lay.dump(caches, str(out), slots)
        dumped.append(G.GdnFile(f"{out}.tp{rank}"))
        assert (dumped[-1].rank, dumped[-1].world) == (rank, 2)
        bound = {n: types.SimpleNamespace(kv_cache=tuple(t.clone() for t in lay.states[n])) for n in specs}
        lay.bind(specs, bound)
        with pytest.raises(ValueError, match="bound kv_cache"):
            lay.register(caches, group_of)
    for i in geo.attn:
        k = torch.cat([f.kv(i, slice(None), 0, 10)[0] for f in dumped])
        v = torch.cat([f.kv(i, slice(None), 0, 10)[1] for f in dumped])
        assert torch.equal(k, rows["k"][i]) and torch.equal(v, rows["v"][i])
    kd = geo.key_dim // 2
    for i in geo.delta:
        parts = [f.conv(i) for f in dumped]
        conv = torch.cat([torch.cat([p[:kd] for p in parts]), torch.cat([p[kd:2 * kd] for p in parts]),
                          torch.cat([p[2 * kd:] for p in parts])])
        assert torch.equal(conv, rows["conv"][i])
        assert torch.equal(torch.cat([f.ssm(i) for f in dumped]), rows["ssm"][i])
    with pytest.raises(ValueError, match="n_ctx"):    # states hold only the file's last position
        lay.fill(caches, str(path), 0, 9, slots)


def test_gdn_plugin_refuses_other_state_layouts(full, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setattr(G, "tp_rank_world", lambda: (0, 1))
    monkeypatch.delenv("VLLM_SSM_CONV_STATE_LAYOUT", raising=False)
    geo = G.Geometry.of(full.model.config)
    for kw, match in (({"ssm": torch.bfloat16}, "float32"), ({"mode": "align"}, "mode 'none'")):
        lay = arch.for_kind("qwen3_5").cache(full.model.config, "bfloat16")
        spec = _specs(geo, 1, "SD", 64, **kw)
        caches = _vllm_caches(geo, 1, spec)
        lay.bind({n: spec for n in caches if "linear_attn" in n}, {})
        with pytest.raises(ValueError, match=match):
            lay.register(caches, {n: int("linear_attn" in n) for n in caches})


def test_unpack_states_matches_vllm_bind() -> None:
    """``MambaBase.bind_kv_cache``'s unpack, restated: conv bytes then S bytes of each block's page."""
    shapes, dtypes = ((3, 8), (2, 4, 4)), (torch.bfloat16, torch.float32)
    content = 3 * 8 * 2 + 2 * 4 * 4 * 4
    raw = torch.arange(5 * (content + 32), dtype=torch.int32).to(torch.int8)
    view = raw.as_strided((5, 1, 1, content), (content + 32, 1, 1, 1))
    conv, ssm = G.unpack_states(view, shapes, dtypes)
    assert conv.shape == (5, 3, 8) and ssm.shape == (5, 2, 4, 4)
    page = raw[2 * (content + 32):2 * (content + 32) + content]
    assert torch.equal(conv[2].reshape(-1).view(torch.int8), page[:48])
    assert torch.equal(ssm[2].reshape(-1).view(torch.int8), page[48:])
    assert conv.data_ptr() == view.data_ptr()


def test_qwen38_server_entry() -> None:
    from kvt.config.load import load_model, load_vllm_servers
    from kvt_vllm.serve import command

    s = load_vllm_servers()["qwen3.8-27b-h200"]
    m = load_model(s.model)
    assert (s.model, s.devices, s.port, s.tp, s.inflight, s.shm_gb, s.build_chunk, s.attempts) == \
        ("qwen3.8-27b", (1,), 8105, 1, 8, 64.0, 4096, 4)
    assert s.max_model_len == m.context_max and s.gpu_memory_utilization == 0.80 and m.adapter == "qwen3_5"
    assert s.engine_args == ("--language-model-only",)
    a = argparse.Namespace(vllm="vllm", model="/m", tokenizer="/t", name=s.model, host=s.host, port=s.port, tp=1,
                           gpu_mem=s.gpu_memory_utilization, max_model_len=s.max_model_len, max_num_seqs=0,
                           run_dir=str(Path("/run")), engine_args=json.dumps(list(s.engine_args)))
    cmd = command(a)
    assert "--language-model-only" in cmd
    assert "--no-enable-prefix-caching" in cmd   # mamba cache mode "none": one state block per request
