"""kvt -> vLLM GLM-5.3 cache layout (CPU): the rope reorder against HF's ``apply_rotary_pos_emb_interleave`` and vLLM's
adjacent-pair rotation, a tiny GLM-5.3 cache exported and compared with vLLM's write rule recomputed from the model's
own projections, slot mapping, the bf16 MLA / fp8 ue8m0 indexer rows, the indexer-layer rule, the file round trip, and
the connector's scheduler arithmetic (vLLM-only part skipped without vllm)."""

from __future__ import annotations

import types

import pytest
import torch
from mla_helpers import load, tiny

from kvt.gen.vllm_slots import cache_tensors, export_cache
from kvt.models.mla_dsa import index_layers
from kvt_vllm import layout as L


@pytest.fixture(scope="module", autouse=True)
def roots(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    base = tmp_path_factory.mktemp("kvt_roots")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def glm(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    return load(tiny("glm_moe_dsa", tmp_path_factory.mktemp("tiny")), fp32=True)


def _freqs(rot: int, pos: torch.Tensor, theta: float = 8e6) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / theta ** (torch.arange(0, rot, 2, dtype=torch.float64) / rot)
    f = pos.double()[:, None] * inv[None]
    return f.cos().float(), f.sin().float()


# ------------------------------------------------------------------------------------------------- rope algebra
@pytest.mark.parametrize("rot", [8, 64])
def test_reorder_maps_hf_interleave_onto_vllm_pairs(rot: int) -> None:
    from transformers.models.glm_moe_dsa import modeling_glm_moe_dsa as hf

    T = 11
    g = torch.Generator().manual_seed(rot)
    x = torch.randn(1, 1, T, rot, generator=g)
    pos = torch.arange(T) * 997                            # far positions: every pair's angle matters
    cos_h, sin_h = _freqs(rot, pos)
    cos, sin = torch.cat([cos_h, cos_h], -1)[None], torch.cat([sin_h, sin_h], -1)[None]   # HF rotary: cat(f, f)
    _, k_hf = hf.apply_rotary_pos_emb_interleave(x, x, cos, sin)
    v = L.rope_pairs(x[0, 0], cos_h, sin_h, rot)           # vLLM: pair i = dims (2i, 2i+1), angle of freq i
    assert torch.allclose(L.hf_to_vllm_rope(k_hf[0, 0], rot), v, atol=1e-5)
    assert torch.equal(L.vllm_to_hf_rope(L.hf_to_vllm_rope(k_hf, rot), rot), k_hf)
    assert not torch.allclose(k_hf[0, 0], v, atol=1e-3)    # the reorder is not the identity


def test_reorder_keeps_pass_dims() -> None:
    x = torch.randn(3, 128)
    y = L.hf_to_vllm_rope(x, 64)
    assert torch.equal(y[:, 64:], x[:, 64:]) and torch.equal(y[:, 0], x[:, 0]) and torch.equal(y[:, 1], x[:, 32])
    assert torch.equal(y[:, 2], x[:, 1]) and torch.equal(y[:, 63], x[:, 63])


# ------------------------------------------------------------------------------------------------- tiny GLM-5.3
def _vllm_rows(a, ids: torch.Tensor) -> tuple[list, list, dict]:  # noqa: ANN001
    """What vLLM's ``fused_norm_rope`` writes per layer, recomputed from the model's own projections: kv_a_layernorm
    of c_kv, the adjacent-pair rotation of the raw rope key, and the indexer key k_norm(wk(h)) rotated on its first
    ``qk_rope_head_dim`` dims (``indexer_rope_interleave``)."""
    hidden: dict[int, torch.Tensor] = {}
    hooks = [layer.self_attn.register_forward_pre_hook(
        lambda m, args, kw, i=i: hidden.__setitem__(i, kw.get("hidden_states", args[0] if args else None)),
        with_kwargs=True) for i, layer in enumerate(a.decoder_layers())]
    try:
        with torch.no_grad():
            a.prefill(ids[None])
    finally:
        for h in hooks:
            h.remove()
    cfg = a.model.config
    rot = int(cfg.qk_rope_head_dim)
    theta = float(cfg.rope_parameters["rope_theta"])
    cos, sin = _freqs(rot, torch.arange(len(ids)), theta)
    lat, kpe, ix = [], [], {}
    with torch.no_grad():
        for i, layer in enumerate(a.decoder_layers()):
            at, h = layer.self_attn, hidden[i][0]
            c = at.kv_a_proj_with_mqa(h)
            kv_c, k_pe = c.split([at.kv_lora_rank, at.qk_rope_head_dim], -1)
            lat.append(at.kv_a_layernorm(kv_c))
            kpe.append(L.rope_pairs(k_pe, cos, sin, rot))
            if getattr(at, "indexer", None) is not None:
                k = at.indexer.k_norm(at.indexer.wk(h))
                ix[i] = L.rope_pairs(k, cos, sin, rot)
    return lat, kpe, ix


def test_export_equals_vllm_write_rule(glm, tmp_path) -> None:  # noqa: ANN001
    ids = torch.randint(16, 97, (23,), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        cache = glm.prefill(ids[None]).cache
    layers = index_layers(glm.model.config)
    rot = glm.cache.slot("rope_k").width
    path = tmp_path / "c.safetensors"
    export_cache(cache, path, length=20, index_layers=layers, rope=rot, extra={"prefix": "k"})
    f = L.KvFile(path)
    assert (f.meta.n_ctx, f.meta.layers, f.meta.index_layers, f.meta.rope) == (20, len(cache.layers), layers, rot)
    assert f.meta.extra == {"prefix": "k"}
    lat, kpe, ix = _vllm_rows(glm, ids)
    assert set(ix) == set(layers) and layers
    for i in range(len(cache.layers)):
        a, b = f.mla(i, 0, 20)
        assert torch.allclose(a.float(), lat[i][:20].float(), atol=1e-4), f"latent layer {i}"
        assert torch.allclose(b.float(), kpe[i][:20].float(), atol=1e-4), f"k_pe layer {i}"
    for i in layers:
        assert torch.allclose(f.index(i, 0, 20).float(), ix[i][:20].float(), atol=1e-4), f"index layer {i}"
    a, _ = f.mla(1, 5, 9)
    assert torch.equal(a, f.mla(1, 0, 20)[0][5:9])


def test_cache_tensors_refuses_missing_indexer(glm) -> None:  # noqa: ANN001
    with torch.no_grad():
        cache = glm.prefill(torch.arange(16, 24)[None]).cache
    with pytest.raises(ValueError, match="indexer keys"):
        cache_tensors(cache, 8, (0, 1, 2), 8)


# ------------------------------------------------------------------------------------------------- paged layout
def test_slots_for_follows_block_table() -> None:
    s = L.slots_for([7, 2, 9], 4, 3, 10)
    assert s.tolist() == [7 * 4 + 3, 2 * 4, 2 * 4 + 1, 2 * 4 + 2, 2 * 4 + 3, 9 * 4, 9 * 4 + 1]
    with pytest.raises(ValueError):
        L.slots_for([7], 4, 0, 5)


def test_mla_rows_round_trip() -> None:
    cache = torch.zeros(10, 1, 4, 576, dtype=torch.bfloat16)      # [blocks, 1, block, 576] as some backends bind it
    c3 = L.blocks3d(cache, 576)
    assert c3.shape == (10, 4, 576) and c3.data_ptr() == cache.data_ptr()
    lat, kpe = torch.randn(6, 512).bfloat16(), torch.randn(6, 64).bfloat16()
    s = L.slots_for([5, 1], 4, 1, 7)
    L.write_mla(c3, s, lat, kpe)
    a, b = L.read_mla(c3, s, 512)
    assert torch.equal(a, lat) and torch.equal(b, kpe)
    assert torch.equal(cache[5, 0, 1], torch.cat([lat[0], kpe[0]]))         # position 1: block 5, row 1
    assert torch.equal(cache[1, 0, 2], torch.cat([lat[5], kpe[5]]))         # position 6: block 1, row 2
    assert int((cache.float().abs().sum(-1) > 0).sum()) == 6
    with pytest.raises(ValueError):
        L.blocks3d(cache, 512)


def test_indexer_rows_byte_layout_and_dequant() -> None:
    bs, D = 4, 128
    cache = torch.zeros(6, bs, D + 4, dtype=torch.uint8)
    k = torch.randn(5, D) * torch.tensor([0.01, 1.0, 30.0, 1e-6, 3.0])[:, None]
    s = L.slots_for([3, 0], bs, 2, 7)
    L.write_index(cache, s, k)
    back = L.read_index(cache, s, D)
    vals, scale = L.quantize_index(k)
    assert torch.allclose(back, vals.float() * scale, atol=0)
    assert float(((back - k).norm() / k.norm())) < 4e-2   # fp8 e4m3, 3 mantissa bits, pow-2 scales: ~3% on Gaussian keys
    assert torch.equal(torch.log2(scale), torch.log2(scale).round())                     # ue8m0: powers of two
    assert torch.all(k.abs().amax(-1) / scale[:, 0] <= L.FP8_MAX)
    flat = cache.view(6, -1)
    t, blk, off = 0, 3, 2                                                                  # token 0 -> block 3, row 2
    assert torch.equal(flat[blk, off * D:(off + 1) * D], vals[t].view(torch.uint8))
    sc = flat[blk, bs * D + off * 4: bs * D + off * 4 + 4].clone().view(torch.float32)
    assert float(sc) == float(scale[t, 0])
    assert int(flat[1:3].sum()) == 0 and int(flat[4:].sum()) == 0                          # other blocks untouched
    assert float(scale[3, 0]) == float(torch.exp2(torch.ceil(torch.log2(torch.tensor(1e-4 / 448)))))   # amax floor


def test_index_layer_rule_matches_kvt_on_glm53() -> None:
    types_ = ["full"] * 3 + [("full" if (i - 2) % 4 == 0 else "shared") for i in range(3, 78)]
    cfg = types.SimpleNamespace(model_type="glm_moe_dsa", num_hidden_layers=78, indexer_types=types_)
    got = L.vllm_index_layers(78, freq=4, offset=3)
    assert got == index_layers(cfg) and len(got) == 21 and got[:5] == (0, 1, 2, 6, 10) and got[-1] == 74
    assert L.vllm_index_layers(4) == (0, 1, 2, 3)
    assert L.vllm_index_layers(4, pattern="FSFS") == (0, 2)


def test_file_meta_round_trip(tmp_path) -> None:  # noqa: ANN001
    p = tmp_path / "x.safetensors"
    lat, kpe, ix = torch.randn(3, 5, 16).bfloat16(), torch.randn(3, 5, 8).bfloat16(), torch.randn(2, 5, 16).bfloat16()
    meta = L.save_kv(p, lat, kpe, ix, index_layers=(0, 2))
    f = L.KvFile(p)
    assert f.meta == meta and torch.equal(f.index(2, 1, 4), ix[1, 1:4])
    with pytest.raises(ValueError):
        L.save_kv(p, lat, kpe, ix, index_layers=(0,))
    assert L.layer_of("model.layers.17.self_attn.indexer.k_cache") == 17


# ------------------------------------------------------------------------------------------------- connector
def test_connector_scheduler_arithmetic() -> None:
    pytest.importorskip("vllm")
    from kvt_vllm.inject import matched_tokens, plan_fill

    p = {"kvt_kv": "/dev/shm/x.safetensors", "kvt_n_ctx": 100, "kvt_row": "it1|first"}
    assert matched_tokens(None, 0, 120) == 0 and matched_tokens({}, 0, 120) == 0
    assert matched_tokens(p, 0, 120) == 100 and matched_tokens(p, 64, 120) == 36 and matched_tokens(p, 128, 140) == 0
    with pytest.raises(ValueError):
        matched_tokens(p, 0, 100)                        # n_ctx must leave a prompt tail for vLLM to prefill
    f = plan_fill(p, ([3, 4],), 64, 36)
    assert (f.start, f.end, f.block_ids, f.row) == (64, 100, ((3, 4),), "it1|first")
    with pytest.raises(ValueError):
        plan_fill(p, ([3, 4],), 0, 36)


# ------------------------------------------------------------------------------------------------- phase A export
def _req(row: str, ids: list[int], n_ctx: int):  # noqa: ANN202
    from kvt.evals.arms import NativePrefix
    from kvt.gen.base import GenRequest

    return GenRequest(row_id=row, prompt_ids=tuple(ids), messages=None, thinking=True, max_new=8, sampling=None,
                      seed=1, stop_ids=frozenset({0}), prefix=NativePrefix(key=f"doc{n_ctx}", ids=tuple(ids[:n_ctx])))


def test_export_generator_writes_caches_once_per_document(glm, tmp_path) -> None:  # noqa: ANN001
    import json

    from kvt.gen.vllm_slots import KV_DIR, REQUESTS, ExportGenerator

    ids = list(range(16, 40))
    reqs = [_req("a|first", ids, 18), _req("b|first", ids[:18] + [50, 51], 18), _req("c|first", ids, 10)]
    ex = ExportGenerator(tmp_path, glm)
    ex.run(reqs, lambda r: None, done=frozenset())
    lines = [json.loads(x) for x in (tmp_path / REQUESTS).read_text().splitlines()]
    assert [q["n_ctx"] for q in lines] == [18, 18, 10] and lines[0]["kv"] == lines[1]["kv"] != lines[2]["kv"]
    assert len(list((tmp_path / KV_DIR).glob("*.safetensors"))) == 2
    f = L.KvFile(tmp_path / lines[0]["kv"])
    assert f.meta.n_ctx == 18 and f.meta.index_layers == index_layers(glm.model.config)
    with torch.no_grad():
        ref = glm.prefill(torch.tensor([ids[:18]])).cache
    lat, kpe, _ = cache_tensors(ref, 18, f.meta.index_layers, f.meta.rope)
    assert torch.allclose(f.mla(0, 0, 18)[1].float(), kpe[0].float(), atol=1e-4)
    again = ExportGenerator(tmp_path, glm)
    again.run(reqs, lambda r: None, done=frozenset())
    assert again.exported == 0                                       # same digests: nothing new
    small = ExportGenerator(tmp_path / "s", glm, max_bytes=1)
    small.run(reqs, lambda r: None, done=frozenset())
    assert small.exported == 2 and small.deferred == 1               # one document per round past the budget


def test_connector_check_on_vllm() -> None:
    pytest.importorskip("vllm")
    from kvt_vllm.gates.connector_check import main

    assert main() == 0
