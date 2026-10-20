"""RoPE strip / re-apply audit (numeric, CPU, transformers 5.20.1, no weights).

The map works in RoPE-free key space: source cache keys are STRIPPED (inverse rotation at the source positions with
the source's own rotary embedding), mapped, and the RECEIVER's RoPE is re-applied at the receiver positions. Every
check below compares ``kvt.models.rope.RotaryCodec`` (built through the adapters' own ``cache_spec_for`` /
``rope_spec``) against what the REAL HF modules write into the cache, captured from a forward with hooks (never a
reimplementation of HF's rotation):

1. strip(HF cache, pos) == the pre-RoPE key the attention module computed (hook), fp32 ~1e-6, bf16 noise;
2. apply(pre-RoPE key, pos) == HF cache;
3. cross-position (same model) and cross-model (source rope != receiver rope, incl. yarn s 1.0 <-> 1.416):
   apply_recv(strip_src(cache_src, p_src), p_dst) == the receiver's own cache at p_dst;
4. left padding (per-row [B, T] positions) and chunked prefill;
5. Qwen3 k_norm BEFORE RoPE: stripped key == k_norm(k_proj(x)), nothing re-normalizes;
6. Ministral3 / Mistral-Medium yarn: inv_freq / attention_scaling of the codec == the model's rotary module; cache =
   s * R(k); Llama-4 query scaling touches queries only;
7. ERNIE interleaved; 8. GLM MLA rope key (de-interleaved write), DSA indexer partial rope, latent without rope;
9. FUTURE rope types (default, linear, dynamic, yarn, longrope, llama3, proportional) on tiny Qwen3 configs, at
   lengths below and beyond the original max;
10. the new codec vs the OLD ``QwenRotaryAdapter`` (goldens from ~/kvt_ref, tests/golden/rope_audit/capture_old.py).

Run: ``cd /home/xqsun/kv_cache && OMP_NUM_THREADS=4 .venv/bin/python -m pytest tests/rope_audit -q -rA -s``.
Lines tagged ``[audit]`` print the measured numbers.
"""

from __future__ import annotations

import copy
import json
import math
import tomllib
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor, nn

from kvt.models.base import Placement, RopeSpec
from kvt.models.gqa import GqaAdapter, _geometry
from kvt.models.mla_dsa import MlaDsaAdapter
from kvt.models.rope import RotaryCodec

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "golden" / "rope_audit"
MODELS = ROOT / "configs" / "models"
VOCAB = 97
FP32 = 2e-6          # relative (to max |ref|) tolerance at fp32
BF16 = 2.0 ** -6     # relative tolerance at bf16 (a few bf16 ulps of the largest entry)
CPU = Placement(devices=("cpu",))


def rel(got: Tensor, ref: Tensor) -> float:
    got, ref = got.detach().double(), ref.detach().double()
    return float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30))


def note(msg: str) -> None:
    print(f"[audit] {msg}")


def deinterleave(x: Tensor) -> Tensor:
    """(x0, x1, x2, x3, ...) -> (x0, x2, ..., x1, x3, ...): the basis of GLM's de-interleaved rope write."""
    return torch.cat([x[..., 0::2], x[..., 1::2]], dim=-1)


# ================================================================================================= tiny HF models
QWEN_DEFAULT = {"rope_type": "default", "rope_theta": 1_000_000.0}
# yarn with s != 1 (mscale_all_dim 0 -> attention_factor = 0.1 ln(64) + 1 = 1.4159) and Llama-4 beta from position 16
MISTRAL_YARN = {"rope_type": "yarn", "type": "yarn", "rope_theta": 1_000_000.0, "factor": 64.0,
                "original_max_position_embeddings": 16, "beta_fast": 4.0, "beta_slow": 1.0, "mscale": 1.0,
                "mscale_all_dim": 0.0, "llama_4_scaling_beta": 0.1}
ERNIE_DEFAULT = {"rope_type": "default", "rope_theta": 500_000.0}
GLM_DEFAULT = {"rope_type": "default", "rope_theta": 1_000_000.0}


def _seeded(make: Callable[[], nn.Module], seed: int, dtype: torch.dtype) -> nn.Module:
    torch.manual_seed(seed)
    model = make()
    with torch.no_grad():   # non-trivial norm weights: a skipped / doubled norm must show
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.uniform_(0.5, 1.5)
    model = model.to(dtype).eval()
    # model.to(bf16) would also cast the rotary inv_freq buffer; production loads keep it float32
    # (from_pretrained(dtype=bf16) and GqaAdapter's streamed loader re-create it: test_inv_freq_stays_fp32_on_load)
    rot = model.model.rotary_emb
    model.model.rotary_emb = type(rot)(config=model.config)
    return model


def make_model(family: str, *, rope: dict | None = None, dtype: torch.dtype = torch.float32, seed: int = 0,
               layers: int = 2, head_dim: int = 16, max_pos: int = 4096, **extra: object) -> nn.Module:
    import transformers as tf

    if family == "qwen3":
        cfg = tf.Qwen3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=96, num_hidden_layers=layers,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=head_dim,
                             max_position_embeddings=max_pos, rope_parameters=dict(rope or QWEN_DEFAULT),
                             tie_word_embeddings=False, initializer_range=0.1, pad_token_id=0, **extra)
        return _seeded(lambda: tf.Qwen3ForCausalLM(cfg), seed, dtype)
    if family == "llama":
        cfg = tf.LlamaConfig(vocab_size=VOCAB, hidden_size=64, intermediate_size=96, num_hidden_layers=layers,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=head_dim,
                             max_position_embeddings=max_pos, rope_parameters=dict(rope or QWEN_DEFAULT),
                             tie_word_embeddings=False, initializer_range=0.1, pad_token_id=0, **extra)
        return _seeded(lambda: tf.LlamaForCausalLM(cfg), seed, dtype)
    if family == "ministral3":
        cfg = tf.Ministral3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=96, num_hidden_layers=layers,
                                  num_attention_heads=4, num_key_value_heads=2, head_dim=head_dim,
                                  max_position_embeddings=max_pos, rope_parameters=dict(rope or MISTRAL_YARN),
                                  tie_word_embeddings=False, sliding_window=None, initializer_range=0.1,
                                  pad_token_id=0, **extra)
        return _seeded(lambda: tf.Ministral3ForCausalLM(cfg), seed, dtype)
    if family == "ernie4_5":
        cfg = tf.Ernie4_5Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=96, num_hidden_layers=layers,
                                num_attention_heads=4, num_key_value_heads=2, head_dim=head_dim,
                                max_position_embeddings=max_pos, rope_parameters=dict(rope or ERNIE_DEFAULT),
                                tie_word_embeddings=True, use_bias=False, initializer_range=0.1, pad_token_id=0)
        return _seeded(lambda: tf.Ernie4_5ForCausalLM(cfg), seed, dtype)
    if family == "ernie4_5_moe":
        cfg = tf.Ernie4_5_MoeConfig(vocab_size=VOCAB, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
                                    num_hidden_layers=max(layers, 2), num_attention_heads=4, num_key_value_heads=2,
                                    max_position_embeddings=max_pos, moe_num_experts=4, moe_k=2,
                                    moe_num_shared_experts=1, moe_layer_start_index=1, moe_layer_interval=1,
                                    rope_parameters=dict(rope or ERNIE_DEFAULT), tie_word_embeddings=True,
                                    use_bias=False, initializer_range=0.1, pad_token_id=0)
        return _seeded(lambda: tf.Ernie4_5_MoeForCausalLM(cfg), seed, dtype)
    mla = dict(vocab_size=VOCAB, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
               num_attention_heads=4, num_key_value_heads=4, kv_lora_rank=16, q_lora_rank=24,
               qk_rope_head_dim=extra.pop("qk_rope_head_dim", 8), qk_nope_head_dim=8, v_head_dim=8,
               n_routed_experts=4, num_experts_per_tok=2, n_shared_experts=1, first_k_dense_replace=1,
               max_position_embeddings=max_pos, tie_word_embeddings=False, initializer_range=0.2, pad_token_id=0,
               rope_parameters=dict(rope or GLM_DEFAULT))
    if family == "glm4_moe_lite":
        cfg = tf.Glm4MoeLiteConfig(num_hidden_layers=layers, **mla, **extra)
        return _seeded(lambda: tf.Glm4MoeLiteForCausalLM(cfg), seed, dtype)
    if family == "glm_moe_dsa":
        n = max(layers, 3)
        cfg = tf.GlmMoeDsaConfig(num_hidden_layers=n, index_n_heads=4, index_head_dim=2 * mla["qk_rope_head_dim"],
                                 index_topk=4096, indexer_types=(["full", "shared", "full", "shared"] * n)[:n],
                                 **mla, **extra)
        return _seeded(lambda: tf.GlmMoeDsaForCausalLM(cfg), seed, dtype)
    raise ValueError(family)


GQA_FAMILIES = ("qwen3", "ministral3", "ernie4_5", "ernie4_5_moe")
CONVENTION = {"qwen3": "half", "llama": "half", "ministral3": "half", "ernie4_5": "interleaved",
              "ernie4_5_moe": "interleaved"}


# ================================================================================================= adapters / specs
def gqa_spec_ns(cfg: object, conv: str) -> SimpleNamespace:
    text = cfg.get_text_config(decoder=True)
    n, _, n_kv, hd = _geometry(text)
    return SimpleNamespace(name="audit", rope={"k": conv, "v": "none"},
                           geometry={"layers": n, "kv_heads": n_kv, "head_dim": hd}, weights="bf16")


def mla_spec_ns(cfg: object, rope: dict | None = None) -> SimpleNamespace:
    dsa = cfg.model_type == "glm_moe_dsa"
    geo = {"layers": int(cfg.num_hidden_layers), "latent": int(cfg.kv_lora_rank), "rope_k": int(cfg.qk_rope_head_dim)}
    if dsa:
        geo.update(index=int(cfg.index_head_dim),
                   index_layers=sum(t == "full" for t in cfg.indexer_types[: cfg.num_hidden_layers]))
    rope = rope or ({"rope_k": "half", "latent": "none", "index": "half"} if dsa
                    else {"rope_k": "half", "latent": "none"})
    return SimpleNamespace(name="audit", rope=rope, geometry=geo, weights="bf16", fp8_bwd_dtype=None)


def gqa_adapter(model: nn.Module, conv: str | None = None, prefill_chunk: int | None = None) -> GqaAdapter:
    conv = conv or CONVENTION[model.config.model_type]
    spec = gqa_spec_ns(model.config, conv)
    cache = GqaAdapter.cache_spec_for(spec, model.config)
    return GqaAdapter(spec, model, None, cache, CPU, ["cpu"] * cache.n_layers, prefill_chunk=prefill_chunk,
                      train=False)


def mla_adapter(model: nn.Module, prefill_chunk: int | None = None) -> MlaDsaAdapter:
    spec = mla_spec_ns(model.config)
    cache = MlaDsaAdapter.cache_spec_for(spec, model.config)
    a = MlaDsaAdapter()
    a.spec, a.model, a.cache, a.placement, a.tok = spec, model, cache, CPU, None
    a.prefill_chunk = prefill_chunk
    a.layer_devices = tuple(torch.device("cpu") for _ in range(cache.n_layers))
    a._codecs = {s.name: RotaryCodec(s.rope, s.width) for s in cache.slots if s.rope is not None}
    a._index_layers = frozenset(cache.slot("index").layers) if "index" in cache.slot_names else frozenset()
    return a


def codecs_of(model: nn.Module) -> dict[str, RotaryCodec]:
    """slot -> RotaryCodec, through the adapters' cache_spec_for (the production path)."""
    if model.config.model_type in ("glm4_moe_lite", "glm_moe_dsa"):
        cache = MlaDsaAdapter.cache_spec_for(mla_spec_ns(model.config), model.config)
    else:
        cache = GqaAdapter.cache_spec_for(gqa_spec_ns(model.config, CONVENTION[model.config.model_type]),
                                          model.config)
    return {s.name: RotaryCodec(s.rope, s.head_dim) for s in cache.slots if s.rope is not None}


# ================================================================================================= HF capture
def capture(model: nn.Module, ids: Tensor, pos: Tensor, *, mask: Tensor | None = None,
            chunks: int | None = None) -> dict[str, list[Tensor | None]]:
    """One HF forward (optionally in chunks on a growing DynamicCache). Returns per layer, in head layout
    [B, H, T, d]: ``pre_k`` (GQA: the attention module's pre-RoPE key: k_norm output / k_proj output), ``k`` (cache),
    and for MLA ``pre_rope_k`` (raw kv_a_proj_with_mqa rope part), ``rope_k`` (cache values), ``pre_latent``
    (kv_a_layernorm output), ``latent`` (cache keys), ``pre_index`` (indexer k_norm output), ``index`` (indexer
    cache, None on shared layers)."""
    from transformers import DynamicCache

    cfg = model.config
    mla = cfg.model_type in ("glm4_moe_lite", "glm_moe_dsa")
    rec: dict[str, dict[int, list[Tensor]]] = {}

    def keep(kind: str, i: int, fn: Callable[[Tensor], Tensor]) -> Callable[..., None]:
        def hook(_m: nn.Module, _a: tuple, out: Tensor) -> None:
            rec.setdefault(kind, {}).setdefault(i, []).append(fn(out).detach().clone())
        return hook

    hooks = []
    for i, layer in enumerate(model.model.layers):
        at = layer.self_attn
        if mla:
            lat = int(cfg.kv_lora_rank)
            hooks.append(at.kv_a_proj_with_mqa.register_forward_hook(
                keep("pre_rope_k", i, lambda o, lat=lat: o[..., lat:][:, None])))
            hooks.append(at.kv_a_layernorm.register_forward_hook(keep("pre_latent", i, lambda o: o[:, None])))
            if getattr(at, "indexer", None) is not None:
                hooks.append(at.indexer.k_norm.register_forward_hook(keep("pre_index", i, lambda o: o[:, None])))
        else:
            n_kv, hd = _geometry(cfg)[2:]
            if hasattr(at, "k_norm"):   # Qwen3: [B, T, n_kv, hd] (k_norm BEFORE RoPE)
                hooks.append(at.k_norm.register_forward_hook(keep("pre_k", i, lambda o: o.transpose(1, 2))))
            else:
                hooks.append(at.k_proj.register_forward_hook(keep("pre_k", i, lambda o, n_kv=n_kv, hd=hd: o.view(
                    o.shape[0], o.shape[1], n_kv, hd).transpose(1, 2))))
    cache = DynamicCache(config=cfg)
    total = ids.shape[1]
    step = chunks or total
    try:
        with torch.no_grad():
            for a in range(0, total, step):
                b = min(total, a + step)
                m = None if mask is None else mask[:, :b]
                model(input_ids=ids[:, a:b], position_ids=pos[:, a:b], attention_mask=m, past_key_values=cache,
                      use_cache=True)
    finally:
        for h in hooks:
            h.remove()
    n = cfg.num_hidden_layers
    out: dict[str, list[Tensor | None]] = {k: [torch.cat(v[i], dim=-2) if i in v else None for i in range(n)]
                                          for k, v in rec.items()}
    if mla:
        out["latent"] = [layer.keys for layer in cache.layers]
        out["rope_k"] = [layer.values for layer in cache.layers]
        out["index"] = [None if getattr(layer, "indexer_keys", None) is None or layer.indexer_keys.numel() == 0
                        else layer.indexer_keys[:, None] for layer in cache.layers]
    else:
        out["k"] = [layer.keys for layer in cache.layers]
    out["_cache"] = cache  # type: ignore[assignment]
    return out


def ids_pos(b: int = 2, t: int = 9, offsets: tuple[int, ...] = (0, 37), seed: int = 0) -> tuple[Tensor, Tensor]:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(3, VOCAB, (b, t), generator=g)
    pos = torch.stack([torch.arange(o, o + t) for o in offsets[:b]])
    return ids, pos


def content(model: nn.Module, cap: dict, slot: str, i: int) -> Tensor:
    """The RoPE-free content the strip must return for ``slot`` on layer ``i`` (from the hooks)."""
    if slot == "k":
        return cap["pre_k"][i]
    if slot == "rope_k":
        raw = cap["pre_rope_k"][i]
        interleaved = model.config.model_type == "glm_moe_dsa" or bool(getattr(model.config, "rope_interleave", False))
        return deinterleave(raw) if interleaved else raw
    if slot == "index":   # GLM-DSA indexer: interleaved rope on the first qk_rope_head_dim dims, rest passes through
        raw, dr = cap["pre_index"][i], int(model.config.qk_rope_head_dim)
        return torch.cat([deinterleave(raw[..., :dr]), raw[..., dr:]], dim=-1)
    raise KeyError(slot)


ALL_FAMILIES = ("qwen3", "ministral3", "ernie4_5", "ernie4_5_moe", "glm4_moe_lite", "glm4_moe_lite_noil",
                "glm_moe_dsa")


def build_family(fam: str, dtype: torch.dtype, **kw: object) -> nn.Module:
    if fam == "glm4_moe_lite_noil":
        return make_model("glm4_moe_lite", dtype=dtype, rope_interleave=False, **kw)
    return make_model(fam, dtype=dtype, **kw)


# ================================================================================================= (1) + (2)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("fam", ALL_FAMILIES)
def test_strip_recovers_prerope_and_apply_reproduces_cache(fam: str, dtype: torch.dtype) -> None:
    """(1) strip(HF cache, pos) == hooked pre-RoPE key; (2) apply(pre-RoPE key, pos) == HF cache, every layer and
    slot, per-row [B, T] positions (offsets 5 and 31490)."""
    model = build_family(fam, dtype)
    ids, pos = ids_pos(offsets=(5, 31490))
    cap = capture(model, ids, pos)
    tol = FP32 if dtype == torch.float32 else BF16
    worst: dict[str, list[float]] = {}
    for slot, codec in codecs_of(model).items():
        for i, cached in enumerate(cap[slot]):
            if cached is None:
                continue
            ref = content(model, cap, slot, i)
            e_strip = rel(codec.strip(cached, pos), ref)
            e_apply = rel(codec.apply(ref, pos), cached)
            # fp32-math strip of the same bf16 cache (what the MLA adapter does), for comparison
            e_strip32 = rel(codec.strip(cached.float(), pos), ref)
            w = worst.setdefault(slot, [0.0, 0.0, 0.0])
            w[0], w[1], w[2] = max(w[0], e_strip), max(w[1], e_apply), max(w[2], e_strip32)
    for slot, (es, ea, es32) in worst.items():
        note(f"{fam:20s} {str(dtype)[6:]:8s} {slot:7s} strip-vs-prerope {es:.2e}  apply-vs-cache {ea:.2e}  "
             f"(fp32-math strip {es32:.2e})")
        assert es <= tol, f"{fam} {slot}: strip error {es:.3e} > {tol:.1e}"
        assert ea <= tol, f"{fam} {slot}: apply error {ea:.3e} > {tol:.1e}"
    if fam in ("glm4_moe_lite", "glm4_moe_lite_noil", "glm_moe_dsa"):
        for i, lat in enumerate(cap["latent"]):   # (8) latent: no rope, cached as the kv_a_layernorm output
            assert torch.equal(lat, cap["pre_latent"][i]), f"layer {i}: latent cache != kv_a_layernorm output"


@pytest.mark.parametrize("fam", ["qwen3", "ernie4_5", "glm4_moe_lite", "glm_moe_dsa"])
def test_convention_is_discriminating(fam: str) -> None:
    """Sanity of the audit itself: the WRONG convention fails (half <-> interleaved), so (1) can catch a mix-up."""
    model = build_family(fam, torch.float32)
    ids, pos = ids_pos()
    cap = capture(model, ids, pos)
    for slot, codec in codecs_of(model).items():
        wrong = "interleaved" if codec.rope.convention == "half" else "half"
        bad = RotaryCodec(RopeSpec(wrong, codec.rope.rotary_dim, codec.rope.theta, codec.rope.scaling,
                                   codec.rope.attention_scaling), codec.head_dim)
        i = next(j for j, c in enumerate(cap[slot]) if c is not None)
        e = rel(bad.strip(cap[slot][i], pos), content(model, cap, slot, i))
        note(f"{fam:20s} {slot:7s} wrong convention {wrong!r}: strip error {e:.2e}")
        assert e > 1e-2


# ================================================================================================= adapters end to end
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("fam", ALL_FAMILIES)
def test_adapter_to_slots_from_slots(fam: str, dtype: torch.dtype) -> None:
    """The adapters' own to_slots / from_slots: slots == hooked content (stride 1 and 2); from_slots at positions p
    == the HF cache of a forward at p (unpadded batch, positions [0, T))."""
    model = build_family(fam, dtype)
    mla = fam.startswith("glm")
    a = mla_adapter(model) if mla else gqa_adapter(model)
    ids, _ = ids_pos(offsets=(0, 0))
    t = ids.shape[1]
    pos = torch.arange(t).expand(2, -1)
    cap = capture(model, ids, pos)
    tol = FP32 if dtype == torch.float32 else BF16
    for stride in (1, 2):
        slots = a.to_slots(cap["_cache"], stride=stride)
        for slot in [s for s in slots if s != "v" and s != "latent"]:
            for i, x in enumerate(slots[slot]):
                if x is None:
                    continue
                ref = content(model, cap, slot, i)[:, :, ::stride]           # [B, H, T', d]
                b, h, tt, d = ref.shape
                ref = ref.transpose(1, 2).reshape(b, tt, h * d)
                e = rel(x, ref)
                assert e <= tol, f"{fam} to_slots {slot} layer {i} stride {stride}: {e:.3e}"
        if mla:
            for i, x in enumerate(slots["latent"]):
                assert torch.equal(x, cap["pre_latent"][i][:, 0, ::stride])
    slots = a.to_slots(cap["_cache"])
    rebuilt = a.from_slots(slots, positions=torch.arange(t), dtype=dtype, frozen=False)
    errs = []
    for i, layer in enumerate(rebuilt.layers):
        if mla:
            errs.append(rel(layer.values, cap["rope_k"][i]))
            assert torch.equal(layer.keys, cap["latent"][i])
            if cap["index"][i] is not None:
                errs.append(rel(layer.indexer_keys[:, None], cap["index"][i]))
        else:
            errs.append(rel(layer.keys, cap["k"][i]))
    note(f"{fam:20s} {str(dtype)[6:]:8s} adapter from_slots(to_slots(cache)) vs cache: max {max(errs):.2e}")
    assert max(errs) <= tol


# ================================================================================================= (3) cross position
@pytest.mark.parametrize("fam", ALL_FAMILIES)
def test_cross_position_same_model(fam: str) -> None:
    """strip at source positions, apply at DIFFERENT receiver positions == HF's own cache at the receiver positions
    (layer 0: its pre-RoPE key depends only on the token embeddings, not on positions). [T] and [B, T] positions."""
    model = build_family(fam, torch.float32)
    ids, p_src = ids_pos(offsets=(0, 5))
    _, p_dst = ids_pos(offsets=(1000, 31490))
    src, dst = capture(model, ids, p_src), capture(model, ids, p_dst)
    for slot, codec in codecs_of(model).items():
        i = next(j for j, c in enumerate(src[slot]) if c is not None)
        moved = codec.apply(codec.strip(src[slot][i], p_src), p_dst)
        e = rel(moved, dst[slot][i])
        moved1 = codec.apply(codec.strip(src[slot][i][:1], p_src[0]), p_dst[0])       # [T] positions
        e1 = rel(moved1, dst[slot][i][:1])
        note(f"{fam:20s} {slot:7s} cross-position layer {i}: {e:.2e} ([T] form {e1:.2e})")
        assert e <= 4 * FP32 and e1 <= 4 * FP32


# ================================================================================================= (3) cross model
REAL_YARN = {
    # rope_parameters of the pinned config.json files (checked in test_real_config_rope_specs)
    "ministral-3b": {"rope_type": "yarn", "type": "yarn", "rope_theta": 1_000_000.0, "factor": 16.0, "beta_fast": 32.0,
                     "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0,
                     "original_max_position_embeddings": 16384, "llama_4_scaling_beta": 0.1},
    "mistral-128b": {"rope_type": "yarn", "type": "yarn", "rope_theta": 1_000_000.0, "factor": 64.0, "beta_fast": 4.0,
                     "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 0.0,
                     "original_max_position_embeddings": 4096, "llama_4_scaling_beta": 0.0},
}
CROSS = {
    "qwen3 1e6->1e4": ("qwen3", {}, {"rope": {"rope_type": "default", "rope_theta": 10_000.0}}),
    "qwen3 default->yarn s=1.416": ("qwen3", {}, {"rope": dict(REAL_YARN["mistral-128b"]), "max_pos": 262144}),
    "ministral3 3b->128b (s 1.0->1.416)": ("ministral3", {"rope": REAL_YARN["ministral-3b"], "max_pos": 262144,
                                                          "head_dim": 128},
                                           {"rope": REAL_YARN["mistral-128b"], "max_pos": 262144, "head_dim": 128}),
    "ministral3 128b->3b (s 1.416->1.0)": ("ministral3", {"rope": REAL_YARN["mistral-128b"], "max_pos": 262144,
                                                          "head_dim": 128},
                                           {"rope": REAL_YARN["ministral-3b"], "max_pos": 262144, "head_dim": 128}),
    "ernie 5e5->1e4": ("ernie4_5", {}, {"rope": {"rope_type": "default", "rope_theta": 10_000.0}}),
    "glm4.7 1e6->8e6": ("glm4_moe_lite", {"qk_rope_head_dim": 64},
                        {"rope": {"rope_type": "default", "rope_theta": 8_000_000.0}, "qk_rope_head_dim": 64}),
    "glm-dsa 1e6->8e6": ("glm_moe_dsa", {"qk_rope_head_dim": 64},
                         {"rope": {"rope_type": "default", "rope_theta": 8_000_000.0}, "qk_rope_head_dim": 64}),
}


@pytest.mark.parametrize("case", list(CROSS))
def test_cross_model_receiver_rope(case: str) -> None:
    """Source and receiver differ ONLY in rope (receiver = source weights loaded into a model with another theta /
    yarn): recv.apply(src.strip(src cache, p_src), p_dst) == the receiver's own layer-0 cache at p_dst. This is the
    exact operation of a mapped arm with an identity map."""
    fam, skw, rkw = CROSS[case]
    src = make_model(fam, layers=1 if not fam.startswith("glm") else 3, **copy.deepcopy(skw))
    rcv = make_model(fam, layers=1 if not fam.startswith("glm") else 3, seed=1, **copy.deepcopy(rkw))
    missing = rcv.load_state_dict(src.state_dict(), strict=True)
    assert not missing.missing_keys
    ids, p_src = ids_pos(offsets=(0, 3))
    _, p_dst = ids_pos(offsets=(17, 31490))
    cs, cr = codecs_of(src), codecs_of(rcv)
    a, b = capture(src, ids, p_src), capture(rcv, ids, p_dst)
    for slot in cs:
        i = next(j for j, c in enumerate(a[slot]) if c is not None)
        moved = cr[slot].apply(cs[slot].strip(a[slot][i], p_src), p_dst)
        e = rel(moved, b[slot][i])
        note(f"{case:36s} {slot:7s} s_src={cs[slot].scaling:.4f} s_dst={cr[slot].scaling:.4f}: {e:.2e}")
        assert e <= 4 * FP32


# ================================================================================================= (4) padding / chunks
@pytest.mark.parametrize("fam", ALL_FAMILIES)
def test_left_padding_per_row_positions(fam: str) -> None:
    """Batched left-padded rows (attention mask, position_ids = cumsum - 1): strip with the per-row [B, T] positions
    recovers every row's content, and the stripped real tokens equal the unpadded single-row forward's (all layers)."""
    model = build_family(fam, torch.float32)
    t, pad = 9, 3
    ids, _ = ids_pos(t=t, offsets=(0, 0))
    ids[0, :pad] = 0
    mask = torch.ones(2, t, dtype=torch.long)
    mask[0, :pad] = 0
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    cap = capture(model, ids, pos, mask=mask)
    alone = capture(model, ids[:1, pad:], torch.arange(t - pad)[None])
    for slot, codec in codecs_of(model).items():
        for i, cached in enumerate(cap[slot]):
            if cached is None:
                continue
            got = codec.strip(cached, pos)
            assert rel(got, content(model, cap, slot, i)) <= FP32
            e = rel(got[:1, :, pad:], codec.strip(alone[slot][i], torch.arange(t - pad)))
            assert e <= 1e-5, f"{fam} {slot} layer {i}: padded row vs unpadded {e:.3e}"
    # the adapters' to_slots is UNPADDED-only (column t = position t): on this cache it would strip row 0 at wrong
    # positions. Measured, not asserted (documented contract in ModelAdapter.to_slots).
    slot, codec = next(iter(codecs_of(model).items()))
    i = next(j for j, c in enumerate(cap[slot]) if c is not None)
    wrong = rel(codec.strip(cap[slot][i][:1], torch.arange(t))[..., pad:, :], content(model, cap, slot, i)[:1, :, pad:])
    note(f"{fam:20s} left-padded row stripped with column positions (to_slots contract violated): {wrong:.2e}")


@pytest.mark.parametrize("fam", ALL_FAMILIES)
def test_chunked_prefill_positions(fam: str) -> None:
    """Chunked prefill (HF forward per chunk on a growing cache, and the adapter's chunked_prefill): the cache equals
    the one-shot cache and the adapter's to_slots strips it to the one-shot content."""
    model = build_family(fam, torch.float32)
    ids, _ = ids_pos(t=11, offsets=(0, 0))
    pos = torch.arange(11).expand(2, -1)
    one = capture(model, ids, pos)
    chunked = capture(model, ids, pos, chunks=4)
    a = mla_adapter(model, prefill_chunk=4) if fam.startswith("glm") else gqa_adapter(model, prefill_chunk=4)
    out = a.prefill(ids)
    slots = a.to_slots(out.cache)
    for slot, codec in codecs_of(model).items():
        for i, c in enumerate(one[slot]):
            if c is None:
                continue
            assert rel(chunked[slot][i], c) <= 1e-5
            assert rel(codec.strip(chunked[slot][i], pos), content(model, one, slot, i)) <= 1e-5
            ref = content(model, one, slot, i)
            b, h, tt, d = ref.shape
            assert rel(slots[slot][i], ref.transpose(1, 2).reshape(b, tt, h * d)) <= 1e-5


# ================================================================================================= (5) Qwen3 k_norm
def test_qwen3_k_norm_before_rope_nothing_renormalizes() -> None:
    """Qwen3 computes RoPE(k_norm(k_proj(x))): the strip recovers EXACTLY the k_norm output (with its learned weight),
    not k_proj(x) and not a re-normalized key; from_slots re-applies RoPE only (no k_norm on the way back)."""
    model = make_model("qwen3")
    at = model.model.layers[0].self_attn
    ids, pos = ids_pos()
    proj: dict[str, Tensor] = {}
    h = at.k_proj.register_forward_hook(lambda _m, _a, o: proj.__setitem__("k", o.detach().clone()))
    cap = capture(model, ids, pos)
    h.remove()
    codec = codecs_of(model)["k"]
    stripped = codec.strip(cap["k"][0], pos)
    n_kv, hd = 2, 16
    raw = proj["k"].view(2, -1, n_kv, hd).transpose(1, 2)
    expect = at.k_norm(raw.transpose(1, 2)).transpose(1, 2)
    e_norm = rel(stripped, expect)
    e_raw = rel(stripped, raw)
    renorm = at.k_norm(stripped.transpose(1, 2)).transpose(1, 2)        # a second k_norm would change it
    e_twice = rel(renorm, stripped)
    note(f"qwen3 k_norm: strip vs k_norm(k_proj) {e_norm:.2e}; vs raw k_proj {e_raw:.2e}; k_norm applied twice "
         f"moves it by {e_twice:.2e}")
    assert e_norm <= FP32 and e_raw > 1e-2 and e_twice > 1e-2
    a = gqa_adapter(model)
    _, p0 = ids_pos(offsets=(0, 0))
    c0 = capture(model, ids, p0)
    rebuilt = a.from_slots(a.to_slots(c0["_cache"]), positions=p0[0], dtype=torch.float32, frozen=False)
    for i, layer in enumerate(rebuilt.layers):
        assert rel(layer.keys, c0["k"][i]) <= FP32


# ================================================================================================= (6) yarn / llama-4
def _rotary_of(model: nn.Module) -> nn.Module:
    return model.model.rotary_emb


@pytest.mark.parametrize("which", ["tiny-yarn", "ministral-3b", "mistral-128b"])
def test_yarn_frequencies_and_attention_scaling(which: str) -> None:
    """Ministral3 yarn: the codec's inv_freq / attention_scaling == the model's rotary module (bitwise); the cache
    holds s * R(k) (|cache| = s |pre-RoPE| per token); strip divides s out, at positions far past original_max."""
    if which == "tiny-yarn":
        model = make_model("ministral3", max_pos=1024)
    else:
        model = make_model("ministral3", rope=REAL_YARN[which], max_pos=262144, head_dim=128, layers=1)
    codec = codecs_of(model)["k"]
    rot = _rotary_of(model)
    assert torch.equal(codec.inv_freq, rot.inv_freq.float()), "codec inv_freq != model rotary inv_freq"
    assert codec.scaling == float(rot.attention_scaling)
    ids, pos = ids_pos(offsets=(4090, 200000))
    cap = capture(model, ids, pos)
    k, pre = cap["k"][0], cap["pre_k"][0]
    ratio = (k.norm(dim=-1) / pre.norm(dim=-1))
    note(f"{which:14s} s={codec.scaling:.6f} |cache|/|pre| in [{ratio.min():.6f}, {ratio.max():.6f}]; "
         f"strip err {rel(codec.strip(k, pos), pre):.2e}; apply err {rel(codec.apply(pre, pos), k):.2e}")
    assert torch.allclose(ratio, torch.full_like(ratio, codec.scaling), rtol=1e-5)
    assert rel(codec.strip(k, pos), pre) <= FP32 and rel(codec.apply(pre, pos), k) <= FP32


def test_llama4_query_scaling_touches_queries_only() -> None:
    """Ministral3's 1 + beta log(1 + floor(pos / original_max)) multiplies the QUERIES after RoPE: two models that
    differ only in beta write bit-identical caches (incl. past original_max), while their attention outputs differ."""
    r0 = dict(MISTRAL_YARN, llama_4_scaling_beta=0.0)
    m0, m1 = make_model("ministral3", rope=r0), make_model("ministral3")
    m0.load_state_dict(m1.state_dict())
    ids, pos = ids_pos(t=9, offsets=(10, 40))       # original_max 16: floor(pos/16) in {0, 1, 2, 3}
    outs: dict[int, Tensor] = {}
    for tag, m in ((0, m0), (1, m1)):
        h = m.model.layers[0].self_attn.o_proj.register_forward_hook(
            lambda _m, a, _o, tag=tag: outs.__setitem__(tag, a[0].detach().clone()))
        cap = capture(m, ids, pos)
        h.remove()
        outs[10 + tag] = cap["k"][0]
    assert torch.equal(outs[10], outs[11]), "llama-4 beta changed the cached keys"
    d = rel(outs[1], outs[0])
    note(f"llama-4 beta 0 vs 0.1: cached keys bit-identical; layer-0 attention output differs by {d:.2e}")
    assert d > 1e-4


# ================================================================================================= (8) GLM details
def test_glm_rope_key_and_index_layout() -> None:
    """GLM (rope_interleave=True): the cache holds cat(x_even c - x_odd s, x_odd c + x_even s), i.e. the half-split
    rotation of the DE-INTERLEAVED raw key: the 'half' strip returns deinterleave(raw), not raw. The DSA indexer key
    rotates its first qk_rope_head_dim dims the same way and passes the rest through; the latent is position-free."""
    model = make_model("glm_moe_dsa", qk_rope_head_dim=64)
    cs = codecs_of(model)
    ids, pos = ids_pos(offsets=(0, 31490))
    cap = capture(model, ids, pos)
    raw = cap["pre_rope_k"][0]
    s = cs["rope_k"].strip(cap["rope_k"][0], pos)
    e_de, e_raw = rel(s, deinterleave(raw)), rel(s, raw)
    note(f"glm rope_k: half-strip vs deinterleave(raw) {e_de:.2e}; vs raw (interleaved basis) {e_raw:.2e}")
    assert e_de <= FP32 and e_raw > 1e-2
    dr = 64
    ix = cs["index"].strip(cap["index"][0], pos)
    pre = cap["pre_index"][0]
    assert cs["index"].rope.rotary_dim == dr and cs["index"].head_dim == 2 * dr
    assert rel(ix[..., :dr], deinterleave(pre[..., :dr])) <= FP32
    assert torch.equal(ix[..., dr:], cap["index"][0][..., dr:]) and torch.equal(ix[..., dr:], pre[..., dr:])
    other = capture(model, ids, pos + 1000)
    assert torch.equal(other["latent"][0], cap["latent"][0]), "latent depends on position"
    # the same codec frequency set drives the indexer and the main rope key (one rotary module)
    assert torch.equal(cs["index"].inv_freq, cs["rope_k"].inv_freq)
    assert torch.equal(cs["rope_k"].inv_freq, model.model.rotary_emb.inv_freq.float())


# ================================================================================================= (9) future types
FUT_MAXPOS = 32
FUTURE = {
    "default": {"rope_type": "default", "rope_theta": 10_000.0},
    "linear": {"rope_type": "linear", "rope_theta": 10_000.0, "factor": 4.0},
    "dynamic": {"rope_type": "dynamic", "rope_theta": 10_000.0, "factor": 4.0},
    "yarn": {"rope_type": "yarn", "rope_theta": 10_000.0, "factor": 4.0, "original_max_position_embeddings": 8},
    "yarn-notrunc-attnfactor": {"rope_type": "yarn", "rope_theta": 10_000.0, "factor": 4.0,
                                "original_max_position_embeddings": 8, "truncate": False, "attention_factor": 1.3},
    "yarn-deepseek-mscale": {"rope_type": "yarn", "rope_theta": 10_000.0, "factor": 40.0, "mscale": 1.0,
                             "mscale_all_dim": 0.707, "original_max_position_embeddings": 8},
    "longrope": {"rope_type": "longrope", "rope_theta": 10_000.0, "original_max_position_embeddings": 16,
                 "short_factor": [1.0 + 0.05 * i for i in range(8)], "long_factor": [1.5 + 0.25 * i for i in range(8)]},
    "llama3": {"rope_type": "llama3", "rope_theta": 10_000.0, "factor": 8.0, "low_freq_factor": 1.0,
               "high_freq_factor": 4.0, "original_max_position_embeddings": 8},
    "proportional": {"rope_type": "proportional", "rope_theta": 10_000.0, "factor": 2.0},
    "proportional-partial": {"rope_type": "proportional", "rope_theta": 10_000.0, "factor": 1.0,
                             "partial_rotary_factor": 0.5},
}
# Known codec limits (strict xfail: the check runs, and a fix flips these to XPASS -> failure to update the list).
KNOWN = {
    ("dynamic", 48): "dynamic NTK: HF regrows inv_freq from max(position)+1 > max_position_embeddings; codec is static",
    ("longrope", 24): "longrope: HF switches to long_factor once max(position)+1 > original_max; codec keeps short",
    ("longrope", 48): "longrope: HF switches to long_factor once max(position)+1 > original_max; codec keeps short",
    ("proportional-partial", 12): "proportional + partial_rotary_factor: rope_spec drops the factor and the adapter "
                                  "narrows rotary_dim; HF rotates the FULL head with zero-frequency tail pairs",
    ("proportional-partial", 24): "same as proportional-partial-12",
    ("proportional-partial", 48): "same as proportional-partial-12",
}


def _future_params() -> list:
    out = []
    for rtype in FUTURE:
        for length in (12, 24, 48):
            marks = [pytest.mark.xfail(strict=True, reason=KNOWN[(rtype, length)])] if (rtype, length) in KNOWN else []
            out.append(pytest.param(rtype, length, marks=marks, id=f"{rtype}-{length}"))
    return out


@pytest.mark.parametrize(("rtype", "length"), _future_params())
def test_future_rope_types(rtype: str, length: int) -> None:
    """Tiny Qwen3 (max_position_embeddings 32) with each HF rope_type: the codec built through
    GqaAdapter.cache_spec_for (rope_spec -> ROPE_INIT_FUNCTIONS recomputation from the config) vs the cache the
    model writes at T = 12 (< every threshold), 24 (> longrope original 16) and 48 (> max_position_embeddings)."""
    try:
        model = make_model("qwen3", rope=FUTURE[rtype], max_pos=FUT_MAXPOS, layers=1)
    except Exception as exc:    # noqa: BLE001
        pytest.skip(f"transformers refuses this config: {exc}")
    ids, _ = ids_pos(b=1, t=length, offsets=(0,))
    pos = torch.arange(length)[None]
    try:
        codec = codecs_of(model)["k"]
    except Exception as exc:    # noqa: BLE001
        pytest.fail(f"codec construction failed for {rtype}: {type(exc).__name__}: {exc}")
    rot = _rotary_of(model)
    cap = capture(model, ids, pos)
    hf_inv = rot.inv_freq.float()
    same_freq = codec.inv_freq.shape == hf_inv.shape and torch.equal(codec.inv_freq, hf_inv)
    e = rel(codec.strip(cap["k"][0], pos), cap["pre_k"][0])
    note(f"future {rtype:24s} T={length:2d}: codec inv_freq == module(after fwd) {same_freq}, s codec "
         f"{codec.scaling:.4f} module {float(rot.attention_scaling):.4f}, strip err {e:.2e}")
    assert e <= 1e-5, f"{rtype} T={length}: strip error {e:.3e}"


def test_dynamic_ntk_chunked_cache_has_mixed_frequencies() -> None:
    """HF dynamic NTK is STATEFUL: the rotary module regrows inv_freq when max(position)+1 exceeds what it has seen.
    A chunked prefill to 48 tokens (max_position_embeddings 32) rotates chunks 1-2 with the base frequencies and
    chunk 3 with grown ones, so no single inv_freq strips the cache. Measured."""
    model = make_model("qwen3", rope=FUTURE["dynamic"], max_pos=FUT_MAXPOS, layers=1)
    ids, _ = ids_pos(b=1, t=48, offsets=(0,))
    pos = torch.arange(48)[None]
    cap = capture(model, ids, pos, chunks=16)
    codec = codecs_of(model)["k"]
    s = codec.strip(cap["k"][0], pos)
    per_chunk = [rel(s[..., a:a + 16, :], cap["pre_k"][0][..., a:a + 16, :]) for a in (0, 16, 32)]
    note("dynamic chunked (16/16/16) strip err per chunk: " + ", ".join(f"{x:.2e}" for x in per_chunk))
    assert per_chunk[0] <= 1e-5 and per_chunk[1] <= 1e-5 and per_chunk[2] > 1e-3


def test_codec_reads_frequencies_from_config_not_module() -> None:
    """Documents HOW the new codec gets its angles: it recomputes inv_freq from RopeSpec (theta + scaling dict) and
    never looks at the model's rotary module. A model whose rotary module is patched (e.g. a remote-code rope, or a
    module-level override) is therefore not followed; the old QwenRotaryAdapter called model.model.rotary_emb."""
    model = make_model("qwen3", layers=1)
    rot = _rotary_of(model)
    rot.inv_freq.mul_(1.01)        # simulate a model whose module frequencies differ from the config formula
    ids, pos = ids_pos()
    cap = capture(model, ids, pos)
    e = rel(codecs_of(model)["k"].strip(cap["k"][0], pos), cap["pre_k"][0])
    note(f"patched rotary module (inv_freq * 1.01): config-derived codec strip err {e:.2e}")
    assert e > 1e-3


def test_inv_freq_stays_fp32_on_load(tmp_path: Path) -> None:
    """The codec computes angles from float32 inv_freq. HF's from_pretrained(dtype=bf16) keeps the rotary buffer
    float32 (checked here on a saved tiny checkpoint per family); a whole-model ``.to(torch.bfloat16)`` would NOT, and
    the cache would then be rotated with bf16-rounded frequencies that no strip undoes at long positions (measured)."""
    from transformers import AutoModelForCausalLM

    for fam in ("qwen3", "ministral3", "ernie4_5", "glm4_moe_lite", "glm_moe_dsa"):
        d = tmp_path / fam
        make_model(fam).save_pretrained(d)
        m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16)
        assert m.model.rotary_emb.inv_freq.dtype == torch.float32, fam
    bad = make_model("qwen3", dtype=torch.bfloat16)
    bad.model.rotary_emb.inv_freq = bad.model.rotary_emb.inv_freq.to(torch.bfloat16)
    ids, pos = ids_pos(offsets=(5, 31490))
    cap = capture(bad, ids, pos)
    e = rel(codecs_of(bad)["k"].strip(cap["k"][0], pos), cap["pre_k"][0])
    note(f"hazard: bf16 inv_freq buffer (model.to(bf16)), positions up to 31498: strip err {e:.2e}")
    assert e > 0.1


# ================================================================================================= real configs
PINNED = {
    "qwen3-8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "ernie-0.3b": ("baidu/ERNIE-4.5-0.3B-PT", "b565cf6caebdb7a1eadf00100857b1ed5e044f12"),
    "ernie-21b": ("baidu/ERNIE-4.5-21B-A3B-PT", "87db95487941cb39592ee0abca3b9155a6d19c5c"),
    "ministral-3b": ("mistralai/Ministral-3-3B-Instruct-2512-BF16", "b6d637bef2393152b3da2b2fde72eecdee30557e"),
    "mistral-128b": ("mistralai/Mistral-Medium-3.5-128B", "22b2b868a15677cfa6061277ed2f653d1349a9ab"),
    "glm4.7-flash": ("zai-org/GLM-4.7-Flash", "7dd20894a642a0aa287e9827cb1a1f7f91386b67"),
    "glm5.3": ("zai-org/GLM-5.3", "ba32f8c19c8738e2c57c71798c601d477a7bf844"),
}


def real_config(name: str):  # noqa: ANN201
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig

    repo, rev = PINNED[name]
    try:
        path = hf_hub_download(repo, "config.json", revision=rev, local_files_only=True)
    except Exception:   # noqa: BLE001
        pytest.skip(f"{name}: pinned config.json not in the local HF cache")
    return AutoConfig.from_pretrained(str(Path(path).parent))


def toml_spec(name: str) -> SimpleNamespace:
    d = tomllib.loads((MODELS / f"{name}.toml").read_text())
    return SimpleNamespace(name=name, rope=d["rope"], geometry=d["geometry"], weights=d["weights"],
                           fp8_bwd_dtype=d.get("fp8_bwd_dtype"))


def real_cache_spec(name: str):  # noqa: ANN201
    cfg = real_config(name)
    spec = toml_spec(name)
    cls = MlaDsaAdapter if tomllib.loads((MODELS / f"{name}.toml").read_text())["adapter"] == "mla_dsa" else GqaAdapter
    return cfg, cls.cache_spec_for(spec, cfg)


def real_rotary(cfg):  # noqa: ANN001, ANN201
    import importlib

    text = cfg.get_text_config(decoder=True)
    mt = text.model_type
    mod = importlib.import_module(f"transformers.models.{mt}.modeling_{mt}")
    cls = next(getattr(mod, n) for n in dir(mod) if n.endswith("RotaryEmbedding") and not n.startswith("_"))
    return cls(config=text)


@pytest.mark.parametrize("name", list(PINNED))
def test_real_config_rope_specs(name: str) -> None:
    """Pinned config.json -> the adapter's cache_spec_for (TOML rope conventions) -> RotaryCodec: inv_freq and
    attention_scaling bitwise equal to the real model's rotary module built from the same config (tf 5.20.1)."""
    cfg, cache = real_cache_spec(name)
    rot = real_rotary(cfg)
    for slot in cache.slots:
        if slot.rope is None:
            continue
        codec = RotaryCodec(slot.rope, slot.head_dim)
        same = torch.equal(codec.inv_freq, rot.inv_freq.float())
        note(f"{name:13s} {slot.name:7s} conv={slot.rope.convention:11s} rotary_dim={slot.rope.rotary_dim:3d}/"
             f"{slot.head_dim:3d} theta={slot.rope.theta:.0f} s={slot.rope.attention_scaling:.6f} "
             f"module s={float(rot.attention_scaling):.6f} inv_freq bitwise={same}")
        assert same and codec.scaling == float(rot.attention_scaling)
    expect_s = {"mistral-128b": 1.4158883083359672, "ministral-3b": 1.0}.get(name, 1.0)
    assert math.isclose(cache.slots[0].rope.attention_scaling, expect_s, rel_tol=1e-12)


# ================================================================================================= (10) old adapter
def _old_cases() -> list[tuple[str, str]]:
    out = []
    for group in ("tf4", "tf5"):
        p = GOLDEN / f"old_{group}.json"
        if p.exists():
            out += [(group, k) for k in sorted(json.loads(p.read_text())) if not k.startswith("_")]
    return out


@pytest.mark.parametrize(("group", "slot_key"), _old_cases())
def test_matches_old_qwen_rotary_adapter(group: str, slot_key: str) -> None:
    """New codec (pinned config -> cache_spec_for under tf 5.20.1) vs the OLD QwenRotaryAdapter.strip_keys /
    apply_keys on the model's own rotary module (tf 4.57.3 for Qwen3 / ERNIE / Mistral, tf 5.x for GLM), random keys,
    fp32 + bf16, positions [T], [B, T] incl. 31490, 16381.. (across Ministral's original 16384) and 262000."""
    from safetensors.torch import load_file

    tensors = load_file(str(GOLDEN / f"old_{group}.safetensors"))
    meta = json.loads((GOLDEN / f"old_{group}.json").read_text())[slot_key]
    name, slot = slot_key.rsplit(".", 1)
    _, cache = real_cache_spec(name)
    sl = cache.slot(slot)
    codec = RotaryCodec(sl.rope, meta["head_dim"])
    old_inv = tensors[f"{name}.inv_freq"]
    inv_eq = torch.equal(codec.inv_freq, old_inv)
    lines = []
    for key in sorted(k[: -len(".x")] for k in tensors if k.startswith(slot_key + ".") and k.endswith(".x")):
        x, pos = tensors[f"{key}.x"], tensors[f"{key}.pos"]
        tol = FP32 if x.dtype == torch.float32 else 0.0
        for op in ("strip", "apply"):
            got = getattr(codec, op)(x, pos)
            ref = tensors[f"{key}.{op}"]
            e = rel(got, ref)
            lines.append((key.split(".", 2)[2], op, torch.equal(got, ref), e))
            if x.dtype == torch.float32:
                assert e <= tol, f"{key} {op}: {e:.3e}"
            else:
                assert e <= BF16, f"{key} {op}: {e:.3e}"
    nbit = sum(b for _, _, b, _ in lines)
    note(f"old-vs-new {slot_key:20s} inv_freq bitwise={inv_eq} (max rel {rel(codec.inv_freq, old_inv):.1e}); "
         f"{nbit}/{len(lines)} bitwise; worst rel {max(e for *_, e in lines):.2e} "
         f"[{', '.join(f'{k}:{op}' for k, op, b, _ in lines if not b) or 'all bitwise'}]")
