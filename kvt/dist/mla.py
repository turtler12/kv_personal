"""Tensor parallelism of the MLA (+ DSA) MoE text models of ``kvt.models.mla_dsa`` (GLM-4.7-Flash ``glm4_moe_lite``,
GLM-5.3 ``glm_moe_dsa``; ``docs/TP.md``): head-sharded attention, expert-parallel MoE (:mod:`kvt.dist.moe`),
tensor-parallel dense MLPs, and a streamed sharded loader (a whole 745 GB checkpoint never sits in one process).

**Layout** (rank r of ``world``, :func:`mla_plan`): attention heads ``q_slice(H, 1, world, r)``: ``q_b_proj`` (or
``q_proj`` when ``q_lora_rank`` is None) and ``kv_b_proj`` column-parallel by head, ``o_proj`` row-parallel (+
all-reduce, a forward hook, so the absorbed decode's ``o_proj`` call reduces too); ``q_a_proj``,
``kv_a_proj_with_mqa``, every norm, the rotary module and the DSA indexer (``wq_b``, ``wk``, ``k_norm``,
``weights_proj``) are replicated, so the latent, the rope key and the indexer key (the cache, the slots) are
REPLICATED and every rank's indexer picks the identical top-k from identical inputs. Dense MLPs: gate / up
column-parallel, down row-parallel (+ all-reduce). MoE blocks: :mod:`kvt.dist.moe`. Embeddings, final norm and
``lm_head`` replicated: identical logits on every rank. FP8 weights (GLM-5.3, 128 x 128 blocks) are cut with their
``weight_scale_inv`` blocks; a cut that splits a block is refused (every GLM-5.3 cut at world <= 32 is aligned:
2 heads x (192 + 256) rows = 7 blocks).

**Expert-only mode** (:func:`mla_mode` = ``"experts"``: the world does not divide the heads, e.g. GLM-4.7-Flash's 20
heads on 8 ranks): the attention is NOT cut (every rank holds and runs every head, no all-reduce after ``o_proj``),
while the MoE blocks stay expert-parallel and the dense MLPs tensor-parallel as above, so the residual stream is still
identical on every rank. The plan's ``q`` is then every head. Inference only (a SOURCE: prefill / ``to_slots``, or an
eval receiver): with the attention whole, a frozen prefix's slot gradient is already whole on every rank, which the
stage-2 gradient sync would count ``world`` times, so a training load refuses it (``MlaDsaAdapter.load``).

**The plan seen by the rest of kvt** is a :class:`~kvt.dist.shard.ShardPlan` with ONE KV head (``n_kv = 1``,
``kv = slice(0, 1)`` on every rank): MLA is MQA over the shared latent, and that KV head is replicated over all ranks
(the ``world > n_kv`` case of ``docs/TP.md``). So whole-slot views (``kvt.stats.gather``: keep rank 0's copy),
``SlotMap.shard`` (1 head block = this rank's) and the stage-2 ``GradSync`` (a replicated head's gradient is summed
over the ranks holding it: each rank's slot gradient covers its query heads only) need no MLA case. Slots and
``to_slots`` / ``from_slots`` are the whole model's.

**Loading** (:func:`load_sharded`): a meta-device model (FP8 modules swapped in by transformers' own FP8 quantizer
preprocessing, exactly as ``from_pretrained`` does), sharded by :func:`shard_mla_model`, then every checkpoint tensor
streamed onto ``device``: replicated tensors whole, sliced ones read as their slice only (``safe_open.get_slice``),
routed experts only for this rank's experts (the checkpoint's per-expert ``experts.<e>.{gate,up,down}_proj`` merged
into the fused 3-D tensors as transformers' ``qwen2_moe`` conversion does: gate rows then up rows), MTP layers past
``num_hidden_layers`` skipped. TP = 1 never comes here (``from_pretrained`` as before).
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import Tensor, nn

from kvt.dist import tp
from kvt.dist.moe import fp8_cut, input_hook, is_moe, linear_cuts, moe_cuts, narrow_, reduce_hook, shard_moe
from kvt.dist.shard import ShardPlan, kv_slice, q_slice, shard_of

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from kvt.config.schema import ModelSpec

EXPERT_KEY = re.compile(r"^(?P<prefix>model\.layers\.\d+\.mlp\.experts)\.(?P<e>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)"
                        r"\.(?P<leaf>weight|weight_scale_inv)$")
"""A per-expert checkpoint key (DeepSeek / GLM layout); transformers fuses them into ``gate_up_proj`` / ``down_proj``."""
LAYER_KEY = re.compile(r"^model\.layers\.(\d+)\.")


def _text(cfg: Any) -> Any:
    return cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg


def _even(n: int, world: int, rank: int, what: str) -> slice:
    if n % world:
        raise ValueError(f"TP world {world} does not divide {what} {n}")
    per = n // world
    return slice(rank * per, (rank + 1) * per)


def _rows(heads: slice, per: int) -> slice:
    return slice(heads.start * per, heads.stop * per)


def _dense_mlp(mlp: nn.Module) -> bool:
    return all(hasattr(mlp, n) for n in ("gate_proj", "up_proj", "down_proj")) and not is_moe(mlp)


# ------------------------------------------------------------------------------------------------- plan
FORCE_MODE: Literal["heads", "experts"] | None = None
"""Tests only: the :func:`mla_mode` of every world > 1 (e.g. ``"experts"`` on a model whose heads do split, to check
the expert-only split against TP 1 on the GPUs at hand)."""


def mla_mode(cfg: Any, world: int) -> Literal["heads", "experts"]:
    """How ``world`` ranks split the MLA model of ``cfg``: ``"heads"`` when they divide the attention heads (and at
    world 1), else ``"experts"`` (attention whole on every rank; module doc). Matches
    ``kvt.models.placement.TpDims.mode`` (whose expert-only types are those this loader supports)."""
    if world > 1 and FORCE_MODE is not None:
        return FORCE_MODE
    return "heads" if world == 1 or int(_text(cfg).num_attention_heads) % world == 0 else "experts"


def mla_plan(model: nn.Module, rank: int, world: int) -> ShardPlan:
    """The :class:`ShardPlan` of an MLA MoE causal LM (``model.model.layers``; real or meta tensors) for ``rank``:
    ``n_kv = 1`` replicated (module doc), the local query heads (every head in :func:`mla_mode` ``"experts"``), and
    per sliced tensor name its (dim, slice)."""
    text = _text(model.config)
    n_q = int(text.num_attention_heads)
    heads = mla_mode(text, world) == "heads"
    q, kv = (q_slice(n_q, 1, world, rank) if heads else slice(0, n_q)), kv_slice(1, world, rank)
    cuts: dict[str, tuple[int, slice]] = {}
    for i, layer in enumerate(model.model.layers):
        base = f"model.layers.{i}"
        attn = layer.self_attn
        qn = "q_proj" if getattr(attn, "q_lora_rank", None) is None else "q_b_proj"
        if heads:
            if getattr(attn.o_proj, "bias", None) is not None:
                raise ValueError(f"{base}: an o_proj bias is not supported under tensor parallelism")
            cuts.update(linear_cuts(getattr(attn, qn), f"{base}.self_attn.{qn}", 0, _rows(q, int(attn.qk_head_dim))))
            cuts.update(linear_cuts(attn.kv_b_proj, f"{base}.self_attn.kv_b_proj", 0,
                                    _rows(q, int(attn.qk_nope_head_dim) + int(attn.v_head_dim))))
            cuts.update(linear_cuts(attn.o_proj, f"{base}.self_attn.o_proj", 1, _rows(q, int(attn.v_head_dim))))
        mlp = layer.mlp
        if is_moe(mlp):
            cuts.update(moe_cuts(mlp, f"{base}.mlp", rank, world))
        elif _dense_mlp(mlp):
            inter = _even(int(mlp.gate_proj.weight.shape[0]), world, rank, "the MLP width")
            for proj, dim in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
                cuts.update(linear_cuts(getattr(mlp, proj), f"{base}.mlp.{proj}", dim, inter))
        else:
            raise ValueError(f"{base}: unknown MLP {type(mlp).__name__}")
    return ShardPlan(rank=rank, world=world, n_q=n_q, n_kv=1, head_dim=int(text.qk_nope_head_dim)
                     + int(text.qk_rope_head_dim), q=q, kv=kv, cuts=cuts)


def shard_mla_model(model: nn.Module, *, rank: int | None = None, world: int | None = None) -> ShardPlan | None:
    """Shard ``model`` (real or meta tensors) in place over ``world`` ranks (default: the ``tp`` group) and return its
    plan (also ``model._kvt_tp``, :func:`kvt.dist.shard.shard_of`); world 1 leaves it untouched and returns None. Local
    head counts on the attention modules (``num_heads``: the absorbed decode reshapes ``kv_b_proj`` by it), Megatron's
    f on every attention / dense MLP input, g as a forward hook on ``o_proj`` and on each dense MLP block (outside the
    block's compiled forward), the MoE blocks expert-parallel. In :func:`mla_mode` ``"experts"`` the attention modules
    are left whole (no cut, no hook)."""
    rank = tp.rank if rank is None else rank
    world = tp.world if world is None else world
    if world == 1:
        return None
    if shard_of(model) is not None:
        raise ValueError("model is already sharded")
    plan = mla_plan(model, rank, world)
    heads = plan.n_q_local < plan.n_q
    for name, (dim, s) in plan.cuts.items():
        narrow_(model, name, dim, s)
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        if heads:
            attn.num_heads = plan.n_q_local
            attn.register_forward_pre_hook(input_hook, with_kwargs=True)
            attn.o_proj.register_forward_hook(reduce_hook)
        mlp = layer.mlp
        if is_moe(mlp):
            shard_moe(mlp, f"model.layers.{i}.mlp", plan.cuts)
        else:
            if hasattr(mlp, "intermediate_size"):
                mlp.intermediate_size = int(mlp.gate_proj.weight.shape[0])
            mlp.register_forward_pre_hook(input_hook, with_kwargs=True)
            mlp.register_forward_hook(reduce_hook)   # on the block: outside its compiled forward (kvt.models.fuse)
    model._kvt_tp = plan
    return plan


# ------------------------------------------------------------------------------------------------- placement
def tp_dims(hf_config: PretrainedConfig, weights: str) -> dict[str, float]:
    """Sizing of an MLA MoE model for ``kvt.models.placement.tp_layout`` from its config alone (no torch work):
    ``n_q`` (query heads: a TP degree must divide them), ``n_experts`` (routed experts per MoE layer: also divided),
    ``replicated_bytes`` R (on every rank: embedding + lm_head in bf16, and per layer the latent projections
    ``q_a_proj`` + ``kv_a_proj_with_mqa``, the norms, the router and, on DSA models, the indexer), ``total_bytes`` W
    (every decoder-layer parameter). Per rank: ``R + (W - R) / N``. Decoder-layer linears count 1 byte per
    parameter for ``fp8_native`` (2 otherwise); routers / norms / ``weights_proj`` stay bf16 (FP8 scales ignored:
    < 0.01 %)."""
    t = _text(hf_config)
    lin = 1.0 if weights == "fp8_native" else 2.0
    d, n_q, n_layers = int(t.hidden_size), int(t.num_attention_heads), int(t.num_hidden_layers)
    q_lora = getattr(t, "q_lora_rank", None)
    lat, rope = int(t.kv_lora_rank), int(t.qk_rope_head_dim)
    nope, v = int(t.qk_nope_head_dim), int(t.v_head_dim)
    vocab = int(t.vocab_size)
    table = 2.0 * vocab * d * (1 if getattr(t, "tie_word_embeddings", False) else 2)
    rep_attn = lin * (d * (lat + rope) + (d * q_lora if q_lora else 0)) + 2.0 * (lat + (q_lora or 0) + 2 * d)
    if getattr(t, "index_n_heads", None):
        ih, idim = int(t.index_n_heads), int(t.index_head_dim)
        rep_attn += lin * ((q_lora or d) * ih * idim + d * idim) + 2.0 * (d * ih + 2 * idim)
    sharded_attn = lin * ((q_lora or d) * n_q * (nope + rope) + lat * n_q * (nope + v) + n_q * v * d)
    types_ = list(getattr(t, "mlp_layer_types", None) or [])
    if not types_:
        first = int(getattr(t, "first_k_dense_replace", 0))
        types_ = ["dense"] * first + ["sparse"] * (n_layers - first)
    n_exp = int(getattr(t, "n_routed_experts", 0) or 0)
    moe_i, dense_i = int(getattr(t, "moe_intermediate_size", 0) or 0), int(t.intermediate_size)
    shared = int(getattr(t, "n_shared_experts", 0) or 0)
    rep = table + n_layers * rep_attn
    total = table + n_layers * (rep_attn + sharded_attn)
    for kind in types_[:n_layers]:
        if kind == "sparse":
            router = 4.0 * n_exp * d
            rep += router
            total += router + lin * 3 * d * moe_i * (n_exp + shared)
        else:
            total += lin * 3 * d * dense_i
    return {"n_q": float(n_q), "n_experts": float(n_exp), "replicated_bytes": rep, "total_bytes": total}


# ------------------------------------------------------------------------------------------------- loading
def cached_checkpoint(spec: ModelSpec, n_layers: int) -> tuple[str | None, str | None]:
    """(checkpoint directory, None) of ``spec`` from the LOCAL cache with every shard holding one of its first
    ``n_layers`` decoder layers (or a non-layer tensor) present, or (None, why):
    no Hub request and no download (a rank resolving or fetching 745 GB alone while the others wait in a collective
    would hold the whole group; the account's Hub API rate limit also fails such calls). Fetch first with
    ``python -m kvt weights --model <name>``."""
    from kvt import paths
    from kvt.models.fp8_dequant import CheckpointIndex, checkpoint_dir

    hint = f"run `python -m kvt weights --model {spec.name}` first (tensor-parallel loads never download)"
    try:
        root = checkpoint_dir(spec.hf_id, spec.revision, cache_dir=str(paths.weights_cache(spec.hf_cache)),
                              local_only=True)
        index = CheckpointIndex.of(root)
    except Exception as e:   # noqa: BLE001 - any miss is reported to every rank with the hint
        return None, f"{spec.name}: no complete local snapshot at revision {spec.revision} ({e}); {hint}"
    need = {f for k, f in index.weight_map.items() if (m := LAYER_KEY.match(k)) is None or int(m.group(1)) < n_layers}
    missing = sorted(f for f in need if not (index.root / f).is_file())
    if missing:
        return None, f"{spec.name}: {len(missing)} checkpoint shards missing locally, e.g. {missing[:3]}; {hint}"
    return str(root), None


@contextmanager
def fp8_regex_cache(cfg: PretrainedConfig) -> Iterator[None]:
    """Python's ``re`` compile cache raised (``re._MAXCACHE``, read at call time) to hold every pattern transformers'
    FP8 quantizer preprocessing matches, then restored. ``should_convert_module`` runs ``re.match(f"{key}\\.")`` and
    ``re.match(key)`` for every module against every ``modules_to_not_convert`` key: GLM-5.3 lists 541 keys, i.e. 1082
    patterns, over the stock 512-entry cache, so each match recompiled (~39 s of the 78-layer meta model, ~2 s with
    the cache). Only the compile cache changes: same patterns, same matches, same modules. A no-op without an FP8
    ``quantization_config`` or when the stock cache already fits."""
    q = getattr(cfg, "quantization_config", None)
    keys = q.get("modules_to_not_convert") if isinstance(q, dict) else getattr(q, "modules_to_not_convert", None)
    old = re._MAXCACHE
    re._MAXCACHE = max(old, 4 * len(keys or ()) + 512)
    try:
        yield
    finally:
        re._MAXCACHE = old


def meta_model(cfg: PretrainedConfig, *, dtype: torch.dtype) -> nn.Module:
    """The whole causal LM of ``cfg`` on the meta device, FP8 modules swapped in when ``cfg`` carries a
    ``quantization_config`` (transformers' FP8 quantizer preprocessing, the step ``from_pretrained`` runs before
    loading weights)."""
    from transformers import AutoModelForCausalLM

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype, attn_implementation="sdpa")
    q = getattr(cfg, "quantization_config", None)
    if q is not None:
        from transformers.quantizers.auto import AutoHfQuantizer

        quantizer = AutoHfQuantizer.from_config(q, pre_quantized=True)
        with torch.device("meta"), fp8_regex_cache(cfg):
            quantizer.preprocess_model(model=model, dtype=dtype)
        model.hf_quantizer = quantizer
    return model


def _target_dtype(name: str, meta: Tensor, got: Tensor, strict_fp32: tuple[str, ...]) -> torch.dtype:
    """The dtype a checkpoint tensor takes: FP8 stays FP8 (and must be expected so), scales keep their stored dtype,
    ``_keep_in_fp32_modules_strict`` tensors float32, the rest the meta model's dtype."""
    fp8 = got.element_size() == 1 and got.is_floating_point()
    if fp8 != (meta.element_size() == 1 and meta.is_floating_point()):
        raise TypeError(f"{name}: checkpoint {got.dtype} vs model {meta.dtype} (FP8 modules_to_not_convert mismatch)")
    if fp8 or name.endswith("_scale_inv"):
        return got.dtype
    if strict_fp32 and any(s in name for s in strict_fp32):
        return torch.float32
    return meta.dtype


def _read(handle: Any, key: str, cut: tuple[int, slice] | None) -> Tensor:
    """Checkpoint tensor ``key`` (its ``cut`` only: a slice read, never the whole tensor)."""
    if cut is None:
        return handle.get_tensor(key)
    dim, s = cut
    sl = handle.get_slice(key)
    index = (slice(None),) * dim + (slice(s.start, s.stop),)
    return sl[index]


def load_sharded(spec: ModelSpec, cfg: PretrainedConfig, *, device: torch.device | str,
                 dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """This rank's shard of ``spec`` (an MLA MoE checkpoint, bf16 or FP8 native) on ``device``, eval mode, frozen
    (module doc). ``cfg`` = the (FP8-fixed) config ``MlaDsaAdapter.load`` built. The checkpoint directory is
    resolved by rank 0 (:func:`cached_checkpoint`) and shared."""
    from safetensors import safe_open

    from kvt.models.fp8_dequant import CheckpointIndex

    found = cached_checkpoint(spec, int(_text(cfg).num_hidden_layers)) if tp.is_main else None
    root, why = tp.agree_obj(found)
    if why is not None:
        raise FileNotFoundError(why)
    dev = torch.device(device)
    model = meta_model(cfg, dtype=dtype)
    plan = shard_mla_model(model)
    assert plan is not None
    n_layers = int(_text(cfg).num_hidden_layers)
    strict = tuple(getattr(model, "_keep_in_fp32_modules_strict", None) or ())
    tied = bool(getattr(_text(cfg), "tie_word_embeddings", False))
    meta = dict(model.named_parameters())
    meta.update((n, b) for n, b in model.named_buffers() if b is not None)
    expected = set(model.state_dict()) - ({"lm_head.weight"} if tied else set())   # params + persistent buffers
    index = CheckpointIndex.of(root)
    fused: dict[str, Tensor] = {}
    pieces: dict[str, int] = {}
    loaded: set[str] = set()
    by_shard: dict[str, list[str]] = {}
    for key, shard in index.weight_map.items():
        m = LAYER_KEY.match(key)
        if m is not None and int(m.group(1)) >= n_layers:     # MTP / truncated layers
            continue
        by_shard.setdefault(shard, []).append(key)
    for shard in sorted(by_shard):
        with safe_open(str(index.root / shard), framework="pt", device="cpu") as f:
            for key in by_shard[shard]:
                e = EXPERT_KEY.match(key)
                if e is not None:
                    _expert_piece(f, key, e, plan, meta, fused, pieces, dev, strict)
                    continue
                if key not in expected:
                    if tied and key == "lm_head.weight":
                        continue
                    raise KeyError(f"{spec.name}: checkpoint tensor {key} has no model parameter")
                cut = plan.cuts.get(key)
                t = _read(f, key, cut)
                t = t.to(device=dev, dtype=_target_dtype(key, meta[key], t, strict))
                _set(model, key, t, meta[key])
                loaded.add(key)
    for name, t in fused.items():
        need = int(meta[name].shape[0]) * (2 if ".gate_up_proj" in name else 1)
        if pieces[name] != need:
            raise KeyError(f"{spec.name}: {name}: {pieces[name]} of {need} expert pieces in the checkpoint")
        _set(model, name, t, meta[name])
        loaded.add(name)
    missing = expected - loaded
    if missing:
        raise KeyError(f"{spec.name}: {len(missing)} model tensors not in the checkpoint, e.g. {sorted(missing)[:5]}")
    rotary = model.model.rotary_emb
    model.model.rotary_emb = type(rotary)(config=model.config).to(dev)     # inv_freq float32, computed
    if tied:
        model.lm_head.weight = model.model.embed_tokens.weight
    left = [n for n, p in [*model.named_parameters(), *model.named_buffers()] if p.is_meta]
    if left:
        raise RuntimeError(f"{spec.name}: tensors left on the meta device: {left[:5]}")
    quantizer = getattr(model, "hf_quantizer", None)
    if quantizer is not None:
        quantizer.postprocess_model(model)
    model.eval()
    model.requires_grad_(False)
    return model


def _expert_piece(f: Any, key: str, m: re.Match, plan: ShardPlan, meta: Mapping[str, Tensor],
                  fused: dict[str, Tensor], pieces: dict[str, int], dev: torch.device,
                  strict: tuple[str, ...]) -> None:
    """One per-expert checkpoint tensor into this rank's fused ``gate_up_proj`` (gate rows, then up rows) /
    ``down_proj`` (+ ``_scale_inv``), when the expert is local."""
    prefix, e, proj, leaf = m.group("prefix"), int(m.group("e")), m.group("proj"), m.group("leaf")
    target = f"{prefix}.{'down_proj' if proj == 'down_proj' else 'gate_up_proj'}" + (
        "" if leaf == "weight" else "_scale_inv")
    if target not in meta:
        raise KeyError(f"checkpoint tensor {key}: the model has no {target}")
    own = plan.cuts[f"{prefix}.gate_up_proj"][1]
    if not own.start <= e < own.stop:
        return
    t = f.get_tensor(key)
    ref = meta[target]
    t = t.to(device=dev, dtype=_target_dtype(target, ref, t, strict))
    buf = fused.get(target)
    if buf is None:
        buf = fused[target] = torch.empty(ref.shape, dtype=t.dtype, device=dev)
    row = buf[e - own.start]
    if proj == "down_proj":
        row.copy_(t)
    else:
        half = int(row.shape[0]) // 2
        if int(t.shape[0]) != half:
            raise ValueError(f"{key}: {tuple(t.shape)} is not half of {target}'s {tuple(row.shape)}")
        (row[:half] if proj == "gate_proj" else row[half:]).copy_(t)
    pieces[target] = pieces.get(target, 0) + 1


def _set(model: nn.Module, name: str, t: Tensor, meta: Tensor) -> None:
    """Replace the meta parameter / buffer ``name`` by ``t`` (shapes must agree)."""
    if tuple(t.shape) != tuple(meta.shape):
        raise ValueError(f"{name}: checkpoint shape {tuple(t.shape)} != this rank's {tuple(meta.shape)}")
    mod_name, _, leaf = name.rpartition(".")
    mod = model.get_submodule(mod_name)
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(t, requires_grad=False)
    elif leaf in mod._buffers:
        mod._buffers[leaf] = t
    else:
        raise KeyError(f"{name}: no such parameter or buffer")


__all__ = ["EXPERT_KEY", "cached_checkpoint", "fp8_cut", "load_sharded", "meta_model", "mla_mode", "mla_plan",
           "shard_mla_model", "tp_dims"]
