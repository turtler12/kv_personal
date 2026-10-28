"""Tensor parallelism of the MLA (+ DSA) MoE models of ``kvt.models.mla_dsa`` (``docs/TP.md``).

Head-sharded attention (or whole attention in ``"experts"`` mode when the world does not divide the heads),
expert-parallel MoE, tensor-parallel dense MLPs, and a streamed sharded loader. The latent / rope / indexer keys stay
REPLICATED, so the plan exposes ONE replicated KV head (``n_kv = 1``) and the rest of kvt needs no MLA case.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import Tensor, nn

from kvt.dist import tp
from kvt.dist.moe import fp8_cut, input_hook, is_moe, linear_cuts, moe_cuts, narrow_, reduce_hook, shard_moe
from kvt.dist.shard import ShardPlan, _even, _rows, _text, kv_slice, q_slice, shard_of

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from kvt.config.schema import ModelSpec

EXPERT_KEY = re.compile(r"^(?P<prefix>model\.layers\.\d+\.mlp\.experts)\.(?P<e>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)"
                        r"\.(?P<leaf>weight|weight_scale_inv)$")
"""A per-expert checkpoint key (DeepSeek / GLM layout); transformers fuses them into ``gate_up_proj`` / ``down_proj``."""
LAYER_KEY = re.compile(r"^model\.layers\.(\d+)\.")


def _dense_mlp(mlp: nn.Module) -> bool:
    return all(hasattr(mlp, n) for n in ("gate_proj", "up_proj", "down_proj")) and not is_moe(mlp)


FORCE_MODE: Literal["heads", "experts"] | None = None
"""Tests only: the :func:`mla_mode` of every world > 1 (e.g. ``"experts"`` on a model whose heads do split, to check
the expert-only split against TP 1 on the GPUs at hand)."""


def mla_mode(cfg: Any, world: int) -> Literal["heads", "experts"]:
    """``"heads"`` when ``world`` divides the attention heads (or is 1), else ``"experts"`` (attention whole)."""
    if world > 1 and FORCE_MODE is not None:
        return FORCE_MODE
    return "heads" if world == 1 or int(_text(cfg).num_attention_heads) % world == 0 else "experts"


def mla_plan(model: nn.Module, rank: int, world: int) -> ShardPlan:
    """The :class:`ShardPlan` of an MLA MoE causal LM for ``rank``: ``n_kv = 1`` replicated, local query heads, cuts."""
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
    """Shard ``model`` in place over ``world`` ranks and return its plan (also ``model._kvt_tp``); world 1 returns
    None."""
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
            mlp.register_forward_hook(reduce_hook)   # on the block: outside its compiled forward
    model._kvt_tp = plan
    return plan


def cached_checkpoint(spec: ModelSpec, n_layers: int, rename: Callable[[str], str] | None = None
                      ) -> tuple[str | None, str | None]:
    """(local checkpoint dir, None) when every needed shard is cached, else (None, why); ``rename`` maps checkpoint
    keys to model keys. Never touches the Hub, since one rank downloading would stall the group."""
    from kvt import paths
    from kvt.models.fp8_dequant import CheckpointIndex, checkpoint_dir

    hint = f"run `python -m kvt weights --model {spec.name}` first (tensor-parallel loads never download)"
    try:
        root = checkpoint_dir(spec.hf_id, spec.revision, cache_dir=str(paths.weights_cache(spec.hf_cache)),
                              local_only=True)
        index = CheckpointIndex.of(root)
    except Exception as e:   # noqa: BLE001 - any miss is reported to every rank with the hint
        return None, f"{spec.name}: no complete local snapshot at revision {spec.revision} ({e}); {hint}"
    name = rename or (lambda k: k)
    need = {f for k, f in index.weight_map.items()
            if (m := LAYER_KEY.match(name(k))) is None or int(m.group(1)) < n_layers}
    missing = sorted(f for f in need if not (index.root / f).is_file())
    if missing:
        return None, f"{spec.name}: {len(missing)} checkpoint shards missing locally, e.g. {missing[:3]}; {hint}"
    return str(root), None


@contextmanager
def fp8_regex_cache(cfg: PretrainedConfig) -> Iterator[None]:
    """Temporarily raise ``re._MAXCACHE`` to fit every FP8 ``modules_to_not_convert`` pattern (avoids recompiling)."""
    q = getattr(cfg, "quantization_config", None)
    keys = q.get("modules_to_not_convert") if isinstance(q, dict) else getattr(q, "modules_to_not_convert", None)
    old = re._MAXCACHE
    re._MAXCACHE = max(old, 4 * len(keys or ()) + 512)
    try:
        yield
    finally:
        re._MAXCACHE = old


def meta_model(cfg: PretrainedConfig, *, dtype: torch.dtype, attn: str = "sdpa") -> nn.Module:
    """The causal LM of ``cfg`` on the meta device, FP8 modules swapped in as ``from_pretrained`` would."""
    from transformers import AutoModelForCausalLM

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype, attn_implementation=attn)
    q = getattr(cfg, "quantization_config", None)
    if q is not None:
        from transformers.quantizers.auto import AutoHfQuantizer

        quantizer = AutoHfQuantizer.from_config(q, pre_quantized=True)
        with torch.device("meta"), fp8_regex_cache(cfg):
            quantizer.preprocess_model(model=model, dtype=dtype)
        model.hf_quantizer = quantizer
    return model


def _target_dtype(name: str, meta: Tensor, got: Tensor, strict_fp32: tuple[str, ...]) -> torch.dtype:
    """Checkpoint tensor dtype: FP8 and scales as stored, strict-fp32 modules float32, else the meta model's."""
    fp8 = got.element_size() == 1 and got.is_floating_point()
    if fp8 != (meta.element_size() == 1 and meta.is_floating_point()):
        raise TypeError(f"{name}: checkpoint {got.dtype} vs model {meta.dtype} (FP8 modules_to_not_convert mismatch)")
    if fp8 or name.endswith("_scale_inv"):
        return got.dtype
    if strict_fp32 and any(s in name for s in strict_fp32):
        return torch.float32
    return meta.dtype


def _read(handle: Any, key: str, cut: tuple[int, slice] | None) -> Tensor:
    """Checkpoint tensor ``key``, reading only its ``cut``."""
    if cut is None:
        return handle.get_tensor(key)
    dim, s = cut
    sl = handle.get_slice(key)
    index = (slice(None),) * dim + (slice(s.start, s.stop),)
    return sl[index]


def load_sharded(spec: ModelSpec, cfg: PretrainedConfig, *, device: torch.device | str,
                 dtype: torch.dtype = torch.bfloat16, shard: Callable[[nn.Module], ShardPlan | None] | None = None,
                 rename: Callable[[str], str] | None = None, attn: str = "sdpa") -> nn.Module:
    """This rank's shard of ``spec`` on ``device``, streamed tensor by tensor; eval mode, frozen. ``shard`` cuts the
    meta model (default :func:`shard_mla_model`), ``rename`` maps checkpoint keys to model keys (default: equal);
    keys the model class ignores on load are skipped."""
    from safetensors import safe_open

    from kvt.models.fp8_dequant import CheckpointIndex

    name = rename or (lambda k: k)
    found = cached_checkpoint(spec, int(_text(cfg).num_hidden_layers), name) if tp.is_main else None
    root, why = tp.agree_obj(found)
    if why is not None:
        raise FileNotFoundError(why)
    dev = torch.device(device)
    model = meta_model(cfg, dtype=dtype, attn=attn)
    plan = (shard or shard_mla_model)(model)
    assert plan is not None
    ignore = [re.compile(p) for p in getattr(model, "_keys_to_ignore_on_load_unexpected", None) or ()]
    n_layers = int(_text(cfg).num_hidden_layers)
    strict = tuple(getattr(model, "_keep_in_fp32_modules_strict", None) or ())
    tied = bool(getattr(_text(cfg), "tie_word_embeddings", False))
    meta = dict(model.named_parameters())
    meta.update((n, b) for n, b in model.named_buffers() if b is not None)
    expected = set(model.state_dict()) - ({"lm_head.weight"} if tied else set())
    index = CheckpointIndex.of(root)
    fused: dict[str, Tensor] = {}
    pieces: dict[str, int] = {}
    loaded: set[str] = set()
    by_shard: dict[str, list[tuple[str, str]]] = {}
    for ckpt_key, file in index.weight_map.items():
        key = name(ckpt_key)
        m = LAYER_KEY.match(key)
        if (m is not None and int(m.group(1)) >= n_layers) or any(p.search(key) for p in ignore):   # MTP / truncated
            continue
        by_shard.setdefault(file, []).append((ckpt_key, key))
    for file in sorted(by_shard):
        with safe_open(str(index.root / file), framework="pt", device="cpu") as f:
            for ckpt_key, key in by_shard[file]:
                e = EXPERT_KEY.match(key)
                if e is not None:
                    _expert_piece(f, ckpt_key, e, plan, meta, fused, pieces, dev, strict)
                    continue
                if key not in expected:
                    if tied and key == "lm_head.weight":
                        continue
                    raise KeyError(f"{spec.name}: checkpoint tensor {ckpt_key} ({key}) has no model parameter")
                if key in loaded:
                    raise KeyError(f"{spec.name}: two checkpoint tensors load {key}")
                cut = plan.cuts.get(key)
                t = _read(f, ckpt_key, cut)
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
    rotary = type(model.model.rotary_emb)
    for mod_name, mod in list(model.named_modules()):          # inv_freq computed in float32 (every rotary copy)
        if type(mod) is rotary:
            model.set_submodule(mod_name, rotary(config=model.config).to(dev))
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
    """Copy a local expert's checkpoint tensor into the fused ``gate_up_proj`` (gate then up) / ``down_proj``."""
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
    """Replace the meta parameter / buffer ``name`` by ``t``."""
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
           "shard_mla_model"]
