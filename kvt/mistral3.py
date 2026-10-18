# pyright: reportMissingImports=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""Ministral-3 / Mistral-Medium-3.5 TEXT models on transformers 4.57 (1018; tonight's pair ministral-3B -> mistral-128B).

Both checkpoints are ``Mistral3ForConditionalGeneration`` (Pixtral vision + text) whose ``text_config.model_type`` is
``ministral3``, which 4.57 does not have. In transformers 5.x (``models/ministral3/modular_ministral3.py``) it is
``MistralForCausalLM`` plus Llama-4 query scaling AFTER RoPE (keys, and so the KV cache, are plain RoPE'd keys):

    q *= 1 + beta * log(1 + floor(position / original_max_position_embeddings))      (beta = llama_4_scaling_beta)

This module rebuilds exactly that on 4.57:

* :func:`mistral_config` -- ``text_config`` -> a 4.57 ``MistralConfig`` (``rope_parameters`` -> ``rope_theta`` +
  ``rope_scaling`` (yarn), minus ``llama_4_scaling_beta`` / ``type``, which are kept as ``llama_4_scaling_beta`` /
  ``llama_4_original_max`` attributes). 4.57's ``_compute_yarn_parameters`` on that dict equals 5.6's on
  ``rope_parameters`` (tests/kvt/test_mistral3.py checks logits against the 5.6.2 reference).
* :class:`Ministral3Attention` -- 4.57 ``MistralAttention`` + the query scaling (skipped when beta == 0: then it IS
  ``MistralAttention.forward``; 5.6 multiplies by exactly 1.0). Positions = the ``position_ids`` the decoder layer
  passes (4.57 ``MistralModel`` always passes them; ``cache_position`` is the fallback).
* :class:`Ministral3ForCausalLM` -- ``MistralForCausalLM`` with every layer's attention re-classed (no new params).
* :func:`load_ministral3` -- meta-device build, then the HF ``model-*.safetensors`` shards are streamed one TENSOR at a
  time (``safe_open`` mmap; vision tower / projector skipped; keys ``language_model.model.*`` (3B) and
  ``model.language_model.*`` (128B) -> ``model.*``) straight to the owning module's device; FP8 e4m3 weights are
  DEQUANTIZED to bf16 with the 5.x convention (``integrations/finegrained_fp8.py`` ``Fp8Dequantize``:
  ``w = w_fp8.to(scale.dtype) * weight_scale_inv``; per-tensor here, ``weight_block_size`` null); the static
  ``activation_scale`` is dropped (bf16 compute, so the model can be back-propagated through). Peak host RAM ~ one
  tensor (the 3.2 GB embedding); the dequant runs on the destination device.
* :func:`receiver_device_map` -- N GPUs: embeddings (+ rotary) on the first, decoder layers split by count with the
  first GPU taking a smaller share (``KVT_RECEIVER_GPU0_SHARE``, default 0.6 of a full share: it also holds the source
  model and the map), final norm + lm_head on the last; accelerate ``dispatch_model`` hooks make a plain
  ``model(input_ids)`` run across the GPUs (``kvt.decode.layer_device`` reads the hooks' execution devices).
* :func:`load_tokenizer` -- the 128B's ``tokenizer.json`` (its ``tokenizer_config`` names the 5.x-only
  ``TokenizersBackend``) as a ``PreTrainedTokenizerFast`` for BOTH models (same 131,072 ids; only the names of ids
  34-37 differ in the 3B's file), BOS ``<s>`` prepended like both official tokenizers (``add_bos_token``).
"""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Any

MODEL_TYPES = ("ministral3",)
_SKIP = ("vision_tower", "multi_modal_projector")
_PREFIXES = (("model.language_model.", "model."), ("language_model.model.", "model."),
             ("language_model.lm_head.", "lm_head."), ("lm_head.", "lm_head."))
_TEXT_KEYS = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
              "head_dim", "hidden_act", "max_position_embeddings", "rms_norm_eps", "tie_word_embeddings", "vocab_size",
              "attention_dropout", "sliding_window", "initializer_range", "use_cache", "bos_token_id", "eos_token_id",
              "pad_token_id")
# the tokenizer both models use (the 128B's tokenizer.json; see load_tokenizer)
TOKENIZER_REPO = ("mistralai/Mistral-Medium-3.5-128B", "22b2b868a15677cfa6061277ed2f653d1349a9ab")
SPECIAL = {"unk": ("<unk>", 0), "bos": ("<s>", 1), "eos": ("</s>", 2), "pad": ("<pad>", 11)}


# ---------------------------------------------------------------------------------------------- config / model
def text_config_dict(config: Any) -> dict[str, Any]:
    """The text config of a Mistral3 checkpoint config (a ``config.json`` dict, or already a text config dict)."""
    if isinstance(config, (str, Path)):
        import json

        config = json.loads(Path(config).read_text())
    text = config.get("text_config", config)
    if text.get("model_type") not in MODEL_TYPES:
        raise ValueError(f"not a ministral3 text config: model_type={text.get('model_type')!r}")
    return dict(text)


def mistral_config(text: dict[str, Any]) -> Any:
    """``text_config`` (ministral3) -> transformers 4.57 ``MistralConfig`` (+ ``llama_4_scaling_beta`` /
    ``llama_4_original_max`` / ``kvt_family`` attributes)."""
    from transformers import MistralConfig

    rp = dict(text.get("rope_parameters") or {})
    beta = float(rp.pop("llama_4_scaling_beta", 0.0) or 0.0)
    theta = float(rp.pop("rope_theta", text.get("rope_theta", 10_000.0)))
    rp.pop("type", None)
    rope_type = rp.pop("rope_type", "default")
    original_max = rp.get("original_max_position_embeddings") or text.get("max_position_embeddings")
    rope_scaling = None if rope_type == "default" else {"rope_type": rope_type, **rp}
    kw = {k: text[k] for k in _TEXT_KEYS if k in text}
    cfg = MistralConfig(**kw, rope_theta=theta, rope_scaling=rope_scaling)
    cfg.llama_4_scaling_beta = beta
    cfg.llama_4_original_max = int(original_max) if original_max else None
    cfg.kvt_family = "ministral3"
    return cfg


def llama4_query_scale(position_ids: Any, beta: float, original_max: int) -> Any:
    """5.x ``get_llama_4_attn_scale``: ``[batch, 1, seq, 1]`` = 1 + beta * log(1 + floor(pos / original_max))."""
    import torch

    scaling = 1 + beta * torch.log(1 + torch.floor(position_ids / original_max))
    return scaling[:, None, :, None]


def _attention_class() -> Any:
    from transformers.models.mistral.modeling_mistral import (
        ALL_ATTENTION_FUNCTIONS,
        MistralAttention,
        apply_rotary_pos_emb,
        eager_attention_forward,
    )

    class Ministral3Attention(MistralAttention):
        """4.57 ``MistralAttention`` + the ministral3 Llama-4 query scaling after RoPE (5.x ``Ministral3Attention``)."""

        def forward(self, hidden_states: Any, position_embeddings: Any, attention_mask: Any,
                    past_key_values: Any = None, cache_position: Any = None, **kwargs: Any) -> Any:
            beta = float(getattr(self.config, "llama_4_scaling_beta", 0.0) or 0.0)
            if beta == 0.0:  # 5.x multiplies by exactly 1.0: the plain Mistral attention
                return super().forward(hidden_states, position_embeddings, attention_mask,
                                       past_key_values=past_key_values, cache_position=cache_position, **kwargs)
            position_ids = kwargs.get("position_ids")
            if position_ids is None:
                if cache_position is None:
                    raise ValueError("ministral3 query scaling needs position_ids (or cache_position)")
                position_ids = cache_position.unsqueeze(0)
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)

            query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
            scale = llama4_query_scale(position_ids.to(query_states.device), beta, self.config.llama_4_original_max)
            query_states = query_states * scale.to(query_states.dtype)

            if past_key_values is not None:
                cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
                key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx,
                                                                  cache_kwargs)

            attention_interface = eager_attention_forward
            if self.config._attn_implementation != "eager":
                attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
            attn_output, attn_weights = attention_interface(
                self, query_states, key_states, value_states, attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout, scaling=self.scaling,
                sliding_window=getattr(self.config, "sliding_window", None), **kwargs,
            )
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            return self.o_proj(attn_output), attn_weights

    return Ministral3Attention


_CLASSES: dict[str, Any] = {}


def ministral3_classes() -> tuple[Any, Any]:
    """(Ministral3Attention, Ministral3ForCausalLM), built lazily (transformers is imported only here)."""
    if not _CLASSES:
        from transformers import MistralForCausalLM

        attn = _attention_class()

        class Ministral3ForCausalLM(MistralForCausalLM):
            """4.57 ``MistralForCausalLM`` whose attentions are :class:`Ministral3Attention` (same parameters)."""

            def __init__(self, config: Any) -> None:
                super().__init__(config)
                for layer in self.model.layers:
                    layer.self_attn.__class__ = attn  # re-class: no new parameters, no re-initialisation

        _CLASSES.update(attention=attn, causal_lm=Ministral3ForCausalLM)
    return _CLASSES["attention"], _CLASSES["causal_lm"]


def build_model(config: Any, *, device: Any = None, dtype: Any = None) -> Any:
    """A randomly initialised :class:`Ministral3ForCausalLM` (``device="meta"``: no storage)."""
    import torch

    from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding

    _attn, cls = ministral3_classes()
    if dtype is not None:
        config.torch_dtype = dtype
    if device is None:
        model = cls(config)
    else:
        with torch.device(device):
            model = cls(config)
    if dtype is None or str(device) == "meta":
        return model
    model = model.to(dtype)
    dev = model.model.embed_tokens.weight.device  # the rotary inv_freq stays float32 (as from_pretrained keeps it)
    model.model.rotary_emb = MistralRotaryEmbedding(config=model.config, device=dev)
    return model


# ---------------------------------------------------------------------------------------------- device map
def receiver_devices(device: str) -> list[str]:
    """GPUs the receiver spans. ``KVT_RECEIVER_GPUS`` ("0,1,2") overrides; else a ``cuda`` device means EVERY visible
    GPU (``cuda:0`` is the first of them); any other device (cpu, an explicit list) is used as given."""
    env = os.environ.get("KVT_RECEIVER_GPUS", "").strip()
    if env:
        return [d if d.startswith(("cuda", "cpu")) else f"cuda:{d}" for d in (x.strip() for x in env.split(",")) if d]
    if "," in device:
        return [d.strip() for d in device.split(",") if d.strip()]
    if device.startswith("cuda"):
        import torch

        n = torch.cuda.device_count()
        if n > 1:
            return [f"cuda:{i}" for i in range(n)]
    return [device]


def receiver_device_map(n_layers: int, devices: list[str], *, first_share: float | None = None) -> dict[str, str]:
    """Module -> device for :class:`Ministral3ForCausalLM` over ``devices``: embeddings + rotary on the first device,
    decoder layers in contiguous blocks (the first device a ``first_share`` fraction of a full share), final norm +
    lm_head on the last device."""
    if not devices:
        raise ValueError("no devices")
    if first_share is None:
        first_share = float(os.environ.get("KVT_RECEIVER_GPU0_SHARE", "0.6"))
    n_dev = len(devices)
    weights = [first_share if (i == 0 and n_dev > 1) else 1.0 for i in range(n_dev)]
    total = sum(weights)
    counts = [int(round(n_layers * w / total)) for w in weights]
    counts[-1] += n_layers - sum(counts)  # rounding remainder to the last device
    if min(counts) < 0:
        raise ValueError(f"cannot split {n_layers} layers over {devices} with first_share={first_share}")
    dmap = {"model.embed_tokens": devices[0], "model.rotary_emb": devices[0]}
    layer = 0
    for dev, c in zip(devices, counts):
        for _ in range(c):
            dmap[f"model.layers.{layer}"] = dev
            layer += 1
    dmap.update({"model.norm": devices[-1], "lm_head": devices[-1]})
    return dmap


def module_device(dmap: dict[str, str], name: str) -> str:
    """The device of parameter/module ``name`` under ``dmap`` (longest matching module prefix)."""
    best = None
    for mod, dev in dmap.items():
        if (name == mod or name.startswith(mod + ".")) and (best is None or len(mod) > len(best[0])):
            best = (mod, dev)
    if best is None:
        raise KeyError(f"{name} is not covered by the device map")
    return best[1]


# ---------------------------------------------------------------------------------------------- weights
def remap_key(key: str) -> str | None:
    """Checkpoint key -> ``Ministral3ForCausalLM`` parameter name (None = not a text-model weight / a scale)."""
    if any(s in key for s in _SKIP):
        return None
    for old, new in _PREFIXES:
        if key.startswith(old):
            return new + key[len(old):]
    return None


def dequantize_fp8(weight: Any, scale_inv: Any, *, dtype: Any) -> Any:
    """5.x ``Fp8Dequantize`` for a per-tensor (or per-block) ``weight_scale_inv``: ``w.to(scale.dtype) * scale``,
    then cast to ``dtype``."""
    rows, cols = weight.shape[-2:]
    scales = scale_inv
    if scales.numel() == 1:
        block_m, block_n = rows, cols
    else:
        block_m, block_n = rows // scales.shape[-2], cols // scales.shape[-1]
    q = weight.to(scales.dtype)
    reshaped = q.reshape(-1, rows // block_m, block_m, cols // block_n, block_n)
    expanded = scales.reshape(-1, rows // block_m, cols // block_n).unsqueeze(-1).unsqueeze(2)
    return (reshaped * expanded).reshape(q.shape).to(dtype)


def _is_fp8(t: Any) -> bool:
    import torch

    return t.dtype in {getattr(torch, n) for n in ("float8_e4m3fn", "float8_e5m2") if hasattr(torch, n)}


def _set_tensor(model: Any, name: str, tensor: Any) -> None:
    import torch

    mod_name, _, leaf = name.rpartition(".")
    mod = model.get_submodule(mod_name)
    if leaf in mod._parameters:
        old = mod._parameters[leaf]
        if tuple(old.shape) != tuple(tensor.shape):
            raise ValueError(f"{name}: checkpoint shape {tuple(tensor.shape)} != model {tuple(old.shape)}")
        mod._parameters[leaf] = torch.nn.Parameter(tensor, requires_grad=old.requires_grad)
    elif leaf in mod._buffers:
        mod._buffers[leaf] = tensor
    else:
        raise KeyError(f"{name}: no such parameter")


def load_weights(model: Any, snapshot: str | Path, dmap: dict[str, str], *, dtype: Any) -> dict[str, int]:
    """Stream the snapshot's ``model.safetensors.index.json`` shards into ``model`` (meta or materialised), one tensor
    at a time, each to its ``dmap`` device in ``dtype`` (FP8 dequantized there). Returns counts."""
    import json

    import torch
    from safetensors import safe_open

    snapshot = Path(snapshot)
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
    else:  # single-file checkpoint (tests)
        single = snapshot / "model.safetensors"
        with safe_open(str(single), framework="pt", device="cpu") as f:
            weight_map = {k: single.name for k in f.keys()}
    wanted: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key, shard in weight_map.items():
        name = remap_key(key)
        if name is None or key.endswith((".weight_scale_inv", ".activation_scale", "_scale_inv")):
            continue
        wanted[shard].append((key, name))
    expected = {n for n, _ in model.named_parameters()}
    if getattr(model.config, "tie_word_embeddings", False):
        expected.discard("lm_head.weight")
    handles: dict[str, Any] = {}

    def handle(shard: str) -> Any:
        if shard not in handles:
            handles[shard] = safe_open(str(snapshot / shard), framework="pt", device="cpu").__enter__()
        return handles[shard]

    loaded, dequantized = set(), 0
    try:
        for shard in sorted(wanted):
            f = handle(shard)
            for key, name in wanted[shard]:
                if name not in expected:
                    if name == "lm_head.weight":  # tied model: the checkpoint's lm_head copy is not used
                        continue
                    raise KeyError(f"checkpoint tensor {key} -> {name} has no model parameter")
                dev = torch.device(module_device(dmap, name))
                t = f.get_tensor(key)
                if _is_fp8(t):
                    skey = key[: -len("weight")] + "weight_scale_inv" if key.endswith("weight") else key + "_scale_inv"
                    if skey not in weight_map:
                        raise KeyError(f"{key} is FP8 but {skey} is missing")
                    scale = handle(weight_map[skey]).get_tensor(skey).to(dev)
                    t = dequantize_fp8(t.to(dev), scale, dtype=dtype)
                    dequantized += 1
                else:
                    t = t.to(device=dev, dtype=dtype)
                _set_tensor(model, name, t)
                loaded.add(name)
                del t
    finally:
        for h in handles.values():
            h.__exit__(None, None, None)
    missing = expected - loaded
    if missing:
        raise KeyError(f"{len(missing)} model parameters not in the checkpoint, e.g. {sorted(missing)[:5]}")
    return {"tensors": len(loaded), "fp8_dequantized": dequantized}


def _finish(model: Any, dmap: dict[str, str], *, force_hooks: bool = False) -> Any:
    """Rotary buffers (computed, not stored) on the embedding device, tied lm_head, eval mode, accelerate hooks."""
    import torch
    from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding

    dev0 = torch.device(dmap["model.embed_tokens"])
    model.model.rotary_emb = MistralRotaryEmbedding(config=model.config, device=dev0)
    if getattr(model.config, "tie_word_embeddings", False):
        if module_device(dmap, "lm_head") != dmap["model.embed_tokens"]:
            raise ValueError("a tied model needs lm_head on the embedding device")
        model.lm_head.weight = model.model.embed_tokens.weight
    leftover = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    if leftover:
        raise RuntimeError(f"tensors left on the meta device: {leftover[:5]}")
    model.eval()
    if len(set(dmap.values())) > 1 or force_hooks:  # as from_pretrained(device_map=...): accelerate hooks
        from accelerate import dispatch_model

        dispatch_model(model, device_map=dmap, skip_keys=model._skip_keys_device_placement, force_hooks=force_hooks)
    return model


def snapshot_path(model_id: str, revision: str, *, local_files_only: bool, weights: bool = True) -> Path:
    """The pinned snapshot (configs + tokenizer; + the HF-format ``model-*.safetensors`` shards when ``weights`` --
    never the duplicate ``consolidated*.safetensors`` Mistral-format weights)."""
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "*.jinja", "tokenizer*"] + (["model-*.safetensors", "model.safetensors"] if weights else [])
    return Path(snapshot_download(repo_id=model_id, revision=revision, local_files_only=local_files_only,
                                  allow_patterns=patterns))


def load_ministral3(spec: Any, *, device: str = "cuda:0", dtype: str | Any = "bfloat16",
                    local_files_only: bool = False, snapshot: str | Path | None = None,
                    devices: list[str] | None = None) -> Any:
    """Load a pinned Mistral3 checkpoint's TEXT model as a :class:`kvt.modeling.LoadedCheckpoint` (bf16, dequantized,
    over :func:`receiver_devices` (``device``) with :func:`receiver_device_map`)."""
    import torch

    from .modeling import LoadedCheckpoint, assert_expected_shape, infer_model_shape

    rt = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "float32": torch.float32, "fp32": torch.float32,
          "float16": torch.float16}.get(dtype, dtype) if isinstance(dtype, str) else dtype
    snap = Path(snapshot) if snapshot is not None else snapshot_path(spec.model_id, spec.revision,
                                                                      local_files_only=local_files_only)
    cfg = mistral_config(text_config_dict(snap / "config.json"))
    assert_expected_shape(spec, infer_model_shape(cfg))
    # only a model too big for one GPU (the 128B receiver) spreads over GPUs; the 3B source stays on ``device``
    multi = spec.model_id.startswith("mistralai/Mistral-Medium")
    devs = devices if devices is not None else (receiver_devices(device) if multi else [device])
    dmap = receiver_device_map(cfg.num_hidden_layers, devs) if len(devs) > 1 else {
        "model.embed_tokens": devs[0], "model.rotary_emb": devs[0], "model.layers": devs[0], "model.norm": devs[0],
        "lm_head": devs[0]}
    cfg._attn_implementation = "sdpa"
    model = build_model(cfg, device="meta", dtype=rt)
    stats = load_weights(model, snap, dmap, dtype=rt)
    model = _finish(model, dmap)
    print(f"[mistral3] {spec.model_id}: {stats['tensors']} tensors ({stats['fp8_dequantized']} FP8 -> {rt}) over "
          f"{sorted(set(dmap.values()))}", flush=True)
    return LoadedCheckpoint(spec=spec, tokenizer=load_tokenizer(local_files_only=local_files_only), model=model,
                            config=cfg, model_kwargs={"device_map": dmap, "dtype": rt})


# ---------------------------------------------------------------------------------------------- tokenizer
def load_tokenizer(*, local_files_only: bool = False, tokenizer_file: str | Path | None = None) -> Any:
    """The shared Mistral3 tokenizer (see the module docstring): ``PreTrainedTokenizerFast`` over the 128B's
    ``tokenizer.json`` with ``<unk>``=0, ``<s>``=1, ``</s>``=2, ``<pad>``=11, BOS prepended (``<s> $A``), and the
    128B's chat template attached."""
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast

    if tokenizer_file is None:
        snap = snapshot_path(*TOKENIZER_REPO, local_files_only=local_files_only, weights=False)
        tokenizer_file = snap / "tokenizer.json"
    tokenizer_file = Path(tokenizer_file)
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_file), unk_token=SPECIAL["unk"][0], bos_token=SPECIAL["bos"][0],
        eos_token=SPECIAL["eos"][0], pad_token=SPECIAL["pad"][0], clean_up_tokenization_spaces=False,
        model_max_length=1 << 30,
    )
    for name, (text, idx) in SPECIAL.items():
        if tok.convert_tokens_to_ids(text) != idx:
            raise ValueError(f"tokenizer {tokenizer_file}: {name} {text!r} is id {tok.convert_tokens_to_ids(text)}, "
                             f"expected {idx}")
    tok._tokenizer.post_processor = TemplateProcessing(
        single="<s> $A", pair="<s> $A <s>:1 $B:1", special_tokens=[("<s>", SPECIAL["bos"][1])])
    template = tokenizer_file.parent / "chat_template.jinja"
    if template.exists():
        tok.chat_template = template.read_text()
    return tok
