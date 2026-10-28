"""MlaDsaAdapter: GLM-4.7-Flash (``glm4_moe_lite``: MLA, bf16) and GLM-5.3 (``glm_moe_dsa``: MLA + DSA, FP8 native).
Slots: ``latent`` = the cache ``keys`` (kv_a_layernorm(c_kv), no RoPE), ``rope_k`` = the cache ``values`` (shared rope
key, RoPE stripped in fp32), ``index`` = DSA indexer keys (``trainable=False``). Columns hold positions 0..T-1 unless
the cache is marked shifted. Decode = :class:`MlaDecodeState` (static buffers, absorbed MLA on one-query steps).
Tensor parallelism: ``docs/TP.md``."""

from __future__ import annotations

import functools
import sys
import types
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import torch
from torch import Tensor, nn

from kvt import paths
from kvt.models.base import (
    AdapterKind,
    CacheSpec,
    Capability,
    ForwardOut,
    ModelAdapter,
    NativeCache,
    Placement,
    RopeSpec,
    Slot,
    Slots,
    is_shifted,
    mark_shifted,
    sdpa_first,
    shifted_feed,
)
from kvt.models.rope import RotaryCodec, model_rotary, rope_spec

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from kvt.config.schema import ModelSpec
    from kvt.dist.shard import ShardPlan

MIN_TRANSFORMERS = (5, 15)
"""Oldest transformers with the compressed MLA cache and the GlmMoeDsa / Glm4MoeLite classes (a true constant)."""

@dataclass(frozen=True)
class MlaVariant:
    """What differs between the MLA model types served: which layers keep indexer keys, the ``rope_interleave`` rule
    (None = read the config) and modules a FP8 checkpoint stores in bf16."""

    index: Literal["none", "indexer_types", "all"]
    rope_interleave: bool | None
    bf16_in_ckpt: tuple[str, ...] = ()


VARIANTS: Mapping[str, MlaVariant] = {
    "glm4_moe_lite": MlaVariant(index="none", rope_interleave=None),
    "glm_moe_dsa": MlaVariant(index="indexer_types", rope_interleave=True, bf16_in_ckpt=("indexer.weights_proj",)),
}
"""HF ``model_type`` -> :class:`MlaVariant`: GLM-4.7-Flash (MLA; ``Glm4MoeLiteAttention`` follows
``config.rope_interleave``) and GLM-5.3 (MLA + DSA; its modeling code always interleaves, in attention and indexer,
and its config class has no such attribute)."""


def variant(hf_config: PretrainedConfig, name: str = "") -> MlaVariant:
    """The :class:`MlaVariant` of a (text) config; ValueError for a model type this adapter does not serve."""
    mt = str(getattr(_text_config(hf_config), "model_type", None))
    if mt not in VARIANTS:
        raise ValueError(f"{name or mt}: MlaDsaAdapter serves {tuple(VARIANTS)}, not {mt!r}")
    return VARIANTS[mt]


def rope_interleave(hf_config: PretrainedConfig) -> bool:
    """Whether the model rotates interleaved rope pairs (de-interleaving before the half-split rotation)."""
    v = variant(hf_config)
    return bool(_text_config(hf_config).rope_interleave) if v.rope_interleave is None else v.rope_interleave


def index_layers(hf_config: PretrainedConfig) -> tuple[int, ...]:
    """Layer ids that keep indexer keys (empty for plain MLA)."""
    cfg = _text_config(hf_config)
    rule = variant(cfg).index
    n = int(cfg.num_hidden_layers)
    if rule == "none":
        return ()
    if rule == "all":
        return tuple(range(n))
    return tuple(i for i, t in enumerate(cfg.indexer_types[:n]) if t == "full")


def require_tf5() -> None:
    """Raise unless transformers >= 5.15."""
    import transformers

    parts = tuple(int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit())
    if parts < MIN_TRANSFORMERS:
        raise RuntimeError(f"MlaDsaAdapter needs transformers >= {'.'.join(map(str, MIN_TRANSFORMERS))} "
                           f"(found {transformers.__version__})")


def fix_fp8_config(hf_config: PretrainedConfig, bf16_in_ckpt: Sequence[str]) -> bool:
    """Add ``bf16_in_ckpt`` to the FP8 ``modules_to_not_convert`` in place; returns whether the config is
    FP8-quantised."""
    q = getattr(hf_config, "quantization_config", None)
    if q is None:
        return False
    skip = list((q.get("modules_to_not_convert") if isinstance(q, dict) else q.modules_to_not_convert) or [])
    for name in bf16_in_ckpt:
        if name not in skip:
            skip.append(name)
    if isinstance(q, dict):
        q["modules_to_not_convert"] = skip
    else:
        q.modules_to_not_convert = skip
    return True


def check_bf16_modules(model: nn.Module, bf16_in_ckpt: Sequence[str]) -> None:
    """Raise unless every ``bf16_in_ckpt`` module of a loaded FP8 model kept a > 1-byte weight."""
    suffixes = tuple(bf16_in_ckpt)
    bad = [n for n, m in model.named_modules() if suffixes and n.endswith(suffixes)
           and getattr(getattr(m, "weight", None), "element_size", lambda: 2)() < 2]
    if bad:
        raise RuntimeError(f"{len(bad)} modules stored in bf16 were loaded as FP8 (e.g. {bad[:3]}): "
                           "modules_to_not_convert did not reach the quantizer")


FP8_KERNEL_DIR_ENV = paths.ENV_FP8_KERNEL_DIR
"""Env: a local snapshot of ``kernels-community/finegrained-fp8`` (``.../snapshots/<sha>``) to load the FP8 Triton
kernels from (:func:`use_local_fp8_kernels`) instead of resolving them on the Hub in every process."""
FP8_KERNEL_REPO = "kernels--kernels-community--finegrained-fp8"
"""The kernel's directory in the Hub cache (``lazy_load_kernel('finegrained-fp8')`` fetches it there)."""


def fp8_kernel_dir() -> str | None:
    """``$KVT_FP8_KERNEL_DIR``, else the one ``finegrained-fp8`` snapshot in the local Hub cache, else None."""
    from pathlib import Path

    path = paths.fp8_kernel_dir_env()
    if path:
        return path
    from huggingface_hub import constants

    snaps = Path(constants.HF_HUB_CACHE) / FP8_KERNEL_REPO / "snapshots"
    found = sorted(d for d in snaps.glob("*") if (d / "build").is_dir()) if snaps.is_dir() else []
    return str(found[0]) if len(found) == 1 else None


def use_local_fp8_kernels() -> str | None:
    """Register the local ``finegrained-fp8`` snapshot (:func:`fp8_kernel_dir`) and drop DeepGEMM, so a load makes no
    Hub call (TP ranks otherwise hit rate limits). Returns the dir or None."""
    path = fp8_kernel_dir()
    if not path:
        return None
    from pathlib import Path

    from kernels import get_local_kernel
    from transformers.integrations import hub_kernels

    if not isinstance(hub_kernels._KERNEL_MODULE_MAPPING.get("finegrained-fp8"), types.ModuleType):
        hub_kernels._KERNEL_MODULE_MAPPING["finegrained-fp8"] = get_local_kernel(Path(path), trust_remote_code=True)
    hub_kernels._HUB_KERNEL_MAPPING.pop("deep-gemm", None)
    return path


def triton_fp8(model: nn.Module) -> int:
    """Route every FP8 linear / experts module through the Triton kernels, never DeepGEMM, so a TP rank matches the
    layer-split numerics. Returns the number flagged."""
    n = 0
    for m in model.modules():
        if hasattr(m, "_deepgemm_disabled"):
            m._deepgemm_disabled = True
            n += 1
    return n


_GROUPED_MM_CHECK = """
import sys, torch
d = torch.device(sys.argv[1])
g = torch.Generator(device=d).manual_seed(0)
x = torch.randn(40, 256, device=d, dtype=torch.bfloat16, generator=g)
w = torch.randn(4, 192, 256, device=d, dtype=torch.bfloat16, generator=g)
ends = [8, 8, 30, 40]
out = torch._grouped_mm(x, w.transpose(-2, -1), offs=torch.tensor(ends, device=d, dtype=torch.int32))
ref = torch.cat([x[a:b] @ w[e].T for e, (a, b) in enumerate(zip([0] + ends[:-1], ends))])
err, scale = (out.float() - ref.float()).abs().max().item(), ref.float().abs().max().item()
sys.exit(0 if err <= 0.02 * scale else f"max error {err:.3g} > 0.02 x {scale:.3g}")
"""


def _check_grouped_mm(device: torch.device) -> str | None:
    from kvt.models.kernels import isolated

    return isolated(_GROUPED_MM_CHECK, device)


GROUPED_MM = "torch grouped_mm experts"


def padded_grouped_mm(x: Tensor, w: Tensor, offs: Tensor) -> Tensor:
    """``torch._grouped_mm(x, w, offs)`` as one batched matmul over experts padded to the largest group: ``x`` [S, i]
    sorted by expert, ``w`` [E, i, o], ``offs`` [E] cumulative group ends; rows past ``offs[-1]`` give 0. One host
    sync (as transformers' per-expert loop); same products, float rounding aside."""
    counts = torch.diff(offs.long(), prepend=offs.new_zeros(1).long())
    cnt = counts.tolist()
    total, cap = sum(cnt), max(cnt, default=0)
    out = x.new_zeros(x.shape[0], w.shape[2])
    if total == 0:
        return out
    e = torch.repeat_interleave(torch.arange(w.shape[0], device=x.device), counts, output_size=total)
    slot = torch.arange(total, device=x.device) - (offs.long() - counts)[e]
    buf = x.new_zeros(w.shape[0], cap, x.shape[1])
    buf[e, slot] = x[:total].to(w.dtype)
    out[:total] = torch.bmm(buf, w)[e, slot]
    return out


PADDED_ROWS = 12288
"""Routed rows up to which :func:`frozen_grouped_mm` pads (one bmm); above, the per-expert loop is faster (padding to
the largest group grows with uneven routing). B300, Hy3 widths, 48 experts: fwd + input-grad bwd 2.4 / 3.7 ms padded vs
4.4 / 4.5 looped at 2k / 8k rows, 10.0 / 19.6 vs 5.8 / 9.1 at 32k / 64k."""


def looped_grouped_mm(x: Tensor, w: Tensor, offs: Tensor) -> Tensor:
    """``torch._grouped_mm(x, w, offs)`` as one ``torch.mm`` per expert group (one host sync); rows past ``offs[-1]``
    give 0."""
    out = x.new_zeros(x.shape[0], w.shape[2])
    start = 0
    for i, end in enumerate(offs.tolist()):
        if end > start:
            torch.mm(x[start:end].to(w.dtype), w[i], out=out[start:end])
        start = end
    return out


def frozen_grouped_mm(x: Tensor, w: Tensor, offs: Tensor) -> Tensor:
    """The grouped GEMM where torch's fails: padded up to :data:`PADDED_ROWS` routed rows, looped above."""
    rows = int(offs[-1]) if offs.numel() else 0
    return padded_grouped_mm(x, w, offs) if rows <= PADDED_ROWS else looped_grouped_mm(x, w, offs)


class _FrozenGroupedMM(torch.autograd.Function):
    """:func:`frozen_grouped_mm` with the input gradient only (frozen experts: stage 2 trains no receiver weight), the
    same kernel choice each way; nothing but the weight view and offsets is saved."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, w: Tensor, offs: Tensor) -> Tensor:
        ctx.save_for_backward(w, offs)
        ctx.x_dtype = x.dtype
        return frozen_grouped_mm(x, w, offs)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, None, None]:
        w, offs = ctx.saved_tensors
        if ctx.needs_input_grad[1]:
            raise RuntimeError("frozen grouped mm: the expert weights are frozen here (no weight gradient)")
        gx = frozen_grouped_mm(grad, w.transpose(1, 2), offs).to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
        return gx, None, None


def bf16_experts(model: nn.Module) -> bool:
    """Send the bf16 routed experts' grouped GEMM through :func:`frozen_grouped_mm` on any GPU where torch's grouped
    GEMM fails its probe (B300: ``cublasCreate`` fails in the probe process), with grad too while the experts are
    frozen (input gradient only). Returns whether any does."""
    from kvt.models.kernels import decide

    if model.config._experts_implementation != "grouped_mm":
        return False
    devs = dict.fromkeys(p.device for p in model.parameters() if p.is_cuda)
    bad = [d for d in devs if not decide(GROUPED_MM, d, _check_grouped_mm)]
    if bad:
        _grouped_mm_where_it_works()
    return bool(bad)


@functools.cache
def _grouped_mm_where_it_works() -> None:
    import transformers.integrations.moe as moe

    from kvt.models.kernels import failed

    grouped = moe._grouped_mm

    def routed(input: Tensor, weight: Tensor, offs: Tensor) -> Tensor:
        if failed(GROUPED_MM, input.device):
            if not torch.is_grad_enabled():
                return frozen_grouped_mm(input, weight, offs)
            if not weight.requires_grad:     # frozen experts: no weight gradient
                return _FrozenGroupedMM.apply(input, weight, offs)
        return grouped(input, weight, offs)

    can = moe._can_use_grouped_mm
    moe._can_use_grouped_mm = lambda input, weight, offs: can(input, weight, offs) and not failed(GROUPED_MM,
                                                                                                    input.device)
    moe._grouped_mm = routed


def _heads_split(plan: ShardPlan | None) -> bool:
    """Whether this rank holds a part of the attention heads (False: unsharded or expert-only mode)."""
    return plan is not None and plan.n_q_local < plan.n_q


def _text_config(hf_config: PretrainedConfig) -> PretrainedConfig:
    return hf_config.get_text_config() if hasattr(hf_config, "get_text_config") else hf_config


def _out_tensor(output: Any) -> Tensor:
    return output[0] if isinstance(output, tuple) else output


INDEXER_CHUNK_BYTES = 2 << 30
"""Bound on one DSA indexer query chunk's fp32 [B, s, heads, T] scores."""


def _chunked_indexer(ix: nn.Module) -> Callable[..., Tensor]:
    """``ix.forward`` (the HF DSA indexer) under no_grad with its fp32 [B, S, heads, T] scores built a query chunk at a
    time: each query's top-k reads only its own row, so a long or packed forward no longer needs S x T x heads floats."""
    rope = sys.modules[type(ix).__module__].apply_rotary_pos_emb_interleave
    rot = ix.qk_rope_head_dim

    @torch.no_grad()
    def forward(hidden_states: Tensor, q_resid: Tensor, position_embeddings: tuple[Tensor, Tensor],
                attention_mask: Tensor, position_ids: Tensor | None = None, past_key_values: Any = None) -> Tensor:
        b, s, _ = hidden_states.shape
        cos, sin = position_embeddings
        q = ix.wq_b(q_resid).view(b, s, ix.n_heads, ix.head_dim)
        q_rot, q_pass = torch.split(q, [rot, ix.head_dim - rot], dim=-1)
        k = ix.k_norm(ix.wk(hidden_states)).unsqueeze(2)
        k_rot, k_pass = torch.split(k, [rot, ix.head_dim - rot], dim=-1)
        q_rot, k_rot = rope(q_rot, k_rot, cos, sin, unsqueeze_dim=2)
        q = torch.cat([q_rot, q_pass], dim=-1)
        k = torch.cat([k_rot, k_pass], dim=-1).squeeze(2)
        if past_key_values is not None:
            k = past_key_values.update_indexer(k, ix.layer_idx)
        kt = k.transpose(-1, -2).float().unsqueeze(1)                                       # [B, 1, D, T]
        w = ix.weights_proj(hidden_states.to(ix.weights_proj.weight.dtype)).float() * (ix.n_heads ** -0.5)
        t = kt.shape[-1]
        step = max(1, INDEXER_CHUNK_BYTES // (b * ix.n_heads * t * 4))
        out = []
        for a in range(0, s, step):
            sc = torch.matmul(q[:, a:a + step].float(), kt).mul_(ix.softmax_scale).relu_()  # [B, s', heads, T]
            score = torch.matmul(w[:, a:a + step].unsqueeze(-2), sc).squeeze(-2)          # [B, s', T]
            m = attention_mask if attention_mask.shape[1] == 1 else attention_mask[:, a:a + step]
            score = score.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else score + m
            out.append(score.topk(min(ix.index_topk, t), dim=-1).indices.to(torch.int32))
        return torch.cat(out, dim=1)

    return forward


def _indexers_without_grad(model: nn.Module) -> None:
    """Run every DSA indexer under no_grad, query-chunked (:func:`_chunked_indexer`): it returns top-k indices only (no
    gradient path), so autograd would keep its [S, heads, T] fp32 scores for nothing."""
    for layer in model.model.layers:
        ix = getattr(layer.self_attn, "indexer", None)
        if ix is not None:
            ix.forward = _chunked_indexer(ix)


# ------------------------------------------------------------------------------------------------- adapter
class MlaDsaAdapter(ModelAdapter):
    """GLM-4.7-Flash / GLM-5.3 (module docstring). Engine ``padded`` on :class:`MlaDecodeState` (CUDA-graph steps)."""

    capabilities: ClassVar[Capability] = Capability.ATTENTION_SCORES
    engine: ClassVar[Literal["ring", "padded"]] = "padded"
    kind: ClassVar[AdapterKind] = "mla_dsa"
    tp: ShardPlan | None = None
    """Tensor parallel (``kvt.dist.mla``): this rank's shard, ONE replicated KV head (slots are the whole model's)."""
    ROUTES: ClassVar[Mapping[str, tuple[str, ...]]] = {
        "rope_k": ("rope_k",), "latent": ("latent",), "index": ("rope_k", "latent")}
    """Same-kind routing (critic #1; old ``glm5_map.py:203-213, 258``): rope keys from rope keys, latents from
    latents; the indexer key (a different projection of the same hidden state) reads both, slot-major."""
    SLOT_SCHEME: ClassVar[str] = "mla-dsa-fp32strip-v1"
    token_features: ClassVar[bool] = True       # CPU-exactness-tested; GPU smoke pending
    """What the slots hold: ``latent`` = ``kv_a_layernorm(c_kv)`` as cached; ``rope_k`` = the shared rope key, RoPE
    stripped in float32 (half-split on the de-interleaved write) and rounded once to the cache dtype; ``index`` = the
    indexer key with its first ``rotary_dim`` dims stripped the same way, on the indexer's full layers."""

    # ---------------------------------------------------------------------------------------------- geometry
    @classmethod
    def cache_spec_for(cls, spec: ModelSpec, hf_config: PretrainedConfig) -> CacheSpec:
        cfg = _text_config(hf_config)
        var = variant(cfg, spec.name)
        n = int(cfg.num_hidden_layers)
        layers = tuple(range(n))
        dr = int(cfg.qk_rope_head_dim)
        dsa = var.index != "none"
        names = ("rope_k", "latent", "index") if dsa else ("rope_k", "latent")
        if set(spec.rope) != set(names):
            raise ValueError(f"{spec.name}: rope must name exactly the slots {names}, got {sorted(spec.rope)}")
        if spec.rope["latent"] != "none" or "none" in (spec.rope["rope_k"], spec.rope.get("index", "half")):
            raise ValueError(f"{spec.name}: latent has no RoPE; rope_k / index do ({dict(spec.rope)})")
        rot, il = model_rotary(cfg), rope_interleave(cfg)

        def rope(slot: str) -> RopeSpec:
            return rope_spec(spec.rope[slot], cfg, rotary_dim=dr, rotary=rot, rope_interleave=il)

        slots = [Slot("rope_k", dr, 1, rope("rope_k"), layers),
                 Slot("latent", int(cfg.kv_lora_rank), 1, None, layers)]
        geometry = {"layers": n, "latent": int(cfg.kv_lora_rank), "rope_k": dr}
        if dsa:
            full = index_layers(cfg)
            slots.append(Slot("index", int(cfg.index_head_dim), 1, rope("index"), full, trainable=False))
            geometry.update(index=int(cfg.index_head_dim), index_layers=len(full))
        if dict(spec.geometry) != geometry:
            raise ValueError(f"{spec.name}: geometry {dict(spec.geometry)} != the checkpoint's {geometry}")
        return CacheSpec(n_layers=n, slots=tuple(slots))

    # ---------------------------------------------------------------------------------------------- loading
    @classmethod
    def load(cls, spec: ModelSpec, placement: Placement, *, train: bool = False,
             prefill_chunk: int | None = None) -> MlaDsaAdapter:
        """Load with weights frozen (``train`` changes nothing here); ends with the RoPE self-check (raises on
        failure)."""
        from transformers import AutoModelForCausalLM

        from kvt import paths
        from kvt.dist import tp
        from kvt.dist.shard import is_tp_placement, shard_of
        from kvt.models import registry
        from kvt.models.fp8_grad import install_fp8_row_chunking
        from kvt.models.fuse import fuse_elementwise
        from kvt.models.placement import device_map

        require_tf5()
        if spec.weights == "fp8_dequant":
            raise ValueError(f"{spec.name}: MlaDsaAdapter keeps FP8 native (weights = 'fp8_native'), not fp8_dequant")
        if spec.skip_modules or spec.weight_key_remap:
            raise ValueError(f"{spec.name}: GLM checkpoints load whole (no skip_modules / weight_key_remap)")
        cfg = registry.hf_config(spec)
        cache = cls.cache_spec_for(spec, cfg)
        var = variant(cfg, spec.name)
        fp8 = fix_fp8_config(cfg, var.bf16_in_ckpt)
        if fp8 != (spec.weights == "fp8_native"):
            raise ValueError(f"{spec.name}: weights = {spec.weights!r} but the checkpoint is "
                             f"{'FP8' if fp8 else 'not FP8'}")
        if fp8 and use_local_fp8_kernels() is None and tp.world > 1 and tp.is_main:   # before any FP8 kernel resolves
            import logging

            logging.getLogger(__name__).warning(
                "%s: %s unset: every one of the %d ranks resolves the FP8 kernels on the Hub (rate limit: HTTP 429); "
                "see docs/TP.md, GLM-5.3 launch checklist", spec.name, FP8_KERNEL_DIR_ENV, tp.world)
        sharded = is_tp_placement(placement)
        devices = (str(tp.device()),) if sharded else tuple(placement.devices)
        if sharded and tp.world > 1:     # this rank's heads / experts, streamed
            from kvt.dist.mla import load_sharded, mla_mode

            if train and mla_mode(cfg, tp.world) == "experts":
                raise ValueError(f"{spec.name}: {tp.world} tensor-parallel ranks do not split its "
                                 f"{_text_config(cfg).num_attention_heads} heads; the expert-only split (attention "
                                 "whole on every rank) serves inference only, not a stage-2 receiver")

            model = load_sharded(spec, cfg, device=devices[0], dtype=torch.bfloat16)
            triton_fp8(model)            # the layer split's FP8 kernels (transformers: no DeepGEMM on > 1 device)
        else:
            from kvt.dist.mla import fp8_regex_cache

            dmap = device_map(spec, placement, cfg) if len(devices) > 1 else {"": devices[0]}
            with fp8_regex_cache(cfg):       # its FP8 preprocessing matches 2 regexes per modules_to_not_convert key
                model = AutoModelForCausalLM.from_pretrained(
                    spec.hf_id, revision=spec.revision, cache_dir=str(paths.weights_cache(spec.hf_cache)), config=cfg,
                    device_map=dmap, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
        for p in model.parameters():
            p.requires_grad_(False)
        if fp8:
            check_bf16_modules(model, var.bf16_in_ckpt)
            install_fp8_row_chunking()
        else:
            bf16_experts(model)
        fuse_elementwise(model)
        _indexers_without_grad(model)
        a = cls()
        a.spec, a.model, a.cache, a.placement = spec, model, cache, placement
        a.tp = shard_of(model)
        a.tok = registry.load_tokenizer(spec)
        a.prefill_chunk = prefill_chunk
        a.layer_devices = tuple(next(layer.parameters()).device for layer in a.decoder_layers())
        a._codecs = {s.name: RotaryCodec(s.rope, s.width) for s in cache.slots if s.rope is not None}
        a._index_layers = frozenset(cache.slot("index").layers) if "index" in cache.slot_names else frozenset()
        a.rope_provenance = a.rope_selfcheck()
        return a

    @property
    def input_device(self) -> torch.device:
        return self.model.get_input_embeddings().weight.device

    @property
    def dtype(self) -> torch.dtype:
        """The compute / cache dtype (bf16; FP8 weights keep bf16 activations)."""
        return self.model.get_input_embeddings().weight.dtype

    def decoder_layers(self) -> list[nn.Module]:
        return list(self.model.model.layers)[: self.cache.n_layers]

    def grad_context(self) -> AbstractContextManager[None]:
        if self.spec.weights != "fp8_native":
            return nullcontext()
        from kvt.models.fp8_grad import fp8_input_grads

        assert self.spec.fp8_bwd_dtype is not None
        return fp8_input_grads(self.model, self.spec.fp8_bwd_dtype)

    # ---------------------------------------------------------------------------------------------- forwards
    def new_cache(self, batch: int = 1) -> NativeCache:
        from transformers import DynamicCache

        return DynamicCache(config=self.model.config)

    @contextmanager
    def _record_outputs(self, layers: Sequence[int], pick: Callable[[nn.Module], nn.Module], *,
                        inputs: bool) -> Iterator[dict[int, Tensor]]:
        """Hooks on ``pick(decoder_layer)`` of ``layers``: their output (or first input) per layer."""
        got: dict[int, Tensor] = {}
        hooks = []
        all_layers = self.decoder_layers()
        for layer in dict.fromkeys(layers):
            mod = pick(all_layers[layer])
            if inputs:
                hooks.append(mod.register_forward_pre_hook(
                    lambda _m, args, _l=layer: got.__setitem__(_l, args[0])))
            else:
                hooks.append(mod.register_forward_hook(
                    lambda _m, _a, out, _l=layer: got.__setitem__(_l, _out_tensor(out))))
        try:
            yield got
        finally:
            for h in hooks:
                h.remove()

    def forward(self, ids: Tensor, cache: NativeCache, *, position_ids: Tensor, attention_mask: Tensor | None = None,
                logits_to_keep: int | slice = 1, hidden_layers: Sequence[int] = ()) -> ForwardOut:
        dev = self.input_device
        if not is_shifted(cache) and shifted_feed(int(cache.get_seq_length()), position_ids, attention_mask):
            mark_shifted(cache)
        kw: dict[str, Any] = dict(input_ids=ids.to(dev), past_key_values=cache, position_ids=position_ids.to(dev),
                                  use_cache=True, logits_to_keep=logits_to_keep)
        if attention_mask is not None:
            kw["attention_mask"] = attention_mask.to(dev)
        with self._record_outputs(hidden_layers, lambda m: m, inputs=False) as hidden, sdpa_first():
            out = self.model(**kw)
        return ForwardOut(logits=out.logits, cache=out.past_key_values,
                          hidden=tuple(hidden[i] for i in hidden_layers))

    def o_proj_inputs(self, ids: Tensor, cache: NativeCache, layers: Sequence[int]) -> list[Tensor]:
        """Last-position ``o_proj`` inputs [B, H * v_head_dim] per layer; ``cache`` is extended like ``forward``."""
        past = int(cache.get_seq_length())
        pos = torch.arange(past, past + ids.shape[1]).expand(ids.shape[0], -1)
        with torch.no_grad(), self._record_outputs(layers, lambda m: m.self_attn.o_proj, inputs=True) as got:
            self.forward(ids, cache, position_ids=pos)
        if not _heads_split(self.tp):
            return [got[i][:, -1].detach() for i in layers]
        from kvt.dist import tp

        return [tp.all_gather(got[i][:, -1].detach().contiguous(), -1) for i in layers]   # every rank's heads

    # ---------------------------------------------------------------------------------------------- slots
    def to_slots(self, cache: NativeCache, *, stride: int = 1, positions: Tensor | None = None) -> Slots:
        """Base-class contract. ``positions`` [B, T] (or [1, T]) = each column's token position; required for a cache
        marked shifted."""
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        out: Slots = {s: [None] * self.cache.n_layers for s in self.cache.slot_names}
        layers = cache.layers
        if len(layers) != self.cache.n_layers:
            raise ValueError(f"cache has {len(layers)} layers, the model {self.cache.n_layers}")
        B, T = int(layers[0].keys.shape[0]), int(layers[0].keys.shape[2])
        sampled: Tensor | None = None
        if positions is None:
            if is_shifted(cache):
                raise ValueError("this cache is left-padded or was fed at positions other than its columns: pass "
                                 "positions [B, T] to to_slots (DECISIONS #24 B2)")
        else:
            p = torch.as_tensor(positions).long()
            if p.ndim != 2 or p.shape[1] != T or p.shape[0] not in (1, B):
                raise ValueError(f"positions must be [B, T] = [{B}, {T}] (or [1, {T}]), got {tuple(p.shape)}")
            sampled = p[:, ::stride]
        for i, layer in enumerate(layers):
            lat, rk = layer.keys[:, 0], layer.values[:, 0]
            pos = (torch.arange(0, lat.shape[1], stride, device=rk.device) if sampled is None
                   else sampled.to(rk.device))
            out["latent"][i] = lat[:, ::stride]
            out["rope_k"][i] = self._codecs["rope_k"].strip_slot(rk[:, ::stride].float(), pos).to(rk.dtype)
            ix = getattr(layer, "indexer_keys", None)
            if (i in self._index_layers) != (ix is not None and ix.numel() > 0):
                raise ValueError(f"layer {i}: indexer keys {'missing' if ix is None else 'unexpected'}")
            if ix is not None and ix.numel() > 0:
                out["index"][i] = self._codecs["index"].strip_slot(ix[:, ::stride].float(), pos).to(ix.dtype)
        return out

    def from_slots(self, slots: Slots, *, positions: Tensor, dtype: torch.dtype, frozen: bool) -> NativeCache:
        """Base-class contract; a cache built at positions other than 0..T-1 is marked shifted."""
        cache = self.new_cache()
        p = torch.as_tensor(positions).long()
        T = int(p.shape[-1])
        if not bool((p.cpu() == torch.arange(T)).all()):
            mark_shifted(cache)
        for i, layer in enumerate(cache.layers):
            dev = self.layer_devices[i]
            pos = positions.to(dev)
            lat = slots["latent"][i].to(dev, dtype)[:, None]
            rk = self._codecs["rope_k"].apply_slot(slots["rope_k"][i].to(dev, torch.float32), pos).to(dtype)[:, None]
            layer.lazy_initialization(lat, rk)
            layer.keys, layer.values = lat, rk
            ix = None
            if i in self._index_layers:
                ix = self._codecs["index"].apply_slot(slots["index"][i].to(dev, torch.float32), pos).to(dtype)
                layer.lazy_initialization_indexer(ix)
                layer.indexer_keys = ix
            if frozen:
                layer.update = (lambda ks, vs, *a, _k=lat, _v=rk, **kw:
                                (torch.cat([_k, ks], dim=-2), torch.cat([_v, vs], dim=-2)))
                if ix is not None:
                    layer.update_indexer = lambda new, _i=ix: torch.cat([_i, new], dim=1)
        return cache

    def cache_rows(self, cache: NativeCache, length: int) -> Slots:
        """Base-class contract: ``latent`` = cache keys, ``rope_k`` = cache values, ``index`` = indexer keys."""
        out: Slots = {s: [None] * self.cache.n_layers for s in self.cache.slot_names}
        for i, layer in enumerate(cache.layers):
            out["latent"][i] = layer.keys[0, 0, :length].detach()
            out["rope_k"][i] = layer.values[0, 0, :length].detach()
            if i in self._index_layers:
                k = getattr(layer, "indexer_keys", None)
                if k is None or k.numel() == 0:
                    raise ValueError(f"layer {i}: no indexer keys in the cache")
                out["index"][i] = k[0, :length].detach()
        return out

    @classmethod
    def layout_only(cls, spec: ModelSpec, device: str = "cpu") -> MlaDsaAdapter:
        """Base-class contract (:class:`MlaDsaLayout`): config, slot geometry and RoPE codecs, no weights."""
        from kvt.models import registry

        cfg = registry.hf_config(spec)
        cache = cls.cache_spec_for(spec, cfg)
        a = MlaDsaLayout()
        a.spec, a.model, a.cache, a.placement = spec, None, cache, Placement(devices=(device,))   # type: ignore[assignment]
        a.hf_config, a.prefill_chunk, a.tp = cfg, None, None
        a.layer_devices = tuple(torch.device(device) for _ in range(cache.n_layers))
        a._codecs = {s.name: RotaryCodec(s.rope, s.width) for s in cache.slots if s.rope is not None}
        a._index_layers = frozenset(cache.slot("index").layers) if "index" in cache.slot_names else frozenset()
        return a

    # ---------------------------------------------------------------------------------------------- stage-2 memory
    def stage2_saved_bytes(self) -> tuple[int, int]:
        """(bytes per prefix token, per (prefix, continuation) token pair) that SDPA keeps for backward over all layers
        at this rank's heads: the expanded K and the ``kv_b_proj`` output V views (K_nope + V), and the [S, T] mask
        (DSA top-k AND causal) as a bias in the compute dtype."""
        attn, item = self.decoder_layers()[0].self_attn, self.dtype.itemsize
        width = 2 * attn.qk_nope_head_dim + attn.qk_rope_head_dim + attn.v_head_dim
        return self.cache.n_layers * attn.num_heads * width * item, self.cache.n_layers * item

    # ---------------------------------------------------------------------------------------------- decode
    def new_decode_state(self, n_slots: int, capacity: int) -> MlaDecodeState:
        from kvt.models import moe_decode
        from kvt.models.mla_absorb import install_absorbed_decode

        install_absorbed_decode(self.model)
        moe_decode.install(self.model)
        return MlaDecodeState(self, n_slots, capacity)

    # ---------------------------------------------------------------------------------------------- capability
    def attention_mass(self, ids: Tensor, *, query_every: int, min_gap: int, sinks: int, stride: int,
                       query_block: int) -> Tensor:
        """Retrieval attention mass [L, 1, ceil(T / stride)] fp32 of absorbed queries under a DENSE causal softmax (DSA
        top-k ignored), summed over all query heads."""
        from kvt.models.mla_absorb import latent_scores, queries, rotate

        if min(query_every, min_gap, stride, query_block) < 1:
            raise ValueError("query_every, min_gap, stride and query_block must be positive")
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError(f"attention_mass takes one sequence [1, T], got {tuple(ids.shape)}")
        T = int(ids.shape[1])
        L = self.cache.n_layers
        n_samples = -(-T // stride)
        mass = torch.zeros(L, n_samples * stride)
        qpos = torch.arange(min_gap, max(T, min_gap), query_every)
        if len(qpos):
            attn = [layer.self_attn for layer in self.decoder_layers()]
            seen: dict[int, list[Tensor]] = {i: [] for i in range(L)}
            span = [0, 0]

            def grab(i: int) -> Callable[..., None]:
                def hook(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                    h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                    sel = qpos[(qpos >= span[0]) & (qpos < span[1])] - span[0]
                    seen[i].append(h[0, sel.to(h.device)].detach())
                return hook

            hooks = [m.register_forward_pre_hook(grab(i), with_kwargs=True) for i, m in enumerate(attn)]
            cache = self.new_cache()
            chunk = self.prefill_chunk or T
            try:
                with torch.no_grad():
                    for start in range(0, T, chunk):
                        span[:] = [start, min(T, start + chunk)]
                        self.forward(ids[:, start:span[1]], cache, position_ids=torch.arange(start, span[1])[None])
            finally:
                for h in hooks:
                    h.remove()
            rotary = self.model.model.rotary_emb
            with torch.no_grad():
                for i in range(L):
                    layer = cache.layers[i]
                    dev = layer.keys.device
                    lat, rk = layer.keys[:, 0], layer.values[:, 0]                 # [1, T, C], [1, T, r]
                    hq = torch.cat(seen[i])[None]                                   # [1, Q, d]
                    cos, sin = rotary(hq, qpos[None].to(dev))
                    _resid, q_pass, q_rot = queries(attn[i], hq)
                    q_rot, _ = rotate(attn[i], q_rot, q_rot[:, :1], cos, sin)
                    keys = torch.arange(T, device=dev)
                    for b in range(0, len(qpos), query_block):
                        qp = qpos[b:b + query_block].to(dev)
                        scores, _ = latent_scores(attn[i], q_pass[:, :, b:b + query_block],
                                                  q_rot[:, :, b:b + query_block], lat, rk)   # [1, H, q, T]
                        causal = keys[None, :] <= qp[:, None]
                        probs = torch.softmax(scores[0].masked_fill(~causal[None], float("-inf")), -1).sum(0)
                        eligible = (keys[None, :] <= (qp[:, None] - min_gap)).float()
                        mass[i, :T] += (probs * eligible).sum(0).cpu()
        if _heads_split(self.tp) and len(qpos):   # this rank's query heads: the sum over all heads
            from kvt.dist import tp

            comm = tp.device() if tp.backend == "nccl" else torch.device("cpu")
            mass = tp.all_reduce(mass.to(comm)).cpu()
        mass[:, :sinks] = 0.0
        return mass.view(L, 1, n_samples, stride).sum(-1)


# ------------------------------------------------------------------------------------------------- decode state
class MlaDsaLayout(MlaDsaAdapter):
    """A weightless GLM receiver (:meth:`MlaDsaAdapter.layout_only`): packs mapped prefixes on its device, bf16, from
    the pinned config; every forward raises."""

    weightless: ClassVar[bool] = True
    hf_config: PretrainedConfig

    @property
    def input_device(self) -> torch.device:
        return self.layer_devices[0]

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16

    def new_cache(self, batch: int = 1) -> NativeCache:
        from transformers import DynamicCache

        return DynamicCache(config=self.hf_config)

    def forward(self, *args: Any, **kwargs: Any) -> ForwardOut:
        raise RuntimeError(f"{self.spec.name}: a layout-only receiver has no weights to run")

    def decoder_layers(self) -> list[nn.Module]:
        raise RuntimeError(f"{self.spec.name}: a layout-only receiver has no layers")

    def from_slot_stream(self, ranges: Iterator[Slots], *, length: int, dtype: torch.dtype) -> NativeCache:
        """The cache of consecutive mapped row ranges, each moved to this receiver's device as it arrives (the
        source devices hold one range at a time)."""
        from kvt.maps.bridge import _joined

        dev = self.layer_devices[0]
        parts = [{k: [None if x is None else x.to(dev) for x in per] for k, per in r.items()} for r in ranges]
        return self.from_slots(_joined(parts), positions=torch.arange(length), dtype=dtype, frozen=False)


class _Window:
    """What one decode-state forward reads / writes: slot ``rows`` [n, 1], written ``cols`` [n, T] (any device), the
    read ``view`` and ``width``."""

    def set(self, rows: Tensor, cols: Tensor, view: slice, width: int) -> None:
        self.rows, self.cols, self.view, self.width = rows, cols, view, width
        self._on: dict[torch.device, tuple[Tensor, Tensor]] = {}

    def index(self, device: torch.device) -> tuple[Tensor, Tensor]:
        if device not in self._on:
            self._on[device] = (self.rows.to(device), self.cols.to(device))
        return self._on[device]


@functools.cache
def _cache_classes() -> tuple[type, type]:
    from transformers.cache_utils import Cache, CacheLayerMixin

    class StaticMlaLayer(CacheLayerMixin):
        """One layer's static latent / rope-key (/ indexer) buffers: writes new tokens at the window's columns, returns
        the window's view."""

        is_sliding = False

        def __init__(self, lat: Tensor, rk: Tensor, ix: Tensor | None, window: _Window) -> None:
            super().__init__()
            self.lat, self.rk, self.ix, self.window = lat, rk, ix, window
            self.is_initialized = True

        def lazy_initialization(self, key_states: Tensor, value_states: Tensor) -> None:
            return None

        def _write(self, buf: Tensor, new: Tensor) -> Tensor:
            w = self.window
            buf[w.index(buf.device)] = new.to(buf.dtype)
            return buf[w.view, : w.width]

        def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any
                   ) -> tuple[Tensor, Tensor]:
            return (self._write(self.lat, key_states[:, 0]).unsqueeze(1),
                    self._write(self.rk, value_states[:, 0]).unsqueeze(1))

        def update_indexer(self, indexer_key_states: Tensor) -> Tensor:
            assert self.ix is not None, "indexer keys on a layer without an indexer buffer"
            return self._write(self.ix, indexer_key_states)

        def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
            return self.window.width, 0

        def get_seq_length(self) -> int:
            return self.window.width - int(self.window.cols.shape[1])

        def get_max_length(self) -> int:
            return int(self.lat.shape[1]) - 1

    class StaticMlaCache(Cache):
        """The decode state's buffers as a transformers Cache for one forward; opts in to absorbed attention."""

        kvt_absorb = True

    return StaticMlaLayer, StaticMlaCache


WINDOW_STEPS = 32
"""A decode step reads a window of at most ~capacity / WINDOW_STEPS columns more than the longest slot needs: one
captured CUDA graph per window size, ``WINDOW_STEPS`` (+1) sizes per state."""
WINDOW_MIN = 256


def window_grain(capacity: int) -> int:
    """Column granularity of decode windows: the power of two >= (capacity + 1) / WINDOW_STEPS, at least WINDOW_MIN."""
    g = WINDOW_MIN
    while g * WINDOW_STEPS < capacity + 1:
        g *= 2
    return g


def window_for(need: int, capacity: int) -> int:
    """Columns a step reads when its longest slot needs ``need`` (its length + 1): rounded up to the grain, at most
    every column (``capacity`` + scratch)."""
    g = window_grain(capacity)
    return min(capacity + 1, -(-max(1, need) // g) * g)


class MlaDecodeState:
    """Static MLA (+ indexer) decode buffers [n_slots, capacity + 1, w] per layer; column = position, column
    ``capacity`` is a scratch column for inactive rows. A one-token step is device work only on a window of
    :func:`window_for` columns (CUDA-graph capturable on one GPU per rank; ``mode`` = the window). Steps run the
    unfused pieces (``fused`` = False), so a captured step replays exactly the eager step's kernels."""

    fused = False

    def __init__(self, adapter: MlaDsaAdapter, n_slots: int, capacity: int) -> None:
        if n_slots < 1 or capacity < 1:
            raise ValueError("n_slots and capacity must be positive")
        self.adapter, self.n_slots, self.capacity = adapter, int(n_slots), int(capacity)
        dev = adapter.input_device
        self._len = torch.zeros(self.n_slots, dtype=torch.long, device=dev)
        self._need = [0] * self.n_slots    # host: columns each slot's next step needs (its length + 1), 0 = free
        self._tracked = False              # True once the engine reserves every live slot's step (no length syncs)
        self._rows = torch.arange(self.n_slots, device=dev)[:, None]
        self._keys = torch.arange(self.capacity + 1, device=dev)
        spec, dt = adapter.cache, adapter.dtype
        lat_w, rk_w = spec.slot("latent").width, spec.slot("rope_k").width
        ix_w = spec.slot("index").width if "index" in spec.slot_names else 0
        layer_cls, self._cache_cls = _cache_classes()
        self._window = _Window()
        self._layers = []
        for i, d in enumerate(adapter.layer_devices):
            shape = (self.n_slots, self.capacity + 1)
            ix = torch.zeros(*shape, ix_w, device=d, dtype=dt) if i in adapter._index_layers else None
            self._layers.append(layer_cls(torch.zeros(*shape, lat_w, device=d, dtype=dt),
                                          torch.zeros(*shape, rk_w, device=d, dtype=dt), ix, self._window))
        devices = {torch.device(d) for d in adapter.layer_devices}
        # this process's verdict only: the engine agrees it over TP ranks (no collective here)
        self.graphable = len(devices) == 1 and next(iter(devices)).type == "cuda"

    def lengths(self) -> Tensor:
        return self._len.to("cpu", copy=True)

    @property
    def mode(self) -> int:
        """The window the next step reads (a captured step is valid for one window)."""
        return window_for(max(self._need), self.capacity)

    def prepare(self) -> None:
        return None

    def reserve(self, slot: int, tokens: int) -> bool:
        """Engine: ``slot``'s next step writes column ``tokens - 1``; False when that exceeds the capacity."""
        self._tracked = True
        if tokens > self.capacity:
            return False
        self._need[slot] = max(self._need[slot], tokens)
        return True

    def _set_len(self, slots: Sequence[int], lens: Sequence[int]) -> None:
        dev = self._len.device
        self._len.index_copy_(0, torch.tensor(list(slots)).to(dev), torch.tensor(list(lens), dtype=torch.long).to(dev))
        for s, n in zip(slots, lens, strict=True):
            self._need[s] = n + 1 if n else 0

    def insert(self, slot: int, prefix: NativeCache, length: int, *, row: int = 0) -> None:
        """Copy positions [0, length) of row ``row`` of the unpadded native cache ``prefix`` into ``slot``."""
        if not 0 < length <= self.capacity:
            raise ValueError(f"prefix length {length} outside (0, capacity {self.capacity}]")
        if is_shifted(prefix):
            raise ValueError("decode-state prefixes must hold positions 0..length-1 in columns 0..length-1; this cache "
                             "is left-padded or was built at other positions (DECISIONS #24 B2)")
        if int(prefix.get_seq_length()) < length:
            raise ValueError(f"prefix holds {prefix.get_seq_length()} positions, {length} requested")
        for layer, src in zip(self._layers, prefix.layers, strict=True):
            layer.lat[slot, :length] = src.keys[row, 0, :length].detach().to(layer.lat)
            layer.rk[slot, :length] = src.values[row, 0, :length].detach().to(layer.rk)
            if layer.ix is not None:
                layer.ix[slot, :length] = src.indexer_keys[row, :length].detach().to(layer.ix)
        self._set_len([slot], [length])

    def _run(self, ids: Tensor, positions: Tensor, mask: Tensor) -> Tensor:
        """One model forward of ``ids`` [n, T] at ``positions`` [n, T] on the current window -> last logits [n, V]."""
        a = self.adapter
        dev = a.input_device
        cache = self._cache_cls(layers=self._layers)
        with torch.no_grad():
            out = a.model(input_ids=ids.to(dev), position_ids=positions.to(dev), attention_mask=mask.to(dev),
                          past_key_values=cache, use_cache=True, logits_to_keep=1)
        return out.logits[:, -1].float()

    def extend(self, slot: int, ids: Tensor) -> Tensor:
        return self.fill([slot], [ids], int(self._len[slot]))[0]

    def fill(self, slots: Sequence[int], prompts: Sequence[Tensor], start: int = 0) -> Tensor:
        """Protocol contract in ONE right-padded forward: row b writes columns ``start..start + n_b - 1`` of
        ``slots[b]``; pads write the scratch column and are masked."""
        lens = [int(torch.as_tensor(p).numel()) for p in prompts]
        k, width = len(slots), max(lens)
        if start + width > self.capacity:
            raise ValueError(f"slots {list(slots)}: {start} + {width} tokens exceed capacity {self.capacity}")
        ids = torch.nn.utils.rnn.pad_sequence([torch.as_tensor(p).long().view(-1).cpu() for p in prompts],
                                              batch_first=True)
        n, q = torch.tensor(lens), torch.arange(width)[None]
        rows = torch.tensor([list(slots)]).T                                                  # [k, 1]
        cols = torch.where(q < n[:, None], start + q, self.capacity)
        self._window.set(rows, cols, slice(slots[0], slots[0] + 1) if k == 1 else rows[:, 0], start + width)
        pos = (start + q).expand(k, width)
        mask = (torch.arange(start + width)[None, None, :] <= pos[:, :, None])[:, None]       # [k, 1, width, W]
        a = self.adapter
        dev = a.input_device
        with torch.no_grad():
            h = a.model.get_decoder()(input_ids=ids.to(dev), position_ids=pos.to(dev), attention_mask=mask.to(dev),
                                      past_key_values=self._cache_cls(layers=self._layers), use_cache=True
                                      ).last_hidden_state
            logits = a.model.get_output_embeddings()(h[torch.arange(k, device=h.device), (n - 1).to(h.device)])
        self._set_len(list(slots), [m + start for m in lens])
        return logits.float()

    def step(self, ids: Tensor, active: Tensor) -> Tensor:
        """Protocol contract on all slots: device work only (no host sync once the engine reserves the slots)."""
        from kvt.models import fuse, moe_decode

        if int(ids.shape[0]) != self.n_slots:
            raise ValueError(f"a step feeds all {self.n_slots} slots, got {int(ids.shape[0])} ids")
        dev = self._len.device
        act = torch.as_tensor(active).to(dev, torch.bool).view(-1)
        if not self._tracked:   # a step driven by hand: the window from the device lengths
            for s, n in enumerate((self._len + act.long()).tolist()):
                self._need[s] = n if n else 0
        need = max(self._need)
        if need > self.capacity:
            raise ValueError("decode state capacity exceeded")
        width = window_for(need, self.capacity)
        ln = self._len
        cols = torch.where(act, ln, self.capacity)[:, None]
        self._window.set(self._rows, cols, slice(None), width)
        keys = self._keys[None, :width]
        mask = torch.where(act[:, None], keys <= ln[:, None], keys == 0)[:, None, None]   # [n, 1, 1, W]
        feed = torch.where(act, torch.as_tensor(ids).to(dev).long().view(-1), 0)[:, None]
        pos = torch.where(act, ln, 0)[:, None]
        with moe_decode.decode(), nullcontext() if self.fused else fuse.eager():
            logits = self._run(feed, pos, mask)
        logits = logits.masked_fill(~act.to(logits.device)[:, None], 0.0)
        self._len.add_(act.long())
        return logits

    def evict(self, slot: int) -> None:
        self._len[slot].fill_(0)
        self._need[slot] = 0


# ------------------------------------------------------------------------------------------------- pod checks
def decode_selfcheck(adapter: MlaDsaAdapter, ids: Tensor, n_new: int = 4) -> dict[str, float]:
    """Max relative logit error (``rel_err``) of the static decode state vs the native DynamicCache path over ``n_new``
    teacher-forced steps."""
    ids = torch.as_tensor(ids).long().view(-1)
    T = int(ids.numel()) - n_new
    if T < 2:
        raise ValueError("need at least 2 prefix tokens before the checked steps")
    with torch.no_grad():
        ref_out = adapter.prefill(ids[None, :T])
        ref, cache = [ref_out.logits[0, -1].float()], ref_out.cache
        for j in range(n_new - 1):
            out = adapter.forward(ids[None, T + j:T + j + 1], cache, position_ids=torch.tensor([[T + j]]))
            ref.append(out.logits[0, -1].float())
        ds = adapter.new_decode_state(1, T + n_new)
        pre = adapter.prefill(ids[None, : T - 1])
        ds.insert(0, pre.cache, T - 1)
        got = [ds.extend(0, ids[T - 1:T])]
        for j in range(n_new - 1):
            got.append(ds.step(ids[T + j:T + j + 1], torch.tensor([True]))[0])
    err = max(float((g.cpu() - r.cpu()).abs().max() / r.abs().max().clamp_min(1e-12))
              for g, r in zip(got, ref, strict=True))
    return {"rel_err": err}


def fp8_selfcheck(adapter: MlaDsaAdapter, *, x_rows: int = 4) -> dict[str, object]:
    """Pod smoke (no CPU path): FP8 kernel vs dequant, ``fp8_input_grads`` vs autograd, the bf16 ``weights_proj`` check
    and the row chunking state."""
    from transformers.integrations import finegrained_fp8 as f8

    from kvt.models.fp8_grad import fp8_grad_check, fp8_kernel_check

    if adapter.spec.weights != "fp8_native":
        raise ValueError(f"{adapter.spec.name}: not an fp8_native model")
    check_bf16_modules(adapter.model, variant(adapter.model.config).bf16_in_ckpt)
    assert adapter.spec.fp8_bwd_dtype is not None
    return {"kernel": fp8_kernel_check(adapter.model, x_rows),
            "grad": fp8_grad_check(adapter.model, adapter.spec.fp8_bwd_dtype, x_rows),
            "row_chunking": bool(getattr(f8.fp8_linear, "_kvt_row_chunked", False))}
