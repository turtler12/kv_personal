"""Dsv4Adapter: DeepSeek-V4 (``deepseek_v4``): one shared K=V head per layer over a sliding window, plus CSA (one pooled
row per ``csa_rate`` tokens + lightning-indexer keys) or HCA (one row per ``hca_rate`` tokens) compressed rows, mHC, MoE.
Slots hold pre-RoPE rows in the model's own dim order, ONE ROW PER TOKEN: a block slot's column t = block t // rate
(zeros until it closes); the compressor states are the raw kv / gate projections (only their tail is injected).
No left padding or packing; no kvt decode state (decode on vLLM: ``kvt_vllm.dsv4``). Slot design:
docs/CANONICAL_RECIPE.md; tensor parallelism: ``kvt.dist.dsv4``."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import torch
from torch import Tensor, nn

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
)

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from kvt.config.schema import ModelSpec
    from kvt.dist.shard import ShardPlan

MODEL_TYPE = "deepseek_v4"
MIN_TRANSFORMERS = (5, 20)
"""Oldest transformers with ``DeepseekV4ForCausalLM`` (a true constant)."""
SLIDING, CSA, HCA = "sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention"
ROPE_KIND = {SLIDING: "main", CSA: "compress", HCA: "compress"}
"""Layer type -> the ``rope_parameters`` entry its raw rows use (compressed rows always use ``compress``)."""

SWA, SWA_MAIN, CSA_KV, CSA_INDEX, HCA_KV = "swa", "swa_main", "csa", "csa_index", "hca"
CSA_STATE, IDX_STATE, HCA_STATE = "csa_state", "idx_state", "hca_state"
ROPE_SLOTS = (SWA, SWA_MAIN, CSA_KV, CSA_INDEX, HCA_KV)
STATE_SLOTS = (CSA_STATE, IDX_STATE, HCA_STATE)

REC_ATTR = "_kvt_dsv4_record"
ROWS_ATTR = "_kvt_dsv4_rows"
ROWS_LEN_ATTR = "_kvt_dsv4_rows_len"
FROZEN_ATTR = "_kvt_dsv4_frozen"
_PARTS = ("swa", "ckv", "cgate", "cblk", "ikv", "igate", "iblk")
BF16_IN_CKPT = ("lm_head",)
"""Linears the FP8 checkpoints store in bf16 that the quantizer would convert once ``modules_to_not_convert`` is set
(its default skips, which hold ``lm_head``, apply only while the config has none). The compressor / indexer
projections and routers are plain modules in the HF model and stay bf16 anyway."""


# ------------------------------------------------------------------------------------------------- geometry
def _text(hf_config: PretrainedConfig) -> PretrainedConfig:
    get = getattr(hf_config, "get_text_config", None)
    return get(decoder=True) if get is not None else hf_config


@dataclass(frozen=True)
class Layout:
    """Layer structure of a ``deepseek_v4`` config."""

    types: tuple[str, ...]
    head_dim: int
    rope_dim: int
    index_dim: int
    window: int
    csa_rate: int
    hca_rate: int
    hidden: int
    n_heads: int

    @property
    def n_layers(self) -> int:
        return len(self.types)

    def of(self, t: str) -> tuple[int, ...]:
        return tuple(i for i, x in enumerate(self.types) if x == t)

    def rate(self, layer: int) -> int:
        return self.csa_rate if self.types[layer] == CSA else self.hca_rate

    @property
    def keep(self) -> int:
        """Raw rows the sliding cache keeps (HF: ``sliding_window - 1``)."""
        return self.window - 1


def layout(hf_config: PretrainedConfig) -> Layout:
    """The :class:`Layout` of a DeepSeek-V4 config; another model type or more than one KV head is refused."""
    cfg = _text(hf_config)
    if getattr(cfg, "model_type", None) != MODEL_TYPE:
        raise ValueError(f"Dsv4Adapter serves {MODEL_TYPE!r}, not {getattr(cfg, 'model_type', None)!r}")
    if int(cfg.num_key_value_heads) != 1:
        raise ValueError(f"Dsv4Adapter: {cfg.num_key_value_heads} KV heads (DeepSeek-V4 shares one K=V head)")
    types = tuple(str(t) for t in cfg.layer_types[: int(cfg.num_hidden_layers)])
    if set(types) - {SLIDING, CSA, HCA}:
        raise ValueError(f"Dsv4Adapter: unknown layer types {sorted(set(types) - {SLIDING, CSA, HCA})}")
    rates = cfg.compress_rates
    return Layout(types=types, head_dim=int(cfg.head_dim), rope_dim=int(cfg.qk_rope_head_dim),
                  index_dim=int(cfg.index_head_dim), window=int(cfg.sliding_window), csa_rate=int(rates[CSA]),
                  hca_rate=int(rates[HCA]), hidden=int(cfg.hidden_size), n_heads=int(cfg.num_attention_heads))


def geometry(lay: Layout) -> dict[str, int]:
    """``ModelSpec.geometry`` of a layout (asserted at load)."""
    return {"layers": lay.n_layers, "head_dim": lay.head_dim, "rope_dim": lay.rope_dim, "index": lay.index_dim,
            "sliding_layers": len(lay.of(SLIDING)), "csa_layers": len(lay.of(CSA)), "hca_layers": len(lay.of(HCA)),
            "window": lay.window, "csa_rate": lay.csa_rate, "hca_rate": lay.hca_rate}


def rotary(hf_config: PretrainedConfig) -> nn.Module:
    """The model's own ``DeepseekV4RotaryEmbedding`` (both rope types) built on the CPU."""
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4RotaryEmbedding

    return DeepseekV4RotaryEmbedding(config=_text(hf_config))


def require_tf() -> None:
    """Raise unless transformers >= 5.20 (``deepseek_v4``)."""
    import transformers

    parts = tuple(int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit())
    if parts < MIN_TRANSFORMERS:
        raise RuntimeError(f"Dsv4Adapter needs transformers >= {'.'.join(map(str, MIN_TRANSFORMERS))} "
                           f"(found {transformers.__version__})")


def _rope_specs(spec: ModelSpec, cfg: PretrainedConfig, lay: Layout) -> dict[str, RopeSpec]:
    from dataclasses import replace

    from kvt.models.rope import layer_type_rope_spec

    rot = rotary(cfg)
    out = {}
    for kind in ("main", "compress"):
        rs = layer_type_rope_spec("half", cfg, kind, rotary=rot, rotary_dim=lay.rope_dim)
        out[kind] = replace(rs, rope_interleave=True)    # V4 rotates interleaved pairs of its LAST rope_dim dims
    return out


def cache_spec(spec: ModelSpec, hf_config: PretrainedConfig) -> CacheSpec:
    """Slot geometry (module doc) from the config + ``spec.rope``; asserts ``spec.geometry``."""
    cfg = _text(hf_config)
    lay = layout(cfg)
    ropes = _rope_specs(spec, cfg, lay)
    sliding, csa, hca = lay.of(SLIDING), lay.of(CSA), lay.of(HCA)
    hd, ix = lay.head_dim, lay.index_dim
    slots = [Slot(SWA, hd, 1, ropes["compress"], csa + hca and tuple(sorted(csa + hca)))]
    if sliding:
        slots.append(Slot(SWA_MAIN, hd, 1, ropes["main"], sliding))
    if csa:
        slots += [Slot(CSA_KV, hd, 1, ropes["compress"], csa), Slot(CSA_INDEX, ix, 1, ropes["compress"], csa,
                                                                     trainable=False)]
    if hca:
        slots.append(Slot(HCA_KV, hd, 1, ropes["compress"], hca))
    if csa:
        slots += [Slot(CSA_STATE, 4 * hd, 1, None, csa), Slot(IDX_STATE, 4 * ix, 1, None, csa, trainable=False)]
    if hca:
        slots.append(Slot(HCA_STATE, 2 * hd, 1, None, hca))
    slots = [s for s in slots if s.layers]
    names = {s.name for s in slots}
    if set(spec.rope) != names:
        raise ValueError(f"{spec.name}: rope must name exactly the slots {sorted(names)}, got {sorted(spec.rope)}")
    bad = [n for n in names if (spec.rope[n] == "none") != (n in STATE_SLOTS)]
    if bad:
        raise ValueError(f"{spec.name}: state slots carry no RoPE, the others do ({sorted(bad)})")
    geo = geometry(lay)
    if dict(spec.geometry) != geo:
        raise ValueError(f"{spec.name}: geometry {dict(spec.geometry)} != the checkpoint's {geo}")
    return CacheSpec(n_layers=lay.n_layers, slots=tuple(slots))


# ------------------------------------------------------------------------------------------------- rows
class _Record:
    """Per-layer pieces recorded by the forwards of one cache: every ``stride``-th token's swa content and compressor /
    indexer kv, gate, and every pooled (pre-RoPE) block."""

    def __init__(self, n_layers: int, stride: int) -> None:
        self.stride = int(stride)
        self.rows: dict[str, list[list[Tensor]]] = {p: [[] for _ in range(n_layers)] for p in _PARTS}
        self.keep: Tensor | None = None

    def get(self, part: str, layer: int, width: int, like: Tensor) -> Tensor:
        got = self.rows[part][layer]
        if not got:
            return like.new_zeros(int(like.shape[0]), 0, width)
        return got[0] if len(got) == 1 else torch.cat(got, dim=1)


class Dsv4Rows:
    """A weightless receiver's mapped prefix: the rows a DeepSeek-V4 cache keeps (:meth:`Dsv4Adapter.cache_rows`)."""

    def __init__(self, rows: Slots, length: int) -> None:
        setattr(self, ROWS_ATTR, rows)
        self.length = int(length)

    def get_seq_length(self) -> int:
        return self.length


def _expand(blocks: Tensor, cols: Tensor, rate: int) -> Tensor:
    """Per-token view [B, len(cols), w] of ``blocks`` [B, nb, w]: column t holds block t // rate, zeros past nb."""
    b, nb, w = blocks.shape
    if nb == 0:
        return blocks.new_zeros(b, int(cols.numel()), w)
    idx = (cols // rate).to(blocks.device)
    got = blocks[:, idx.clamp(max=nb - 1)]
    return torch.where((idx < nb)[None, :, None], got, torch.zeros((), dtype=got.dtype, device=got.device))


MASKED_GATE = -1e30
"""Gate of a masked compressor-state row: its softmax weight in the block pool is exactly 0."""


def _masked(like: Tensor, n: int, w: int) -> tuple[Tensor, Tensor]:
    """(kv 0, gate :data:`MASKED_GATE`) rows [B, n, w] of a masked compressor state, on ``like``'s device / dtype."""
    b = int(like.shape[0])
    return like.new_zeros(b, n, w), like.new_full((b, n, w), MASKED_GATE)


def _pick_blocks(x: Tensor, rate: int, nb: int) -> Tensor:
    """Block rows [B, nb, w] of per-token rows ``x`` [B, T, w]: each block's FIRST column, its LAST column where the
    first is an all-zero row (a native head prefill that never closed the block)."""
    first = x[:, 0:nb * rate:rate]
    last = x[:, rate - 1:nb * rate:rate]
    empty = (first == 0).all(dim=-1, keepdim=True)
    return torch.where(empty, last, first)


# ------------------------------------------------------------------------------------------------- adapter
class Dsv4Adapter(ModelAdapter):
    """DeepSeek-V4-Flash / -Pro (module docstring)."""

    capabilities: ClassVar[Capability] = Capability.NONE
    engine: ClassVar[Literal["ring", "padded"]] = "padded"
    kind: ClassVar[AdapterKind] = "dsv4"
    left_padded_batches: ClassVar[bool] = False
    token_features: ClassVar[bool] = True
    typed_slots: ClassVar[bool] = True
    ROUTES: ClassVar[Mapping[str, tuple[str, ...]]] = {
        SWA: (SWA, SWA_MAIN + "?"), SWA_MAIN: (SWA_MAIN + "?", SWA), CSA_KV: (CSA_KV,),
        CSA_INDEX: (CSA_KV, CSA_INDEX), HCA_KV: (HCA_KV,), CSA_STATE: (CSA_STATE,), IDX_STATE: (IDX_STATE,),
        HCA_STATE: (HCA_STATE,)}
    """Same-kind routing: sliding rows from sliding rows (both RoPE kinds), each compressed kind and each state from
    its own kind; the indexer keys read the CSA rows and the source's indexer keys (as GLM's ``index``)."""
    SLOT_SCHEME: ClassVar[str] = "dsv4-prerope-pertoken-v1"
    EMBED_KEYS: ClassVar[tuple[str, ...]] = ("embed_tokens.weight", "embed.weight")
    """Checkpoint keys of the input embedding table: transformers' name, then DeepSeek's own."""
    MASKED_SCHEME: ClassVar[str] = "dsv4-prerope-pertoken-maskedstates-v1"
    """The receiver's scheme under ``stage1.states = "masked"``: no state slots mapped, their tails injected masked."""
    STATE_SLOTS: ClassVar[tuple[str, ...]] = STATE_SLOTS
    """The compressor-state slots ``stage1.states = "masked"`` leaves unmapped."""
    tp: ShardPlan | None = None
    """Tensor parallel (``kvt.dist.dsv4``): this rank's shard, ONE replicated KV head (slots are the whole model's)."""
    record_inputs: bool = True
    """Record per-token rows during no-grad forwards on a fresh cache (``to_slots`` needs them; evals switch it off)."""

    # ---------------------------------------------------------------------------------------------- geometry
    @classmethod
    def cache_spec_for(cls, spec: ModelSpec, hf_config: PretrainedConfig) -> CacheSpec:
        return cache_spec(spec, hf_config)

    def enable_type_bands(self) -> None:
        """No-op: the slots are already one per layer type (``stage1.band = "type_abs_depth"`` reads them as they are)."""

    # ---------------------------------------------------------------------------------------------- loading
    @classmethod
    def load(cls, spec: ModelSpec, placement: Placement, *, train: bool = False,
             prefill_chunk: int | None = None) -> Dsv4Adapter:
        """Load with weights frozen, HF's eager attention patched to read only the keys each query sees
        (``kvt.models.dsv4_attn``); on the TP placement this rank's shard (``kvt.dist.dsv4``). Ends with the RoPE
        self-check."""
        from transformers import AutoModelForCausalLM

        from kvt import paths
        from kvt.dist import tp
        from kvt.dist.shard import is_tp_placement, shard_of
        from kvt.models import dsv4_attn, registry
        from kvt.models.kernels import ensure_ptxas
        from kvt.models.mla_dsa import check_bf16_modules, fix_fp8_config, triton_fp8, use_local_fp8_kernels
        from kvt.models.placement import device_map

        require_tf()
        if spec.weights == "fp8_dequant":
            raise ValueError(f"{spec.name}: Dsv4Adapter keeps the checkpoint native (weights = 'fp8_native')")
        if spec.skip_modules or spec.weight_key_remap:
            raise ValueError(f"{spec.name}: DeepSeek-V4 checkpoints load whole (no skip_modules / weight_key_remap)")
        cfg = registry.hf_config(spec)
        cache = cls.cache_spec_for(spec, cfg)
        fp8 = fix_fp8_config(cfg, BF16_IN_CKPT)
        if fp8 != (spec.weights == "fp8_native"):
            raise ValueError(f"{spec.name}: weights = {spec.weights!r} but the checkpoint is "
                             f"{'FP8' if fp8 else 'not FP8'}")
        if fp8:
            use_local_fp8_kernels()
        sharded = is_tp_placement(placement)
        devices = (str(tp.device()),) if sharded else tuple(placement.devices)
        for d in devices:         # the FP8 / FP4 Triton kernels compile on first use: a ptxas that knows the GPU (B300)
            ensure_ptxas(d)
        if sharded and tp.world > 1:                 # this rank's heads / groups / experts, streamed
            from kvt.dist.dsv4 import load_sharded

            model = load_sharded(spec, cfg, device=devices[0], dtype=torch.bfloat16)
        else:
            dmap = device_map(spec, placement, cfg) if len(devices) > 1 else {"": devices[0]}
            model = AutoModelForCausalLM.from_pretrained(
                spec.hf_id, revision=spec.revision, cache_dir=str(paths.weights_cache(spec.hf_cache)), config=cfg,
                device_map=dmap, dtype=torch.bfloat16, attn_implementation="eager").eval()
        for p in model.parameters():
            p.requires_grad_(False)
        dsv4_attn.install(model)
        if fp8:
            check_bf16_modules(model, BF16_IN_CKPT)
            cap_grouped_block_m(devices)
        if fp8 and (len(devices) > 1 or (sharded and tp.world > 1)):
            triton_fp8(model)            # the layer split's Triton kernels on every device / rank (no DeepGEMM)
        a = cls()
        a._init(spec, cfg, cache, placement, prefill_chunk, model)
        a.tp = shard_of(model)
        a.tok = registry.load_tokenizer(spec)
        a.rope_provenance = a.rope_selfcheck()
        return a

    def _init(self, spec: ModelSpec, cfg: PretrainedConfig, cache: CacheSpec, placement: Placement,
              prefill_chunk: int | None, model: nn.Module | None) -> None:
        self.spec, self.model, self.cache, self.placement = spec, model, cache, placement   # type: ignore[assignment]
        self.hf_config, self.lay, self.prefill_chunk = cfg, layout(cfg), prefill_chunk
        self._live: _Record | None = None
        self._rec_stride = 1
        if model is None:
            self.layer_devices = tuple(torch.device(placement.devices[0]) for _ in range(self.lay.n_layers))
            self._rotary = rotary(cfg)
            return
        self.layer_devices = tuple(next(layer.parameters()).device for layer in self.decoder_layers())
        self._rotary = model.model.rotary_emb
        self._install_hooks()

    def _install_hooks(self) -> None:
        def hook(part: str, layer: int, token: bool) -> Callable[..., None]:
            def record(_m: nn.Module, _args: Any, out: Any) -> None:
                rec = self._live
                if rec is None:
                    return
                t = (out[0] if isinstance(out, tuple) else out).detach()
                if token and rec.keep is not None:
                    t = t[:, rec.keep.to(t.device)]
                rec.rows[part][layer].append(t)
            return record

        for i, layer in enumerate(self.decoder_layers()):
            at = layer.self_attn
            at.kv_norm.register_forward_hook(hook("swa", i, True))
            c = at.compressor
            if c is None:
                continue
            c.kv_proj.register_forward_hook(hook("ckv", i, True))
            c.gate_proj.register_forward_hook(hook("cgate", i, True))
            c.kv_norm.register_forward_hook(hook("cblk", i, False))
            ix = getattr(c, "indexer", None)
            if ix is not None:
                ix.kv_proj.register_forward_hook(hook("ikv", i, True))
                ix.gate_proj.register_forward_hook(hook("igate", i, True))
                ix.kv_norm.register_forward_hook(hook("iblk", i, False))

    @property
    def dtype(self) -> torch.dtype:
        if self.model is None:
            return torch.bfloat16
        return self.model.get_input_embeddings().weight.dtype

    def decoder_layers(self) -> list[nn.Module]:
        return list(self.model.model.layers)[: self.cache.n_layers]

    def grad_context(self) -> AbstractContextManager[None]:
        """Input gradients through the frozen FP8 linears / grouped linears and FP4 experts (``fp8_grad``)."""
        if self.spec.weights != "fp8_native":
            return nullcontext()
        from kvt.models.fp8_grad import fp8_input_grads

        assert self.spec.fp8_bwd_dtype is not None
        return fp8_input_grads(self.model, self.spec.fp8_bwd_dtype)

    @contextmanager
    def unrecorded(self) -> Iterator[None]:
        """Forwards inside record no rows (``record_inputs`` off): their caches give no ``to_slots``."""
        was, self.record_inputs = self.record_inputs, False
        try:
            yield
        finally:
            self.record_inputs = was

    # ---------------------------------------------------------------------------------------------- forwards
    def new_cache(self, batch: int = 1) -> NativeCache:
        from transformers import DynamicCache

        return DynamicCache(config=self.hf_config)

    @contextmanager
    def _recording(self, cache: NativeCache, past: int, n: int) -> Iterator[None]:
        rec = getattr(cache, REC_ATTR, None)
        if (not self.record_inputs or torch.is_grad_enabled() or getattr(cache, FROZEN_ATTR, False)
                or (rec is None and past > 0)):
            yield
            return
        if rec is None:
            rec = _Record(self.lay.n_layers, self._rec_stride)
            setattr(cache, REC_ATTR, rec)
        pos = torch.arange(past, past + n)
        rec.keep = None if rec.stride == 1 else torch.nonzero(pos % rec.stride == 0).flatten()
        self._live = rec
        try:
            yield
        finally:
            self._live = None

    def forward(self, ids: Tensor, cache: NativeCache, *, position_ids: Tensor, attention_mask: Tensor | None = None,
                logits_to_keep: int | slice = 1, hidden_layers: Sequence[int] = ()) -> ForwardOut:
        if self.model is None:
            raise RuntimeError(f"{self.spec.name}: a layout-only receiver has no weights to run a forward")
        past, n = int(cache.get_seq_length()), int(ids.shape[1])
        if attention_mask is not None and not bool(attention_mask.bool().all()):
            raise ValueError("DeepSeek-V4: no padded batches (its compressors pool by cache position)")
        if not bool((position_ids.cpu() == torch.arange(past, past + n)).all()):
            raise ValueError(f"DeepSeek-V4: positions must continue the cache ({past}..{past + n - 1}); no shifted, "
                             "packed or padded feeds")
        dev = self.input_device
        hidden: dict[int, Tensor] = {}
        hooks = [self.decoder_layers()[i].register_forward_hook(
            lambda _m, _a, out, _i=i: hidden.__setitem__(_i, out)) for i in dict.fromkeys(hidden_layers)]
        try:
            with self._recording(cache, past, n):
                out = self.model(input_ids=ids.to(dev), past_key_values=cache, position_ids=position_ids.to(dev),
                                 use_cache=True, logits_to_keep=logits_to_keep)
        finally:
            for h in hooks:
                h.remove()
        return ForwardOut(logits=out.logits, cache=out.past_key_values,
                          hidden=tuple(hidden[i] for i in hidden_layers))

    def capture_slots(self, ids: Tensor, *, stride: int = 1, chunk: int | None = None) -> Slots:
        """Base-class contract; records only every ``stride``-th token while it prefills."""
        self._rec_stride = int(stride)
        try:
            out = self.prefill(ids, logits_to_keep=1, chunk=chunk)
        finally:
            self._rec_stride = 1
        return self.to_slots(out.cache, stride=stride)

    def o_proj_inputs(self, ids: Tensor, cache: NativeCache, layers: Sequence[int]) -> list[Tensor]:
        """Last-position inputs of the grouped output projection [B, heads * head_dim] per layer (every rank's heads)."""
        got: dict[int, Tensor] = {}
        hooks = [self.decoder_layers()[i].self_attn.o_a_proj.register_forward_pre_hook(
            lambda _m, args, _i=i: got.__setitem__(_i, args[0])) for i in dict.fromkeys(layers)]
        past = int(cache.get_seq_length())
        try:
            with torch.no_grad():
                self.forward(ids, cache, position_ids=torch.arange(past, past + ids.shape[1])[None])
        finally:
            for h in hooks:
                h.remove()
        out = [got[i][:, -1].reshape(got[i].shape[0], -1).detach() for i in layers]
        if self.tp is None:
            return out
        from kvt.dist import tp

        return [tp.all_gather(x.contiguous(), -1) for x in out]

    def new_decode_state(self, n_slots: int, capacity: int) -> Any:
        raise NotImplementedError(f"{self.spec.name}: no kvt decode state for DeepSeek-V4; decode on vLLM "
                                  "(kvt_vllm.dsv4, configs/vllm.toml deepseek-v4-pro-b300)")

    # ---------------------------------------------------------------------------------------------- rope
    def _rope(self, x: Tensor, pos: Tensor, kind: str, *, inverse: bool = False) -> Tensor:
        """HF's interleaved RoPE of the last ``rope_dim`` dims of ``x`` [B, n, w] at ``pos`` [n]; ``inverse`` strips it
        in float32."""
        from transformers.models.deepseek_v4.modeling_deepseek_v4 import apply_rotary_pos_emb

        if x.shape[1] == 0:
            return x
        y = x.float() if inverse else x
        p = pos.to(x.device).long()[None].expand(int(x.shape[0]), -1)
        cos, sin = (t.to(y.device) for t in self._rotary(y, position_ids=p, layer_type=kind))  # layer split
        out = apply_rotary_pos_emb(y.unsqueeze(1), cos, -sin if inverse else sin).squeeze(1)
        return out.to(x.dtype)

    # ---------------------------------------------------------------------------------------------- slots
    def slot_rows(self, slot: str, total: int) -> int:
        """Rows ``from_slots`` reads: the sliding tail, the compressor-state tails, every row of the block slots."""
        lay = self.lay
        n = {SWA: lay.keep, SWA_MAIN: lay.keep, CSA_STATE: 2 * lay.csa_rate, IDX_STATE: 2 * lay.csa_rate,
             HCA_STATE: lay.hca_rate}.get(slot)
        return int(total) if n is None else min(int(total), n)

    def block_rates(self) -> dict[str, int]:
        """Block slot -> rate: ``from_slots`` reads each block's first column (its last where the first is all-zero),
        so mappers map only those columns (``kvt.maps.bridge``)."""
        lay = self.lay
        rates = {CSA_KV: lay.csa_rate, CSA_INDEX: lay.csa_rate, HCA_KV: lay.hca_rate}
        return {s: r for s, r in rates.items() if s in self.cache.slot_names}

    def to_slots(self, cache: NativeCache, *, stride: int = 1, positions: Tensor | None = None) -> Slots:
        """Base-class contract from the rows the forwards recorded (a no-grad prefill on a fresh cache with
        ``record_inputs`` on); a cache without them, or one a later forward moved past them, is refused."""
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        lay = self.lay
        T = int(cache.get_seq_length())
        if positions is not None and int(torch.as_tensor(positions).shape[-1]) != T:
            raise ValueError(f"positions cover {int(torch.as_tensor(positions).shape[-1])} columns, the cache {T}")
        rec: _Record | None = getattr(cache, REC_ATTR, None)
        if rec is None:
            raise ValueError("DeepSeek-V4: this cache has no recorded rows (to_slots reads what a no-grad prefill on a "
                             "fresh cache records with record_inputs on; a from_slots cache keeps only its window, "
                             "blocks and state tails)")
        if stride % rec.stride:
            raise ValueError(f"stride {stride} is not a multiple of the recorded stride {rec.stride}")
        sub = stride // rec.stride
        cols = torch.arange(0, T, stride)
        out: Slots = {s: [None] * lay.n_layers for s in self.cache.slot_names}
        like = next(t for per in rec.rows["swa"] for t in per)
        got = sum(int(t.shape[1]) for t in rec.rows["swa"][0])
        if got != -(-T // rec.stride):
            raise ValueError(f"DeepSeek-V4: {got} recorded rows at stride {rec.stride} for a {T}-token cache (a "
                             "forward ran without recording)")
        hd, ix = lay.head_dim, lay.index_dim
        for i, t in enumerate(lay.types):
            out[SWA_MAIN if t == SLIDING else SWA][i] = rec.get("swa", i, hd, like)[:, ::sub]
            if t == SLIDING:
                continue
            r = lay.rate(i)
            blocks = _expand(rec.get("cblk", i, hd, like), cols, r)
            state = torch.cat([rec.get("ckv", i, 0, like), rec.get("cgate", i, 0, like)], dim=-1)[:, ::sub]
            if t == CSA:
                out[CSA_KV][i], out[CSA_STATE][i] = blocks, state
                out[CSA_INDEX][i] = _expand(rec.get("iblk", i, ix, like), cols, r)
                out[IDX_STATE][i] = torch.cat([rec.get("ikv", i, 0, like), rec.get("igate", i, 0, like)],
                                              dim=-1)[:, ::sub]
            else:
                out[HCA_KV][i], out[HCA_STATE][i] = blocks, state
        return out

    def from_slots(self, slots: Slots, *, positions: Tensor, dtype: torch.dtype, frozen: bool) -> NativeCache:
        """Base-class contract: positions must be 0..T-1. Each block's row comes from its first column (its last where
        the first is an all-zero native-head row); the compressor states from the tails (:meth:`slot_rows`), masked
        (:func:`_masked`) for a state slot the slots lack."""
        p = torch.as_tensor(positions).long().cpu()
        T = int(p.shape[-1])
        if p.ndim != 1 or not bool((p == torch.arange(T)).all()):
            raise ValueError("DeepSeek-V4: a mapped prefix holds positions 0..T-1 (no shifted or packed prefixes)")
        rows = self._stored_rows(slots, T, dtype)
        if self.model is None:
            return Dsv4Rows(rows, T)    # type: ignore[return-value]
        return self._native_cache(rows, slots, T, dtype, frozen)

    def _stored_rows(self, slots: Slots, T: int, dtype: torch.dtype) -> Slots:
        """The rows the cache keeps (RoPE applied), per slot and layer [B, n, w]; state slots raw (their tails), absent
        when ``slots`` lack them (masked)."""
        lay = self.lay
        out: Slots = {s: [None] * lay.n_layers for s in self.cache.slot_names}
        for i, t in enumerate(lay.types):
            dev = self.layer_devices[i]
            sw = SWA_MAIN if t == SLIDING else SWA
            x = slots[sw][i]
            n = min(int(x.shape[1]), lay.keep, T)
            out[sw][i] = self._rope(x[:, -n:].to(dev, dtype), torch.arange(T - n, T), ROPE_KIND[t]) if n else \
                x[:, :0].to(dev, dtype)
            if t == SLIDING:
                continue
            r = lay.rate(i)
            nb = T // r
            names = (CSA_KV, CSA_INDEX) if t == CSA else (HCA_KV,)
            for name in names:
                x = slots[name][i]
                if int(x.shape[1]) != T:
                    raise ValueError(f"layer {i} slot {name}: {x.shape[1]} rows for a {T}-token prefix")
                out[name][i] = self._rope(_pick_blocks(x.to(dev, dtype), r, nb), torch.arange(nb) * r, "compress")
            for name in (CSA_STATE, IDX_STATE) if t == CSA else (HCA_STATE,):
                if name not in slots:            # a map without this state: from_slots injects masked tails
                    continue
                x = slots[name][i]
                need = T - r * max(nb - (1 if t == CSA else 0), 0)
                if need and (x is None or int(x.shape[1]) < need):
                    raise ValueError(f"layer {i} slot {name}: the cache needs its last {need} rows")
                w = self.cache.slot(name).width
                out[name][i] = x[:, -need:].to(dev, dtype) if need else out[sw][i].new_zeros(out[sw][i].shape[0], 0, w)
        for name in STATE_SLOTS:
            if name in out and name not in slots:
                del out[name]
        return out

    def _native_cache(self, rows: Slots, slots: Slots, T: int, dtype: torch.dtype, frozen: bool) -> NativeCache:
        lay = self.lay
        cache = self.new_cache()
        setattr(cache, ROWS_ATTR, rows)
        setattr(cache, ROWS_LEN_ATTR, T)
        if frozen:
            setattr(cache, FROZEN_ATTR, True)
        hd, ix = lay.head_dim, lay.index_dim
        for i, (t, layer) in enumerate(zip(lay.types, cache.layers, strict=True)):
            sw = rows[SWA_MAIN if t == SLIDING else SWA][i][:, None]
            layer.lazy_initialization(sw, sw)
            layer.keys = layer.values = sw
            layer.cumulative_length = T
            if t != SLIDING:
                r = lay.rate(i)
                nb = T // r
                comp = self.decoder_layers()[i].self_attn.compressor
                entries = [("compressor", CSA_KV if t == CSA else HCA_KV, CSA_STATE if t == CSA else HCA_STATE,
                            2 * hd if t == CSA else hd, comp)]
                if t == CSA:
                    entries.append(("indexer", CSA_INDEX, IDX_STATE, 2 * ix, comp.indexer))
                for name, blk, st, w, mod in entries:
                    layer.compressed_kv[name] = rows[blk][i]
                    layer.entry_count[name] = nb
                    tail = T - r * nb
                    if st not in rows:                     # masked state: kv 0, gate -1e30 (softmax weight 0)
                        half = w // 2
                        layer.buffer_kv[name], layer.buffer_gate[name] = _masked(sw, tail, w)
                        if t == CSA and nb:
                            layer.overlap_kv[name], layer.overlap_gate[name] = _masked(sw, r, half)
                        continue
                    state = rows[st][i]
                    buf = state[:, state.shape[1] - tail:]
                    layer.buffer_kv[name], layer.buffer_gate[name] = buf[..., :w], buf[..., w:]
                    if t == CSA and nb:
                        half = w // 2
                        prev = state[:, state.shape[1] - tail - r: state.shape[1] - tail]
                        layer.overlap_kv[name] = prev[..., :half]
                        layer.overlap_gate[name] = prev[..., w:w + half] + mod.position_bias[:, :half]
            if frozen:
                _freeze(layer)
        return cache

    def cache_rows(self, cache: NativeCache, length: int) -> Slots:
        """Base-class contract, DeepSeek-V4 layout: batch row 0 of the rows the cache keeps (``from_slots`` caches and
        weightless prefixes; a prefill's own rows via its records), slot -> per layer [n, w] on CPU."""
        T = int(cache.get_seq_length())
        if int(length) != T:
            raise ValueError(f"DeepSeek-V4: cache_rows gives a whole {T}-token cache, not rows [0, {length})")
        rows = getattr(cache, ROWS_ATTR, None)
        if rows is None:
            rows = self._stored_rows(self.to_slots(cache), T, self.dtype)
        elif getattr(cache, ROWS_LEN_ATTR, T) != T:
            raise ValueError(f"DeepSeek-V4: the mapped {getattr(cache, ROWS_LEN_ATTR)}-token prefix has moved on to "
                             f"{T} tokens; its stored rows are stale")
        return {s: [None if x is None else x[0].detach().cpu() for x in per] for s, per in rows.items()}

    def kept_columns(self, slot: str, layer: int, n: int) -> Tensor:
        """Positions of an ``n``-token prefix whose ``slot`` rows on ``layer`` its cache keeps (:meth:`cache_rows`):
        the sliding / compressor-state tails, each closed block's first position."""
        lay = self.lay
        if slot in (SWA, SWA_MAIN):
            return torch.arange(n - min(n, lay.keep), n)
        r = lay.rate(layer)
        nb = n // r
        if slot in (CSA_KV, CSA_INDEX, HCA_KV):
            return torch.arange(nb) * r
        return torch.arange(r * max(nb - (1 if lay.types[layer] == CSA else 0), 0), n)

    def slots_from_rows(self, rows: Mapping[str, Sequence[Tensor | None]], n: int, positions: Tensor) -> Slots:
        """``to_slots`` columns ``positions`` [p] of an ``n``-token prefix from the rows its cache keeps (``cache_rows``
        form, per layer [m, w]; a vLLM capture): RoPE stripped in float32 and rounded once, block rows expanded per
        token, tails at their positions, zeros where the cache keeps no row. Slots [1, p, w] in :attr:`dtype`."""
        lay = self.lay
        cols = torch.as_tensor(positions).long().cpu()
        if cols.numel() and not 0 <= int(cols.min()) <= int(cols.max()) < n:
            raise ValueError(f"positions {cols.tolist()[:4]}... outside the {n}-token prefix")
        out: Slots = {s: [None] * lay.n_layers for s in self.cache.slot_names}
        for name, per in rows.items():
            if name not in out:
                raise ValueError(f"DeepSeek-V4: rows of slot {name!r}, which {self.spec.name} has no slot of")
            for i, x in enumerate(per):
                if x is None:
                    continue
                at = self.kept_columns(name, i, n)
                if int(x.shape[0]) != len(at):
                    raise ValueError(f"layer {i} slot {name}: {x.shape[0]} rows, an {n}-token prefix keeps {len(at)}")
                y = x[None].to(self.layer_devices[i])
                if name in ROPE_SLOTS:
                    y = self._rope(y.to(self.dtype), at, "compress" if name != SWA_MAIN else "main", inverse=True)
                y = y.to(self.dtype)
                if name in (CSA_KV, CSA_INDEX, HCA_KV):
                    out[name][i] = _expand(y, cols, lay.rate(i))
                    continue
                j = cols - int(at[0]) if len(at) else cols.new_full(cols.shape, -1)
                hit = j >= 0
                z = y.new_zeros(1, len(cols), int(y.shape[-1]))
                z[:, hit.to(z.device)] = y[:, j[hit].to(y.device)]
                out[name][i] = z
        return out

    def slots_from_strided(self, rows: Mapping[str, Sequence[Tensor | None]], n: int, positions: Tensor) -> Slots:
        """``to_slots`` columns ``positions`` [p] of an ``n``-token prefix from a strided capture: sliding rows at
        exactly ``positions`` (RoPE stripped in float32), block slots as :meth:`slots_from_rows`; no states."""
        cols = torch.as_tensor(positions).long().cpu()
        bad = sorted(set(rows) - {SWA, SWA_MAIN, CSA_KV, CSA_INDEX, HCA_KV})
        if bad:
            raise ValueError(f"DeepSeek-V4: a strided capture holds no per-token rows of {bad}")
        out = self.slots_from_rows({s: per for s, per in rows.items() if s not in (SWA, SWA_MAIN)}, n, cols)
        for name in (SWA, SWA_MAIN):
            for i, x in enumerate(rows.get(name, ())):
                if x is None:
                    continue
                if int(x.shape[0]) != len(cols):
                    raise ValueError(f"layer {i} slot {name}: {x.shape[0]} strided rows for {len(cols)} positions")
                y = x[None].to(self.layer_devices[i], self.dtype)
                out[name][i] = self._rope(y, cols, ROPE_KIND[self.lay.types[i]], inverse=True).to(self.dtype)
        return out

    @classmethod
    def layout_only(cls, spec: ModelSpec, device: str = "cpu") -> Dsv4Adapter:
        """Base-class contract: config, slot geometry and the rotary module, no weights (``from_slots`` returns
        :class:`Dsv4Rows`)."""
        from kvt.models import registry

        cfg = registry.hf_config(spec)
        a = Dsv4Layout()
        a._init(spec, cfg, cls.cache_spec_for(spec, cfg), Placement(devices=(device,)), None, None)
        a.record_inputs = False
        return a

    def _layer_rows(self, cache: NativeCache) -> Slots:
        """Batch row 0 of the RoPE'd rows the HF cache layers hold: sliding tail, CSA / HCA / indexer blocks."""
        out: Slots = {s: [None] * self.lay.n_layers for s in ROPE_SLOTS if s in self.cache.slot_names}
        for i, (t, layer) in enumerate(zip(self.lay.types, cache.layers, strict=True)):
            out[SWA_MAIN if t == SLIDING else SWA][i] = layer.keys[0, 0]
            if t != SLIDING:
                for name, entry in ((CSA_KV if t == CSA else HCA_KV, "compressor"),
                                    *(((CSA_INDEX, "indexer"),) if t == CSA else ())):
                    c = layer.compressed_kv[entry]
                    out[name][i] = layer.keys.new_zeros(0, self.cache.slot(name).width) if c is None else c[0]
        return out

    def rope_selfcheck(self, **kwargs: object) -> Mapping[str, object]:
        """The live rotary module's frequencies == every RoPE slot's spec, and a prefill's own slots rebuilt by
        ``from_slots`` give the rows its HF cache layers hold (sliding tail, CSA / HCA / indexer blocks); raises
        :class:`~kvt.models.rope.RopeSelfCheckError`."""
        from kvt.models.rope import RopeSelfCheckError, _selfcheck_ids, describe

        lay = self.lay
        report: dict[str, object] = {}
        for s in self.cache.slots:
            if s.rope is None:
                continue
            kind = "main" if s.name == SWA_MAIN else "compress"
            live = getattr(self._rotary, f"{kind}_inv_freq").detach().float().cpu()
            if s.rope.inv_freq is None or not torch.equal(torch.tensor(s.rope.inv_freq), live):
                raise RopeSelfCheckError(f"{self.spec.name} slot {s.name}: spec inv_freq != the live rotary's")
            report[s.name] = {"rope": describe(s.rope)}
        n = 2 * max(lay.hca_rate, lay.window)
        ids = torch.tensor([_selfcheck_ids(self, n)], device=self.input_device)
        with torch.no_grad():
            native = self.prefill(ids)
            back = self.from_slots(self.to_slots(native.cache), positions=torch.arange(n), dtype=self.dtype,
                                   frozen=False)
            a, b = self._layer_rows(native.cache), self._layer_rows(back)
        tol = 1e-2 if self.dtype in (torch.bfloat16, torch.float16) else 1e-5
        for name in ROPE_SLOTS:
            for i, (x, y) in enumerate(zip(a.get(name, []), b.get(name, []), strict=True)):
                if x is None or (x.numel() == 0 and y.numel() == 0):
                    continue
                err = float((x.float() - y.float()).abs().max() / x.float().abs().max().clamp_min(1e-12))
                if x.shape != y.shape or err > tol:
                    raise RopeSelfCheckError(f"{self.spec.name} slot {name} layer {i}: rebuilt rows differ by "
                                             f"{err:.3e} ({tuple(x.shape)} vs {tuple(y.shape)})")
        return {"tokens": n, "slots": report}

    # ---------------------------------------------------------------------------------------------- sizing
    def capture_bytes(self) -> tuple[int, int]:
        """(slot bytes per token as captured, activation bytes per query token at 32k context: this rank's query /
        output heads, indexer scores + block bias over the T/4 rows, HF's window mask, residual streams, routed rows;
        attention logits and indexer scores per head go in fixed-size query pieces, ``kvt.models.dsv4_attn``)."""
        isz, lay, cfg = self.dtype.itemsize, self.lay, _text(self.hf_config)
        kv = isz * sum(s.width * len(s.layers) for s in self.cache.slots)
        ctx = 32768
        n = ctx // lay.csa_rate
        heads = lay.n_heads if self.model is None else int(self.decoder_layers()[0].self_attn.num_heads)
        attn = 5 * heads * lay.head_dim * isz
        index = 3 * n * 4 + 2 * (n + 1) * isz
        mask = 3 * (lay.window + ctx)
        streams = 6 * int(cfg.hc_mult) * lay.hidden * isz
        routed = int(cfg.num_experts_per_tok) * (2 * lay.hidden + 3 * int(cfg.moe_intermediate_size)) * isz
        return kv, attn + index + mask + streams + routed


GROUPED_BLOCK_M_CAP = 64
"""B300 (sm_103): the FP4 experts' grouped MX kernel faults (CUDA misaligned address, sticky) at M tile 128, reached
once a call averages > 64 rows per expert (prefill chunk 4096, or expert-parallel ranks at chunk 1024)."""


def cap_grouped_block_m(devices: Sequence[str]) -> bool:
    """Cap the finegrained-fp8 grouped kernels' M tile at :data:`GROUPED_BLOCK_M_CAP` on sm_103 devices; returns
    whether it did (a no-op on other GPUs)."""
    import sys

    devs = [torch.device(d) for d in devices]
    if not any(d.type == "cuda" and torch.cuda.get_device_capability(d) == (10, 3) for d in devs):
        return False
    from transformers.integrations.finegrained_fp8 import load_finegrained_fp8_kernel

    load_finegrained_fp8_kernel()
    mods = [m for n, m in list(sys.modules.items())
            if n.endswith(".grouped") and hasattr(m, "mxfp_dynamic_matmul_grouped_kernel")]
    for m in mods:
        if not getattr(m, "_kvt_block_m_cap", False):
            base = m.adaptive_block_size_m
            m.adaptive_block_size_m = lambda target_m, _b=base: min(_b(target_m), GROUPED_BLOCK_M_CAP)
            m._kvt_block_m_cap = True
    if not mods:
        raise RuntimeError("finegrained-fp8: no grouped kernel module to cap (kernel layout changed?)")
    return True


def _freeze(layer: Any) -> None:
    """A grad-carrying prefix layer: forwards on top read it, never write it (stage 2's one student forward)."""
    keys = layer.keys

    def update(key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
        full = torch.cat([keys, key_states], dim=-2)
        return full, full

    layer.update = update
    if not hasattr(layer, "compressed_kv"):
        return

    def store(name: str, kv: Tensor, gate: Tensor) -> tuple[Tensor, Tensor, int]:
        first = layer.entry_count[name] * layer.compress_rate
        bkv, bgate = layer.buffer_kv[name], layer.buffer_gate[name]
        if bkv is not None and bkv.shape[1]:
            kv, gate = torch.cat([bkv, kv], dim=1), torch.cat([bgate, gate], dim=1)
        usable = (kv.shape[1] // layer.compress_rate) * layer.compress_rate
        return kv[:, :usable], gate[:, :usable], first

    def states(name: str, compressed: Tensor) -> Tensor:
        have = layer.compressed_kv[name]
        return compressed if have is None else torch.cat([have, compressed], dim=1)

    layer.store_compression_weights = store
    layer.update_compressor_states = states
    if hasattr(layer, "overlap_kv"):
        layer.update_overlap_state = lambda name, *a, **k: (layer.overlap_kv[name], layer.overlap_gate[name])


class Dsv4Layout(Dsv4Adapter):
    """A weightless DeepSeek-V4 receiver (:meth:`Dsv4Adapter.layout_only`)."""

    weightless: ClassVar[bool] = True

    def prefill(self, ids: Tensor, **kwargs: Any) -> ForwardOut:
        raise RuntimeError(f"{self.spec.name}: a layout-only receiver has no weights to run a forward")
