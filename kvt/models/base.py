"""Model-side interfaces: cache slots, the per-architecture ``ModelAdapter`` ABC, capabilities, decode state, prefix
providers, slot routing between two adapters, and the shared start-token guard.

Everything outside ``kvt/models/`` talks to a model ONLY through these types (no model-name or model-type branches
elsewhere). Adapters: ``kvt/models/gqa.py`` (GqaAdapter: Qwen3, Ministral3 / Mistral-Medium-3.5, ERNIE-4.5; agent A)
and ``kvt/models/mla_dsa.py`` (MlaDsaAdapter: GLM-4.7-Flash, GLM-5.3; agent B).

Slots (frozen): GQA ``k`` and ``v`` (width n_kv * head_dim, heads = n_kv, head-major inside the width); MLA
``rope_k`` (64, RoPE), ``latent`` (512, ``kv_a_layernorm`` output, no RoPE) and, on DSA models, ``index`` (128,
partial RoPE on the first 64 dims, only on the indexer's "full" layers, ``trainable=False``). Slot tensors are
RoPE-FREE content: [B, T, width] per layer.
"""

from __future__ import annotations

import enum
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, TypeAlias

import torch
from torch import Tensor, nn

from kvt.stats.base import FeatureGroup

if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedTokenizerBase
    from transformers.cache_utils import Cache

    from kvt.config.schema import ModelSpec

NativeCache: TypeAlias = "Cache"
"""The model's own HF cache object (DynamicCache / StaticCache; MLA: with indexer keys). Opaque outside adapters."""

Slots: TypeAlias = dict[str, list[Tensor | None]]
"""slot name -> per layer (index = layer id, length = CacheSpec.n_layers) [B, T, width] RoPE-free; None where the
slot does not exist on that layer (GLM-5.3 ``index`` on non-indexer layers)."""

AdapterKind: TypeAlias = Literal["gqa", "mla_dsa"]
Routing: TypeAlias = dict[str, tuple[str, ...]]
"""target slot -> source slots it reads, in SLOT-MAJOR input order."""


# ------------------------------------------------------------------------------------------------- slots
@dataclass(frozen=True)
class RopeSpec:
    """RoPE of one slot, resolved by the adapter from ``ModelSpec.rope`` (convention, explicit) and the HF config
    (dims, theta, scaling). ``convention``: ``half`` = half-split rotate (Qwen, Mistral, GLM's de-interleaved write);
    ``interleaved`` = even/odd pairs (ERNIE-4.5). ``rotary_dim`` < head width = partial RoPE on the first dims
    (GLM index: 64 of 128). ``attention_scaling`` = yarn's cos/sin factor (Mistral-128B 1.416), inverted by the strip."""

    convention: Literal["half", "interleaved"]
    rotary_dim: int
    theta: float
    scaling: Mapping[str, float | str] | None
    attention_scaling: float = 1.0


@dataclass(frozen=True)
class Slot:
    """One named cache slot. ``width`` = features per token per layer (GQA: n_kv * head_dim), ``heads`` = head
    blocks inside the width (GQA n_kv, MLA 1), ``layers`` = layer ids holding the slot, ``trainable`` = stage-2
    adapters attach here (GLM index: False)."""

    name: str
    width: int
    heads: int
    rope: RopeSpec | None
    layers: tuple[int, ...]
    trainable: bool = True

    @property
    def head_dim(self) -> int:
        return self.width // self.heads


@dataclass(frozen=True)
class CacheSpec:
    """The cache geometry of one model (``ModelAdapter.cache_spec_for``)."""

    n_layers: int
    slots: tuple[Slot, ...]

    def bytes_per_token(self, dtype_bytes: int = 2) -> int:
        """Cache bytes per token over every layer and slot (GLM-5.3: 78*576*2 + 21*128*2)."""
        return sum(s.width * len(s.layers) for s in self.slots) * dtype_bytes

    def slot(self, name: str) -> Slot:
        for s in self.slots:
            if s.name == name:
                return s
        raise KeyError(f"no slot {name!r} (have {self.slot_names})")

    @property
    def slot_names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.slots)


@dataclass(frozen=True)
class Placement:
    """Devices of one loaded model, absolute inside the step's CUDA_VISIBLE_DEVICES (``"cuda:0"``, ``"cpu"``).
    Contiguous layer blocks by parameter bytes (``kvt/models/placement.py``); ``first_share`` = devices[0]'s share
    when it also holds the source and map."""

    devices: tuple[str, ...]
    first_share: float = 1.0


# ------------------------------------------------------------------------------------------------- capabilities
class Capability(enum.Flag):
    """Optional adapter features that methods may require (checked on CPU at ``kvt run --plan``)."""

    NONE = 0
    ATTENTION_OUTPUT = enum.auto()   # native Q*, K*, V*, W_O, O* at chosen positions (HeteroFold attn_calib)
    ATTENTION_SCORES = enum.auto()   # attention mass per (layer, head block, key) at sampled queries (rwridge)
    ATTENTION_PROBS = enum.auto()    # per-layer attention output / probabilities / hidden hooks (LossConfig per-layer)


class CapabilityError(RuntimeError):
    """An adapter lacks a capability a method or loss needs."""

    def __init__(self, adapter: type, capability: Capability, detail: str = "") -> None:
        self.adapter = adapter
        self.capability = capability
        super().__init__(f"{adapter.__name__} lacks {capability.name}" + (f": {detail}" if detail else ""))


class StartTokenError(ValueError):
    """A sequence does not start with exactly one copy of its start sequence."""


# ------------------------------------------------------------------------------------------------- outputs
@dataclass
class ForwardOut:
    """``logits`` [B, k, V] (k = logits_to_keep), ``cache`` = the (extended) native cache, ``hidden`` = the requested
    decoder-layer outputs [B, T, d_model] in ``hidden_layers`` order."""

    logits: Tensor
    cache: NativeCache
    hidden: tuple[Tensor, ...] = ()


@dataclass
class PerLayerTrace:
    """Per-layer tensors recorded by ``ModelAdapter.per_layer_capture`` during one forward (ATTENTION_PROBS), keyed by
    layer id, at the forward's positions: ``attn_out`` [B, T, d_model] (o_proj output), ``attn_probs`` [B, H, T, S]
    (eager softmax), ``hidden`` [B, T, d_model] (decoder layer output). Only requested kinds are filled."""

    attn_out: dict[int, Tensor] = field(default_factory=dict)
    attn_probs: dict[int, Tensor] = field(default_factory=dict)
    hidden: dict[int, Tensor] = field(default_factory=dict)


@dataclass
class AttnProbe:
    """Native attention of the receiver at query positions (ATTENTION_OUTPUT; HeteroFold teacher), per layer in
    ``layers`` order, batch 1, detached, on CPU unless stated: ``q`` [H, Q, hd] post-q_norm with RoPE, ``k`` / ``v``
    [n_kv, T, hd] native cache (k RoPE'd), ``o`` [Q, d_model] attention output after o_proj, ``w_o`` [d_model, H*hd].
    ``scaling`` = softmax scale; GQA group size = H // n_kv.

    ``q`` is the EFFECTIVE query: it includes every query scale the model applies after RoPE (Ministral3's Llama-4
    ``1 + beta * log(1 + floor(pos / original_max))`` factor), so ``o = softmax(q k^T * scaling, causal) v W_o^T``
    holds exactly per query (the contract test asserts it)."""

    layers: tuple[int, ...]
    q_positions: Tensor
    q: list[Tensor]
    k: list[Tensor]
    v: list[Tensor]
    o: list[Tensor]
    w_o: list[Tensor]
    scaling: float


# ------------------------------------------------------------------------------------------------- engine protocols
class DecodeState(Protocol):
    """Fixed-capacity per-slot decode storage of one adapter, allocated once per engine pass
    (``ModelAdapter.new_decode_state``): GQA = a StaticCache ring (``kvt/engine/ring.py``, CUDA-graph capturable);
    MLA = static latent + rope-key + indexer buffers (``kvt/engine/padded.py``; no per-step DynamicCache copies).
    Positions are implicit: slot s's next token sits at ``lengths()[s]``."""

    n_slots: int
    capacity: int
    graphable: bool

    def lengths(self) -> Tensor:
        """[n_slots] int64 tokens held per slot (0 = free)."""
        ...

    def insert(self, slot: int, prefix: NativeCache, length: int, *, row: int = 0) -> None:
        """Copy positions [0, length) of batch row ``row`` of ``prefix`` into ``slot`` (replacing its contents)."""
        ...

    def extend(self, slot: int, ids: Tensor) -> Tensor:
        """Run ``ids`` [n] natively on top of ``slot`` (the question tail after a prefix); return the last token's
        logits [V] fp32."""
        ...

    def step(self, ids: Tensor, active: Tensor) -> Tensor:
        """One token per slot: ``ids`` [n_slots] int64, ``active`` [n_slots] bool. Returns logits [n_slots, V] fp32;
        inactive slots are left unchanged."""
        ...

    def evict(self, slot: int) -> None:
        """Free ``slot`` (length 0)."""
        ...


class PrefixProvider(Protocol):
    """The document prefix of a generation / choice request, built on the receiver. Native arms prefill the receiver;
    mapped arms prefill the source, ``to_slots``, ``SlotMap.apply(dtype=map_dtype)``, ``from_slots(frozen=False)``;
    control arms prefill the adapted source. Requests with equal ``key`` share one build (same doc, same arm)."""

    key: str
    length: int

    def build(self, receiver: ModelAdapter) -> NativeCache:
        """Batch-1 cache of the prefix on the receiver's layer devices at positions [0, length)."""
        ...


# ------------------------------------------------------------------------------------------------- adapter
class ModelAdapter(ABC):
    """One loaded model bound to its architecture family. Classmethods run on CPU before any load."""

    capabilities: ClassVar[Capability]
    engine: ClassVar[Literal["ring", "padded"]]
    kind: ClassVar[AdapterKind]

    spec: ModelSpec
    model: nn.Module
    tok: PreTrainedTokenizerBase
    cache: CacheSpec
    placement: Placement
    layer_devices: tuple[torch.device, ...]
    prefill_chunk: int | None

    @classmethod
    def has(cls, cap: Capability) -> bool:
        return (cls.capabilities & cap) == cap

    @classmethod
    @abstractmethod
    def cache_spec_for(cls, spec: ModelSpec, hf_config: PretrainedConfig) -> CacheSpec:
        """Slot geometry from the HF config + ``spec.rope``; asserts ``spec.geometry``. CPU, no weights."""

    @classmethod
    @abstractmethod
    def load(cls, spec: ModelSpec, placement: Placement, *, train: bool = False,
             prefill_chunk: int | None = None) -> ModelAdapter:
        """Load weights at ``spec.revision`` over ``placement`` (``kvt/models/placement.py`` device map; FP8 per
        ``spec.weights``). ``train=True``: frozen weights but autograd-capable forward (inputs may carry grad).
        ``spec.hf_id`` / ``spec.tokenizer_id`` may be a LOCAL checkpoint directory (the revision is then not checked):
        load through ``from_pretrained`` / ``AutoConfig.from_pretrained``, and resolve FP8 shard files with a helper
        that accepts a local directory, never through hub-only download APIs."""

    @property
    def input_device(self) -> torch.device:
        """Device of the embedding (where ids go)."""
        return self.layer_devices[0]

    @abstractmethod
    def new_cache(self, batch: int = 1) -> NativeCache:
        """An empty growable cache for ``prefill`` / ``forward``."""

    @abstractmethod
    def forward(self, ids: Tensor, cache: NativeCache, *, position_ids: Tensor, attention_mask: Tensor | None = None,
                logits_to_keep: int | slice = 1, hidden_layers: Sequence[int] = ()) -> ForwardOut:
        """One forward of ``ids`` [B, T] on top of ``cache`` (extended in place). ``attention_mask`` is the 2-D
        [B, past + T] padding mask (left padding) or None."""

    def prefill(self, ids: Tensor, *, cache: NativeCache | None = None, attention_mask: Tensor | None = None,
                position_ids: Tensor | None = None, logits_to_keep: int = 1) -> ForwardOut:
        """``forward`` in chunks of ``self.prefill_chunk`` query tokens (exact: causal attention per chunk on the
        growing cache). Adapters with extra cache bookkeeping (MLA indexer) override."""
        return chunked_prefill(self, ids, cache=cache, chunk=self.prefill_chunk, attention_mask=attention_mask,
                               position_ids=position_ids, logits_to_keep=logits_to_keep)

    @abstractmethod
    def to_slots(self, cache: NativeCache, *, stride: int = 1) -> Slots:
        """RoPE-free slot features of positions 0, stride, 2*stride, ... : slot -> per layer [B, T', width] in the
        cache dtype (no copy beyond the strip). The cache must be UNPADDED (column t holds position t): left-padded
        batch caches are decode-only."""

    @abstractmethod
    def from_slots(self, slots: Slots, *, positions: Tensor, dtype: torch.dtype, frozen: bool) -> NativeCache:
        """Re-apply RoPE at ``positions`` ([T] or [B, T] int64), cast to ``dtype`` and place each layer on its device.
        ``frozen=True``: a grad-carrying immutable prefix that later forwards extend without copying (stage 2);
        ``frozen=False``: a plain cache (eval)."""

    @abstractmethod
    def new_decode_state(self, n_slots: int, capacity: int) -> DecodeState:
        """Static decode storage for ``n_slots`` rows of up to ``capacity`` tokens."""

    @abstractmethod
    def decoder_layers(self) -> list[nn.Module]:
        """The decoder layers in order (activation recompute in stage 2)."""

    def grad_context(self) -> AbstractContextManager[None]:
        """Context for backward through the frozen receiver (``fp8_input_grads`` for fp8_native weights)."""
        return nullcontext()

    @abstractmethod
    def o_proj_inputs(self, ids: Tensor, cache: NativeCache, layers: Sequence[int]) -> list[Tensor]:
        """Last-position o_proj inputs [B, H*hd] per layer of a forward of ``ids`` on ``cache`` (select_k's
        attention-output cosine tie-break). Every adapter has this; not a capability."""

    def attention_probe(self, ids: Tensor, layers: Sequence[int], q_positions: Tensor) -> AttnProbe:
        """Native attention at ``q_positions`` of one forward of ``ids`` [1, T] (ATTENTION_OUTPUT)."""
        raise CapabilityError(type(self), Capability.ATTENTION_OUTPUT)

    def attention_mass(self, ids: Tensor, *, query_every: int, min_gap: int, sinks: int, stride: int,
                       query_block: int) -> Tensor:
        """Retrieval attention mass [L, heads, ceil(T / stride)] fp32 of one native forward of ``ids`` [1, T]: per
        key t, softmax mass from sampled queries q >= t + min_gap (every ``query_every`` from ``min_gap``), summed
        over each head block's query heads and each stride window; keys t < ``sinks`` get 0 (ATTENTION_SCORES).
        ``heads`` = ``cache.slots[0].heads`` (GQA: n_kv, query heads summed per KV group; MLA: 1, all heads summed);
        keys t > T - 1 - min_gap get exactly 0; the result does not depend on ``query_block`` (a memory bound only)."""
        raise CapabilityError(type(self), Capability.ATTENTION_SCORES)

    def per_layer_capture(self, layers: Sequence[int], *, attn_out: bool, attn_probs: bool,
                          hidden: bool) -> AbstractContextManager[PerLayerTrace]:
        """Hooks recording the requested per-layer tensors of the forwards run inside the context
        (ATTENTION_PROBS; ``attn_probs`` forces eager attention on those layers)."""
        raise CapabilityError(type(self), Capability.ATTENTION_PROBS)


# ------------------------------------------------------------------------------------------------- routing
_ROUTES: dict[tuple[str, str], dict[str, tuple[str, ...]]] = {
    ("gqa", "gqa"): {"k": ("k",), "v": ("v",)},
    # critic #1 (glm5_map.py:203-213, :258): keys from keys, latents from latents; only the index reads both,
    # slot-major (all band rope keys, then all band latents).
    ("mla_dsa", "mla_dsa"): {"rope_k": ("rope_k",), "latent": ("latent",), "index": ("rope_k", "latent")},
}


def routing(src_kind: AdapterKind, tgt_kind: AdapterKind, src_spec: CacheSpec, tgt_spec: CacheSpec) -> Routing:
    """Target slot -> source slots it reads (slot-major order), for every slot of ``tgt_spec``. Cross-family pairs
    raise NotImplementedError (refused at DAG build)."""
    table = _ROUTES.get((src_kind, tgt_kind))
    if table is None:
        raise NotImplementedError(f"no slot routing for {src_kind} -> {tgt_kind}")
    out: Routing = {}
    for slot in tgt_spec.slot_names:
        if slot not in table:
            raise ValueError(f"{tgt_kind} target slot {slot!r} has no route")
        missing = [s for s in table[slot] if s not in src_spec.slot_names]
        if missing:
            raise ValueError(f"route {slot} <- {table[slot]}: source lacks {missing}")
        out[slot] = table[slot]
    return out


def input_order(sources: tuple[str, ...], band: Sequence[int]) -> tuple[tuple[int, str], ...]:
    """``SlotLayerMap.inputs`` for a target slot reading ``sources`` over source layers ``band``: SLOT-MAJOR,
    ((b1, s1), ..., (bn, s1), (b1, s2), ..., (bn, s2))."""
    return tuple((layer, slot) for slot in sources for layer in band)


def feature_groups(route: Routing, src_spec: CacheSpec) -> tuple[FeatureGroup, ...]:
    """Union-find over source slots co-read by one target slot: GQA ``k``, ``v``; MLA ``rope_k+latent``. Groups and
    their slots are ordered by first appearance in ``route``; all slots of a group must live on the same layers."""
    parent: dict[str, str] = {}

    def find(s: str) -> str:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    order: list[str] = []
    for sources in route.values():
        for s in sources:
            if s not in parent:
                parent[s] = s
                order.append(s)
        for s in sources[1:]:
            ra, rb = find(sources[0]), find(s)
            if ra != rb:
                parent[rb] = ra
    groups: dict[str, list[str]] = {}
    for s in order:
        groups.setdefault(find(s), []).append(s)
    out = []
    for members in groups.values():
        slots = [src_spec.slot(s) for s in members]
        if len({sl.layers for sl in slots}) != 1:
            raise ValueError(f"group {members}: slots live on different layers")
        out.append(FeatureGroup(name="+".join(members), slots=tuple(members), layers=slots[0].layers,
                                widths=tuple(sl.width for sl in slots)))
    return tuple(out)


# ------------------------------------------------------------------------------------------------- start tokens
def exactly_one_start(ids: Sequence[int], start: Sequence[int]) -> None:
    """The one start-token guard of stage 1, stage 2 and eval: ``ids`` must begin with ``start`` exactly once
    (raw sequences: ``seq_prefix`` ids; chat sequences: the chat head's start ids). Empty ``start`` passes."""
    n = len(start)
    if n == 0:
        return
    if list(ids[:n]) != list(start):
        raise StartTokenError(f"sequence does not start with {list(start)}: {list(ids[:n])}")
    if list(ids[n:2 * n]) == list(start):
        raise StartTokenError(f"start sequence {list(start)} appears twice")


# ------------------------------------------------------------------------------------------------- prefill
def chunked_prefill(adapter: ModelAdapter, ids: Tensor, *, cache: NativeCache | None, chunk: int | None,
                    attention_mask: Tensor | None = None, position_ids: Tensor | None = None,
                    logits_to_keep: int = 1) -> ForwardOut:
    """Feed ``ids`` [B, T] to ``adapter.forward`` ``chunk`` query tokens at a time on a growing cache (``chunk`` None
    = one forward). ``attention_mask`` (optional) is the 2-D [B, past + T] mask; default positions continue from the
    cache length (or from the mask's cumulative count when a mask is given). Returns the last chunk's ForwardOut
    with ``logits`` = the last ``logits_to_keep`` positions over all chunks."""
    if cache is None:
        cache = adapter.new_cache(ids.shape[0])
    total = ids.shape[1]
    past = int(cache.get_seq_length())
    if position_ids is None:
        if attention_mask is None:
            position_ids = torch.arange(past, past + total, device=ids.device).expand(ids.shape[0], -1)
        else:
            position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)[:, -total:]
    if chunk is None or chunk >= total:
        return adapter.forward(ids, cache, position_ids=position_ids, attention_mask=attention_mask,
                               logits_to_keep=logits_to_keep)
    if logits_to_keep < 1:
        raise ValueError("chunked prefill keeps logits_to_keep >= 1 positions")
    kept: list[Tensor] = []
    out: ForwardOut | None = None
    for a in range(0, total, chunk):
        b = min(total, a + chunk)
        want = b - max(a, total - logits_to_keep)
        mask = None if attention_mask is None else attention_mask[:, : past + b]
        out = adapter.forward(ids[:, a:b], cache, position_ids=position_ids[:, a:b], attention_mask=mask,
                              logits_to_keep=max(want, 1))
        cache = out.cache
        if want > 0:
            kept.append(out.logits)
    assert out is not None
    out.logits = torch.cat(kept, dim=1) if len(kept) > 1 else kept[0]
    return out
