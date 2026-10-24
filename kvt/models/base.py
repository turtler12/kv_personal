"""Model-side interfaces: cache slots, the per-architecture ``ModelAdapter`` ABC, capabilities, decode state, prefix
providers, slot routing between two adapters, and the shared start-token guard.

Everything outside ``kvt/models/`` talks to a model ONLY through these types (no model-name or model-type branches
elsewhere). Adapters: ``kvt/models/gqa.py`` (GqaAdapter: Qwen3, Ministral3 / Mistral-Medium-3.5; agent A)
and ``kvt/models/mla_dsa.py`` (MlaDsaAdapter: GLM-4.7-Flash, GLM-5.3; agent B).

Slots (frozen): GQA ``k`` and ``v`` (width n_kv * head_dim, heads = n_kv, head-major inside the width); MLA
``rope_k`` (64, RoPE), ``latent`` (512, ``kv_a_layernorm`` output, no RoPE) and, on DSA models, ``index`` (128,
partial RoPE on the first 64 dims, only on the indexer's "full" layers, ``trainable=False``). Slot tensors are
RoPE-FREE content: [B, T', width] per layer, T' = the slot's entries for T tokens (:meth:`CacheSpec.entries`; every
current slot keeps one entry per token).

Positions everywhere in this interface are TOKEN positions (0 = the first token of the sequence); an adapter whose
slots hold one entry per block of tokens derives entry positions itself. RoPE is stripped / re-applied by
:class:`kvt.models.rope.RotaryCodec`; every adapter verifies its codecs against the loaded model with
:meth:`ModelAdapter.rope_selfcheck` (``scratchpads/cleanup/rope_audit.md`` section 4). The one "source prefill ->
to_slots -> SlotMap.apply -> from_slots" path is :mod:`kvt.maps.bridge`.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import enum
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, TypeAlias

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

AdapterKind: TypeAlias = str
"""An adapter family name, a key of ``kvt.models.registry.ADAPTERS`` (``"gqa"``, ``"mla_dsa"``)."""
Routing: TypeAlias = dict[str, tuple[str, ...]]
"""target slot -> source slots it reads, in SLOT-MAJOR input order."""


# ------------------------------------------------------------------------------------------------- slots
@dataclass(frozen=True)
class RopeSpec:
    """RoPE of one slot, resolved by the adapter (:func:`kvt.models.rope.rope_spec`) from ``ModelSpec.rope`` (the
    convention, explicit) and the model's OWN rotary class (frequencies and scaling, never recomputed from theta).

    ``convention``: ``half`` = half-split rotate (Qwen, Mistral, GLM's de-interleaved write; the only convention).
    ``rotary_dim`` = ``2 * len(inv_freq)`` (the cos width HF slices by); < the head width = partial
    RoPE on the first dims (GLM index: 64 of 128), and zero-frequency pairs inside it pass through. ``theta`` /
    ``scaling`` = the config's ``rope_theta`` and non-default ``rope_parameters`` (provenance only). ``attention_scaling``
    = yarn's cos/sin factor (Mistral-128B 1.416), inverted by the strip. ``inv_freq`` = the rotary module's float32
    inverse frequencies (exact as Python floats); None only for synthetic default-RoPE specs (fakes, tests), whose
    frequencies are the closed form of ``theta``. ``rope_interleave`` = the model writes its key from an interleaved
    projection that HF de-interleaves before rotating (GLM: True), which permutes the stripped basis; it must match
    across a source / receiver pair (:func:`routing`)."""

    convention: Literal["half"]
    rotary_dim: int
    theta: float
    scaling: Mapping[str, float | str] | None
    attention_scaling: float = 1.0
    inv_freq: tuple[float, ...] | None = None
    rope_interleave: bool = False


SlotKind: TypeAlias = Literal["token", "block", "state"]


@dataclass(frozen=True)
class Slot:
    """One named cache slot. ``width`` = features per entry per layer (GQA: n_kv * head_dim), ``heads`` = head
    blocks inside the width (GQA n_kv, MLA 1), ``layers`` = layer ids holding the slot, ``trainable`` = stage-2
    adapters attach here (GLM index: False).

    Entry layout (every current slot is the default: one entry per token, unbounded): ``kind`` ``token`` = one entry
    per ``span`` tokens (span 1 = per token; > 1 = a compressed block cache), ``block`` = one entry per ``span``-token
    block, ``state`` = one fixed-size recurrent state; ``window`` = keep only the last ``window`` entries (sliding
    window) or None; ``mapped`` = maps write this slot (False: the receiver rebuilds it natively)."""

    name: str
    width: int
    heads: int
    rope: RopeSpec | None
    layers: tuple[int, ...]
    trainable: bool = True
    span: int = 1
    window: int | None = None
    kind: SlotKind = "token"
    mapped: bool = True

    @property
    def head_dim(self) -> int:
        return self.width // self.heads

    @property
    def per_token(self) -> bool:
        """One entry per token, nothing dropped (the layout every current adapter has)."""
        return self.kind == "token" and self.span == 1 and self.window is None

    def entries(self, tokens: int) -> int:
        """Entries this slot holds per layer for a ``tokens``-token sequence."""
        if self.kind == "state":
            return 1
        n = -(-int(tokens) // self.span)
        return n if self.window is None else min(n, self.window)


@dataclass(frozen=True)
class CacheSpec:
    """The cache geometry of one model (``ModelAdapter.cache_spec_for``)."""

    n_layers: int
    slots: tuple[Slot, ...]

    def entries(self, slot: str, tokens: int) -> int:
        """Entries of ``slot`` per layer for ``tokens`` tokens."""
        return self.slot(slot).entries(tokens)

    def bytes_for(self, tokens: int, dtype_bytes: int = 2) -> int:
        """Cache bytes of a ``tokens``-token sequence over every layer and slot."""
        return sum(s.width * len(s.layers) * s.entries(tokens) for s in self.slots) * dtype_bytes

    def bytes_per_token(self, dtype_bytes: int = 2) -> int:
        """Cache bytes per token over every layer and slot (GLM-5.3: 78*576*2 + 21*128*2); only defined when every
        slot keeps one entry per token (otherwise use :meth:`bytes_for`)."""
        if not all(s.per_token for s in self.slots):
            raise ValueError("bytes_per_token needs per-token slots; use bytes_for(tokens)")
        return self.bytes_for(1, dtype_bytes)

    def slot(self, name: str) -> Slot:
        for s in self.slots:
            if s.name == name:
                return s
        raise KeyError(f"no slot {name!r} (have {self.slot_names})")

    @property
    def slot_names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.slots)

    @property
    def mapped_slots(self) -> tuple[Slot, ...]:
        """The slots maps write (``Slot.mapped``): a map's targets; feature-only slots are left out."""
        return tuple(s for s in self.slots if s.mapped)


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
    (``ModelAdapter.new_decode_state``): GQA = a StaticCache ring (``kvt/models/gqa.py``, driven by
    ``kvt/engine/ring.py``; CUDA-graph capturable); MLA = static latent + rope-key + indexer buffers
    (``kvt/models/mla_dsa.py`` ``MlaDecodeState``, driven by ``kvt/engine/padded.py``; no per-step DynamicCache
    copies). Positions are implicit: slot s's next token sits at ``lengths()[s]``; a prefix inserted into a slot holds
    positions [0, length) (an unpadded prefix cache)."""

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

    def fill(self, slots: Sequence[int], prompts: Sequence[Tensor], start: int = 0) -> Tensor:
        """Write each prompt [n_b] into its slot at columns ``start..start + n_b - 1`` (positions = columns; every slot
        already holds the same first ``start`` columns: 0 = a fresh prompt, else one inserted document prefix) in one
        batched forward; return each prompt's next-token logits [k, V] fp32. The engine batches refills through it."""
        ...

    def step(self, ids: Tensor, active: Tensor) -> Tensor:
        """One token per slot: ``ids`` [n_slots] int64, ``active`` [n_slots] bool. Returns logits [n_slots, V] fp32;
        inactive slots are left unchanged and their logit rows are unspecified (engines ignore them)."""
        ...

    def compile_step(self, forward: Callable[..., object]) -> None:
        """Graphable states only (``graphable`` True): run ``step``'s model call through ``forward`` (a
        ``torch.compile``'d ``model.forward``) with the K/V and step-input buffers marked as static addresses, so CUDA
        graphs capture; ``extend`` stays eager. Non-graphable states raise NotImplementedError."""
        ...

    def evict(self, slot: int) -> None:
        """Free ``slot`` (length 0)."""
        ...


class PrefixProvider(Protocol):
    """The document prefix of a generation / choice request, built on the receiver. Native arms prefill the receiver;
    mapped arms go through :func:`kvt.maps.bridge.mapped_prefix` (source prefill, ``to_slots``,
    ``SlotMap.apply(dtype=map_dtype)``, ``from_slots(frozen=False)``); control arms prefill the adapted source.
    Requests with equal ``key`` share one build (same doc, same arm)."""

    key: str
    length: int

    def build(self, receiver: ModelAdapter, chunk: int | None = None) -> NativeCache:
        """Batch-1 cache of the prefix on the receiver's layer devices at positions [0, length). ``chunk`` = the
        receiver forward tokens the caller's memory plan allows (None: no plan; a speed / memory knob only, the
        cache is the same up to float noise): a mapped prefix then never holds the source's whole-prefix slots."""
        ...


# ------------------------------------------------------------------------------------------------- adapter
class ModelAdapter(ABC):
    """One loaded model bound to its architecture family. Classmethods run on CPU before any load.

    Class attributes every adapter declares: ``kind`` (its registry name), ``capabilities``, ``engine``, ``ROUTES``
    (same-kind slot routing: target slot -> the source slots it reads, slot-major; :func:`routing`), ``SLOT_SCHEME``
    (a version tag of what its slots contain, hashed into stats / run keys next to ``MOMENTS_SCHEME``) and
    ``left_padded_batches`` (False: the adapter's forward cannot take a left-padded batch, so batched callers fall
    back to batch 1) and ``token_features`` (True: the adapter may be a SOURCE whose stage-1 design carries exact
    token-identity features, ``kvt.maps.tokfeat``; ``kvt.fit.check_token_source`` refuses any other).

    Instance attributes set by ``load``: ``spec``, ``model``, ``tok``, ``cache``, ``placement``, ``layer_devices``,
    ``prefill_chunk``, ``dtype`` (the compute / cache dtype: what ``from_slots`` callers pass for the receiver's cache
    and decode buffers use) and ``rope_provenance`` (the result of :meth:`rope_selfcheck`, which ``load`` runs last;
    records store it)."""

    capabilities: ClassVar[Capability]
    engine: ClassVar[Literal["ring", "padded"]]
    kind: ClassVar[AdapterKind]
    ROUTES: ClassVar[Mapping[str, tuple[str, ...]]]
    SLOT_SCHEME: ClassVar[str]
    left_padded_batches: ClassVar[bool] = True
    token_features: ClassVar[bool] = False

    spec: ModelSpec
    model: nn.Module
    tok: PreTrainedTokenizerBase
    cache: CacheSpec
    placement: Placement
    layer_devices: tuple[torch.device, ...]
    prefill_chunk: int | None
    dtype: torch.dtype
    rope_provenance: Mapping[str, object]

    @classmethod
    def has(cls, cap: Capability) -> bool:
        return (cls.capabilities & cap) == cap

    @classmethod
    def check_options(cls, options: Mapping[str, object]) -> None:
        """Validate ``ModelSpec.adapter_options`` on CPU (``--plan``). Default: the adapter takes no options."""
        if options:
            raise ValueError(f"{cls.__name__} takes no adapter options, got {sorted(options)}")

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
                position_ids: Tensor | None = None, logits_to_keep: int = 1, chunk: int | None = None) -> ForwardOut:
        """``forward`` in chunks of ``chunk`` (None = ``self.prefill_chunk``) query tokens (exact: causal attention
        per chunk on the growing cache). Adapters with extra cache bookkeeping (MLA indexer) override."""
        return chunked_prefill(self, ids, cache=cache, chunk=chunk or self.prefill_chunk,
                               attention_mask=attention_mask, position_ids=position_ids, logits_to_keep=logits_to_keep)

    @abstractmethod
    def to_slots(self, cache: NativeCache, *, stride: int = 1, positions: Tensor | None = None) -> Slots:
        """RoPE-free slot features of cache columns 0, stride, 2*stride, ... : slot -> per layer [B, T', width] in the
        cache dtype. The strip runs in float32 and rounds once to the cache dtype (DECISIONS #24 B1).

        ``positions`` [B, T] int64 = the token position of every cache column per row (a left-padded batch: pad
        columns clamped to 0, real tokens at 0..len-1); the strip uses ``positions[:, ::stride]``. None = column t holds
        position t, which is only true for an unshifted cache: every adapter marks a cache whose columns may hold other
        positions (:func:`mark_shifted`, from :func:`shifted_feed` or ``from_slots`` at other positions) and raises
        ValueError on a marked cache when ``positions`` is None (B2)."""

    @abstractmethod
    def from_slots(self, slots: Slots, *, positions: Tensor, dtype: torch.dtype, frozen: bool) -> NativeCache:
        """Re-apply RoPE at token ``positions`` ([T] or [B, T] int64; left-padded rows: pad columns clamped to 0),
        cast to ``dtype`` and place each layer on its device. ``frozen=True``: a grad-carrying immutable prefix that
        later forwards extend without copying (stage 2); ``frozen=False``: a plain cache (eval)."""

    def capture_slots(self, ids: Tensor, *, stride: int = 1, chunk: int | None = None) -> Slots:
        """Stage-1 capture of unpadded ``ids`` [B, T]: the RoPE-free slots of one prefill at positions 0..T-1, every
        ``stride``-th column, ``chunk`` query tokens per forward on the growing cache (None = ``prefill_chunk``;
        ``kvt.stats.capture.capture_chunk`` sizes it from free memory). ``kvt/stats/capture.py`` calls only this and
        :meth:`capture_chunks` (an adapter whose native prefill is not the best capture path overrides them)."""
        out = self.prefill(ids, logits_to_keep=1, chunk=chunk)
        return self.to_slots(out.cache, stride=stride)

    def capture_chunks(self, ids: Tensor, *, stride: int, chunk: int) -> Iterator[Slots]:
        """:meth:`capture_slots` piece by piece: piece n = the slots of tokens [n * chunk, (n + 1) * chunk) (``chunk``
        a multiple of ``stride``), so a caller that consumes the pieces in turn (the held-out pass) never holds the
        whole doc's slots. Default: one capture, sliced; an adapter that can strip each forward's new columns
        (GqaAdapter) streams them instead."""
        with torch.no_grad():
            whole = self.capture_slots(ids, stride=stride, chunk=chunk)
        rows, per = int(next(t for v in whole.values() for t in v if t is not None).shape[1]), chunk // stride
        for r in range(0, rows, per):
            yield {s: [None if t is None else t[:, r:r + per] for t in v] for s, v in whole.items()}

    def capture_bytes(self) -> tuple[int, int]:
        """(KV-cache bytes, forward activation bytes) per token of a no-grad prefill: sizing only
        (``kvt.stats.capture.capture_chunk``). Default: the cache spec's slots in the model dtype and 0 = unknown
        activations (the capture then chunks by ``prefill_chunk`` only)."""
        return self.dtype.itemsize * sum(s.width * len(s.layers) for s in self.cache.slots), 0

    def slot_rows(self, slot: str, total: int) -> int:
        """How many of the LAST positions of slot ``slot`` ``from_slots`` reads when the cache holds ``total``
        positions (a sliding-window layer keeps only its tail): what a map must compute (``kvt.maps.bridge.
        mapped_cache``). Default: every position."""
        return int(total)

    def cache_bytes(self, tokens: int) -> int:
        """Bytes of the native cache after a ``tokens``-token no-grad prefill: sizing only (``capture_chunk``, the nu
        sweep's map room). Default: ``capture_bytes()[0]`` per token (a cache that holds every position)."""
        return self.capture_bytes()[0] * int(tokens)

    def mappable_prefix(self, length: int) -> int:
        """The longest prefix length <= ``length`` the cache can be split at (a block cache rounds down to a block
        boundary). Default: every length."""
        return int(length)

    def clone_cache(self, cache: NativeCache, n: int = 1) -> NativeCache:
        """An independent copy of ``cache``; ``n`` > 1 repeats every batch row ``n`` times (row-major). The only
        place outside an adapter's own code that copies a native cache."""
        out = copy.deepcopy(cache)
        if n > 1:
            out.batch_repeat_interleave(n)
        return out

    def rope_selfcheck(self, **kwargs: object) -> Mapping[str, object]:
        """The load-time RoPE self-check of ``scratchpads/cleanup/rope_audit.md`` section 4 for every slot with RoPE
        (:func:`kvt.models.rope.rope_selfcheck`): the codecs equal the live rotary module, an 8-token prefill at
        positions 0 and at a large P strips to the same layer-0 content, and a slot round trip reproduces the cache.
        Raises on failure; returns the provenance (per slot: the RopeSpec, an inv_freq hash and the measured errors).
        ``load`` calls it last and stores the result in ``rope_provenance``."""
        from kvt.models.rope import rope_selfcheck

        return rope_selfcheck(self, **kwargs)  # type: ignore[arg-type]

    @abstractmethod
    def new_decode_state(self, n_slots: int, capacity: int) -> DecodeState:
        """Static decode storage for ``n_slots`` rows of up to ``capacity`` tokens."""

    def prepare_decode(self) -> None:
        """One-time preparation of the model for decode states (e.g. GQA's fused q / k / v weights), run by the engine
        BEFORE it sizes a state from free memory, so the state's budget sees what the preparation allocates. Default:
        nothing."""
        return None

    def decode_bytes(self) -> tuple[int, int]:
        """(bytes per token, fixed bytes per slot) of :meth:`new_decode_state` storage, which the engine sizes its
        fixed-capacity states by. Default: every cache slot's bytes per token, nothing fixed (GQA, MLA)."""
        return self.cache.bytes_per_token(), 0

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
CROSS_ROUTES: dict[tuple[str, str], Mapping[str, tuple[str, ...]]] = {}
"""(source kind, receiver kind) -> routing table for pairs of DIFFERENT adapter kinds. Empty: cross-family pairs are
refused until a table is added here."""

# TRANSITIONAL (deleted once GqaAdapter and the test fakes declare ``ROUTES``; MLA declares its own).
_UNDECLARED_ROUTES: dict[str, Mapping[str, tuple[str, ...]]] = {"gqa": {"k": ("k",), "v": ("v",)}}


def _kind(a: type[ModelAdapter] | str) -> str:
    return a if isinstance(a, str) else a.kind


def _same_kind_routes(a: type[ModelAdapter] | str) -> Mapping[str, tuple[str, ...]]:
    if isinstance(a, str):
        from kvt.models.registry import adapter_class

        a = adapter_class(a)
    routes = getattr(a, "ROUTES", None)
    if routes is None:
        if a.kind not in _UNDECLARED_ROUTES:
            raise NotImplementedError(f"{a.__name__} declares no ROUTES")
        routes = _UNDECLARED_ROUTES[a.kind]
    return routes


def route_table(src: type[ModelAdapter] | str, tgt: type[ModelAdapter] | str) -> Mapping[str, tuple[str, ...]]:
    """The routing table of a (source, receiver) adapter pair, by class or kind name: the receiver's ``ROUTES`` for
    the same kind, :data:`CROSS_ROUTES` otherwise. Cross-family pairs without a table raise NotImplementedError
    (refused at DAG build)."""
    sk, tk = _kind(src), _kind(tgt)
    if sk == tk:
        return _same_kind_routes(tgt)
    if (sk, tk) not in CROSS_ROUTES:
        raise NotImplementedError(f"no slot routing for {sk} -> {tk}")
    return CROSS_ROUTES[(sk, tk)]


def routing(src: type[ModelAdapter] | str, tgt: type[ModelAdapter] | str, src_spec: CacheSpec,
            tgt_spec: CacheSpec) -> Routing:
    """Target slot -> source slots it reads (slot-major order), for every MAPPED slot of ``tgt_spec``
    (:func:`route_table`). Each route must be well-formed: the source slots exist, a ``state`` slot reads only
    ``state`` slots (and token slots only non-state ones), spans are equal, and RoPE'd slots agree on
    ``rope_interleave`` (their stripped bases differ by a permutation otherwise)."""
    table = route_table(src, tgt)
    out: Routing = {}
    for t in tgt_spec.slots:
        if not t.mapped:
            continue
        if t.name not in table:
            raise ValueError(f"{_kind(tgt)} target slot {t.name!r} has no route")
        missing = [s for s in table[t.name] if s not in src_spec.slot_names]
        if missing:
            raise ValueError(f"route {t.name} <- {table[t.name]}: source lacks {missing}")
        for name in table[t.name]:
            s = src_spec.slot(name)
            if (s.kind == "state") != (t.kind == "state"):
                raise ValueError(f"route {t.name} <- {name}: state slots map only to state slots")
            if s.span != t.span:
                raise ValueError(f"route {t.name} <- {name}: span {s.span} != {t.span}")
            if s.rope is not None and t.rope is not None and s.rope.rope_interleave != t.rope.rope_interleave:
                raise ValueError(f"route {t.name} <- {name}: rope_interleave {s.rope.rope_interleave} != "
                                 f"{t.rope.rope_interleave} (the stripped bases differ by a permutation)")
        out[t.name] = tuple(table[t.name])
    return out


def input_order(sources: tuple[str, ...], band: Sequence[int]) -> tuple[tuple[int, str], ...]:
    """``SlotLayerMap.inputs`` for a target slot reading ``sources`` over source layers ``band``: SLOT-MAJOR,
    ((b1, s1), ..., (bn, s1), (b1, s2), ..., (bn, s2))."""
    return tuple((layer, slot) for slot in sources for layer in band)


def feature_groups(route: Routing, src_spec: CacheSpec) -> tuple[FeatureGroup, ...]:
    """Union-find over source slots co-read by one target slot: GQA ``k``, ``v``; MLA ``rope_k+latent``. Groups and
    their slots are ordered by first appearance in ``route``. Slots of a group on different layers (Gemma-4
    ``stage1.band = "type_abs_depth"``: own K/V and the KV-shared layers' h) get ``FeatureGroup.slot_layers``."""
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
        if len({sl.layers for sl in slots}) == 1:
            out.append(FeatureGroup(name="+".join(members), slots=tuple(members), layers=slots[0].layers,
                                    widths=tuple(sl.width for sl in slots)))
            continue
        if len({x for sl in slots for x in sl.layers}) != sum(len(sl.layers) for sl in slots):
            raise ValueError(f"group {members}: slots on different but overlapping layers")
        out.append(FeatureGroup(name="+".join(members), slots=tuple(members),
                                layers=tuple(sorted(x for sl in slots for x in sl.layers)),
                                widths=tuple(sl.width for sl in slots), slot_layers=tuple(sl.layers for sl in slots)))
    return tuple(out)


# ------------------------------------------------------------------------------------------------- start tokens
# ------------------------------------------------------------------------------------------------- shifted caches (B2)
SHIFTED_ATTR = "_kvt_columns_shifted"
"""Attribute set (True) on a native cache whose column t may not hold token position t."""


def mark_shifted(cache: NativeCache) -> None:
    """Mark ``cache`` as holding columns at positions other than their index (``to_slots`` then needs positions)."""
    setattr(cache, SHIFTED_ATTR, True)


def is_shifted(cache: NativeCache) -> bool:
    return bool(getattr(cache, SHIFTED_ATTR, False))


def shifted_feed(past: int, position_ids: Tensor, attention_mask: Tensor | None) -> bool:
    """Whether a forward of ``position_ids`` [B, T] on a cache of ``past`` columns leaves some column != its token
    position: a 2-D mask with a pad before a real token (left padding; right padding keeps column = position), or
    positions other than ``past .. past + T - 1``. Adapters call it in ``forward`` and :func:`mark_shifted` the cache."""
    if attention_mask is not None and attention_mask.ndim == 2:
        m = attention_mask.bool()
        if bool((~m[:, :-1] & m[:, 1:]).any()):
            return True
    t = int(position_ids.shape[-1])
    ref = torch.arange(past, past + t, device=position_ids.device)
    return not bool((position_ids == ref).all())


_NO_CUDNN: contextvars.ContextVar[bool] = contextvars.ContextVar("kvt_sdpa_no_cudnn", default=False)
"""Set by :func:`sdpa_no_cudnn`: :func:`sdpa_first` leaves cuDNN out of its priority list."""


def sdpa_first() -> AbstractContextManager[None]:
    """The SDPA backend priority of every adapter forward: cuDNN's fused attention first (about 1.9x flash at 32k
    causal GQA on Hopper, forward and backward), then flash, mem-efficient, math, keeping only the backends that work
    on the current CUDA device (:func:`sdpa_backends`). A shape or mask a kept backend refuses falls through to the
    next (CPU: math). The same causal softmax with another tiling: outputs agree to bf16 rounding
    (tests/perf_eq/stage1_r2_gpu_check.py). Inside :func:`sdpa_no_cudnn` cuDNN is left out (flash first)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    order = sdpa_backends(torch.cuda.current_device() if torch.cuda.is_available() else None)
    if _NO_CUDNN.get():
        order = tuple(b for b in order if b != SDPBackend.CUDNN_ATTENTION)
    return sdpa_kernel(list(order), set_priority=True)


@contextlib.contextmanager
def sdpa_no_cudnn() -> Iterator[None]:
    """Adapter forwards inside run without cuDNN attention (flash, mem-efficient, math, in :func:`sdpa_first`'s
    order). For one-off sequence lengths (stage 2's single-sequence teacher / source prefills): cuDNN builds a new
    plan per new shape, about 0.5 s of host time per forward on H200 (64 layers share it), which a forward of a
    length never seen again pays in full; repeated shapes (stage-1 capture at a fixed context) keep cuDNN, whose plan
    is cached. Same causal softmax, another tiling: outputs agree to bf16 rounding (both backends pass
    :func:`_check_sdpa`); no key or result format changes (``docs/perf_logs/tp-perf2``)."""
    tok = _NO_CUDNN.set(True)
    try:
        yield
    finally:
        _NO_CUDNN.reset(tok)


def sdpa_checkpoint_context() -> tuple[AbstractContextManager[None], AbstractContextManager[None]]:
    """``torch.utils.checkpoint`` ``context_fn``: (forward, recompute) contexts of a checkpointed module. Its recompute
    runs in backward, outside the forward's :func:`sdpa_first`; it re-enters the same priority (with the forward's
    :func:`sdpa_no_cudnn` state) so both passes pick the same kernel. Another kernel saves tensors of another shape:
    CheckpointError on Gemma-4's masked sliding attention, cuDNN forward vs mem-efficient recompute, every stage 2 on
    the 4x H200 (2026-10-23)."""
    no_cudnn = _NO_CUDNN.get()

    @contextlib.contextmanager
    def again() -> Iterator[None]:
        tok = _NO_CUDNN.set(no_cudnn)
        try:
            with sdpa_first():
                yield
        finally:
            _NO_CUDNN.reset(tok)

    return contextlib.nullcontext(), again()


SDPA_TOL = 2e-2
"""A fused backend's bf16 output vs math in fp32: within this share of the output scale (bf16 rounding)."""


def sdpa_backends(index: int | None) -> tuple[Any, ...]:
    """The SDPA priority list for CUDA device ``index`` (None: CPU, every backend; math is used there): cuDNN,
    flash, mem-efficient, each kept when it passes its once-per-process check (``kvt.models.kernels``), then math."""
    from torch.nn.attention import SDPBackend

    from kvt.models import kernels

    fused = (SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION)
    if index is not None:
        dev = torch.device("cuda", index)
        fused = tuple(b for b in fused
                      if kernels.decide(f"sdpa {b.name.lower()}", dev, lambda d, b=b: _check_sdpa(b, d)))
    return (*fused, SDPBackend.MATH)


def _check_sdpa(backend: Any, dev: torch.device) -> str | None:
    """None when ``backend`` runs every attention shape the adapters use (causal; lower-right GQA on a longer cache,
    as ``kvt.models.gqa``; a boolean mask; q/k head dim != v head dim, as MLA) forward and backward on ``dev`` and
    matches math in fp32; a shape it refuses ("No available kernel") is fine, SDPA then falls through."""
    import warnings

    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.attention.bias import causal_lower_right

    from kvt.models.kernels import close

    gen = torch.Generator().manual_seed(0)

    def r(*shape: int) -> Tensor:
        return torch.randn(*shape, generator=gen).to(dev, torch.bfloat16).requires_grad_()

    mask = torch.ones(64, 64, dtype=torch.bool, device=dev).tril().expand(2, 1, 64, 64)
    cases = (("causal", (r(1, 8, 256, 128), r(1, 8, 256, 128), r(1, 8, 256, 128)), {"is_causal": True}),
             ("gqa lower-right", (r(1, 32, 64, 128), r(1, 8, 256, 128), r(1, 8, 256, 128)),
              {"attn_mask": causal_lower_right(64, 256), "enable_gqa": True}),
             ("masked", (r(2, 8, 64, 128), r(2, 8, 64, 128), r(2, 8, 64, 128)), {"attn_mask": mask}),
             ("qk 192 / v 128", (r(1, 8, 128, 192), r(1, 8, 128, 192), r(1, 8, 128, 128)), {"is_causal": True}))
    with torch.inference_mode(False), torch.enable_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, (q, k, v), kw in cases:
            try:
                with sdpa_kernel([backend]):
                    out = F.scaled_dot_product_attention(q, k, v, **kw)
                    out.float().square().sum().backward()
                torch.cuda.synchronize(dev)
            except RuntimeError as e:
                if "No available kernel" in str(e):
                    continue
                raise
            with sdpa_kernel([SDPBackend.MATH]):
                ref = F.scaled_dot_product_attention(q.detach().float(), k.detach().float(), v.detach().float(), **kw)
            bad = close(out.detach(), ref, SDPA_TOL)
            if bad is None and not all(bool(torch.isfinite(x.grad).all()) for x in (q, k, v)):
                bad = "non-finite gradient"
            if bad is not None:
                return f"{name}: {bad}"
    return None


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
