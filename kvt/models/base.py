"""Model-side interfaces: cache slots, the ``ModelAdapter`` ABC, capabilities, decode state, prefix providers, slot
routing and the start-token guard. Code outside ``kvt/models/`` talks to a model only through these types.

Slot tensors are RoPE-free content [B, T', width] per layer; positions are TOKEN positions (0 = first token). The one
"prefill -> to_slots -> SlotMap.apply -> from_slots" path is :mod:`kvt.maps.bridge`."""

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

from kvt.models.chat import StartTokenError, exactly_one_start  # noqa: F401 - re-exported (torch-free home)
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
    """RoPE of one slot, resolved from ``ModelSpec.rope`` and the model's own rotary module (never recomputed from
    theta). ``rotary_dim`` < head width = partial RoPE; ``rope_interleave`` must match across a pair
    (:func:`routing`)."""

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
    """One named cache slot: ``width`` features per entry per layer, ``heads`` head blocks inside the width, ``layers``
    holding it. ``kind`` / ``span`` / ``window`` set the entry layout (default: one entry per token, unbounded)."""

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
        """One entry per token, nothing dropped."""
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
        """Cache bytes per token over every layer and slot; only defined when every slot is per-token."""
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
        """The slots maps write (``Slot.mapped``)."""
        return tuple(s for s in self.slots if s.mapped)


@dataclass(frozen=True)
class Placement:
    """Devices of one loaded model, absolute inside CUDA_VISIBLE_DEVICES; ``first_share`` = devices[0]'s share when it
    also holds the source and map."""

    devices: tuple[str, ...]
    first_share: float = 1.0


# ------------------------------------------------------------------------------------------------- capabilities
class Capability(enum.Flag):
    """Optional adapter features that methods may require (checked on CPU at ``kvt run --plan``)."""

    NONE = 0
    ATTENTION_OUTPUT = enum.auto()  # native Q*, K*, V*, W_O, O* at chosen positions
    ATTENTION_SCORES = enum.auto()  # attention mass per (layer, head block, key) at sampled queries
    ATTENTION_PROBS = enum.auto()  # per-layer attention output / probabilities / hidden hooks


class CapabilityError(RuntimeError):
    """An adapter lacks a capability a method or loss needs."""

    def __init__(self, adapter: type, capability: Capability, detail: str = "") -> None:
        self.adapter = adapter
        self.capability = capability
        super().__init__(f"{adapter.__name__} lacks {capability.name}" + (f": {detail}" if detail else ""))


# ------------------------------------------------------------------------------------------------- outputs
@dataclass
class ForwardOut:
    """``logits`` [B, k, V] (k = logits_to_keep), ``cache`` = the extended native cache, ``hidden`` = requested layer
    outputs."""

    logits: Tensor
    cache: NativeCache
    hidden: tuple[Tensor, ...] = ()


@dataclass
class PerLayerTrace:
    """Per-layer tensors from ``ModelAdapter.per_layer_capture``, keyed by layer id; only requested kinds are filled."""

    attn_out: dict[int, Tensor] = field(default_factory=dict)
    attn_probs: dict[int, Tensor] = field(default_factory=dict)
    hidden: dict[int, Tensor] = field(default_factory=dict)
    slot_k: dict[int, Tensor] = field(default_factory=dict)   # prefix cache keys [h, rows, d] (stage-2 slot_mse)
    slot_v: dict[int, Tensor] = field(default_factory=dict)   # prefix cache values [h, rows, d]


@dataclass
class AttnProbe:
    """Native receiver attention at query positions, per layer, batch 1, detached. ``q`` is the EFFECTIVE query (every
    post-RoPE scale applied), so ``o = softmax(q k^T * scaling, causal) v W_o^T`` holds exactly."""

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
    """Fixed-capacity per-slot decode storage of one adapter, allocated once per engine pass. Slot s's next token sits
    at ``lengths()[s]``; an inserted prefix holds positions [0, length)."""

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
        """Run ``ids`` [n] natively on top of ``slot``; return the last token's logits [V] fp32."""
        ...

    def fill(self, slots: Sequence[int], prompts: Sequence[Tensor], start: int = 0) -> Tensor:
        """Write each prompt into its slot at columns ``start..`` (every slot already holds the same first ``start``
        columns) in one batched forward; return each prompt's next-token logits [k, V] fp32."""
        ...

    def step(self, ids: Tensor, active: Tensor) -> Tensor:
        """One token per slot; returns logits [n_slots, V] fp32. Inactive slots are unchanged and their logit rows
        unspecified."""
        ...

    def compile_step(self, forward: Callable[..., object]) -> None:
        """Graphable states only: route ``step``'s model call through a compiled ``forward`` with static buffers so CUDA
        graphs capture. Non-graphable states raise NotImplementedError."""
        ...

    def evict(self, slot: int) -> None:
        """Free ``slot`` (length 0)."""
        ...


class PrefixProvider(Protocol):
    """The document prefix of a request, built on the receiver (native, mapped or control arm). Requests with equal
    ``key`` share one build."""

    key: str
    length: int

    def build(self, receiver: ModelAdapter, chunk: int | None = None) -> NativeCache:
        """Batch-1 prefix cache on the receiver's layer devices at positions [0, length). ``chunk`` is a memory knob
        only: the cache is the same up to float noise."""
        ...


# ------------------------------------------------------------------------------------------------- adapter
class ModelAdapter(ABC):
    """One loaded model bound to its architecture family; classmethods run on CPU before any load. Instance attributes
    (``spec``, ``model``, ``tok``, ``cache``, ``dtype``, ``rope_provenance``, ...) are set by ``load``."""

    capabilities: ClassVar[Capability]
    engine: ClassVar[Literal["ring", "padded"]]
    kind: ClassVar[AdapterKind]
    ROUTES: ClassVar[Mapping[str, tuple[str, ...]]]
    SLOT_SCHEME: ClassVar[str]
    left_padded_batches: ClassVar[bool] = True
    token_features: ClassVar[bool] = False
    STATE_SLOTS: ClassVar[tuple[str, ...]] = ()
    """Mapped slots that feed a recurrent state, not an attention cache (``stage1.target_rank`` leaves them full)."""
    weightless: ClassVar[bool] = False
    """A :meth:`layout_only` receiver: packs mapped prefixes (``from_slots``) but never runs a forward; its native
    head rows come from the head store (``kvt.maps.bridge.native_head_slots``)."""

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
        """Validate ``ModelSpec.adapter_options`` on CPU; default: no options allowed."""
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
        """Load weights at ``spec.revision`` over ``placement``; ``train=True`` = frozen weights with an
        autograd-capable forward. ``hf_id`` may be a local checkpoint directory (never use hub-only download APIs)."""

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
        """One forward of ``ids`` [B, T] on top of ``cache`` (extended in place); ``attention_mask`` = 2-D [B, past + T]
        left-padding mask or None."""

    def prefill(self, ids: Tensor, *, cache: NativeCache | None = None, attention_mask: Tensor | None = None,
                position_ids: Tensor | None = None, logits_to_keep: int = 1, chunk: int | None = None) -> ForwardOut:
        """``forward`` in chunks of ``chunk`` query tokens (None = ``self.prefill_chunk``); exact."""
        return chunked_prefill(self, ids, cache=cache, chunk=chunk or self.prefill_chunk,
                               attention_mask=attention_mask, position_ids=position_ids, logits_to_keep=logits_to_keep)

    @abstractmethod
    def to_slots(self, cache: NativeCache, *, stride: int = 1, positions: Tensor | None = None) -> Slots:
        """RoPE-free slot features of cache columns 0, stride, 2*stride, ...: slot -> per layer [B, T', width].
        ``positions`` [B, T] is required on a shifted cache (:func:`mark_shifted`), else ValueError."""

    @abstractmethod
    def from_slots(self, slots: Slots, *, positions: Tensor, dtype: torch.dtype, frozen: bool) -> NativeCache:
        """Re-apply RoPE at token ``positions``, cast to ``dtype`` and place layers on their devices. ``frozen=True`` =
        grad-carrying immutable prefix (stage 2); False = a plain cache (eval)."""

    @classmethod
    def row_scales(cls, spec: ModelSpec, hf_config: PretrainedConfig, read: Callable[[str], Tensor]
                   ) -> dict[str, list[Tensor | None]]:
        """Per slot and layer the [head_dim] factor a cached RoPE row takes before its strip (``read``: a checkpoint
        tensor by key suffix); none = the row itself."""
        return {}

    @classmethod
    def layout_only(cls, spec: ModelSpec, device: str = "cpu") -> ModelAdapter:
        """A :attr:`weightless` receiver of ``spec`` on ``device`` from its config alone (no weights loaded)."""
        raise NotImplementedError(f"{cls.__name__}: no layout-only receiver")

    def cache_rows(self, cache: NativeCache, length: int) -> Slots:
        """Rows [0, length) of batch row 0 of a native cache as stored (RoPE applied): slot -> per layer [T, width],
        or [heads, T, head_dim] for a per-head cache, views on the cache's devices (None where the layer has no such
        slot)."""
        raise NotImplementedError(f"{type(self).__name__}: no cache_rows")

    def capture_slots(self, ids: Tensor, *, stride: int = 1, chunk: int | None = None) -> Slots:
        """Stage-1 capture of unpadded ``ids`` [B, T]: RoPE-free slots of one prefill at positions 0..T-1, every
        ``stride``-th column. The only capture entry point besides :meth:`capture_chunks`."""
        out = self.prefill(ids, logits_to_keep=1, chunk=chunk)
        return self.to_slots(out.cache, stride=stride)

    def capture_chunks(self, ids: Tensor, *, stride: int, chunk: int) -> Iterator[Slots]:
        """:meth:`capture_slots` piece by piece (tokens [n * chunk, (n + 1) * chunk)), so the caller never holds the
        whole doc's slots; ``chunk`` must be a multiple of ``stride``."""
        with torch.no_grad():
            whole = self.capture_slots(ids, stride=stride, chunk=chunk)
        rows, per = int(next(t for v in whole.values() for t in v if t is not None).shape[1]), chunk // stride
        for r in range(0, rows, per):
            yield {s: [None if t is None else t[:, r:r + per] for t in v] for s, v in whole.items()}

    def capture_bytes(self) -> tuple[int, int]:
        """(KV-cache bytes, activation bytes) per token of a no-grad prefill, for sizing; 0 = unknown."""
        return self.dtype.itemsize * sum(s.width * len(s.layers) for s in self.cache.slots), 0

    def slot_rows(self, slot: str, total: int) -> int:
        """How many of the LAST ``total`` positions of ``slot`` ``from_slots`` reads (sliding windows keep only the
        tail). Default: all."""
        return int(total)

    def cache_bytes(self, tokens: int) -> int:
        """Native cache bytes after a ``tokens``-token no-grad prefill (sizing only)."""
        return self.capture_bytes()[0] * int(tokens)

    def stream_bytes(self, tokens: int) -> int:
        """Bytes a :meth:`capture_chunks` pass over a ``tokens``-token doc holds until its last piece (sizing only)."""
        return self.capture_bytes()[0] * int(tokens)

    def mappable_prefix(self, length: int) -> int:
        """Longest prefix length <= ``length`` the cache can be split at. Default: ``length``."""
        return int(length)

    def clone_cache(self, cache: NativeCache, n: int = 1) -> NativeCache:
        """An independent copy of ``cache``; ``n`` > 1 repeats each batch row ``n`` times. The only place outside
        adapters that copies a native cache."""
        out = copy.deepcopy(cache)
        if n > 1:
            out.batch_repeat_interleave(n)
        return out

    def rope_selfcheck(self, **kwargs: object) -> Mapping[str, object]:
        """Load-time RoPE self-check of every RoPE'd slot against the live rotary module; raises on failure, returns the
        provenance ``load`` stores in ``rope_provenance``."""
        from kvt.models.rope import rope_selfcheck

        return rope_selfcheck(self, **kwargs)  # type: ignore[arg-type]

    @abstractmethod
    def new_decode_state(self, n_slots: int, capacity: int) -> DecodeState:
        """Static decode storage for ``n_slots`` rows of up to ``capacity`` tokens."""

    def prepare_decode(self) -> None:
        """One-time model preparation for decode states, run before the engine sizes a state from free memory. Default:
        nothing."""
        return None

    def decode_bytes(self) -> tuple[int, int]:
        """(bytes per token, fixed bytes per slot) of :meth:`new_decode_state` storage."""
        return self.cache.bytes_per_token(), 0

    @abstractmethod
    def decoder_layers(self) -> list[nn.Module]:
        """The decoder layers in order (activation recompute in stage 2)."""

    def grad_context(self) -> AbstractContextManager[None]:
        """Context for backward through the frozen receiver (``fp8_input_grads`` for fp8_native weights)."""
        return nullcontext()

    @abstractmethod
    def o_proj_inputs(self, ids: Tensor, cache: NativeCache, layers: Sequence[int]) -> list[Tensor]:
        """Last-position o_proj inputs [B, H*hd] per layer of a forward of ``ids`` on ``cache``."""

    def attention_probe(self, ids: Tensor, layers: Sequence[int], q_positions: Tensor) -> AttnProbe:
        """Native attention at ``q_positions`` of one forward of ``ids`` [1, T] (ATTENTION_OUTPUT)."""
        raise CapabilityError(type(self), Capability.ATTENTION_OUTPUT)

    def attention_mass(self, ids: Tensor, *, query_every: int, min_gap: int, sinks: int, stride: int,
                       query_block: int) -> Tensor:
        """Retrieval attention mass [L, heads, ceil(T / stride)] fp32 per key from sampled queries q >= t + min_gap
        (ATTENTION_SCORES); keys < ``sinks`` get 0, independent of ``query_block``."""
        raise CapabilityError(type(self), Capability.ATTENTION_SCORES)

    def per_layer_capture(self, layers: Sequence[int], *, attn_out: bool, attn_probs: bool,
                          hidden: bool) -> AbstractContextManager[PerLayerTrace]:
        """Hooks recording the requested per-layer tensors of forwards inside the context (ATTENTION_PROBS;
        ``attn_probs`` forces eager attention)."""
        raise CapabilityError(type(self), Capability.ATTENTION_PROBS)


# ------------------------------------------------------------------------------------------------- routing
CROSS_ROUTES: dict[tuple[str, str], Mapping[str, tuple[str, ...]]] = {}
"""(source kind, receiver kind) -> routing table for pairs of DIFFERENT adapter kinds. Empty: cross-family pairs are
refused until a table is added here."""

# Transitional: adapters without ``ROUTES``.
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
    """Routing table of a (source, receiver) adapter pair: the receiver's ``ROUTES`` for the same kind,
    :data:`CROSS_ROUTES` otherwise (NotImplementedError when missing)."""
    sk, tk = _kind(src), _kind(tgt)
    if sk == tk:
        return _same_kind_routes(tgt)
    if (sk, tk) not in CROSS_ROUTES:
        raise NotImplementedError(f"no slot routing for {sk} -> {tk}")
    return CROSS_ROUTES[(sk, tk)]


def routing(src: type[ModelAdapter] | str, tgt: type[ModelAdapter] | str, src_spec: CacheSpec,
            tgt_spec: CacheSpec, override: Mapping[str, Sequence[str]] | None = None) -> Routing:
    """Target slot -> source slots it reads (slot-major) for every mapped target slot; validates existence, state/token
    kind, span and ``rope_interleave`` agreement. ``override`` (``stage1.route``) replaces the table's entries of the
    named target slots."""
    table = route_table(src, tgt)
    if override:
        unknown = sorted(set(override) - {t.name for t in tgt_spec.slots if t.mapped})
        if unknown:
            raise ValueError(f"stage1.route names target slots {unknown} the map does not fit")
        table = {**table, **{k: tuple(v) for k, v in override.items()}}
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
    """``SlotLayerMap.inputs`` for one target slot: SLOT-MAJOR over ``sources`` x ``band``."""
    return tuple((layer, slot) for slot in sources for layer in band)


def feature_groups(route: Routing, src_spec: CacheSpec) -> tuple[FeatureGroup, ...]:
    """Union-find over source slots co-read by one target slot, ordered by first appearance in ``route``; slots on
    different layers get ``FeatureGroup.slot_layers``."""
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


# ------------------------------------------------------------------------------------------------- shifted caches
SHIFTED_ATTR = "_kvt_columns_shifted"
"""Attribute set (True) on a native cache whose column t may not hold token position t."""


def mark_shifted(cache: NativeCache) -> None:
    """Mark ``cache`` as holding columns at positions other than their index (``to_slots`` then needs positions)."""
    setattr(cache, SHIFTED_ATTR, True)


def is_shifted(cache: NativeCache) -> bool:
    return bool(getattr(cache, SHIFTED_ATTR, False))


def shifted_feed(past: int, position_ids: Tensor, attention_mask: Tensor | None) -> bool:
    """Whether a forward of ``position_ids`` on a ``past``-column cache leaves some column != its token position (left
    padding or non-contiguous positions); adapters then :func:`mark_shifted` the cache."""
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
    """SDPA backend priority of every adapter forward: cuDNN, flash, mem-efficient, math (only backends that pass
    :func:`sdpa_backends`); outputs agree to bf16 rounding."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    order = sdpa_backends(torch.cuda.current_device() if torch.cuda.is_available() else None)
    if _NO_CUDNN.get():
        order = tuple(b for b in order if b != SDPBackend.CUDNN_ATTENTION)
    return sdpa_kernel(list(order), set_priority=True)


@contextlib.contextmanager
def sdpa_no_cudnn() -> Iterator[None]:
    """Run adapter forwards inside without cuDNN attention; for one-off sequence lengths, where cuDNN's per-shape plan
    build dominates. Outputs agree to bf16 rounding."""
    tok = _NO_CUDNN.set(True)
    try:
        yield
    finally:
        _NO_CUDNN.reset(tok)


def sdpa_checkpoint_context() -> tuple[AbstractContextManager[None], AbstractContextManager[None]]:
    """``torch.utils.checkpoint`` ``context_fn``: the recompute re-enters the forward's SDPA priority (and no-cuDNN
    state) so both passes pick the same kernel (else CheckpointError)."""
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
    """SDPA priority list for CUDA device ``index`` (None: CPU): fused backends that pass their once-per-process check,
    then math."""
    from torch.nn.attention import SDPBackend

    from kvt.models import kernels

    fused = (SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION)
    if index is not None:
        dev = torch.device("cuda", index)
        fused = tuple(b for b in fused
                      if kernels.decide(f"sdpa {b.name.lower()}", dev, lambda d, b=b: _check_sdpa(b, d),
                                        slow_path=False))
        if not fused:
            from kvt import slow

            slow.report("kernel sdpa", "no fused SDPA backend passes its check: math attention")
    return (*fused, SDPBackend.MATH)


def _check_sdpa(backend: Any, dev: torch.device) -> str | None:
    """None when ``backend`` runs every adapter attention shape forward and backward on ``dev`` and matches fp32 math; a
    refused shape is fine (SDPA falls through)."""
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


# ------------------------------------------------------------------------------------------------- prefill
def chunked_prefill(adapter: ModelAdapter, ids: Tensor, *, cache: NativeCache | None, chunk: int | None,
                    attention_mask: Tensor | None = None, position_ids: Tensor | None = None,
                    logits_to_keep: int = 1) -> ForwardOut:
    """Feed ``ids`` [B, T] to ``adapter.forward`` ``chunk`` query tokens at a time on a growing cache. Returns the last
    chunk's ForwardOut with ``logits`` = the last ``logits_to_keep`` positions over all chunks."""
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
