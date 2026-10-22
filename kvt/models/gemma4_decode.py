"""The paged decode state of a :class:`~kvt.models.gemma4.Gemma4Adapter` (``kvt.models.base.DecodeState``, the engine's
paged path: ``Gemma4Adapter.paged_decode``).

Storage (per KV-owning layer, on its device, the layer's own KV heads x head dim; :mod:`kvt.models.paged` pools
``[pages, n_kv, PAGE, head_dim]`` of keys and values, page 0 = scratch):

* **Full layers** (31B: 4 x 512; k_eq_v layers store the native value too): GQA-style pages. Slot s lists its pages
  in row s of the full page table (token t at page ``table[s, t // PAGE]``); pages are taken from a free list as the
  slot grows (:meth:`Gemma4PagedState.reserve`, the engine calls it one step ahead) and returned on evict. The pool
  size is the engine's ``pool_pages`` (``Gemma4Adapter.decode_bytes``: full-layer bytes per token).
* **Sliding layers** (31B: 16 x 256, W 1024): a RING of R = :func:`kvt.models.paged.ring` pages per slot (W 1024: 9
  pages), token t at ring page ``(t // PAGE) % R`` (offset ``t % PAGE``): a fixed cost per slot whatever its length,
  and keys older than the window are overwritten instead of held. Ring sets are static page ranges: one per slot
  plus :func:`spare_sets` for cached document prefixes (``decode_bytes``' per-slot cost). A prefix that needs a set
  when none is free takes an unshared cached prefix's (that prefix is dropped), else the oldest shared prefix's: that
  one keeps its full pages for the slots reading it but can no longer be shared (``has_prefix`` is False, so the
  engine builds it again).

Every layer shares one page table per layer type. Attention (``PAGED_IMPL``, :func:`paged_attention`): a step passes
the per-type int32 tables as the model's mask dict and :func:`kvt.models.paged.decode_attention` reads each slot's
tokens (sliding: its last W, ``window`` / ``ring``); a fill passes no mask and each layer returns the rows' keys
(the prefix gathered from the first row's pages, expanded per row, then the new tokens), which the adapter's own
``GEMMA_IMPL`` (:func:`kvt.models.gemma4._attention`: lower-right causal + the sliding band) attends to. E2B's
KV-shared layers read what the last owning layer of their type returned (the pools in a step), under the same table.

Document prefixes (:meth:`build_prefix` / :meth:`share`, as :class:`kvt.models.gqa_decode.GqaDecodeState`): full
pages shared by reference (the partial last page copied into the slot), the sliding ring copied into the slot's ring
(R pages per sliding layer); a prefix's ring set is the building slot's (the slot takes a free set instead). No
shared-prefix cascade groups (``mode`` is always False).

``step`` is device work only (write pages / ring cells and the tables' attended counts computed on the device from the
slot lengths), so the engine captures it (and its draw) as a CUDA graph (``graphable``: one CUDA device and the
Triton kernels pass their checks). The logits are soft-capped (``SoftcapHead`` is the model's ``lm_head``).

Exact: every query attends to exactly the tokens of its own sequence inside its layer's window, as the fixed-capacity
:class:`kvt.models.gemma4.Gemma4DecodeState` and HF's forward do.

Tensor parallelism: the pools hold this rank's local KV heads (``adapter.cache`` is the local spec); every rank makes
the same page decisions from the same calls.
"""

from __future__ import annotations

import functools
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from kvt.models.base import NativeCache, PrefixProvider, is_shifted, sdpa_first
from kvt.models.gqa_decode import fuse_qkv
from kvt.models.paged import PAGE, decode_attention, fast, gather_tokens, ring, write_tokens
from kvt.models.placement import on_device

if TYPE_CHECKING:
    from kvt.models.gemma4 import Gemma4Adapter

__all__ = ["PAGED_IMPL", "Gemma4PagedState", "decode_bytes", "paged_attention"]

SCRATCH = 0
PAGED_IMPL = "kvt_gemma4_paged"
"""Attention of a paged-state forward (:func:`paged_attention`)."""


def spare_sets(n_slots: int) -> int:
    """Sliding ring sets for cached prefixes beyond one per slot (module doc): at least one (an adopt always finds a
    set to take), a quarter of the slots."""
    return n_slots // 4 + 1


def paged_attention(module: nn.Module, query: Tensor, key: Tensor, value: Tensor, attention_mask: Any,
                    dropout: float = 0.0, scaling: float | None = None, sliding_window: int | None = None,
                    **kw: Any) -> tuple[Tensor, None]:
    """``PAGED_IMPL``: an int32 [rows, 1, 1, C] mask = a step's page table of this layer's type (``key`` / ``value``
    = the pools; sliding layers read their last ``sliding_window`` tokens over a ring of C - 2 pages); anything else
    = the adapter's ``GEMMA_IMPL``. Returns [B, Q, Hq, D]."""
    from kvt.models.gemma4 import _attention

    if isinstance(attention_mask, Tensor) and attention_mask.dtype == torch.int32:
        meta = attention_mask[:, 0, 0]
        if meta.device != query.device:
            meta = meta.to(query.device)
        win = int(sliding_window or 0)
        scale = scaling if scaling is not None else query.shape[-1] ** -0.5
        out = decode_attention(query[:, :, 0], key, value, meta, scale, window=win,
                               ring=meta.shape[1] - 2 if win else 0)
        return out[:, None], None
    return _attention(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                      sliding_window=sliding_window, **kw)


def _register() -> None:
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from kvt.models.gemma4 import _register as register_gemma

    register_gemma()
    if PAGED_IMPL not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(PAGED_IMPL, paged_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(PAGED_IMPL, sdpa_mask)   # never used: every forward passes its masks


def decode_bytes(adapter: Gemma4Adapter) -> tuple[int, int]:
    """(bytes per token, fixed bytes per slot) of :class:`Gemma4PagedState`: the full layers' keys + values per token
    (the engine's page size); per slot its sliding ring plus a share of the spare ones (:func:`spare_sets`, counted
    as 1.25 + 1 / 16 rings: exact at 16 slots, within a ring elsewhere) and one full page of table slack."""
    item = adapter.dtype.itemsize
    g, sw = adapter.cache.slot("k_g"), adapter.cache.slot("k_sw")
    per_token = 2 * g.width * len(adapter.lay.full) * item
    per_ring = 2 * sw.width * len(adapter.lay.sliding) * item * PAGE * ring(adapter.lay.window)
    return per_token, per_ring * 21 // 16 + per_token * PAGE


@functools.cache
def _layer_class() -> type:
    from transformers.cache_utils import CacheLayerMixin

    class PagedLayer(CacheLayerMixin):
        """One KV-owning layer of :class:`Gemma4PagedState` (``ring`` = 0: a full layer's growing pages; R: a sliding
        layer's ring). ``update`` writes token q of row b at page ``page[b, q]``, offset ``off[b, q]``, and returns
        the pools (a step) or the keys the rows attend to (a fill: ``prefix`` = (page row, lo, start), the tokens
        ``[lo, start)`` gathered BEFORE the write (a ring write may overwrite them), expanded per row, then the new
        tokens)."""

        is_compileable = False
        is_sliding = False

        def __init__(self, keys: Tensor, values: Tensor, ring_pages: int) -> None:
            super().__init__()
            self.keys, self.values, self.ring = keys, values, int(ring_pages)
            self.dtype, self.device = keys.dtype, keys.device
            self.is_initialized = True
            self.page: Tensor | None = None
            self.off: Tensor | None = None
            self.prefix: tuple[Tensor, int, int] | None = None
            self.decode = False

        def lazy_initialization(self, *args: Any, **kwargs: Any) -> None:   # storage is preallocated
            return None

        def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
            if self.decode:
                write_tokens(self.keys, self.values, key_states, value_states, self.page, self.off)
                return self.keys, self.values
            old = None
            if self.prefix is not None:
                row, lo, start = self.prefix
                old = (gather_tokens(self.keys, row, lo, start, self.ring),
                       gather_tokens(self.values, row, lo, start, self.ring))
            write_tokens(self.keys, self.values, key_states, value_states, self.page, self.off)
            if old is None:
                return key_states, value_states
            b = key_states.shape[0]
            return (torch.cat([old[0].expand(b, -1, -1, -1), key_states], 2),
                    torch.cat([old[1].expand(b, -1, -1, -1), value_states], 2))

        def get_mask_sizes(self, query_length: int, *args: Any) -> tuple[int, int]:
            return query_length, 0

        def get_seq_length(self, *args: Any, **kwargs: Any) -> int:   # not read: positions are always passed
            return 0

        def get_max_length(self) -> int:
            return -1

    return PagedLayer


@dataclass
class _Prefix:
    """A cached document prefix: ``full`` read-only full-layer pages, ``tail`` = the full-layer page of its last
    ``length % PAGE`` tokens (copied into each sharing slot), ``ring`` = its sliding ring set, ``refs`` = slots
    sharing it."""

    length: int
    full: list[int]
    tail: int | None
    ring: int | None              # None: its ring went to another prefix (no longer shareable)
    refs: int = 0

    @property
    def pages(self) -> list[int]:
        return self.full + ([self.tail] if self.tail is not None else [])


@dataclass
class _Slot:
    pages: list[int] = field(default_factory=list)   # full-layer pages in token order; the first are a prefix's
    prefix: str | None = None


def pages_for(tokens: int) -> int:
    return -(-tokens // PAGE)


class Gemma4PagedState:
    """Paged decode storage (module doc): ``n_slots`` slots of up to ``capacity`` tokens. ``pool_pages`` = the full
    layers' pool in pages (the engine sizes it); without it the pool holds every slot full and a slot takes all its
    pages at its first insert / fill."""

    def __init__(self, adapter: Gemma4Adapter, n_slots: int, capacity: int, *, pool_pages: int | None = None) -> None:
        from kvt.models.gemma4 import _cache_of

        if n_slots < 1 or capacity < 1:
            raise ValueError("n_slots and capacity must be >= 1")
        _register()
        fuse_qkv(adapter.model)
        self.adapter, self.model = adapter, adapter.model
        lay = adapter.lay
        self.n_slots, self.capacity, self.window = int(n_slots), int(capacity), lay.window
        self.width = pages_for(capacity + 1)                # full-layer page-table entries per slot
        self.ring = ring(lay.window)                         # sliding ring pages per slot
        self._lazy = pool_pages is not None
        n_full = 1 + (pool_pages if pool_pages is not None else self.n_slots * self.width)
        n_sets = self.n_slots + spare_sets(self.n_slots)
        n_ring = 1 + n_sets * self.ring
        dev = self._dev = adapter.input_device
        cls = _layer_class()
        self._layers: list[Any] = []
        self._sliding: list[bool] = []
        for i in lay.own:
            sliding = lay.is_sliding(i)
            s = adapter.cache.slot("k_sw" if sliding else "k_g")
            # one [keys | values] block per layer; never read before written, except the scratch page (zeroed: the
            # inactive rows of a step read it)
            kv = torch.empty(2, n_ring if sliding else n_full, s.heads, PAGE, s.head_dim, dtype=adapter.dtype,
                             device=adapter.layer_devices[i])
            kv[:, SCRATCH].zero_()
            self._layers.append(cls(kv[0], kv[1], self.ring if sliding else 0))
            self._sliding.append(sliding)
        self._cache = _cache_of(self._layers)
        self._len = torch.zeros(self.n_slots, dtype=torch.long, device=dev)
        # per slot: [attended tokens (step), 0, pages...] (kvt.models.paged meta rows; no shared-prefix groups)
        self._meta_g = torch.zeros(self.n_slots, 2 + self.width, dtype=torch.int32, device=dev)
        self._meta_sw = torch.zeros(self.n_slots, 2 + self.ring, dtype=torch.int32, device=dev)
        self._meta_g[:, 0] = 1
        self._meta_sw[:, 0] = 1
        self._ring_of = list(range(self.n_slots))            # ring set of each slot
        self._free_sets = list(range(n_sets - 1, self.n_slots - 1, -1))
        for s in range(self.n_slots):
            self._meta_sw[s, 2:] = self._set_pages(s)
        self._ids = torch.zeros(self.n_slots, 1, dtype=torch.long, device=dev)
        self._pos = torch.zeros(self.n_slots, 1, dtype=torch.long, device=dev)
        devices = set(adapter.layer_devices)
        self._write = {(d, sl): (torch.zeros(self.n_slots, 1, dtype=torch.long, device=d),
                                 torch.zeros(self.n_slots, 1, dtype=torch.long, device=d))
                       for d in devices for sl in (False, True)}
        self._free = list(range(n_full - 1, 0, -1))         # pop() hands out low page ids first
        self._slots = [_Slot() for _ in range(self.n_slots)]
        self._prefixes: OrderedDict[str, _Prefix] = OrderedDict()   # oldest first
        self._starts: dict[int, int] = {}                  # slot -> length, known on the host since its last change
        self._dirty: dict[tuple[int, int], int] = {}       # (slot, page index) -> full page, not yet on the device
        one = next(iter(devices))
        self.graphable = (len(devices) == 1 and one.type == "cuda" and fast(one) and fast(one, wide=True))

    # ---------------------------------------------------------------------------------------------- rings
    def _set_pages(self, ring_set: int) -> Tensor:
        """The sliding pages of ring set ``ring_set`` (int32 [R])."""
        return torch.arange(1 + ring_set * self.ring, 1 + (ring_set + 1) * self.ring, dtype=torch.int32)

    def _ring_row(self, slot: int) -> None:
        self._meta_sw[slot, 2:].copy_(on_device(self._set_pages(self._ring_of[slot]), self._dev))

    def _copy_ring(self, src_set: int, dst_set: int) -> None:
        """Copy a ring set's pages into another's on every sliding layer (a shared prefix's window into a slot)."""
        src, dst = self._set_pages(src_set).long(), self._set_pages(dst_set).long()
        with torch.no_grad():
            for layer, sliding in zip(self._layers, self._sliding, strict=True):
                if sliding:
                    for pool in (layer.keys, layer.values):
                        pool[dst.to(pool.device)] = pool[src.to(pool.device)]

    # ---------------------------------------------------------------------------------------------- pages
    @property
    def pool_pages(self) -> int:
        return next(len(layer.keys) for layer, sl in zip(self._layers, self._sliding, strict=True) if not sl) - 1

    @property
    def mode(self) -> bool:
        """Whether a step runs shared-prefix groups: never (module doc)."""
        return False

    def available(self, keep: frozenset[str] = frozenset()) -> int:
        """Full-layer pages that can be handed out now: free ones plus those of unshared cached prefixes (except
        ``keep``)."""
        return len(self._free) + sum(len(p.pages) for k, p in self._prefixes.items() if p.refs == 0 and k not in keep)

    def has_prefix(self, key: str) -> bool:
        p = self._prefixes.get(key)
        return p is not None and p.ring is not None

    def _drop_prefix(self, key: str) -> None:
        p = self._prefixes.pop(key)
        self._free.extend(p.pages)
        if p.ring is not None:
            self._free_sets.append(p.ring)

    def _retire(self, key: str) -> None:
        """Take the cached prefix ``key`` out of the cache: dropped when unshared, else renamed (its slots keep reading
        its full pages; once unshared it is reclaimed as any cached prefix)."""
        p = self._prefixes[key]
        if p.refs == 0:
            self._drop_prefix(key)
            return
        dead = f"{key}\x00retired{id(p)}"
        self._prefixes[dead] = self._prefixes.pop(key)
        for s in self._slots:
            if s.prefix == key:
                s.prefix = dead

    def _take(self, n: int) -> list[int] | None:
        """``n`` full pages, reclaiming unshared cached prefixes oldest first; None (nothing taken) when short."""
        if n > self.available():
            return None
        while len(self._free) < n:
            self._drop_prefix(next(k for k, p in self._prefixes.items() if p.refs == 0))
        return [self._free.pop() for _ in range(n)]

    def _take_set(self) -> int:
        """A free ring set: reclaiming the oldest unshared cached prefix, else the ring of the oldest shared one
        (module doc)."""
        while not self._free_sets:
            key = next((k for k, p in self._prefixes.items() if p.refs == 0), None)
            if key is not None:
                self._drop_prefix(key)
            else:
                p = next((p for p in self._prefixes.values() if p.ring is not None), None)
                if p is None:
                    raise RuntimeError("no free sliding ring set")
                self._free_sets.append(p.ring)
                p.ring = None
        return self._free_sets.pop()

    def _set(self, slot: int, start: int, pages: Sequence[int]) -> None:
        for j, p in enumerate(pages, start):
            self._dirty[(slot, j)] = p

    def prepare(self) -> None:
        """Bring the device page table up to date before a captured step replays (``step`` does it itself)."""
        self._flush()

    def _flush(self) -> None:
        if not self._dirty:
            return
        idx = torch.tensor(list(self._dirty), dtype=torch.long)
        vals = torch.tensor(list(self._dirty.values()), dtype=torch.int32)
        self._dirty.clear()
        self._meta_g.index_put_((on_device(idx[:, 0], self._dev), on_device(idx[:, 1] + 2, self._dev)),
                                on_device(vals, self._dev))

    def reserve(self, slot: int, tokens: int) -> bool:
        """Make ``slot`` hold full-layer pages for its first ``tokens`` tokens (its sliding ring is fixed); False
        (nothing changed) when the pool is short."""
        s = self._slots[slot]
        n = pages_for(tokens) - len(s.pages)
        if n <= 0:
            return True
        if pages_for(tokens) > self.width:
            raise ValueError(f"slot {slot}: {tokens} tokens exceed the state's {self.width * PAGE - 1}-token rows")
        got = self._take(n)
        if got is None:
            return False
        self._set(slot, len(s.pages), got)
        s.pages.extend(got)
        return True

    def build_prefix(self, slot: int, prefix: PrefixProvider, chunk: int) -> None:
        """Write ``prefix`` into the free ``slot`` piece by piece (``prefix.pieces``: token ids prefilled on top of
        the tokens so far, or the cache of the next positions), then keep it as the cached prefix ``prefix.key``."""
        self._check_free(slot)
        start = 0
        for piece in prefix.pieces(self.adapter, chunk):   # type: ignore[attr-defined]
            if isinstance(piece, Tensor):
                self.fill([slot], [piece], start)
                start += int(piece.numel())
            else:
                start += self._put(slot, start, piece)
        if start != prefix.length:
            raise ValueError(f"prefix {prefix.key!r}: its pieces hold {start} tokens, not {prefix.length}")
        self.adopt(slot, prefix.key)

    def adopt(self, slot: int, key: str) -> None:
        """Keep the tokens ``slot`` holds as the cached prefix ``key`` (its full pages and its ring set) and free the
        slot (it takes a free ring set)."""
        s = self._slots[slot]
        length = self._starts[slot]
        n = pages_for(length)
        self._free.extend(reversed(s.pages[n:]))
        full = length // PAGE
        ring_set = self._ring_of[slot]
        self._ring_of[slot] = self._take_set()
        self._ring_row(slot)
        if key in self._prefixes:
            self._retire(key)
        self._prefixes[key] = _Prefix(length, s.pages[:full], s.pages[full] if n > full else None, ring_set)
        self._clear(slot)

    def _put(self, slot: int, start: int, cache: NativeCache) -> int:
        """Write every token of the batch-1 ``cache`` (an adapter cache of positions ``start .. start + n - 1``: full
        layers hold all n, sliding layers at least their last W - 1) into ``slot``; returns n."""
        n = int(cache.get_seq_length())
        if not self.reserve(slot, start + n if self._lazy else self.capacity + 1):
            raise RuntimeError("decode-state pool is full")
        pos = torch.arange(start, start + n)
        full_pages = torch.tensor(self._slots[slot].pages, dtype=torch.long)
        ring_pages = self._set_pages(self._ring_of[slot]).long()
        with torch.no_grad():
            for i, layer, sliding in zip(self.adapter.lay.own, self._layers, self._sliding, strict=True):
                src = cache.layers[i]
                k, v = src.keys, src.values
                kept = int(k.shape[2])
                if k.shape[0] != 1 or (k.shape[1], k.shape[3]) != (layer.keys.shape[1], layer.keys.shape[3]):
                    raise ValueError(f"cache layer {i} {tuple(k.shape)} cannot fill {tuple(layer.keys.shape[1:])} "
                                     "pages")
                if sliding:
                    m = min(kept, n, self.window, self.ring * PAGE)
                    p = pos[n - m:]
                    page, off = ring_pages[(p // PAGE) % self.ring], p % PAGE
                    k, v = k[:, :, kept - m:], v[:, :, kept - m:]
                else:
                    if kept != n:
                        raise ValueError(f"layer {i}: a full layer holds {kept} of {n} positions")
                    page, off = full_pages[pos // PAGE], pos % PAGE
                d = layer.device
                write_tokens(layer.keys, layer.values, k.to(layer.dtype), v.to(layer.dtype), on_device(page[None], d),
                             on_device(off[None], d))
        self._len[slot].fill_(start + n)
        self._starts[slot] = start + n
        return n

    def share(self, slot: int, key: str) -> int:
        """Start ``slot`` (free) with the cached prefix ``key``: its full pages by reference, its partial last page
        copied into a page of the slot's own, its sliding ring copied into the slot's. Returns the prefix length."""
        p = self._prefixes[key]
        if p.ring is None:
            raise KeyError(f"prefix {key!r} is no longer shareable (its ring went to another prefix): build it again")
        self._check_free(slot)
        p.refs += 1                  # first: taking the slot's own page may reclaim unshared prefixes, never this one
        own: list[int] = []
        if p.tail is not None:
            got = self._take(1)
            if got is None:
                p.refs -= 1
                raise RuntimeError("no page left for a shared prefix's last page (the engine reserves it)")
            own = got
            with torch.no_grad():
                for layer, sliding in zip(self._layers, self._sliding, strict=True):
                    if not sliding:
                        for pool in (layer.keys, layer.values):
                            pool[own[0]].copy_(pool[p.tail])
        self._copy_ring(p.ring, self._ring_of[slot])   # type: ignore[arg-type]
        self._prefixes.move_to_end(key)
        s = self._slots[slot]
        s.pages, s.prefix = p.full + own, key
        self._set(slot, 0, s.pages)
        self._len[slot].fill_(p.length)
        self._starts[slot] = p.length
        return p.length

    def _check_free(self, slot: int) -> None:
        if not 0 <= slot < self.n_slots:
            raise IndexError(f"slot {slot} not in [0, {self.n_slots})")
        if self._slots[slot].pages or self._starts.get(slot):
            self.evict(slot)

    def evict(self, slot: int) -> None:
        """Protocol contract: free ``slot`` (its own full pages return to the pool; a shared prefix loses one
        reference; the ring stays the slot's)."""
        if not 0 <= slot < self.n_slots:
            raise IndexError(f"slot {slot} not in [0, {self.n_slots})")
        s = self._slots[slot]
        own = s.pages
        if s.prefix is not None:
            p = self._prefixes.get(s.prefix)
            if p is not None:
                p.refs -= 1
                own = own[len(p.full):]
        self._free.extend(reversed(own))
        self._clear(slot)

    def _clear(self, slot: int) -> None:
        self._set(slot, 0, [SCRATCH] * len(self._slots[slot].pages))
        self._slots[slot] = _Slot()
        self._len[slot].fill_(0)
        self._starts[slot] = 0

    def move(self, src: Sequence[int], dst: Sequence[int]) -> None:
        """Move the rows of slots ``src`` to the free slots ``dst`` (pages, rings, lengths: the engine compacts its
        rows into the first slots before a narrower step)."""
        if not src:
            return
        self._flush()
        dev = self._dev
        s, d = on_device(torch.tensor(list(src)), dev), on_device(torch.tensor(list(dst)), dev)
        self._meta_g.index_copy_(0, d, self._meta_g.index_select(0, s))
        self._len.index_copy_(0, d, self._len.index_select(0, s))
        for a, b in zip(src, dst, strict=True):
            if self._slots[b].pages:
                raise ValueError(f"slot {b} is not free")
            self._slots[b], self._slots[a] = self._slots[a], _Slot()
            self._ring_of[a], self._ring_of[b] = self._ring_of[b], self._ring_of[a]
            self._ring_row(a)
            self._ring_row(b)
            if a in self._starts:
                self._starts[b] = self._starts.pop(a)
        self._meta_g.index_fill_(0, s, 0)
        self._len.index_fill_(0, s, 0)

    # ---------------------------------------------------------------------------------------------- protocol
    def lengths(self) -> Tensor:
        return self._len.clone()

    def insert(self, slot: int, prefix: NativeCache, length: int, *, row: int = 0) -> None:
        """Protocol contract: batch row 0 of an unpadded cache of this adapter at positions 0..length-1 holding every
        token (a sliding layer may hold only its tail) into ``slot``."""
        if row != 0:
            raise ValueError("paged prefixes are batch-1 caches")
        if is_shifted(prefix):
            raise ValueError("decode-state prefixes must hold positions 0..length-1 (DECISIONS #24 B2)")
        held = int(prefix.get_seq_length())
        if length != held:
            raise ValueError(f"insert takes the whole prefix: length {length} != the {held} tokens it holds")
        if not 0 < length <= self.capacity:
            raise ValueError(f"prefix length {length} outside (0, capacity {self.capacity}]")
        self._check_free(slot)
        self._put(slot, 0, prefix)

    def extend(self, slot: int, ids: Tensor) -> Tensor:
        """Protocol contract: :meth:`fill` of one row on top of the slot's current length."""
        start = self._starts.get(slot)
        return self.fill([slot], [ids], int(self._len[slot]) if start is None else start)[0]

    def fill(self, slots: Sequence[int], prompts: Sequence[Tensor], start: int = 0) -> Tensor:
        """Write each prompt [n_b] into its slot at positions ``start..start + n_b - 1`` in ONE right-padded forward
        and return each prompt's next-token logits [k, V] fp32 (soft-capped). Every slot holds the same first
        ``start`` tokens (0: a fresh prompt; else one shared prefix, or with one row the slot's own tokens)."""
        lens = [int(p.numel()) for p in prompts]
        k, width, dev = len(slots), max(lens), self._dev
        for s, n in zip(slots, lens, strict=True):
            if start + n > self.capacity:
                raise ValueError(f"slot {s}: {start} + {n} tokens exceed capacity {self.capacity}")
            if not self.reserve(s, start + n if self._lazy else self.capacity + 1):
                raise RuntimeError("decode-state pool is full")
        self._flush()
        ids = torch.nn.utils.rnn.pad_sequence([on_device(p.reshape(-1), dev) for p in prompts], batch_first=True)
        end = on_device(torch.tensor(lens), dev) + start
        idx = on_device(torch.tensor(list(slots)), dev)
        pos = start + torch.arange(width, device=dev)[None].expand(k, width)
        real = pos < end[:, None]
        rows_g = self._meta_g.index_select(0, idx)[:, 2:]
        rows_sw = self._meta_sw.index_select(0, idx)[:, 2:]
        page_g = torch.where(real, rows_g.gather(1, (pos // PAGE).clamp(max=self.width - 1)).long(), SCRATCH)
        live = real & (pos >= end[:, None] - self.ring * PAGE)   # ring cells of one fill: the last R pages' tokens
        page_sw = torch.where(live, rows_sw.gather(1, (pos // PAGE) % self.ring).long(), SCRATCH)
        off_g, off_sw = torch.where(real, pos % PAGE, 0), torch.where(live, pos % PAGE, 0)
        lo = max(0, start - (self.window - 1))
        for layer, sliding in zip(self._layers, self._sliding, strict=True):
            d = layer.device
            page, off, rows = (page_sw, off_sw, rows_sw) if sliding else (page_g, off_g, rows_g)
            layer.page, layer.off, layer.decode = page.to(d), off.to(d), False
            layer.prefix = (rows[0].to(d), lo if sliding else 0, start) if start else None
        from kvt.models.gemma4 import _no_masks
        from kvt.models.gqa import _attn_impl

        try:
            with torch.no_grad(), _attn_impl(self.model, PAGED_IMPL), sdpa_first():
                h = self.model.get_decoder()(input_ids=ids, position_ids=pos, past_key_values=self._cache,
                                             use_cache=True, attention_mask=_no_masks()).last_hidden_state
                last = h[torch.arange(k, device=h.device), (end - start - 1).to(h.device)]
                logits = self.model.get_output_embeddings()(last).float()
        finally:
            for layer in self._layers:
                layer.prefix = None
        self._len[idx] = end
        self._starts.update((s, start + m) for s, m in zip(slots, lens, strict=True))
        return logits

    def step(self, ids: Tensor, active: Tensor) -> Tensor:
        """Protocol contract, on the first ``w = len(ids)`` slots: one token each, logits [w, V] fp32 (soft-capped).
        Only device work (the page-table changes are flushed first, outside a CUDA-graph capture)."""
        if not (self._dev.type == "cuda" and torch.cuda.is_current_stream_capturing()):
            self._flush()
        elif self._dirty:
            raise RuntimeError("page-table changes pending inside a CUDA-graph capture")
        w = int(ids.shape[0])
        act = active.to(self._dev, torch.bool).reshape(w)
        ln, mg, msw = self._len[:w], self._meta_g[:w], self._meta_sw[:w]
        j = (ln // PAGE).clamp(max=self.width - 1)
        page_g = torch.where(act, mg[:, 2:].gather(1, j[:, None])[:, 0].long(), SCRATCH)
        page_sw = torch.where(act, msw[:, 2:].gather(1, ((ln // PAGE) % self.ring)[:, None])[:, 0].long(), SCRATCH)
        off = torch.where(act, ln % PAGE, 0)
        n = torch.where(act, ln + 1, 1).to(torch.int32)
        mg[:, 0].copy_(n)
        msw[:, 0].copy_(n)
        for (_d, sliding), (p, o) in self._write.items():
            p[:w].copy_((page_sw if sliding else page_g)[:, None])
            o[:w].copy_(off[:, None])
        self._ids[:w].copy_(ids.reshape(w, 1))
        self._pos[:w].copy_(ln[:, None])
        for layer, sliding in zip(self._layers, self._sliding, strict=True):
            p, o = self._write[(layer.device, sliding)]
            layer.page, layer.off, layer.decode, layer.prefix = p[:w], o[:w], True, None
        from kvt.models.gemma4 import _no_masks
        from kvt.models.gqa import _attn_impl

        try:
            with torch.no_grad(), _attn_impl(self.model, PAGED_IMPL):
                out = self.model(input_ids=self._ids[:w], past_key_values=self._cache, position_ids=self._pos[:w],
                                 attention_mask=_no_masks(mg[:, None, None], msw[:, None, None]), use_cache=True,
                                 logits_to_keep=1)
        finally:
            for layer in self._layers:
                layer.decode = False
        self._len[:w].add_(act.long())
        self._starts.clear()   # the active slots grew on the device
        return out.logits[:, -1].float()

    def compile_step(self, forward: Any) -> None:
        """Protocol contract: not used; the engine captures the whole step (and its draw) as a CUDA graph."""
        raise NotImplementedError("Gemma4PagedState steps are captured by the engine, not compiled")
