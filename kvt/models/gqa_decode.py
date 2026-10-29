"""The paged decode state of a :class:`~kvt.models.gqa.GqaAdapter` (``kvt.models.base.DecodeState``).

One KV pool per layer ``[pages, n_kv, PAGE, head_dim]`` (page 0 = scratch); slots map tokens to pages through a page
table, and a cached document prefix is shared by reference (full pages read-only, the partial last page copied).
Exact: every query attends to exactly its own sequence's tokens. Under TP the pools hold this rank's local KV heads."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from kvt.dist import tp
from kvt.models.base import NativeCache, PrefixProvider, is_shifted, sdpa_first
from kvt.models.paged import PAGE, decode_attention, fast, gather_pages, group_slots, write_tokens
from kvt.models.placement import on_device

if TYPE_CHECKING:
    from kvt.models.gqa import GqaAdapter

__all__ = ["GqaDecodeState", "fuse_qkv", "slot_attention"]

SCRATCH = 0                   # the page every write without a page of its own goes to
CASCADE_L2 = 4                # group shared prefixes once the re-reads they save exceed this many L2 caches per layer
RECOMPILE_LIMIT = 64          # dynamo recompiles per function (fused pieces see every prefill + decode shape)


def slot_attention(module: nn.Module, query: Tensor, key: Tensor, value: Tensor, attention_mask: Any,
                   scaling: float | None = None, dropout: float = 0.0, **_: Any) -> tuple[Tensor, None]:
    """``GQA_IMPL``: a step reads the layer's pools via paged decode attention; a fill runs lower-right causal SDPA over
    the rows' keys. Returns [B, Q, Hq, D]."""
    from kvt.models.gqa import _causal_attention

    scale = scaling if scaling is not None else query.shape[-1] ** -0.5
    if attention_mask.dtype == torch.int32:
        meta = attention_mask[:, 0, 0].to(query.device)
        return decode_attention(query[:, :, 0], key, value, meta, scale)[:, None], None
    t = attention_mask.shape[-1]
    return _causal_attention(module, query, key[:, :, :t], value[:, :, :t], None, scaling=scaling)


class _FusedQkv:
    """One attention block's q / k / v projections as one [q | k | v] GEMM in inference forwards; exact."""

    def __init__(self, projs: list[nn.Linear]) -> None:
        self.projs = projs
        self.sizes = [p.out_features for p in projs]
        with torch.no_grad():
            self.weight = torch.cat([p.weight for p in projs])
            self.bias = torch.cat([p.bias for p in projs]) if projs[0].bias is not None else None
            for p, w in zip(projs, self.weight.split(self.sizes), strict=True):
                p.weight.data = w   # the projections keep their parameters, now views of the fused weight
            if self.bias is not None:
                for p, b in zip(projs, self.bias.split(self.sizes), strict=True):
                    p.bias.data = b
        self.kept: tuple[Tensor, Tensor | None, Tensor | None] | None = None
        q, k, v = projs
        q.forward, k.forward, v.forward = self.q, self.part(k, 1), self.part(v, 2)   # type: ignore[method-assign]

    def q(self, x: Tensor) -> Tensor:
        p = self.projs[0]
        if torch.is_grad_enabled() or p.weight.data_ptr() != self.weight.data_ptr():
            return torch.nn.functional.linear(x, p.weight, p.bias)
        q, k, v = torch.nn.functional.linear(x, self.weight, self.bias).split(self.sizes, -1)
        self.kept = (x, k, v)
        return q

    def part(self, proj: nn.Linear, i: int):  # noqa: ANN201
        def forward(x: Tensor) -> Tensor:
            kept = self.kept
            if kept is not None and kept[0] is x and kept[i] is not None:
                out, rest = kept[i], kept[3 - i]
                self.kept = None if rest is None else ((x, None, rest) if i == 1 else (x, rest, None))
                return out   # type: ignore[return-value]
            return torch.nn.functional.linear(x, proj.weight, proj.bias)
        return forward


def fuse_qkv(model: nn.Module) -> None:
    """Fuse every decoder layer's q / k / v projections of a CUDA model once (exact, same dot products); plain
    single-device ``nn.Linear`` only, CPU models untouched."""
    if getattr(model, "_kvt_fused_qkv", False):
        return
    for layer in model.model.layers:
        projs = [getattr(layer.self_attn, n, None) for n in ("q_proj", "k_proj", "v_proj")]
        if not all(type(p) is nn.Linear for p in projs):
            continue
        ws = [p.weight for p in projs]   # type: ignore[union-attr]
        if (any(w.requires_grad or not w.is_cuda for w in ws) or len({(w.device, w.dtype) for w in ws}) != 1
                or len({p.bias is None for p in projs}) != 1):   # type: ignore[union-attr]
            continue
        _FusedQkv(projs)   # type: ignore[arg-type]
    model._kvt_fused_qkv = True


def _layer_class() -> type:
    from transformers.cache_utils import CacheLayerMixin

    class PagedLayer(CacheLayerMixin):
        """One layer of :class:`GqaDecodeState`: ``update`` writes tokens into their pages and returns the pools (a
        step) or the keys the rows attend to (a fill)."""

        is_compileable = False
        is_sliding = False

        def __init__(self, keys: Tensor, values: Tensor) -> None:
            super().__init__()
            self.keys, self.values = keys, values
            self.dtype, self.device = keys.dtype, keys.device
            self.is_initialized = True
            self.page: Tensor | None = None
            self.off: Tensor | None = None
            self.prefix: tuple[Tensor, int] | None = None   # (page row, start) of a fill after a prefix
            self.decode = False

        def lazy_initialization(self, key_states: Tensor, value_states: Tensor) -> None:
            return None

        def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
            write_tokens(self.keys, self.values, key_states, value_states, self.page, self.off)
            if self.decode:
                return self.keys, self.values
            if self.prefix is None:
                return key_states, value_states
            row, start = self.prefix
            b = key_states.shape[0]
            pk, pv = gather_pages(self.keys, row, start), gather_pages(self.values, row, start)
            return (torch.cat([pk.expand(b, -1, -1, -1), key_states], 2),
                    torch.cat([pv.expand(b, -1, -1, -1), value_states], 2))

        def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
            return query_length, 0

        def get_seq_length(self) -> int:
            return 0

        def get_max_length(self) -> int:
            return -1

    return PagedLayer


@dataclass
class _Prefix:
    """A document prefix in pages: ``full`` read-only pages, ``tail`` = its partial last page, ``refs`` = sharing
    slots."""

    length: int
    full: list[int]
    tail: int | None
    refs: int = 0

    @property
    def pages(self) -> list[int]:
        return self.full + ([self.tail] if self.tail is not None else [])


@dataclass
class _Slot:
    pages: list[int] = field(default_factory=list)   # in token order; the first ``len(prefix.full)`` are shared
    prefix: str | None = None


def pages_for(tokens: int) -> int:
    return -(-tokens // PAGE)


class GqaDecodeState:
    """Paged decode storage for ``n_slots`` slots of up to ``capacity`` tokens. Without ``pool_pages`` the pool holds
    every slot full, so callers that never :meth:`reserve` can step a slot up to ``capacity``."""

    def __init__(self, adapter: GqaAdapter, n_slots: int, capacity: int, *, pool_pages: int | None = None) -> None:
        from kvt.models.gqa import _cache_of, _register_gqa

        if n_slots < 1 or capacity < 1:
            raise ValueError("n_slots and capacity must be >= 1")
        _register_gqa()
        fuse_qkv(adapter.model)
        cfg = torch._dynamo.config   # past the limit a fused piece runs eager
        cfg.recompile_limit = max(cfg.recompile_limit, RECOMPILE_LIMIT)
        self.adapter, self.model = adapter, adapter.model
        self.n_slots, self.capacity = int(n_slots), int(capacity)
        self.width = pages_for(capacity + 1)
        self._lazy = pool_pages is not None
        n_pages = 1 + (pool_pages if pool_pages is not None else self.n_slots * self.width)
        dev = self._dev = adapter.input_device
        shape = (n_pages, adapter.n_kv, PAGE, adapter.head_dim)
        layer = _layer_class()
        # one [keys | values] block per layer; never initialised (no token is read before it is written)
        self._layers = [layer(*torch.empty(2, *shape, dtype=adapter.dtype, device=d).unbind(0))
                        for d in adapter.layer_devices]
        self._cache = _cache_of(self._layers)
        self._len = torch.zeros(n_slots, dtype=torch.long, device=dev)
        self._group = group_slots(adapter.n_heads, adapter.n_kv)
        # rows [0, n_slots): slots; rows [n_slots, 2 n_slots): shared-prefix groups (kvt.models.paged)
        self._meta = torch.zeros(2 * n_slots, 2 + self.width + self._group, dtype=torch.int32, device=dev)
        self._meta[:n_slots, 0] = 1
        self._groups = 0                                 # groups on the device (0: no cascade)
        self._regroup = False
        self._ids = torch.zeros(n_slots, 1, dtype=torch.long, device=dev)
        self._pos = torch.zeros(n_slots, 1, dtype=torch.long, device=dev)
        self._write = {d: (torch.zeros(n_slots, 1, dtype=torch.long, device=d),
                           torch.zeros(n_slots, 1, dtype=torch.long, device=d)) for d in set(adapter.layer_devices)}
        self._causal = torch.ones(1, 1, 1, 1, dtype=torch.bool, device=dev)
        self._free = list(range(n_pages - 1, 0, -1))   # pop() hands out low page ids first
        self._slots = [_Slot() for _ in range(n_slots)]
        self._prefixes: OrderedDict[str, _Prefix] = OrderedDict()
        self._starts: dict[int, int] = {}               # slot -> length, known on the host since its last change
        self._dirty: dict[tuple[int, int], int] = {}    # (slot, page index) -> page, not yet on the device
        devices = set(adapter.layer_devices)
        # this process's verdict only: the engine agrees it over TP ranks (no collective here)
        self.graphable = (len(devices) == 1 and next(iter(devices)).type == "cuda" and adapter.family.graphs
                          and fast(next(iter(devices))))

    # ---------------------------------------------------------------------------------------------- pages
    @property
    def pool_pages(self) -> int:
        return len(self._layers[0].keys) - 1

    def available(self, keep: frozenset[str] = frozenset()) -> int:
        """Pages that can be handed out now: free ones plus those of unshared cached prefixes (except ``keep``)."""
        return len(self._free) + sum(len(p.pages) for k, p in self._prefixes.items() if p.refs == 0 and k not in keep)

    def has_prefix(self, key: str) -> bool:
        return key in self._prefixes

    def _take(self, n: int) -> list[int] | None:
        """``n`` pages, reclaiming unshared cached prefixes oldest first; None (and nothing taken) when short."""
        if n > self.available():
            return None
        while len(self._free) < n:
            key = next(k for k, p in self._prefixes.items() if p.refs == 0)
            self._free.extend(self._prefixes.pop(key).pages)
        return [self._free.pop() for _ in range(n)]

    def _set(self, slot: int, start: int, pages: Sequence[int]) -> None:
        for j, p in enumerate(pages, start):
            self._dirty[(slot, j)] = p

    @property
    def mode(self) -> bool:
        """Whether a step runs the shared-prefix (cascade) kernels: a captured step is only valid in its mode."""
        self._flush()
        return self._groups > 0

    def prepare(self) -> None:
        """Bring the device page table up to date before a captured step replays (``step`` does it itself)."""
        self._flush()

    def _flush(self) -> None:
        """Copy the page-table changes (and changed groups) to the device."""
        dev = self._dev
        if self._regroup:
            self._regroup = False
            self._upload_groups()
        if not self._dirty:
            return
        idx = torch.tensor(list(self._dirty), dtype=torch.long)
        vals = torch.tensor(list(self._dirty.values()), dtype=torch.int32)
        self._dirty.clear()
        self._meta.index_put_((on_device(idx[:, 0], dev), on_device(idx[:, 1] + 2, dev)), on_device(vals, dev))

    def _upload_groups(self) -> None:
        """Group the slots sharing a cached prefix's full pages; each grouped slot skips those pages in its own pass."""
        n, w = self.n_slots, self.width
        rows = torch.zeros(n, self._meta.shape[1], dtype=torch.int32)
        skip = torch.zeros(n, dtype=torch.int32)
        by_key: dict[str, list[int]] = {}
        for s, slot in enumerate(self._slots):
            if slot.prefix is not None and self._prefixes[slot.prefix].full:
                by_key.setdefault(slot.prefix, []).append(s)
        groups = [(self._prefixes[key].full, slots[a:a + self._group]) for key, slots in by_key.items()
                  for a in range(0, len(slots), self._group) if len(slots[a:a + self._group]) > 1]
        page_bytes = 2 * self._layers[0].keys[0].numel() * self._layers[0].keys.element_size()
        saved = sum((len(part) - 1) * len(full) for full, part in groups) * page_bytes
        l2 = torch.cuda.get_device_properties(self._dev).L2_cache_size if self._dev.type == "cuda" else 0
        if saved < CASCADE_L2 * l2:   # concurrent re-reads of a small prefix hit L2: the plain kernel is faster
            groups = []
        for g, (full, part) in enumerate(groups):
            rows[g, 0], rows[g, 1] = len(part), len(full)
            rows[g, 2:2 + len(full)] = torch.tensor(full, dtype=torch.int32)
            rows[g, 2 + w:2 + w + len(part)] = torch.tensor(part, dtype=torch.int32)
            skip[part] = len(full)
        self._groups = len(groups)
        tp.lockstep("decode groups", self._groups)   # a captured step is valid in one mode: the same on every rank
        self._meta[n:].copy_(on_device(rows, self._dev))
        self._meta[:n, 1].copy_(on_device(skip, self._dev))

    def reserve(self, slot: int, tokens: int) -> bool:
        """Make ``slot`` hold pages for its first ``tokens`` tokens; False (nothing changed) when the pool is short."""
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
        """Write ``prefix`` into the free ``slot``'s pages piece by piece, then keep them as cached prefix
        ``prefix.key``; raises when the pool runs short."""
        self._check_free(slot)
        start = 0
        # the native_slots oracle splices in build() only (MappedPrefix.pieces() refuses it): one whole cache
        pieces = ([prefix.build(self.adapter, chunk)] if getattr(prefix, "native", None)
                  else prefix.pieces(self.adapter, chunk))   # type: ignore[attr-defined]
        for piece in pieces:
            if isinstance(piece, Tensor):
                self.fill([slot], [piece], start)
                start += int(piece.numel())
            else:
                start += self._put(slot, start, piece)
        if start != prefix.length:
            raise ValueError(f"prefix {prefix.key!r}: its pieces hold {start} tokens, not {prefix.length}")
        self.adopt(slot, prefix.key)

    def adopt(self, slot: int, key: str) -> None:
        """Keep the tokens ``slot`` holds as the cached prefix ``key`` and free the slot without returning those
        pages."""
        s = self._slots[slot]
        length = self._starts[slot]
        n = pages_for(length)
        self._free.extend(reversed(s.pages[n:]))   # pages reserved past the tokens (a state without a pool size)
        full = length // PAGE
        self._prefixes[key] = _Prefix(length, s.pages[:full], s.pages[full] if n > full else None)
        self._clear(slot)

    def _put(self, slot: int, start: int, cache: NativeCache, n: int | None = None) -> int:
        """Write the first ``n`` (default all) positions of the batch-1 ``cache`` into ``slot`` from ``start``; returns
        the count."""
        kv = self.adapter._kv(cache)
        n = int(kv[0][0].shape[2]) if n is None else n
        if not self.reserve(slot, start + n if self._lazy else self.capacity + 1):
            raise RuntimeError("decode-state pool is full")
        pos = torch.arange(start, start + n)
        page = torch.tensor(self._slots[slot].pages, dtype=torch.long)[pos // PAGE][None]
        at = {d: (on_device(page, d), on_device((pos % PAGE)[None], d)) for d in set(self.adapter.layer_devices)}
        with torch.no_grad():
            for layer, (k, v) in zip(self._layers, kv, strict=True):
                b, h, t, d = k.shape
                if b != 1 or t < n or (h, d) != (layer.keys.shape[1], layer.keys.shape[3]):
                    raise ValueError(f"cache layer {tuple(k.shape)} cannot fill {n} positions of "
                                     f"{tuple(layer.keys.shape[1:])} pages")
                write_tokens(layer.keys, layer.values, k[:, :, :n], v[:, :, :n], *at[layer.device])
        self._len[slot].fill_(start + n)
        self._starts[slot] = start + n
        return n

    def share(self, slot: int, key: str) -> int:
        """Start the free ``slot`` with cached prefix ``key`` (full pages shared, last page copied); returns its
        length."""
        p = self._prefixes[key]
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
                for layer in self._layers:
                    for pool in (layer.keys, layer.values):
                        pool[own[0]].copy_(pool[p.tail])
        self._prefixes.move_to_end(key)
        s = self._slots[slot]
        s.pages, s.prefix = p.full + own, key
        self._regroup = True
        self._set(slot, 0, s.pages)
        self._len[slot].fill_(p.length)
        self._starts[slot] = p.length
        return p.length

    def _check_free(self, slot: int) -> None:
        if not 0 <= slot < self.n_slots:
            raise IndexError(f"slot {slot} not in [0, {self.n_slots})")
        if self._slots[slot].pages:
            self.evict(slot)

    def evict(self, slot: int) -> None:
        """Protocol contract: free ``slot`` (its own pages return to the pool; a shared prefix loses one reference)."""
        if not 0 <= slot < self.n_slots:
            raise IndexError(f"slot {slot} not in [0, {self.n_slots})")
        s = self._slots[slot]
        own = s.pages
        if s.prefix is not None:
            p = self._prefixes.get(s.prefix)
            if p is not None:
                p.refs -= 1
                own = own[len(p.full):]
            self._regroup = True
        self._free.extend(reversed(own))
        self._clear(slot)

    def _clear(self, slot: int) -> None:
        self._set(slot, 0, [SCRATCH] * len(self._slots[slot].pages))
        self._slots[slot] = _Slot()
        self._len[slot].fill_(0)
        self._starts[slot] = 0

    def move(self, src: Sequence[int], dst: Sequence[int]) -> None:
        """Move the rows of slots ``src`` to the free slots ``dst`` (pages, lengths)."""
        if not src:
            return
        self._flush()
        dev = self._dev
        s, d = on_device(torch.tensor(list(src)), dev), on_device(torch.tensor(list(dst)), dev)
        self._meta.index_copy_(0, d, self._meta.index_select(0, s))
        self._len.index_copy_(0, d, self._len.index_select(0, s))
        for a, b in zip(src, dst, strict=True):
            if self._slots[b].pages:
                raise ValueError(f"slot {b} is not free")
            self._slots[b], self._slots[a] = self._slots[a], _Slot()
            if a in self._starts:
                self._starts[b] = self._starts.pop(a)
        self._meta.index_fill_(0, s, 0)
        self._len.index_fill_(0, s, 0)
        self._regroup = True

    # ---------------------------------------------------------------------------------------------- protocol
    def lengths(self) -> Tensor:
        return self._len.clone()

    def insert(self, slot: int, prefix: NativeCache, length: int, *, row: int = 0) -> None:
        """Protocol contract: copy positions [0, length) of batch row ``row`` of ``prefix`` into ``slot``'s own
        pages."""
        if row != 0:
            raise ValueError("paged prefixes are batch-1 caches")
        if not 0 <= length <= self.capacity:
            raise ValueError(f"prefix of {length} tokens does not fit capacity {self.capacity}")
        if is_shifted(prefix):
            raise ValueError("decode-state prefixes must hold positions 0..length-1 in columns 0..length-1; this cache "
                             "is left-padded or was built at other positions (DECISIONS #24 B2)")
        self._check_free(slot)
        self._put(slot, 0, prefix, length)

    def extend(self, slot: int, ids: Tensor) -> Tensor:
        """Protocol contract: :meth:`fill` of one row on top of the slot's current length."""
        start = self._starts.get(slot)
        return self.fill([slot], [ids], int(self._len[slot]) if start is None else start)[0]

    def fill(self, slots: Sequence[int], prompts: Sequence[Tensor], start: int = 0) -> Tensor:
        """Write each prompt into its slot from ``start`` in one right-padded forward; returns next-token logits [k, V]
        fp32. Every slot must hold the same first ``start`` tokens."""
        lens = [int(p.numel()) for p in prompts]
        k, width, dev = len(slots), max(lens), self._dev
        for s, n in zip(slots, lens, strict=True):
            if start + n > self.capacity:
                raise ValueError(f"slot {s}: {start} + {n} tokens exceed capacity {self.capacity}")
            if not self.reserve(s, start + n if self._lazy else self.capacity + 1):
                raise RuntimeError("decode-state pool is full")
        self._flush()
        ids = torch.nn.utils.rnn.pad_sequence([on_device(p.reshape(-1), dev) for p in prompts], batch_first=True)
        n = on_device(torch.tensor(lens), dev)
        idx = on_device(torch.tensor(list(slots)), dev)
        pos = start + torch.arange(width, device=dev)[None].expand(k, width)
        real = pos < (n + start)[:, None]
        rows = self._meta.index_select(0, idx)[:, 2:2 + self.width]
        page = torch.where(real, rows.gather(1, (pos // PAGE).clamp(max=self.width - 1)).long(), SCRATCH)
        off = torch.where(real, pos % PAGE, 0)
        for layer in self._layers:
            d = layer.device
            layer.page, layer.off, layer.decode = page.to(d), off.to(d), False
            layer.prefix = (rows[0].to(d), start) if start else None
        from kvt.models.gqa import GQA_IMPL, _attn_impl

        try:
            with torch.no_grad(), _attn_impl(self.model, GQA_IMPL), sdpa_first():
                h = self.model.get_decoder()(input_ids=ids, position_ids=pos, past_key_values=self._cache,
                                             use_cache=True,
                                             attention_mask=self._causal.expand(k, 1, width, start + width)
                                             ).last_hidden_state
                last = h[torch.arange(k, device=h.device), (n - 1).to(h.device)]
                logits = self.model.get_output_embeddings()(last).float()
        finally:
            for layer in self._layers:
                layer.prefix = None
        self._len[idx] = n + start
        self._starts.update((s, start + m) for s, m in zip(slots, lens, strict=True))
        return logits

    def step(self, ids: Tensor, active: Tensor) -> Tensor:
        """Protocol contract, on the first ``w = len(ids)`` slots: one token each, logits [w, V] fp32; device work only
        (CUDA-graph capturable)."""
        if not (self._dev.type == "cuda" and torch.cuda.is_current_stream_capturing()):
            self._flush()
        elif self._dirty or self._regroup:
            raise RuntimeError("page-table changes pending inside a CUDA-graph capture")
        w = int(ids.shape[0])
        act = active.to(self._dev, torch.bool).reshape(w)
        ln, meta = self._len[:w], self._meta[:w]
        j = (ln // PAGE).clamp(max=self.width - 1)
        page = torch.where(act, meta[:, 2:].gather(1, j[:, None])[:, 0].long(), SCRATCH)
        off = torch.where(act, ln % PAGE, 0)
        meta[:, 0].copy_(torch.where(act, ln + 1, 1))
        for p, o in self._write.values():
            p[:w].copy_(page[:, None])
            o[:w].copy_(off[:, None])
        self._ids[:w].copy_(ids.reshape(w, 1))
        self._pos[:w].copy_(ln[:, None])
        for layer in self._layers:
            p, o = self._write[layer.device]
            layer.page, layer.off, layer.decode, layer.prefix = p[:w], o[:w], True, None
        from kvt.models.gqa import GQA_IMPL, _attn_impl

        with torch.no_grad(), _attn_impl(self.model, GQA_IMPL):
            mask = self._meta if self._groups else meta   # with groups: their rows too (the cascade kernels)
            out = self.model(input_ids=self._ids[:w], past_key_values=self._cache, position_ids=self._pos[:w],
                             attention_mask=mask[:, None, None], use_cache=True, logits_to_keep=1)
        self._len[:w].add_(act.long())
        self._starts.clear()
        return out.logits[:, -1].float()

    def compile_step(self, forward: Any) -> None:
        """Protocol contract: not used; the engine captures the whole step as a CUDA graph."""
        raise NotImplementedError("GqaDecodeState steps are captured by the engine, not compiled")
