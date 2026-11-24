"""The decode state of a :class:`~kvt.models.qwen3_5.Qwen35Adapter`: attention K / V in static per-slot pages (paged
decode attention), DeltaNet conv state + float32 S per slot; page 0 and the last DeltaNet row are scratch.

Every forward is HF's own ``Qwen3_5ForCausalLM.forward`` on a Cache serving these buffers. ``step`` is device work only
(CUDA-graph capturable on one GPU per rank); ``fill`` runs one forward per tail length, ``insert`` takes a whole prefix.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor

from kvt.models.base import NativeCache, is_shifted
from kvt.models.paged import PAGE, fast, write_tokens

if TYPE_CHECKING:
    from kvt.models.qwen3_5 import Qwen35Adapter

__all__ = ["Qwen35DecodeState", "decode_bytes"]

SCRATCH = 0   # the page inactive rows write to


def decode_bytes(adapter: Qwen35Adapter) -> tuple[int, int]:
    """(bytes per token, fixed bytes per slot) of :class:`Qwen35DecodeState`: K / V per token; DeltaNet conv state + S
    per slot, plus the page its last tokens round up to."""
    item = torch.empty(0, dtype=adapter.dtype).element_size()
    per_token = 2 * adapter.n_kv * adapter.head_dim * len(adapter.attn_layers) * item
    per_slot = PAGE * per_token
    for i in adapter.delta_layers:
        la = adapter.decoder_layers()[i].linear_attn
        per_slot += la.conv_dim * la.conv_kernel_size * item + la.num_v_heads * la.head_k_dim * la.head_v_dim * 4
    return per_token, per_slot


def _pages(tokens: int) -> int:
    return -(-tokens // PAGE)


class _Call:
    """What one forward reads and writes, shared by every layer: rows, page / offset of each new token, the fill's
    start, and for a step the DeltaNet rows written back (inactive rows -> the scratch row)."""

    def set(self, rows: Tensor, view: slice | None, page: Tensor, off: Tensor, start: int, *, fresh: bool,
            dest: Tensor | None = None) -> None:
        self.rows, self.view, self.page, self.off, self.start, self.fresh = rows, view, page, off, start, fresh
        self.dest = dest
        self._on: dict[torch.device, tuple[Tensor, ...]] = {}

    @property
    def decode(self) -> bool:
        return self.dest is not None

    def on(self, device: torch.device) -> tuple[Tensor, ...]:
        """(rows, page, off, dest) on ``device`` (copied once per device and call)."""
        if device not in self._on:
            dest = self.rows if self.dest is None else self.dest
            self._on[device] = tuple(t.to(device) for t in (self.rows, self.page, self.off, dest))
        return self._on[device]

    def get(self, buf: Tensor) -> Tensor:
        """The rows of ``buf`` (dim 0 = rows) this call reads: a view for a slice, else a gather."""
        return buf[self.view] if self.view is not None else buf.index_select(0, self.on(buf.device)[0])

    def put(self, buf: Tensor, new: Tensor) -> None:
        """Write ``new`` (one entry per batch row) back to the rows of ``buf`` (a step: inactive rows to scratch)."""
        if self.view is not None and not self.decode:
            buf[self.view] = new
        else:
            buf.index_copy_(0, self.on(buf.device)[3], new.to(buf))


@functools.cache
def _layer_classes() -> tuple[type, type]:
    """(attention, DeltaNet) cache layers, built lazily (transformers is imported on first use)."""
    from transformers.cache_utils import CacheLayerMixin, LinearAttentionCacheLayerMixin

    class _AttnPages(CacheLayerMixin):
        """One attention layer's pools [1 + slots x pages, n_kv, PAGE, hd]: ``update`` writes the new tokens and returns
        the pools (a step) or each row's keys / values up to its new tokens (a fill)."""

        is_sliding = False

        def __init__(self, keys: Tensor, values: Tensor, table: Tensor, call: _Call) -> None:
            super().__init__()
            self.keys, self.values, self.table, self.call = keys, values, table, call
            self.dtype, self.device = keys.dtype, keys.device
            self.is_initialized = True

        def lazy_initialization(self, key_states: Tensor, value_states: Tensor) -> None:
            return None

        def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
            c = self.call
            rows, page, off, _dest = c.on(self.device)
            key_states = key_states.to(dtype=self.dtype)
            value_states = value_states.to(dtype=self.dtype)
            # Accelerate can materialize an offloaded attention layer on CUDA while its canonical decode storage stays
            # on CPU. Copy only the values written into the pools, then return/cache-gather on the layer's compute
            # device; same-device decode remains zero-copy.
            write_tokens(self.keys, self.values, key_states.to(self.keys), value_states.to(self.values), page, off)
            if c.decode:
                return self.keys.to(key_states), self.values.to(value_states)
            if not c.start:
                return key_states, value_states
            pages = self.table.index_select(0, rows)[:, :_pages(c.start)]
            out = []
            for pool, new in ((self.keys, key_states), (self.values, value_states)):
                g = pool[pages]                                              # [k, p, n_kv, PAGE, hd]
                k, p, h, _, d = g.shape
                old = g.transpose(1, 2).reshape(k, h, p * PAGE, d)[:, :, :c.start].to(new)
                out.append(torch.cat([old, new], dim=2))
            return out[0], out[1]

        def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
            return self.call.start + query_length, 0

        def get_seq_length(self) -> int:
            return self.call.start

        def get_max_length(self) -> int:
            return int(self.table.shape[1]) * PAGE - 1

    class _DeltaSlots(LinearAttentionCacheLayerMixin):
        """One DeltaNet layer's row buffers (last row = scratch): hands the call's conv states / S to the layer forward
        and writes them back."""

        def __init__(self, conv: Tensor, state: Tensor, call: _Call,
                     execution_device: torch.device | None = None) -> None:
            super().__init__()
            self.conv, self.state, self.call = conv, state, call
            self.execution_device = conv.device if execution_device is None else execution_device
            self.kernel = int(conv.shape[-1])
            self.conv_kernel_size[0] = self.kernel
            self.is_conv_states_initialized[0] = self.is_recurrent_states_initialized[0] = True
            self.dtype, self.device = conv.dtype, conv.device

        def begin(self) -> None:
            c = self.call
            self.conv_states[0] = c.get(self.conv).clone()
            self.recurrent_states[0] = None if c.fresh else c.get(self.state)
            # HF's one-token path bypasses update_conv_state: it reads conv_states[0] for causal_conv1d_update, then
            # passes recurrent_states[0] as FLA's initial_state. In FLA 0.5.2 that value reaches the Triton forward
            # kernel's h0 pointer (the 11th kernel parameter, after o), so both active decode pointers must live on the
            # layer execution device. Prefill still stages them lazily from update_conv_state's projected-input device.
            if c.decode:
                self.conv_states[0] = self.conv_states[0].to(device=self.execution_device)
                if self.recurrent_states[0] is not None:
                    self.recurrent_states[0] = self.recurrent_states[0].to(device=self.execution_device)
            self.has_previous_state[0] = not c.fresh

        def lazy_initialization(self, *args: Any, **kwargs: Any) -> None:
            return None

        def update_conv_state(self, conv_states: Tensor, state_idx: int = 0, **kwargs: Any) -> Tensor:
            if self.has_previous_state[0]:
                full = torch.cat([self.conv_states[0].to(conv_states), conv_states], dim=-1)
                # Accelerate may keep decode storage on CPU while materializing this layer on CUDA. HF reads the
                # recurrent state after this call and passes it directly to the chunk kernel, so place it with the
                # freshly projected conv states before that read. The final state is copied back by ``call.put``.
                recurrent = self.recurrent_states[0]
                if recurrent is not None:
                    self.recurrent_states[0] = recurrent.to(device=conv_states.device)
            else:  # a fresh row: zero left context, as LinearAttentionLayer pads a short prefill
                full = F.pad(conv_states, (max(0, self.kernel - int(conv_states.shape[-1])), 0))
            self.conv_states[0] = full[..., -self.kernel:].to(self.conv)
            return full

        def update_recurrent_state(self, recurrent_states: Tensor, state_idx: int = 0, **kwargs: Any) -> Tensor:
            self.call.put(self.conv, self.conv_states[0])
            self.call.put(self.state, recurrent_states)
            return recurrent_states

    return _AttnPages, _DeltaSlots


class Qwen35DecodeState:
    """Fixed per-slot decode storage: ``n_slots`` rows of up to ``capacity`` tokens (under TP: this rank's heads)."""

    def __init__(self, adapter: Qwen35Adapter, n_slots: int, capacity: int) -> None:
        from transformers.cache_utils import Cache

        from kvt.models.gqa import _register_gqa

        if n_slots < 1 or capacity < 1:
            raise ValueError("n_slots and capacity must be >= 1")
        _register_gqa()
        self.adapter, self.model = adapter, adapter.model
        self.n_slots, self.capacity = int(n_slots), int(capacity)
        self.width = _pages(self.capacity + 1)     # pages per slot (column ``capacity``: a step past the end)
        dev = self._dev = torch.device(adapter.input_device)
        self._len = torch.zeros(self.n_slots, dtype=torch.long, device=dev)
        self._tracked = False                      # True once the engine reserves every live slot's step
        table = 1 + torch.arange(self.n_slots * self.width).view(self.n_slots, self.width)   # slot s: its own pages
        self._meta = torch.zeros(self.n_slots, 2 + self.width, dtype=torch.int32, device=dev)  # [len, 0, pages...]
        self._meta[:, 2:] = table.to(device=dev, dtype=torch.int32)
        self._slots = torch.arange(self.n_slots, device=dev)
        self._call = _Call()
        attn_cls, delta_cls = _layer_classes()
        layers: list[Any] = []
        tables: dict[torch.device, Tensor] = {}
        dt = adapter.dtype
        for i, d in enumerate(adapter.layer_devices):
            if i in adapter.attn_layers:
                shape = (1 + self.n_slots * self.width, adapter.n_kv, PAGE, adapter.head_dim)
                tab = tables.setdefault(d, table.to(d))
                layers.append(attn_cls(torch.zeros(shape, dtype=dt, device=d), torch.zeros(shape, dtype=dt, device=d),
                                       tab, self._call))
            else:
                block = adapter.decoder_layers()[i]
                la = block.linear_attn
                conv = torch.zeros(self.n_slots + 1, la.conv_dim, la.conv_kernel_size, dtype=dt, device=d)
                state = torch.zeros(self.n_slots + 1, la.num_v_heads, la.head_k_dim, la.head_v_dim,
                                    dtype=torch.float32, device=d)
                owner = la if hasattr(la, "_hf_hook") else block
                hook = getattr(owner, "_hf_hook", None)
                execution_device = torch.device(getattr(hook, "execution_device", None) or d)
                layers.append(delta_cls(conv, state, self._call, execution_device))
        self._layers = layers
        self._delta = [layers[i] for i in adapter.delta_layers]
        self._cache = Cache(layers=layers)
        devices = {torch.device(d) for d in adapter.layer_devices}
        # this process's verdict only: the engine agrees it over TP ranks (no collective here)
        self.graphable = len(devices) == 1 and dev.type == "cuda" and fast(dev, wide=adapter.head_dim > 128)

    # --- protocol ---
    def lengths(self) -> Tensor:
        return self._len.to("cpu", copy=True)

    def reserve(self, slot: int, tokens: int) -> bool:
        """Engine: ``slot``'s next step writes token ``tokens - 1``; False when that exceeds the capacity."""
        self._tracked = True
        return tokens <= self.capacity

    def insert(self, slot: int, prefix: NativeCache, length: int, *, row: int = 0) -> None:
        """Copy batch row ``row`` of the unpadded native cache ``prefix`` into ``slot``; ``length`` must be all its
        tokens."""
        if is_shifted(prefix):
            raise ValueError("decode-state prefixes must hold positions 0..length-1 in columns 0..length-1; this cache "
                             "is left-padded or was built at other positions (DECISIONS #24 B2)")
        held = int(prefix.get_seq_length())
        if length != held:
            raise ValueError(f"a recurrent prefix is inserted whole: length {length} != the {held} tokens it holds")
        if not 0 < length <= self.capacity:
            raise ValueError(f"prefix length {length} outside (0, capacity {self.capacity}]")
        pos = torch.arange(length)
        page, off = (1 + slot * self.width + pos // PAGE)[None], (pos % PAGE)[None]
        with torch.no_grad():
            for i, layer in enumerate(self._layers):
                src = prefix.layers[i]
                if i in self.adapter.attn_layers:
                    d = layer.device
                    write_tokens(layer.keys, layer.values, src.keys[row:row + 1, :, :length].to(layer.keys),
                                 src.values[row:row + 1, :, :length].to(layer.values), page.to(d), off.to(d))
                else:
                    layer.conv[slot] = src.conv_states[0][row, :, -layer.kernel:].to(layer.conv)
                    layer.state[slot] = src.recurrent_states[0][row].to(layer.state)
        self._len[slot] = length

    def extend(self, slot: int, ids: Tensor) -> Tensor:
        """:meth:`fill` of one row at the slot's length."""
        return self.fill([slot], [ids], int(self._len[slot]))[0]

    def fill(self, slots: Sequence[int], prompts: Sequence[Tensor], start: int = 0) -> Tensor:
        """One forward per distinct prompt length; ``start`` > 0 requires every slot to hold exactly ``start`` tokens.
        Returns next-token logits [k, V] fp32."""
        prompts = [torch.as_tensor(p).long().reshape(-1).cpu() for p in prompts]
        by_len: dict[int, list[int]] = {}
        for j, p in enumerate(prompts):
            by_len.setdefault(int(p.numel()), []).append(j)
        out: list[Tensor | None] = [None] * len(prompts)
        for n, js in by_len.items():
            rows = torch.tensor([slots[j] for j in js], dtype=torch.long)
            if n < 1 or start + n > self.capacity:
                raise ValueError(f"slots {rows.tolist()}: {start} + {n} tokens outside capacity {self.capacity}")
            held = self._len[rows.to(self._dev)].cpu()
            if start and bool((held != start).any()):
                raise ValueError(f"slots {rows.tolist()} hold {held.tolist()} tokens, not start={start}: a recurrent "
                                 "state only grows at its end")
            pos = (start + torch.arange(n))[None].expand(len(js), n)
            view = slice(int(rows[0]), int(rows[0]) + 1) if len(js) == 1 else None
            self._call.set(rows, view, 1 + rows[:, None] * self.width + pos // PAGE, pos % PAGE, start,
                           fresh=start == 0)
            logits = self._run(torch.stack([prompts[j] for j in js]), pos, None)
            self._len[rows.to(self._dev)] = start + n
            for j, row in zip(js, logits, strict=True):
                out[j] = row
        return torch.stack(out)   # type: ignore[arg-type]

    def step(self, ids: Tensor, active: Tensor) -> Tensor:
        """One token each on the first ``w = len(ids)`` slots; logits [w, V] fp32. Device work only (no host sync
        once the engine reserves the slots)."""
        w = int(ids.shape[0])
        dev = self._dev
        act = torch.as_tensor(active).to(dev, torch.bool).reshape(w)
        ln = self._len[:w]
        capturing = dev.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if not (self._tracked or capturing) and bool((ln[act] >= self.capacity).any()):
            raise ValueError("decode state capacity exceeded")
        meta = self._meta[:w]
        meta[:, 0].copy_(torch.where(act, ln + 1, 1).to(torch.int32))
        j = (ln // PAGE).clamp(max=self.width - 1)
        page = torch.where(act, meta[:, 2:].gather(1, j[:, None])[:, 0].long(), SCRATCH)[:, None]
        off = torch.where(act, ln % PAGE, 0)[:, None]
        dest = torch.where(act, self._slots[:w], self.n_slots)
        self._call.set(self._slots[:w], slice(0, w), page, off, 0, fresh=False, dest=dest)
        feed = torch.as_tensor(ids).to(dev).long().reshape(w, 1)
        logits = self._run(feed, torch.where(act, ln, 0)[:, None], meta[:, None, None])
        self._len[:w].add_(act.long())
        return logits

    def compile_step(self, forward: Any) -> None:
        """Not used: the engine captures the whole step as a CUDA graph."""
        raise NotImplementedError("Qwen35DecodeState steps are captured by the engine, not compiled")

    def evict(self, slot: int) -> None:
        """Free ``slot`` (its state is never read again)."""
        self._len[slot] = 0

    # --- forward ---
    def _run(self, ids: Tensor, pos: Tensor, meta: Tensor | None) -> Tensor:
        """The model's forward of ``ids`` [k, T] at ``pos`` -> last-position logits [k, V] fp32: a step reads the
        int32 page table ``meta`` (paged decode attention), a fill (None) is causal over each row's keys."""
        from kvt.models.gqa import CAUSAL_IMPL, GQA_IMPL, _attn_impl

        for layer in self._delta:
            layer.begin()
        dev = self.adapter.input_device
        with torch.no_grad(), _attn_impl(self.model, CAUSAL_IMPL if meta is None else GQA_IMPL):
            out = self.model(input_ids=ids.to(dev), position_ids=pos.to(dev), past_key_values=self._cache,
                             attention_mask={"full_attention": meta, "linear_attention": None},
                             use_cache=True, logits_to_keep=1)
        return out.logits[:, -1].float()
