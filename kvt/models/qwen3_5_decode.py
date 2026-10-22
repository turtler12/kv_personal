"""The decode state of a :class:`~kvt.models.qwen3_5.Qwen35Adapter` (``kvt.models.base.DecodeState``): fixed per-slot
storage, eager, driven by the engine's fixed-capacity path (``kvt/engine/padded.py`` ``_Fixed``).

Storage per slot (one row), on each layer's device:

* full-attention layers: keys / values [n_slots, n_kv, capacity + 1, head_dim] in the model dtype, exactly what the
  native cache holds (keys post ``k_norm`` with RoPE); column = token position, column ``capacity`` = a scratch column
  that the inactive rows of a step write;
* DeltaNet layers: the conv state [n_slots, conv_dim, kernel] (the last ``kernel`` pre-conv ``in_proj_qkv`` columns,
  model dtype) and the recurrent state S [n_slots, Hv, dk, dv] float32: a fixed size whatever the row's length.

Every forward is the model's own ``Qwen3_5ForCausalLM.forward`` on a transformers ``Cache`` whose layers serve views of
these buffers (:class:`_AttnSlots`, :class:`_DeltaSlots`), so the math is HF's own: a one-token feed runs
``causal_conv1d_update`` and the recurrent gated delta rule, a longer one the chunked rule from the row's state, with
flash-linear-attention's kernels where installed, exactly as HF's decode on a DynamicCache.

* ``step``: one token for each of the first ``w`` slots; attention reads columns ``0..len`` of each row under a per-row
  boolean mask; the DeltaNet states of the active rows are written back (inactive rows stay unchanged).
* ``fill``: the rows of EQUAL tail length in one forward, so a call with k distinct lengths runs k forwards: padding
  is not exact on a recurrent layer (a right pad decays S and shifts the conv window; a left pad after a prefix feeds
  zeros between the prefix state and the tail). Attention is lower-right causal SDPA (``kvt.models.gqa.CAUSAL_IMPL``,
  no mask tensor) over the slot's columns ``0..start + n - 1``.

A recurrent state only grows at its end: ``fill`` writes at ``start`` = the slot's length (0 = a fresh row: its old
state is never read), and ``insert`` takes a whole prefix cache (S cannot be cut back to fewer tokens). Not CUDA-graph
capturable (host-side lengths: a step reads the active flags on the host, as the MLA state does).

Tensor parallelism (``docs/TP.md``, :mod:`kvt.dist.shard_deltanet`): on a head-sharded adapter every buffer holds this
rank's heads (``adapter.n_kv``, each DeltaNet layer's local ``conv_dim`` / ``num_v_heads``), so :func:`decode_bytes`
is per rank; the forwards' all-reduces make the logits identical on every rank, which run the same calls in lockstep.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor

from kvt.models.base import NativeCache, is_shifted

if TYPE_CHECKING:
    from kvt.models.qwen3_5 import Qwen35Adapter

__all__ = ["Qwen35DecodeState", "decode_bytes"]


def decode_bytes(adapter: Qwen35Adapter) -> tuple[int, int]:
    """(bytes per token, fixed bytes per slot) of :class:`Qwen35DecodeState`: the attention layers' keys + values;
    every DeltaNet layer's conv state (model dtype) and S (float32)."""
    item = torch.empty(0, dtype=adapter.dtype).element_size()
    per_token = 2 * adapter.n_kv * adapter.head_dim * len(adapter.attn_layers) * item
    per_slot = 0
    for i in adapter.delta_layers:
        la = adapter.decoder_layers()[i].linear_attn
        per_slot += la.conv_dim * la.conv_kernel_size * item + la.num_v_heads * la.head_k_dim * la.head_v_dim * 4
    return per_token, per_slot


class _Call:
    """What one forward reads and writes, shared by every layer: ``slots`` [k] the slot of each batch row, ``view`` =
    the same slots as a slice (reads are views) or None (gathers), ``cols`` [k, T] the attention columns written,
    ``width`` = attention columns read, ``fresh`` = the rows start empty (their DeltaNet state is not read), ``keep`` =
    the slots whose DeltaNet state is written back (None: every row; set only with ``view`` = slice(0, w), so a row's
    batch index is its slot)."""

    def set(self, slots: Tensor, view: slice | None, cols: Tensor, width: int, fresh: bool,
            keep: Tensor | None) -> None:
        self.slots, self.view, self.cols, self.width, self.fresh, self.keep = slots, view, cols, width, fresh, keep
        self._on: dict[torch.device, tuple[Tensor, Tensor, Tensor | None]] = {}

    def on(self, device: torch.device) -> tuple[Tensor, Tensor, Tensor | None]:
        """(slots, cols, keep) on ``device`` (copied once per device and call)."""
        if device not in self._on:
            keep = None if self.keep is None else self.keep.to(device)
            self._on[device] = (self.slots.to(device), self.cols.to(device), keep)
        return self._on[device]

    def get(self, buf: Tensor) -> Tensor:
        """The rows of ``buf`` (dim 0 = slots) this call reads: a view for a slice, else a gather."""
        return buf[self.view] if self.view is not None else buf.index_select(0, self.on(buf.device)[0])

    def put(self, buf: Tensor, new: Tensor) -> None:
        """Write ``new`` (one entry per batch row) back to the rows of ``buf`` (only ``keep`` when set)."""
        slots, _cols, keep = self.on(buf.device)
        if keep is not None:
            buf.index_copy_(0, keep, new.index_select(0, keep).to(buf.dtype))
        elif self.view is not None:
            buf[self.view] = new
        else:
            buf.index_copy_(0, slots, new.to(buf.dtype))


@functools.cache
def _layer_classes() -> tuple[type, type]:
    """(attention, DeltaNet) cache layers, built lazily (transformers is imported on first use)."""
    from transformers.cache_utils import CacheLayerMixin, LinearAttentionCacheLayerMixin

    class _AttnSlots(CacheLayerMixin):
        """One attention layer's slot buffers: ``update`` writes the new keys / values at the call's columns and
        returns the call's rows, columns ``0..width - 1``."""

        is_sliding = False

        def __init__(self, keys: Tensor, values: Tensor, call: _Call) -> None:
            super().__init__()
            self.keys, self.values, self.call = keys, values, call
            self.dtype, self.device = keys.dtype, keys.device
            self.is_initialized = True

        def lazy_initialization(self, key_states: Tensor, value_states: Tensor) -> None:
            return None

        def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
            c = self.call
            slots, cols, _keep = c.on(self.device)
            out = []
            for buf, new in ((self.keys, key_states), (self.values, value_states)):
                buf[slots[:, None], :, cols] = new.transpose(1, 2).to(buf.dtype)
                out.append(c.get(buf[:, :, :c.width]))
            return out[0], out[1]

        def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
            return self.call.width, 0

        def get_seq_length(self) -> int:
            return self.call.width - int(self.call.cols.shape[1])

        def get_max_length(self) -> int:
            return int(self.keys.shape[2]) - 1

    class _DeltaSlots(LinearAttentionCacheLayerMixin):
        """One DeltaNet layer's slot buffers. :meth:`begin` hands the call's rows to the layer forward: a private
        copy of their conv states (HF's one-token path updates it in place) and their S (None for fresh rows). The
        forward then calls ``update_conv_state`` (multi-token feeds: returns the left context + the new columns, as
        ``LinearAttentionLayer``) and finally ``update_recurrent_state``, which writes the rows' new conv state and
        S back."""

        def __init__(self, conv: Tensor, state: Tensor, call: _Call) -> None:
            super().__init__()
            self.conv, self.state, self.call = conv, state, call
            self.kernel = int(conv.shape[-1])
            self.conv_kernel_size[0] = self.kernel
            self.is_conv_states_initialized[0] = self.is_recurrent_states_initialized[0] = True
            self.dtype, self.device = conv.dtype, conv.device

        def begin(self) -> None:
            c = self.call
            self.conv_states[0] = c.get(self.conv).clone()
            self.recurrent_states[0] = None if c.fresh else c.get(self.state)
            self.has_previous_state[0] = not c.fresh

        def lazy_initialization(self, *args: Any, **kwargs: Any) -> None:
            return None

        def update_conv_state(self, conv_states: Tensor, state_idx: int = 0, **kwargs: Any) -> Tensor:
            if self.has_previous_state[0]:
                full = torch.cat([self.conv_states[0], conv_states], dim=-1)
            else:   # a fresh row: zero left context, as LinearAttentionLayer pads a short prefill
                full = F.pad(conv_states, (max(0, self.kernel - int(conv_states.shape[-1])), 0))
            self.conv_states[0] = full[..., -self.kernel:]
            return full

        def update_recurrent_state(self, recurrent_states: Tensor, state_idx: int = 0, **kwargs: Any) -> Tensor:
            self.call.put(self.conv, self.conv_states[0])
            self.call.put(self.state, recurrent_states)
            return recurrent_states

    return _AttnSlots, _DeltaSlots


class Qwen35DecodeState:
    """Fixed per-slot decode storage of a :class:`Qwen35Adapter` (module doc): ``n_slots`` rows of up to
    ``capacity`` tokens."""

    graphable = False

    def __init__(self, adapter: Qwen35Adapter, n_slots: int, capacity: int) -> None:
        from transformers.cache_utils import Cache

        from kvt.models.gqa import _register_gqa

        if n_slots < 1 or capacity < 1:
            raise ValueError("n_slots and capacity must be >= 1")
        _register_gqa()
        self.adapter, self.model = adapter, adapter.model
        self.n_slots, self.capacity = int(n_slots), int(capacity)
        self._len = torch.zeros(self.n_slots, dtype=torch.long)
        self._call = _Call()
        attn_cls, delta_cls = _layer_classes()
        layers: list[Any] = []
        dt = adapter.dtype
        for i, dev in enumerate(adapter.layer_devices):
            if i in adapter.attn_layers:
                shape = (self.n_slots, adapter.n_kv, self.capacity + 1, adapter.head_dim)
                layers.append(attn_cls(torch.zeros(shape, dtype=dt, device=dev),
                                       torch.zeros(shape, dtype=dt, device=dev), self._call))
            else:
                la = adapter.decoder_layers()[i].linear_attn
                conv = torch.zeros(self.n_slots, la.conv_dim, la.conv_kernel_size, dtype=dt, device=dev)
                state = torch.zeros(self.n_slots, la.num_v_heads, la.head_k_dim, la.head_v_dim, dtype=torch.float32,
                                    device=dev)
                layers.append(delta_cls(conv, state, self._call))
        self._layers = layers
        self._delta = [layers[i] for i in adapter.delta_layers]
        self._cache = Cache(layers=layers)

    # ---------------------------------------------------------------------------------------------- protocol
    def lengths(self) -> Tensor:
        return self._len.clone()

    def insert(self, slot: int, prefix: NativeCache, length: int, *, row: int = 0) -> None:
        """Protocol contract: copy batch row ``row`` of the unpadded native cache ``prefix`` into ``slot``. ``length``
        must be every token the cache holds (its DeltaNet state is that of all of them)."""
        if is_shifted(prefix):
            raise ValueError("decode-state prefixes must hold positions 0..length-1 in columns 0..length-1; this cache "
                             "is left-padded or was built at other positions (DECISIONS #24 B2)")
        held = int(prefix.get_seq_length())
        if length != held:
            raise ValueError(f"a recurrent prefix is inserted whole: length {length} != the {held} tokens it holds")
        if not 0 < length <= self.capacity:
            raise ValueError(f"prefix length {length} outside (0, capacity {self.capacity}]")
        with torch.no_grad():
            for i, layer in enumerate(self._layers):
                src = prefix.layers[i]
                if i in self.adapter.attn_layers:
                    layer.keys[slot, :, :length] = src.keys[row, :, :length].to(layer.keys)
                    layer.values[slot, :, :length] = src.values[row, :, :length].to(layer.values)
                else:
                    layer.conv[slot] = src.conv_states[0][row, :, -layer.kernel:].to(layer.conv)
                    layer.state[slot] = src.recurrent_states[0][row].to(layer.state)
        self._len[slot] = length

    def extend(self, slot: int, ids: Tensor) -> Tensor:
        """Protocol contract: :meth:`fill` of one row at the slot's length."""
        return self.fill([slot], [ids], int(self._len[slot]))[0]

    def fill(self, slots: Sequence[int], prompts: Sequence[Tensor], start: int = 0) -> Tensor:
        """Protocol contract (module doc): one forward per distinct prompt length; ``start`` > 0 requires every slot
        to hold exactly ``start`` tokens. Returns each prompt's next-token logits [k, V] fp32."""
        prompts = [torch.as_tensor(p).long().reshape(-1).cpu() for p in prompts]
        by_len: dict[int, list[int]] = {}
        for j, p in enumerate(prompts):
            by_len.setdefault(int(p.numel()), []).append(j)
        out: list[Tensor | None] = [None] * len(prompts)
        for n, js in by_len.items():
            rows = torch.tensor([slots[j] for j in js], dtype=torch.long)
            if n < 1 or start + n > self.capacity:
                raise ValueError(f"slots {rows.tolist()}: {start} + {n} tokens outside capacity {self.capacity}")
            if start and bool((self._len[rows] != start).any()):
                raise ValueError(f"slots {rows.tolist()} hold {self._len[rows].tolist()} tokens, not start={start}: a "
                                 "recurrent state only grows at its end")
            pos = (start + torch.arange(n))[None].expand(len(js), n)
            view = slice(int(rows[0]), int(rows[0]) + 1) if len(js) == 1 else None
            self._call.set(rows, view, pos, start + n, fresh=start == 0, keep=None)
            logits = self._run(torch.stack([prompts[j] for j in js]), pos, None)
            self._len[rows] = start + n
            for j, row in zip(js, logits, strict=True):
                out[j] = row
        return torch.stack(out)   # type: ignore[arg-type]

    def step(self, ids: Tensor, active: Tensor) -> Tensor:
        """Protocol contract, on the first ``w = len(ids)`` slots: one token each, logits [w, V] fp32."""
        act = torch.as_tensor(active).bool().cpu().reshape(-1)
        w = int(act.numel())
        lens = self._len[:w]
        if bool((lens[act] >= self.capacity).any()):
            raise ValueError("decode state capacity exceeded")
        width = int(lens[act].max()) + 1 if bool(act.any()) else 1
        cols = torch.where(act, lens, self.capacity)
        self._call.set(torch.arange(w), slice(0, w), cols[:, None], width, fresh=False,
                       keep=None if bool(act.all()) else act.nonzero()[:, 0])
        keys = torch.arange(width)[None]
        mask = torch.where(act[:, None], keys <= lens[:, None], keys == 0)[:, None, None]   # [w, 1, 1, W]
        logits = self._run(torch.as_tensor(ids).reshape(w, 1), torch.where(act, lens, 0)[:, None], mask)
        self._len[:w] += act.long()
        return logits

    def compile_step(self, forward: Any) -> None:
        """Protocol contract: not graphable (host-side lengths)."""
        raise NotImplementedError("Qwen35DecodeState steps are eager")

    def evict(self, slot: int) -> None:
        """Protocol contract: free ``slot`` (its state is never read again: the next fill starts fresh or after an
        insert)."""
        self._len[slot] = 0

    # ---------------------------------------------------------------------------------------------- forward
    def _run(self, ids: Tensor, pos: Tensor, mask: Tensor | None) -> Tensor:
        """The model's forward of ``ids`` [k, T] at ``pos`` [k, T] on the call's rows -> last-position logits [k, V]
        fp32. ``mask`` = the attention layers' boolean [k, 1, T, W] mask, None = lower-right causal."""
        from kvt.models.gqa import CAUSAL_IMPL, _attn_impl

        for layer in self._delta:
            layer.begin()
        dev = self.adapter.input_device
        with torch.no_grad(), _attn_impl(self.model, CAUSAL_IMPL):
            out = self.model(input_ids=ids.to(dev), position_ids=pos.to(dev), past_key_values=self._cache,
                             attention_mask={"full_attention": None if mask is None else mask.to(dev),
                                             "linear_attention": None},
                             use_cache=True, logits_to_keep=1)
        return out.logits[:, -1].float()
