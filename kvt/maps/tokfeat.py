"""Token-identity features: the stage-1 knob ``ReldepthRidgeConfig.token_features`` (2026-10-23).

The relative-depth map reads only the band's KV features, which carry a token's identity only through the source's
own (lossy) KV projection; a mapped cache then loses the exact identity of high-entropy tokens (RULER UUID keys and
values). This knob gives the linear map that identity directly:

``embed_t_tm1``: for source token column t, ``x_tok(t) = [E_src[id_t], E_src[id_{t-1}]]`` with ``E_src`` the SOURCE
model's input embedding table (``get_input_embeddings().weight``, in the model dtype; Qwen3-1.7B: 2 x 2048 = 4096
features), the previous-token half zero at a sequence start: token position 0, i.e. the first token of a sequence, of
each sequence of a packed feed and of a left-padded row (its pads too). Position-free, so it joins the RoPE-free design
(keys are mapped RoPE-free and the receiver's RoPE re-applied, as always).

``embed_win`` (2026-10-23, round 5: context bound across several tokens): a causal window of the same embedding rows,
``x_win(t) = [E_t, E_{t-1}, mean E_{t-2..t-5}, mean E_{t-6..t-13}, mean E_{t-14..t-29}]`` (:data:`WINDOWS`; Qwen3-1.7B:
5 x 2048 = 10240 features) in the slot :data:`TOKWIN`. Lag ``j`` of column t is used iff the column's token position
is ``>= j`` (the token ``j`` back is in the same sequence), so the window resets exactly where ``embed_t_tm1``'s
previous token does (a sequence start, each sequence of a packed feed, a left-padded row and its pads). A mean is over
the lags available (zeros when none), summed in float32 in ascending lag order and rounded to the table dtype; the
first two blocks are bitwise ``embed_t_tm1``. Every producer below passes the WHOLE id sequence with absolute columns,
so a piece's window reads the ids before the piece (up to :func:`lookback` = 29 tokens back).

**In the fit.** The feature groups of the pair gain ONE shared block named :data:`TOK` (``FeatureGroup.shared``): every
target (slot, layer) design is ``[band KV features | x_tok]`` and its map's inputs end with ``(SHARED_LAYER, "tok")``
(``kvt.methods.ridge.fit_layers``). The moments accumulate it like any slot (bf16 values, fp64 sums); the stats key
changes through the groups (new moments), every key without the knob is unchanged. ``embed_win`` is the same with the
block :data:`TOKWIN` (width :func:`width`) in place of ``tok``.

**Source adapters** (``ModelAdapter.token_features``): ``gqa`` (GPU-validated), ``qwen3_5``, ``mla_dsa`` and
``gemma4_kv`` (CPU-exactness-tested, tests/models_qwen35/test_qwen35_tokfeat.py, tests/models_mla/test_mla_tokfeat.py,
tests/models_gemma4/test_gemma4_tokfeat.py; Gemma: the RAW table, its sqrt(hidden) forward scale and per-layer input
embeddings excluded, D38). Everything
above is per feature group: on a Qwen3.5 source the block joins every group (``k``, ``v`` and the DeltaNet ``h``;
replicated under head sharding, ``kvt.dist.shard_deltanet.REPLICATED_SLOTS``), on GLM the ``latent`` / ``rope_k``
groups. Any other source adapter is refused at plan time.

**Wherever a map runs.** The features are table lookups of the token ids the SOURCE prefills: no receiver layer runs
on the context (the speedup is kept). A source adapter switched on with :func:`enable` gets its kind's slot attached
(:func:`attach`, on its input device) by every producer of source slots from ids:

* ``kvt.maps.bridge.source_slots`` / ``packed_source_slots``: stage 2 (training, held-out KL, tensor-parallel
  broadcast of the replicated source's slots), eval prefixes built whole (``mapped_prefix``), ``kvt smoke``;
* ``kvt.evals.arms.MappedPrefix.pieces``: eval prefixes built piecewise (paged decode);
* ``kvt.stats.capture.Lookup``: stage-1 moments and the held-out pass (attached after the slot cache, which never
  stores it).

The switch: ``kvt.fit.Models`` (the fit's source, from the method config) and ``kvt.evals.run`` / ``kvt.smoke`` (from
the loaded map, :func:`map_kind`). A map that reads ``tok`` from slots that lack it raises KeyError
(``SlotMap.apply`` / ``TrainableMap``), never maps silently without it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from kvt.stats.base import SHARED_LAYER, FeatureGroup

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from kvt.maps.artifact import SlotMap
    from kvt.models.base import ModelAdapter, Slots

TOK = "tok"
"""The source feature slot of the ``embed_t_tm1`` features (a shared block on :data:`SHARED_LAYER`)."""
TOKWIN = "tokwin"
"""The source feature slot of the ``embed_win`` features (its own slot: a map names its kind by the slot it reads)."""
KINDS: dict[str, str] = {"embed_t_tm1": TOK, "embed_win": TOKWIN}
"""``token_features`` kind -> the source slot that carries it."""
WINDOWS: dict[str, tuple[tuple[int, int], ...]] = {
    "embed_t_tm1": ((0, 0), (1, 1)),
    "embed_win": ((0, 0), (1, 1), (2, 5), (6, 13), (14, 29)),
}
"""``token_features`` kind -> its blocks as inclusive lag ranges ``(lo, hi)``: one embedding row (``lo == hi``) or the
mean of the rows ``lo..hi`` tokens back (module doc)."""
_COLS = 4096
"""Columns per block of :func:`window_features` (bounds its float32 temporaries)."""
ATTR = "_kvt_token_features"
"""Adapter attribute holding the switched-on kind (:func:`enable`)."""


def _check_kind(kind: str) -> str:
    if kind not in KINDS:
        raise ValueError(f"unknown token_features {kind!r} (known: none, {', '.join(KINDS)})")
    return kind


def hidden_size(hf_config: PretrainedConfig) -> int:
    """The input embedding width of a (text) HF config."""
    get = getattr(hf_config, "get_text_config", None)
    text = get(decoder=True) if get is not None else hf_config
    return int(text.hidden_size)


def width(kind: str, hidden: int) -> int:
    """Features per token of ``kind`` on a source with embedding width ``hidden``."""
    return len(WINDOWS[_check_kind(kind)]) * int(hidden)


def lookback(kind: str) -> int:
    """How many tokens back ``kind``'s features of a column read."""
    return max(hi for _lo, hi in WINDOWS[_check_kind(kind)])


def with_tokens(groups: Sequence[FeatureGroup], kind: str, hidden: int) -> tuple[FeatureGroup, ...]:
    """``groups`` (``kvt.models.base.feature_groups``) each with the shared block of ``kind`` appended (module doc)."""
    slot, w = KINDS[_check_kind(kind)], width(kind, hidden)
    return tuple(FeatureGroup(name=f"{g.name}+{slot}", slots=g.slots, layers=g.layers, widths=g.widths,
                              shared=(*g.shared, slot), shared_widths=(*g.shared_widths, w),
                              slot_layers=g.slot_layers) for g in groups)


def enable(adapter: ModelAdapter, kind: str | None) -> None:
    """Switch the source ``adapter``'s token features on (``kind`` None or ``"none"``: nothing). Refuses an adapter
    whose model has no input embedding table and a second, different kind."""
    if kind is None or kind == "none":
        return
    _check_kind(kind)
    have = getattr(adapter, ATTR, None)
    if have is not None and have != kind:
        raise ValueError(f"source adapter already has token features {have!r}, not {kind!r}")
    table(adapter)
    setattr(adapter, ATTR, kind)


def kind_of(adapter: ModelAdapter) -> str | None:
    """The token-feature kind switched on for ``adapter`` (None: off)."""
    return getattr(adapter, ATTR, None)


def token_bytes(adapter: ModelAdapter) -> int:
    """Bytes per token of the source's token features (0 when off): memory sizing only."""
    kind = kind_of(adapter)
    if kind is None:
        return 0
    emb = table(adapter)
    return width(kind, int(emb.shape[1])) * emb.element_size()


def map_kind(m: SlotMap) -> str | None:
    """The token-feature kind a map reads (None: it reads none)."""
    reads = {slot for lm in m.layers for _layer, slot in lm.inputs}
    got = [k for k, s in KINDS.items() if s in reads]
    if len(got) > 1:
        raise ValueError(f"map reads several token-feature slots {got}")
    return got[0] if got else None


def table(adapter: ModelAdapter) -> Tensor:
    """The source's input embedding table [V, d] (the model's own weight, its dtype and device)."""
    get = getattr(adapter.model, "get_input_embeddings", None)
    emb = get() if callable(get) else None
    if emb is None or getattr(emb, "weight", None) is None:
        raise ValueError(f"{type(adapter).__name__}: no input embedding table for token features")
    return emb.weight


def features(emb: Tensor, ids: Tensor, cols: Tensor, positions: Tensor | None = None, *,
             kind: str = "embed_t_tm1") -> Tensor:
    """``kind``'s features [B, len(cols), width] in ``emb``'s dtype, on its device, of token columns ``cols`` of
    ``ids`` [B, T] (``positions`` [B or 1, T]; None = column c holds position c). ``embed_t_tm1``:
    ``[E[id_c], E[id_{c-1}]]``, the second half zero where the column's token position is 0; any other kind:
    :func:`window_features` of its :data:`WINDOWS`."""
    if _check_kind(kind) != "embed_t_tm1":
        return window_features(emb, ids, cols, positions, windows=WINDOWS[kind])
    dev = emb.device
    ids = ids.to(dev)
    cols = cols.to(dev)
    prev = (cols - 1).clamp(min=0)
    pos = cols[None] if positions is None else positions.to(dev)[:, cols]
    cur_e = torch.nn.functional.embedding(ids[:, cols], emb)
    prev_e = torch.nn.functional.embedding(ids[:, prev], emb)
    prev_e = torch.where((pos > 0)[..., None], prev_e, torch.zeros((), dtype=prev_e.dtype, device=dev))
    return torch.cat([cur_e, prev_e], dim=-1)


def window_features(emb: Tensor, ids: Tensor, cols: Tensor, positions: Tensor | None = None, *,
                    windows: Sequence[tuple[int, int]]) -> Tensor:
    """Windowed token features [B, len(cols), len(windows) * d] in ``emb``'s dtype, on its device (module doc,
    ``embed_win``): per block ``(lo, hi)`` the mean of ``E[id_{c-j}]`` over the lags ``j`` in ``lo..hi`` with
    ``position(c) >= j`` (float32 sum in ascending lag order divided by their count, rounded to ``emb``'s dtype; zeros
    when there is none); a one-lag block is the row itself (zero when unavailable; lag 0 always). ``ids`` [B, T] holds
    every column the windows read (the whole sequence up to the last column); ``positions`` as :func:`features`.
    Computed :data:`_COLS` columns at a time."""
    dev = emb.device
    ids = ids.to(dev)
    cols = cols.to(dev)
    pos_all = cols[None] if positions is None else positions.to(dev)[:, cols]
    acc = torch.promote_types(emb.dtype, torch.float32)
    zero, acc_zero = torch.zeros((), dtype=emb.dtype, device=dev), torch.zeros((), dtype=acc, device=dev)
    out = []
    for a in range(0, int(cols.shape[0]), _COLS):
        c, pos = cols[a:a + _COLS], pos_all[:, a:a + _COLS]
        parts = []
        for lo, hi in windows:
            if lo == hi:
                e = torch.nn.functional.embedding(ids[:, (c - lo).clamp(min=0)], emb)
                parts.append(e if lo == 0 else torch.where((pos >= lo)[..., None], e, zero))
                continue
            total, count = acc_zero, acc_zero
            for j in range(lo, hi + 1):
                ok = pos >= j
                e = torch.nn.functional.embedding(ids[:, (c - j).clamp(min=0)], emb).to(acc)
                total = total + torch.where(ok[..., None], e, acc_zero)
                count = count + ok.to(acc)
            parts.append((total / count.clamp(min=1)[..., None]).to(emb.dtype))
        out.append(torch.cat(parts, dim=-1))
    if not out:
        return torch.empty(int(ids.shape[0]), 0, len(windows) * int(emb.shape[1]), dtype=emb.dtype, device=dev)
    return torch.cat(out, dim=1)


def attach(slots: Slots, adapter: ModelAdapter, ids: Tensor, *, start: int = 0, stride: int = 1,
           rows: int | None = None, positions: Tensor | None = None) -> Slots:
    """``slots`` (the source's, columns ``start, start + stride, ...``: ``rows`` of them, default every one of the
    first slot) with the token features of those columns of ``ids`` [B, T] added as its kind's slot (:data:`KINDS`; layer
    :data:`SHARED_LAYER`; a new dict) when ``adapter`` has them switched on (:func:`enable`), else ``slots`` itself."""
    kind = kind_of(adapter)
    if kind is None:
        return slots
    if rows is None:
        rows = next(int(t.shape[1]) for per in slots.values() for t in per if t is not None)
    cols = torch.arange(start, start + rows * stride, stride, dtype=torch.long)
    if rows and int(cols[-1]) >= int(ids.shape[-1]):
        raise ValueError(f"token features: column {int(cols[-1])} outside the {int(ids.shape[-1])} ids")
    n = len(next(iter(slots.values())))
    per: list[Tensor | None] = [None] * max(n, SHARED_LAYER + 1)
    per[SHARED_LAYER] = features(table(adapter), ids if ids.ndim == 2 else ids[None], cols, positions, kind=kind)
    return {**slots, KINDS[kind]: per}
