"""Token-identity features (``ReldepthRidgeConfig.token_features``): SOURCE input-embedding rows appended to the
stage-1 design as one shared block, so a map keeps exact token identity. ``embed_t_tm1`` = ``[E[id_t], E[id_{t-1}]]``;
``embed_win`` = causal lag-window means (:data:`WINDOWS`). Lags reset at every sequence start (position 0). Every
producer of source slots from ids calls :func:`attach` on an :func:`enable`-d adapter; a map reading ``tok`` from slots
that lack it raises KeyError."""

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
    """``groups`` each with the shared block of ``kind`` appended."""
    slot, w = KINDS[_check_kind(kind)], width(kind, hidden)
    return tuple(FeatureGroup(name=f"{g.name}+{slot}", slots=g.slots, layers=g.layers, widths=g.widths,
                              shared=(*g.shared, slot), shared_widths=(*g.shared_widths, w),
                              slot_layers=g.slot_layers) for g in groups)


def enable(adapter: ModelAdapter, kind: str | None) -> None:
    """Switch the source ``adapter``'s token features on (None / ``"none"``: nothing); refuses a second, different
    kind."""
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
    """``kind``'s features [B, len(cols), width] in ``emb``'s dtype of columns ``cols`` of ``ids`` [B, T] (``positions``
    None = column c holds position c)."""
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
    """Windowed features [B, len(cols), len(windows) * d]: per lag block the fp32 mean of available rows (position >=
    lag), rounded to ``emb``'s dtype. ``ids`` must hold every column read."""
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
    """``slots`` plus the token features of their columns of ``ids`` as the kind's slot (new dict) when ``adapter`` has
    them on, else ``slots`` itself."""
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
    ids = ids if ids.ndim == 2 else ids[None]
    remap = getattr(adapter, "id_remap", None)     # ids the source embeds as other rows (ModelSpec.input_id_remap)
    if remap is not None:
        ids = remap.to(ids.device)[ids]
    per[SHARED_LAYER] = features(table(adapter), ids, cols, positions, kind=kind)
    return {**slots, KINDS[kind]: per}
