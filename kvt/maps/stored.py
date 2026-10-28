"""Slots on pod-local scratch for two-phase steps (source and receiver resident one at a time, ``docs/TP.md``):
:class:`SlotStore` keeps one file per item with a bitwise round trip (repeated rows stored once, rows the receiver never
reads dropped) and refuses to fill a disk it would overflow; :class:`StoredSource` stands in for the source adapter of
stage 2 and the stage-1 held-out pass, re-attaching token features from the source's embedding table."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from kvt.config.keys import h16
from kvt.maps import tokfeat
from kvt.maps.bridge import stacked
from kvt.models.base import Slots
from kvt.store import atomic

STORE_FORMAT = "kvt-slot-store-v1"
HEADROOM = 0.05
"""Share of the scratch disk a store leaves free."""
_BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _runs(x: Tensor) -> tuple[Tensor, Tensor] | None:
    """(first row of each run, run lengths) of bitwise-equal consecutive rows of ``x`` [1, n, w]; None: no repeats."""
    n = int(x.shape[1])
    if n < 2 or x.element_size() not in _BITS:
        return None
    bits = x[0].contiguous().view(_BITS[x.element_size()])
    same = (bits[1:] == bits[:-1]).all(-1)
    if not bool(same.any()):
        return None
    starts = torch.cat([torch.ones(1, dtype=torch.bool, device=x.device), ~same]).nonzero().squeeze(1)
    runs = torch.diff(torch.cat([starts, torch.tensor([n], device=x.device)]))
    return starts, runs


def encode(slots: Slots, keep: Mapping[str, int] | None = None) -> tuple[dict[str, Tensor], dict[str, object]]:
    """Tensors + layout of ``slots`` (batch 1): per slot only its last ``keep[slot]`` rows (the rest read back as
    zeros), repeated rows once."""
    tensors: dict[str, Tensor] = {}
    layout: dict[str, object] = {"layers": {s: len(per) for s, per in slots.items()}, "rows": {}}
    rows: dict[str, list[int]] = layout["rows"]   # type: ignore[assignment]
    for s, per in slots.items():
        for i, t in enumerate(per):
            if t is None:
                continue
            name = f"{s}.{i}"
            t = t.detach()
            if t.ndim != 3 or int(t.shape[0]) != 1:
                tensors[name] = t
                continue
            n = int(t.shape[1])
            k = n if keep is None or s not in keep else min(n, int(keep[s]))
            t = t[:, n - k:]
            got = _runs(t)
            if got is not None:
                tensors[f"{name}.runs"] = got[1].to(torch.int64)
                t = t[:, got[0]]
            tensors[name] = t
            rows[name] = [n, n - k]
    return tensors, layout


def decode(tensors: Mapping[str, Tensor], layout: Mapping[str, Any], device: torch.device | str) -> Slots:
    """The slots :func:`encode` stored, on ``device`` (dropped leading rows as zeros)."""
    rows = layout["rows"]
    out: Slots = {s: [None] * int(n) for s, n in layout["layers"].items()}
    for s, per in out.items():
        for i in range(len(per)):
            name = f"{s}.{i}"
            if name not in tensors:
                continue
            t = tensors[name].to(device)
            if name not in rows:
                per[i] = t
                continue
            n, lead = (int(v) for v in rows[name])
            if f"{name}.runs" in tensors:
                t = t.repeat_interleave(tensors[f"{name}.runs"].to(device), dim=1)
            if lead:
                t = torch.cat([t.new_zeros(1, lead, *t.shape[2:]), t], dim=1)
            per[i] = t
    return out


def nbytes(slots: Slots) -> int:
    return sum(t.numel() * t.element_size() for per in slots.values() for t in per if t is not None)


class SlotStore:
    """One item per file under ``root/<what>-<identity hash>``; ``header`` names exactly what the slots are (a store
    of other docs, models or strides is another directory). Writes are atomic, so an interrupted fill resumes."""

    def __init__(self, root: Path, what: str, header: Mapping[str, object]) -> None:
        self.header = {"format": STORE_FORMAT, "what": what, **header}
        self.dir = Path(root) / f"{what}-{h16(self.header)}"
        self.written = self.tokens = 0
        self.reads = self.held_bytes = 0
        self._held: dict[str, tuple[dict[str, Tensor], dict[str, Any]]] = {}

    def path(self, key: str) -> Path:
        return self.dir / f"{key}.safetensors"

    def has(self, key: str) -> bool:
        return self.path(key).is_file()

    def open(self) -> None:
        """Create the directory and its header (rank 0 / the writer)."""
        self.dir.mkdir(parents=True, exist_ok=True)
        atomic.write_json_atomic(self.dir / "header.json", self.header)

    def put(self, key: str, slots: Slots, *, tokens: int, keep: Mapping[str, int] | None = None) -> int:
        """Write item ``key`` (``tokens`` long, for sizing); returns its bytes."""
        tensors, layout = encode(slots, keep)
        atomic.save_safetensors_atomic(self.path(key), tensors, {"layout": json.dumps(layout)})
        size = self.path(key).stat().st_size
        self.written += size
        self.tokens += int(tokens)
        return size

    def get(self, key: str, device: torch.device | str = "cpu", *, hold: int = 0) -> Slots:
        """Item ``key`` on ``device``; ``hold`` > 0 keeps its stored tensors in host memory (pinned for CUDA) while all
        held items fit ``hold`` bytes, so later gets skip the disk."""
        held = self._held.get(key)
        if held is None:
            if not self.has(key):
                raise KeyError(f"slot store {self.dir}: no item {key!r} (not precomputed by the source phase)")
            tensors, meta = atomic.load_safetensors(self.path(key))
            self.reads += 1
            held = (tensors, json.loads(meta["layout"]))
            nb = sum(t.numel() * t.element_size() for t in tensors.values())
            if hold > 0 and self.held_bytes + nb <= hold:
                pin = torch.device(device).type == "cuda"
                self._held[key] = held = ({k: t.pin_memory() if pin else t for k, t in tensors.items()}, held[1])
                self.held_bytes += nb
        return decode(held[0], held[1], device)

    def item_bytes(self, key: str) -> int:
        """Bytes of item ``key`` on disk (0 when absent)."""
        return self.path(key).stat().st_size if self.has(key) else 0

    def check_room(self, tokens_left: int, what: str) -> None:
        """Refuse to go on when the bytes per token written so far, times ``tokens_left``, overflow the scratch disk."""
        if not self.tokens or tokens_left <= 0:
            return
        need = self.written / self.tokens * tokens_left
        free = shutil.disk_usage(self.dir).free
        if need > (1 - HEADROOM) * free:
            per = self.written / self.tokens / 1e3
            raise RuntimeError(f"two-phase {what}: {need / 1e9:.1f} GB more slots ({per:.1f} kB per token) do not "
                               f"fit the {free / 1e9:.1f} GB free under {self.dir} (point speed.scratch_dir at a "
                               "larger pod-local disk)")

    def clear(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


def receiver_rows(route: Mapping[str, Sequence[str]], rows: Callable[[str, int], int], total: int) -> dict[str, int]:
    """Per source slot the last rows any receiver slot it feeds reads of a ``total``-token prefix (row-wise maps:
    target row t reads source row t only)."""
    out: dict[str, int] = {}
    for tgt_slot, srcs in route.items():
        n = int(rows(tgt_slot, total))
        for s in srcs:
            out[s] = max(out.get(s, 0), n)
    return out


class _Table(nn.Module):
    def __init__(self, weight: Tensor) -> None:
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(weight, freeze=True)

    def get_input_embeddings(self) -> nn.Module:
        return self.emb


def example_key(ids: Sequence[int]) -> str:
    """Store key of a stage-2 prefix (examples sharing a prefix share its slots)."""
    return "ex-" + h16([int(t) for t in ids])


class StoredSource:
    """The source adapter in a two-phase fit: ``spec``, ``cache``, ``dtype`` and sizing of the live source it replaces;
    slots of stage-2 prefixes (:meth:`slots`) and held-out docs (:meth:`lookup`) from ``store``, on ``device``."""

    def __init__(self, spec: Any, cache: Any, store: SlotStore, *, dtype: torch.dtype, device: torch.device | str,
                 own_bytes: int, tokens: str | None, table: Tensor | None, rope: object = None,
                 can_pack: bool = False) -> None:
        self.spec, self.cache, self.store, self.dtype = spec, cache, store, dtype
        self.input_device = torch.device(device)
        self.layer_devices = (str(self.input_device),)
        self.tp, self.can_pack = None, bool(can_pack)
        self.own_bytes, self.rope_provenance = int(own_bytes), rope
        self.model = None if table is None else _Table(table.to(self.input_device))
        tokfeat.enable(self, tokens)   # type: ignore[arg-type]

    def on(self, device: torch.device | str) -> StoredSource:
        """Itself, reading slots onto ``device``."""
        self.input_device = torch.device(device)
        self.layer_devices = (str(self.input_device),)
        if self.model is not None:
            self.model.to(self.input_device)
        return self

    def stage2_token_bytes(self, role: str) -> int:
        """The live source's slot bytes per prefix token (token features are added by the caller)."""
        return self.own_bytes

    def slots(self, prefixes: Sequence[Sequence[int]], *, hold: int = 0) -> Slots:
        """Slots ``[1, sum T, w]`` of ``prefixes``, as ``bridge.source_slots`` (one) / ``packed_source_slots`` give
        them; ``hold``: :meth:`SlotStore.get`."""
        parts = [self.store.get(example_key(p), self.input_device, hold=hold) for p in prefixes]
        if len(parts) == 1:
            ids = torch.tensor([list(prefixes[0])], dtype=torch.long)
            return tokfeat.attach(stacked(parts[0]), self, ids)    # type: ignore[arg-type]
        joined = {s: [None if t is None else torch.cat([p[s][i] for p in parts], dim=1) for i, t in enumerate(per)]
                  for s, per in parts[0].items()}
        flat = torch.tensor([[t for p in prefixes for t in p]], dtype=torch.long)
        pos = torch.cat([torch.arange(len(p)) for p in prefixes])[None]
        return tokfeat.attach(stacked(joined), self, flat, positions=pos)   # type: ignore[arg-type]

    def item_bytes(self, prefix: Sequence[int]) -> int:
        """Stored bytes of a stage-2 prefix's item."""
        return self.store.item_bytes(example_key(prefix))

    def lookup(self, stride: int) -> StoredLookup:
        return StoredLookup(self, int(stride))


def doc_key(ids: Sequence[int], stride: int) -> str:
    """Store key of the held-out doc ``ids`` at ``stride`` (by content: a store outlives one doc set)."""
    return f"select-{h16([int(t) for t in ids])}-s{stride}"


def doc_pieces(store: SlotStore, ids: Sequence[int], stride: int, device: torch.device | str,
               chunk: int | None) -> Iterator[tuple[int, Slots]]:
    """(first row, slots) of the stored held-out doc ``ids`` in the pieces of ``chunk`` tokens a live
    :class:`kvt.stats.capture.Lookup` would give."""
    whole = store.get(doc_key(ids, stride), device)
    rows = next(int(t.shape[1]) for per in whole.values() for t in per if t is not None)
    per = rows if chunk is None else int(chunk) // stride
    for r in range(0, rows, per):
        yield r, {s: [None if x is None else x[:, r:r + per] for x in v] for s, v in whole.items()}


class StoredLookup:
    """:class:`kvt.stats.capture.Lookup` of a :class:`StoredSource`: held-out doc slots in the pieces the live source
    would give."""

    def __init__(self, src: StoredSource, stride: int) -> None:
        self.adapter, self.stride = src, stride

    def pieces(self, ids: Sequence[int], chunk: int | None = None) -> Iterator[Slots]:
        t = torch.tensor([list(ids)], dtype=torch.long)
        for r, piece in doc_pieces(self.adapter.store, ids, self.stride, self.adapter.input_device, chunk):
            yield tokfeat.attach(piece, self.adapter, t, start=r * self.stride,  # type: ignore[arg-type]
                                 stride=self.stride)


class StoredTargets:
    """A receiver's :class:`kvt.stats.capture.Lookup` for the held-out pass: stored docs from ``store``, the others
    prefilled live."""

    def __init__(self, live: Any, store: SlotStore | None) -> None:
        self.live, self.store, self.stride = live, store, int(live.stride)

    def stored(self, ids: Sequence[int]) -> bool:
        """Whether ``ids``'s targets come from the store (rank 0's view under TP)."""
        from kvt.train.parallel import agree

        return bool(agree(self.store is not None and self.store.has(doc_key(ids, self.stride))))

    def pieces(self, ids: Sequence[int], chunk: int | None = None) -> Iterator[Slots]:
        if not self.stored(ids):
            yield from self.live.pieces(ids, chunk)
            return
        assert self.store is not None
        for _, piece in doc_pieces(self.store, ids, self.stride, self.live.adapter.input_device, chunk):
            yield piece
