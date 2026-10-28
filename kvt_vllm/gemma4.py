"""The ``gemma4`` cache plugin (Gemma-4 dense text, e.g. Gemma-4-31B): kvt writes each KV-owning layer's cached keys
(key norm + NeoX RoPE) and values (value norm; a k_eq_v layer's from its keys) as [kv heads, rows, head_dim] bf16, a
sliding layer only its last ``min(n_ctx, W - 1)`` positions; the connector writes a TP rank's heads into vLLM's
per-layer caches, logically [blocks, kv heads, block size, K | V], of every cache group (sliding and full layers differ
in heads, head_dim and block size). Imports torch and safetensors (vllm only for the TP rank)."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from kvt_vllm.layout import layer_of, tp_rank_world

log = logging.getLogger(__name__)
FORMAT = "kvt-vllm-gemma4-v1"
"""Format tag of a Gemma-4 cache file (safetensors metadata ``format``)."""
SLIDING = "sliding_attention"


@dataclass(frozen=True)
class Gemma4Meta:
    """A Gemma-4 cache file: per layer, positions [first, n_ctx) of kv heads [head0, head0 + heads)."""

    n_ctx: int
    first: tuple[int, ...]   # -1: no rows (a KV-shared layer)
    head0: tuple[int, ...]
    extra: Mapping[str, str]

    def to_meta(self) -> dict[str, str]:
        return {"format": FORMAT, "n_ctx": str(self.n_ctx), "first": json.dumps(list(self.first)),
                "head0": json.dumps(list(self.head0)), "extra": json.dumps(dict(self.extra))}

    @classmethod
    def from_meta(cls, m: Mapping[str, str]) -> Gemma4Meta:
        if m.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file (format {m.get('format')!r})")
        return cls(n_ctx=int(m["n_ctx"]), first=tuple(json.loads(m["first"])), head0=tuple(json.loads(m["head0"])),
                   extra=json.loads(m.get("extra", "{}")))


def save_gemma4(path: str | Path, k: Sequence[Tensor | None], v: Sequence[Tensor | None], *,
                n_ctx: int | None = None, head0: Sequence[int] | None = None,
                extra: Mapping[str, str] | None = None) -> Gemma4Meta:
    """Write per-layer k / v [heads, rows, head_dim] (rows = the last positions before ``n_ctx``, default the longest
    layer's) atomically as tensors ``k.<layer>`` / ``v.<layer>``."""
    from safetensors.torch import save_file

    rows = [None if x is None else int(x.shape[1]) for x in k]
    n = max(r for r in rows if r is not None) if n_ctx is None else int(n_ctx)
    tensors: dict[str, Tensor] = {}
    for i, (ki, vi) in enumerate(zip(k, v, strict=True)):
        if (ki is None) != (vi is None):
            raise ValueError(f"layer {i}: k and v rows must both be present or both absent")
        if ki is None or vi is None:
            continue
        if ki.dim() != 3 or tuple(vi.shape) != tuple(ki.shape) or ki.shape[1] > n:
            raise ValueError(f"layer {i}: k {tuple(ki.shape)} / v {tuple(vi.shape)} are not one [heads, <= {n}, "
                             "head_dim]")
        tensors[f"k.{i}"], tensors[f"v.{i}"] = ki.contiguous(), vi.contiguous()
    meta = Gemma4Meta(n_ctx=n, first=tuple(-1 if r is None else n - r for r in rows),
                      head0=tuple(head0 or (0,) * len(rows)), extra=dict(extra or {}))
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    save_file(tensors, str(tmp), metadata=meta.to_meta())
    os.replace(tmp, path)
    return meta


class Gemma4File:
    """A Gemma-4 cache file, read per layer, head range and position range (memory-mapped)."""

    def __init__(self, path: str | Path) -> None:
        from safetensors import safe_open

        self.path = str(path)
        self._f = safe_open(self.path, framework="pt", device="cpu")
        self.meta = Gemma4Meta.from_meta(self._f.metadata() or {})

    def shape(self, layer: int) -> tuple[int, ...]:
        """[heads, rows, head_dim] of ``layer``."""
        return tuple(self._f.get_slice(f"k.{layer}").get_shape())

    def kv(self, layer: int, heads: slice, start: int, end: int) -> tuple[Tensor, Tensor]:
        """(k, v) [heads, end - start, head_dim] of positions [start, end) of ``layer`` (file head indices)."""
        f = self.meta.first[layer]
        if f < 0 or not f <= start <= end <= self.meta.n_ctx:
            raise ValueError(f"{self.path}: layer {layer} holds positions [{f}, {self.meta.n_ctx}), "
                             f"[{start}, {end}) asked")
        a, b = start - f, end - f
        return self._f.get_slice(f"k.{layer}")[heads, a:b], self._f.get_slice(f"v.{layer}")[heads, a:b]

    def close(self) -> None:
        self._f = None   # type: ignore[assignment]


def text_of(cfg: Any) -> Any:
    """The decoder config of a plain or multimodal Gemma-4 config."""
    get = getattr(cfg, "get_text_config", None)
    return get(decoder=True) if get is not None else getattr(cfg, "text_config", cfg)


class Gemma4:
    """The plugin (``kvt_vllm.arch.Plugin``)."""

    name = "gemma4"
    kvt_kinds = ("gemma4",)
    model_types = ("gemma4", "gemma4_text")
    served: Mapping[str, str] = {"kv": "bf16"}

    def save(self, path: str | Path, rows: Mapping[str, Sequence[Tensor | None]], *,
             extra: Mapping[str, str] | None = None) -> int:
        """Write kvt cache rows (``k`` / ``v`` per layer [kv heads, rows, head_dim], the Gemma-4 ``cache_rows``) as a
        cache file; returns its bytes."""
        save_gemma4(path, list(rows["k"]), list(rows["v"]), extra=extra)
        return Path(path).stat().st_size

    def file_bytes(self, receiver: Any, n: int) -> int:
        """Tensor bytes of ``save``'s file for an ``n``-token prefix: bf16 K and V of every full layer's positions and
        of every sliding layer's last ``min(n, W - 1)`` (the receiver's ``slot_rows``); no ``h`` or source slots."""
        c = receiver.cache
        return sum(2 * 2 * c.slot(s).width * len(c.slot(s).layers) * int(receiver.slot_rows(s, n))
                   for s in ("k_sw", "k_g"))

    def cache(self, hf_config: Any, cache_dtype: str) -> Gemma4Cache:
        return Gemma4Cache(hf_config, cache_dtype)


class Gemma4Cache:
    """vLLM side: one bf16 cache per attention layer, logically [blocks, local kv heads, block size, 2 * head_dim]
    (K then V); a sliding layer's group frees blocks before the window, so only its last W - 1 positions are written."""

    def __init__(self, cfg: Any, cache_dtype: str) -> None:
        if cache_dtype != "bfloat16":
            raise ValueError(f"KvtInjectConnector writes a bf16 Gemma-4 cache; kv_cache_dtype is {cache_dtype!r} "
                             "(pin 'bfloat16')")
        t = text_of(cfg)
        self.n_layers = int(t.num_hidden_layers)
        if int(getattr(t, "num_kv_shared_layers", 0) or 0):
            raise ValueError("KvtInjectConnector: Gemma-4 KV-shared layers (num_kv_shared_layers > 0) are not "
                             "supported")
        if getattr(t, "enable_moe_block", False):
            raise ValueError("KvtInjectConnector: MoE Gemma-4 models are not supported")
        self.sliding = tuple(str(x) == SLIDING for x in t.layer_types)
        self.window = int(t.sliding_window)
        plc = t.per_layer_config
        self.geo = tuple((int(plc[i].num_key_value_heads), int(plc[i].head_dim)) for i in range(self.n_layers))
        self.layers: dict[str, tuple[int, int]] = {}   # name -> (layer, group)
        self.heads: dict[int, slice] = {}
        self.rank, self.world = 0, 1

    def rows_lo(self, layer: int, start: int, end: int) -> int:
        """First position of [start, end) a later query can read on ``layer`` (a sliding layer: the last W - 1)."""
        return max(start, end - (self.window - 1)) if self.sliding[layer] else start

    def register(self, kv_caches: Mapping[str, Tensor], group_of: Mapping[str, int]) -> None:
        layers = {name: (layer_of(name), group_of[name]) for name in kv_caches}
        if sorted(i for i, _ in layers.values()) != list(range(self.n_layers)):
            raise ValueError(f"KvtInjectConnector: cache layers {sorted(i for i, _ in layers.values())} != "
                             f"0..{self.n_layers - 1}")
        self.rank, self.world = tp_rank_world()
        heads = {}
        for name, kv in kv_caches.items():
            i = layers[name][0]
            n_kv, hd = self.geo[i]
            local = max(1, n_kv // self.world)
            h0 = self.rank * local if self.world <= n_kv else self.rank // (self.world // n_kv)
            if kv.dim() != 4 or kv.shape[1] != local or kv.shape[3] != 2 * hd or kv.dtype != torch.bfloat16:
                raise ValueError(f"KvtInjectConnector: {name} cache {tuple(kv.shape)} {kv.dtype} is not bf16 "
                                 f"[blocks, {local}, block_size, {2 * hd}] (TP {self.world})")
            heads[i] = slice(h0, h0 + local)
        groups = {s: sorted({g for n, (i, g) in layers.items() if self.sliding[i] == s}) for s in (True, False)}
        if set(groups[True]) & set(groups[False]):
            raise ValueError(f"KvtInjectConnector: a cache group mixes sliding and full layers {groups}")
        self.layers, self.heads = layers, heads
        log.info("KvtInjectConnector: %d Gemma-4 caches registered (sliding groups %s, full groups %s, window %d), "
                 "TP rank %d of %d", len(layers), groups[True], groups[False], self.window, self.rank, self.world)

    def fill(self, kv_caches: Mapping[str, Tensor], path: str, start: int, end: int, slots: Sequence[Tensor]) -> None:
        """Positions [start, end) of file ``path`` (this rank's heads; a sliding layer its readable tail) into the
        slots (one tensor per cache group, position ``start`` first)."""
        f = Gemma4File(path)
        m = f.meta
        if len(m.first) != self.n_layers or m.n_ctx < end or any(h != 0 for h in m.head0):
            raise ValueError(f"{path}: {m.n_ctx} positions x {len(m.first)} layers (head0 {m.head0}) do not serve "
                             f"{self.n_layers} layers up to position {end}")
        for name, kv in kv_caches.items():
            layer, g = self.layers[name]
            want = (self.geo[layer][0], self.geo[layer][1])
            if m.first[layer] < 0 or (f.shape(layer)[0], f.shape(layer)[2]) != want:
                raise ValueError(f"{path}: layer {layer} rows {f.shape(layer) if m.first[layer] >= 0 else None} are "
                                 f"not [{want[0]}, n, {want[1]}]")
            lo = self.rows_lo(layer, start, end)
            if lo >= end:
                continue
            k, v = f.kv(layer, self.heads[layer], lo, end)
            s = slots[g][lo - start:].to(kv.device)
            bs = kv.shape[2]
            kv[s // bs, :, s % bs] = torch.cat([k, v], dim=-1).to(kv.device, kv.dtype).transpose(0, 1)
        f.close()

    def dump(self, kv_caches: Mapping[str, Tensor], path: str, slots: Sequence[Tensor]) -> None:
        """Save this rank's heads of a request's rows at ``slots`` (positions [0, n); a sliding layer its last W - 1)
        as a cache file (``<path>.tp<rank>`` under TP)."""
        k: list[Tensor | None] = [None] * self.n_layers
        v: list[Tensor | None] = [None] * self.n_layers
        n = int(slots[0].shape[0])
        for name, kv in kv_caches.items():
            layer, g = self.layers[name]
            lo = self.rows_lo(layer, 0, n)
            s = slots[g][lo:].to(kv.device)
            bs = kv.shape[2]
            rows = kv[s // bs, :, s % bs].transpose(0, 1).cpu()   # [local heads, n - lo, 2 * head_dim]
            hd = self.geo[layer][1]
            k[layer], v[layer] = rows[..., :hd], rows[..., hd:]
        out = path if self.world == 1 else f"{path}.tp{self.rank}"
        save_gemma4(out, k, v, n_ctx=n, head0=[self.heads[i].start for i in range(self.n_layers)],
                    extra={"dump": "vllm"})
