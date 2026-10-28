"""The ``gqa`` cache plugin (Qwen3, Hy3): kvt writes each layer's cached keys (key norm and NeoX RoPE applied, as HF and vLLM
cache them) and values as [kv heads, T, head_dim] bf16; the connector writes a TP rank's own heads into vLLM's per-layer
cache, logically [blocks, kv heads, block size, K | V], and captures a TP 1 source's rows. Imports torch and safetensors
(vllm only for the TP rank)."""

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
FORMAT = "kvt-vllm-gqa-v1"
"""Format tag of a GQA cache file (safetensors metadata ``format``)."""


@dataclass(frozen=True)
class GqaMeta:
    """A GQA cache file: positions [0, n_ctx) of ``layers`` layers, kv heads [head0, head0 + heads) x ``head_dim``."""

    n_ctx: int
    layers: int
    heads: int
    head_dim: int
    head0: int
    extra: Mapping[str, str]

    def to_meta(self) -> dict[str, str]:
        return {"format": FORMAT, "n_ctx": str(self.n_ctx), "layers": str(self.layers), "heads": str(self.heads),
                "head_dim": str(self.head_dim), "head0": str(self.head0), "extra": json.dumps(dict(self.extra))}

    @classmethod
    def from_meta(cls, m: Mapping[str, str]) -> GqaMeta:
        if m.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file (format {m.get('format')!r})")
        return cls(n_ctx=int(m["n_ctx"]), layers=int(m["layers"]), heads=int(m["heads"]),
                   head_dim=int(m["head_dim"]), head0=int(m["head0"]), extra=json.loads(m.get("extra", "{}")))


def save_gqa(path: str | Path, k: Sequence[Tensor], v: Sequence[Tensor], *, head0: int = 0,
             extra: Mapping[str, str] | None = None) -> GqaMeta:
    """Write per-layer k / v [heads, T, head_dim] atomically (tensors ``k.<layer>`` / ``v.<layer>``)."""
    from safetensors.torch import save_file

    h, t, d = (int(x) for x in k[0].shape)
    tensors: dict[str, Tensor] = {}
    for i, (ki, vi) in enumerate(zip(k, v, strict=True)):
        if tuple(ki.shape) != (h, t, d) or tuple(vi.shape) != (h, t, d):
            raise ValueError(f"layer {i}: k {tuple(ki.shape)} / v {tuple(vi.shape)} != [{h}, {t}, {d}]")
        tensors[f"k.{i}"], tensors[f"v.{i}"] = ki.contiguous(), vi.contiguous()
    meta = GqaMeta(n_ctx=t, layers=len(k), heads=h, head_dim=d, head0=head0, extra=dict(extra or {}))
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    save_file(tensors, str(tmp), metadata=meta.to_meta())
    os.replace(tmp, path)
    return meta


class GqaFile:
    """A GQA cache file, read per layer, head range and position range (memory-mapped)."""

    def __init__(self, path: str | Path) -> None:
        from safetensors import safe_open

        self.path = str(path)
        self._f = safe_open(self.path, framework="pt", device="cpu")
        self.meta = GqaMeta.from_meta(self._f.metadata() or {})

    def kv(self, layer: int, heads: slice, start: int, end: int) -> tuple[Tensor, Tensor]:
        """(k, v) [heads, end - start, head_dim] of ``layer`` (file head indices)."""
        return (self._f.get_slice(f"k.{layer}")[heads, start:end], self._f.get_slice(f"v.{layer}")[heads, start:end])

    def close(self) -> None:
        self._f = None   # type: ignore[assignment]


class Gqa:
    """The plugin (``kvt_vllm.arch.Plugin``)."""

    name = "gqa"
    kvt_kinds = ("gqa",)
    model_types = ("qwen3", "hy_v3", "hunyuan_v1_dense")
    served: Mapping[str, str] = {"kv": "bf16"}
    captured = ("k", "v")
    """Source slots ``capture`` returns (keys as cached: key norm and RoPE applied; VllmSource strips the RoPE)."""

    def save(self, path: str | Path, rows: Mapping[str, Sequence[Tensor | None]], *,
             extra: Mapping[str, str] | None = None) -> int:
        """Write kvt cache rows (``k`` / ``v`` per layer [kv heads, T, head_dim]) as a cache file; returns its bytes."""
        k, v = list(rows["k"]), list(rows["v"])
        if any(x is None for x in (*k, *v)):
            raise ValueError("a GQA cache file needs k and v rows on every layer")
        save_gqa(path, k, v, extra=extra)   # type: ignore[arg-type]
        return Path(path).stat().st_size

    def file_bytes(self, receiver: Any, n: int) -> int:
        """Tensor bytes of ``save``'s file for an ``n``-token prefix: every position of every slot."""
        return int(n) * receiver.cache.bytes_per_token()

    def cache(self, hf_config: Any, cache_dtype: str) -> GqaCache:
        return GqaCache(hf_config, cache_dtype)


class GqaCache:
    """vLLM side: one bf16 cache per attention layer, logically [blocks, local kv heads, block size, 2 * head_dim]
    (K then V); this rank holds kv heads [h0, h0 + local)."""

    def __init__(self, cfg: Any, cache_dtype: str) -> None:
        if cache_dtype != "bfloat16":
            raise ValueError(f"KvtInjectConnector writes a bf16 GQA cache; kv_cache_dtype is {cache_dtype!r} "
                             "(pin 'bfloat16')")
        self.n_layers, self.n_kv = int(cfg.num_hidden_layers), int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)
        self.layers: dict[str, tuple[int, int]] = {}   # name -> (layer, group)
        self.heads = slice(0, self.n_kv)
        self.rank, self.world = 0, 1

    def register(self, kv_caches: Mapping[str, Tensor], group_of: Mapping[str, int]) -> None:
        layers = {name: (layer_of(name), group_of[name]) for name in kv_caches}
        if sorted(i for i, _ in layers.values()) != list(range(self.n_layers)):
            raise ValueError(f"KvtInjectConnector: cache layers {sorted(i for i, _ in layers.values())} != "
                             f"0..{self.n_layers - 1}")
        self.rank, self.world = tp_rank_world()
        local = max(1, self.n_kv // self.world)
        h0 = self.rank * local if self.world <= self.n_kv else self.rank // (self.world // self.n_kv)
        for name, kv in kv_caches.items():
            if kv.dim() != 4 or kv.shape[1] != local or kv.shape[3] != 2 * self.head_dim or kv.dtype != torch.bfloat16:
                raise ValueError(f"KvtInjectConnector: {name} cache {tuple(kv.shape)} {kv.dtype} is not bf16 "
                                 f"[blocks, {local}, block_size, {2 * self.head_dim}] (TP {self.world})")
        self.layers, self.heads = layers, slice(h0, h0 + local)
        log.info("KvtInjectConnector: %d GQA caches registered, kv heads [%d, %d) of %d (TP rank %d of %d)",
                 len(layers), h0, h0 + local, self.n_kv, self.rank, self.world)

    def fill(self, kv_caches: Mapping[str, Tensor], path: str, start: int, end: int, slots: Sequence[Tensor]) -> None:
        """Positions [start, end) of file ``path`` (this rank's heads) into the slots (one tensor per cache group)."""
        f = GqaFile(path)
        m = f.meta
        if (m.layers, m.heads, m.head_dim, m.head0) != (self.n_layers, self.n_kv, self.head_dim, 0) or m.n_ctx < end:
            raise ValueError(f"{path}: {m} does not serve {self.n_layers} layers x {self.n_kv} heads x "
                             f"{self.head_dim} up to position {end}")
        for name, kv in kv_caches.items():
            layer, g = self.layers[name]
            k, v = f.kv(layer, self.heads, start, end)
            s = slots[g].to(kv.device)
            bs = kv.shape[2]
            kv[s // bs, :, s % bs] = torch.cat([k, v], dim=-1).to(kv.device, kv.dtype).transpose(0, 1)
        f.close()

    def dump(self, kv_caches: Mapping[str, Tensor], path: str, slots: Sequence[Tensor]) -> None:
        """Save this rank's heads of a request's rows at ``slots`` as a cache file (``<path>.tp<rank>`` under TP)."""
        k: list[Tensor | None] = [None] * self.n_layers
        v: list[Tensor | None] = [None] * self.n_layers
        for name, kv in kv_caches.items():
            layer, g = self.layers[name]
            s = slots[g].to(kv.device)
            bs = kv.shape[2]
            rows = kv[s // bs, :, s % bs].transpose(0, 1).cpu()   # [local heads, n, 2 * head_dim]
            k[layer], v[layer] = rows[..., :self.head_dim], rows[..., self.head_dim:]
        out = path if self.world == 1 else f"{path}.tp{self.rank}"
        save_gqa(out, k, v, head0=self.heads.start, extra={"dump": "vllm"})   # type: ignore[arg-type]

    def capture(self, kv_caches: Mapping[str, Tensor], slots: Sequence[Tensor]) -> dict[str, list[Tensor | None]]:
        """A request's rows at ``slots`` as the HF adapter's slots before the RoPE strip: ``k`` / ``v`` per layer
        [n, kv heads * head_dim] (head-major), bf16 on CPU; every kv head, so TP 1 only."""
        if self.world != 1:
            raise ValueError(f"a GQA capture needs every kv head on one rank (TP {self.world})")
        out: dict[str, list[Tensor | None]] = {"k": [None] * self.n_layers, "v": [None] * self.n_layers}
        for name, kv in kv_caches.items():
            layer, g = self.layers[name]
            s = slots[g].to(kv.device)
            rows = kv[s // kv.shape[2], :, s % kv.shape[2]].cpu()   # [n, heads, 2 * head_dim]
            out["k"][layer] = rows[..., :self.head_dim].reshape(len(s), -1)
            out["v"][layer] = rows[..., self.head_dim:].reshape(len(s), -1)
        return out
