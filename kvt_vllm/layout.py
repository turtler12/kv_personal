"""The exported-cache file shared by kvt (writer) and the vLLM connector (reader), the captured-rows file (connector
writer, kvt reader), and vLLM's GLM-5.3 cache layouts in plain torch: the rope reorder, slot mapping, bf16 MLA rows
[latent | k_pe] and fp8 ue8m0 indexer rows (a reference of ``ops.indexer_k_quant_and_cache``). Imports torch and
safetensors only."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

FORMAT = "kvt-vllm-kv-v1"
"""Format tag of an exported cache file (safetensors metadata ``format``)."""
ROWS_FORMAT = "kvt-vllm-rows-v1"
"""Format tag of a captured-rows file (:func:`save_rows`)."""
HIDDEN_FORMAT = "kvt-vllm-hidden-v1"
"""Format tag of a final-hidden-states file (``save_hidden``)."""
FP8_MAX = 448.0
"""Largest finite float8 e4m3fn magnitude (vLLM's indexer scale divisor; a true constant)."""
QUANT_BLOCK = 128
"""Indexer fp8 quantisation group (``DeepseekV32Indexer.quant_block_size``)."""
SCALE_FLOOR = 1e-4
"""Smallest amax the indexer quantiser divides by (``fmaxf(amax, 1e-4)`` in vLLM's kernels)."""
LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


# ------------------------------------------------------------------------------------------------- rope
def hf_to_vllm_rope(x: Tensor, rot: int) -> Tensor:
    """HF de-interleaved rotated dims ``[..., :rot]`` (``apply_rotary_pos_emb_interleave`` output) in vLLM's
    adjacent-pair order: ``v[2i] = hf[i]``, ``v[2i + 1] = hf[rot / 2 + i]``; dims >= ``rot`` unchanged."""
    if rot % 2 or rot > x.shape[-1]:
        raise ValueError(f"rot {rot} must be even and <= {x.shape[-1]}")
    h = rot // 2
    out = x.clone()
    out[..., 0:rot:2] = x[..., :h]
    out[..., 1:rot:2] = x[..., h:rot]
    return out


def vllm_to_hf_rope(x: Tensor, rot: int) -> Tensor:
    """Inverse of :func:`hf_to_vllm_rope`."""
    h = rot // 2
    out = x.clone()
    out[..., :h] = x[..., 0:rot:2]
    out[..., h:rot] = x[..., 1:rot:2]
    return out


def rope_pairs(x: Tensor, cos: Tensor, sin: Tensor, rot: int) -> Tensor:
    """vLLM's non-NeoX rotation of ``x[..., :rot]`` (pair i = dims 2i, 2i+1; ``cos`` / ``sin`` [..., rot / 2]) in
    float32, as ``fused_norm_rope`` applies it to ``k_pe`` and the interleaved indexer key."""
    x = x.float()
    out = x.clone()
    x1, x2 = x[..., 0:rot:2], x[..., 1:rot:2]
    out[..., 0:rot:2] = x1 * cos - x2 * sin
    out[..., 1:rot:2] = x2 * cos + x1 * sin
    return out


def vllm_index_layers(n_layers: int, freq: int = 1, offset: int = 2, pattern: str | None = None) -> tuple[int, ...]:
    """Layers that own an indexer in vLLM's DSA attention (``skip_topk`` rule of ``deepseek_v32/attention.py``)."""
    out = []
    for i in range(n_layers):
        if pattern is None:
            skip = max(i - offset + 1, 0) % freq != 0
        else:
            skip = i < len(pattern) and pattern[i] == "S"
        if not skip:
            out.append(i)
    return tuple(out)


def layer_of(name: str) -> int:
    """Decoder layer index of a vLLM layer name (``model.layers.7.self_attn.attn`` -> 7)."""
    m = LAYER.search(name)
    if m is None:
        raise ValueError(f"no layer index in {name!r}")
    return int(m.group(1))


def tp_rank_world() -> tuple[int, int]:
    """This vLLM worker's tensor-parallel (rank, world size); (0, 1) outside a vLLM worker."""
    try:
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

        return int(get_tensor_model_parallel_rank()), int(get_tensor_model_parallel_world_size())
    except (ImportError, AssertionError):
        return 0, 1


# ------------------------------------------------------------------------------------------------- paged cache
def slots_for(block_ids: Sequence[int], block_size: int, start: int, end: int) -> Tensor:
    """Slot ids (int64) of token positions [start, end) of a request whose blocks are ``block_ids`` (first = position
    0): ``block_ids[t // block_size] * block_size + t % block_size``."""
    if not 0 <= start <= end or -(-end // block_size) > len(block_ids):
        raise ValueError(f"positions [{start}, {end}) need {-(-end // block_size)} blocks of {block_size}, "
                         f"the request has {len(block_ids)}")
    t = torch.arange(start, end, dtype=torch.long)
    ids = torch.as_tensor(list(block_ids), dtype=torch.long)
    return ids[t // block_size] * block_size + t % block_size


def blocks3d(kv: Tensor, width: int) -> Tensor:
    """A layer's KV cache tensor as [kernel blocks, kernel block size, ``width``] (singleton head dims dropped)."""
    t = kv
    while t.dim() > 3:
        drop = next((d for d in range(1, t.dim() - 1) if t.shape[d] == 1), None)
        if drop is None:
            raise ValueError(f"cache shape {tuple(kv.shape)} is not [blocks, block_size, {width}] up to singletons")
        t = t.squeeze(drop)
    if t.dim() != 3 or t.shape[-1] != width:
        raise ValueError(f"cache shape {tuple(kv.shape)} is not [blocks, block_size, {width}]")
    return t


def write_mla(cache: Tensor, slots: Tensor, latent: Tensor, k_pe: Tensor) -> None:
    """Rows ``[latent | k_pe]`` into a bf16 MLA cache [blocks, block_size, latent + rope] at ``slots``."""
    bs = cache.shape[1]
    s = slots.to(cache.device)
    cache[s // bs, s % bs] = torch.cat([latent, k_pe], dim=-1).to(cache.device, cache.dtype)


def read_mla(cache: Tensor, slots: Tensor, latent: int) -> tuple[Tensor, Tensor]:
    """(latent, k_pe) rows of an MLA cache at ``slots``."""
    bs = cache.shape[1]
    s = slots.to(cache.device)
    rows = cache[s // bs, s % bs]
    return rows[:, :latent], rows[:, latent:]


def _block_bytes(cache: Tensor) -> Tensor:
    """The uint8 indexer cache as [blocks, bytes per block] (values of every token, then their float32 scales)."""
    if cache.dtype != torch.uint8 or cache.stride(-1) != 1 or cache.stride(1) != cache.shape[2]:
        raise ValueError("indexer cache must be uint8 with contiguous [block_size, width] blocks")
    return cache.as_strided((cache.shape[0], cache.shape[1] * cache.shape[2]), (cache.stride(0), 1))


def quantize_index(k: Tensor) -> tuple[Tensor, Tensor]:
    """(fp8 e4m3 values [n, D], float32 scales [n, D / 128]) of indexer keys with power-of-two (ue8m0) scales."""
    n, d = k.shape
    g = k.float().reshape(n, d // QUANT_BLOCK, QUANT_BLOCK)
    scale = (g.abs().amax(-1).clamp_min(SCALE_FLOOR) / FP8_MAX)
    scale = torch.exp2(torch.ceil(torch.log2(scale)))
    vals = (g / scale[..., None]).to(torch.float8_e4m3fn).reshape(n, d)
    return vals, scale


def write_index(cache: Tensor, slots: Tensor, k: Tensor) -> None:
    """Torch reference of ``ops.indexer_k_quant_and_cache(k, cache, slots, 128, "ue8m0")`` on a [blocks, block_size,
    D + D / 128 * 4] uint8 cache: token ``o`` of a block holds bytes ``[o * D, (o + 1) * D)``, its scales sit at
    ``block_size * D + o * 4 * D / 128``."""
    n, d = k.shape
    flat, bs = _block_bytes(cache), cache.shape[1]
    vals, scale = quantize_index(k.to(cache.device))
    s = slots.to(cache.device)
    blk, off = s // bs, s % bs
    cols = off[:, None] * d + torch.arange(d, device=cache.device)
    flat[blk[:, None], cols] = vals.view(torch.uint8)
    g4 = d // QUANT_BLOCK * 4
    cols = bs * d + off[:, None] * g4 + torch.arange(g4, device=cache.device)
    flat[blk[:, None], cols] = scale.contiguous().view(torch.uint8).reshape(n, g4)


def read_index(cache: Tensor, slots: Tensor, dim: int) -> Tensor:
    """Dequantised float32 indexer keys [n, dim] at ``slots`` (inverse of :func:`write_index`)."""
    flat, bs = _block_bytes(cache), cache.shape[1]
    s = slots.to(cache.device)
    blk, off = s // bs, s % bs
    cols = off[:, None] * dim + torch.arange(dim, device=cache.device)
    vals = flat[blk[:, None], cols].contiguous().view(torch.float8_e4m3fn).float()
    g4 = dim // QUANT_BLOCK * 4
    cols = bs * dim + off[:, None] * g4 + torch.arange(g4, device=cache.device)
    scale = flat[blk[:, None], cols].contiguous().view(torch.float32)
    return (vals.reshape(len(s), -1, QUANT_BLOCK) * scale[..., None]).reshape(len(s), dim)


# ------------------------------------------------------------------------------------------------- the file
@dataclass(frozen=True)
class KvMeta:
    """What an exported cache file holds: ``n_ctx`` positions [0, n_ctx) of ``layers`` MLA layers and the indexer
    keys of ``index_layers``; ``rope`` = rope dims (k_pe width, and the rotated head of every indexer key)."""

    n_ctx: int
    layers: int
    index_layers: tuple[int, ...]
    latent: int
    rope: int
    index_dim: int
    extra: Mapping[str, str]

    def to_meta(self) -> dict[str, str]:
        return {"format": FORMAT, "n_ctx": str(self.n_ctx), "layers": str(self.layers),
                "index_layers": ",".join(map(str, self.index_layers)), "latent": str(self.latent),
                "rope": str(self.rope), "index_dim": str(self.index_dim), "extra": json.dumps(dict(self.extra))}

    @classmethod
    def from_meta(cls, m: Mapping[str, str]) -> KvMeta:
        if m.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file (format {m.get('format')!r})")
        il = tuple(int(x) for x in m["index_layers"].split(",") if x)
        return cls(n_ctx=int(m["n_ctx"]), layers=int(m["layers"]), index_layers=il, latent=int(m["latent"]),
                   rope=int(m["rope"]), index_dim=int(m["index_dim"]), extra=json.loads(m.get("extra", "{}")))


def save_kv(path: str | Path, latent: Tensor, k_pe: Tensor, index: Tensor | None, *, index_layers: Sequence[int],
            extra: Mapping[str, str] | None = None) -> KvMeta:
    """Write latent [L, T, C], k_pe [L, T, r] and index [I, T, D] (vLLM order, bf16) atomically; returns the meta."""
    from safetensors.torch import save_file

    L, T, C = latent.shape
    if k_pe.shape[:2] != (L, T):
        raise ValueError(f"k_pe {tuple(k_pe.shape)} does not match latent {tuple(latent.shape)}")
    tensors = {"latent": latent.contiguous(), "k_pe": k_pe.contiguous()}
    d = 0
    if index_layers:
        if index is None or index.shape[:2] != (len(index_layers), T):
            raise ValueError(f"index must be [{len(index_layers)}, {T}, D]")
        tensors["index"] = index.contiguous()
        d = int(index.shape[-1])
    meta = KvMeta(n_ctx=T, layers=L, index_layers=tuple(index_layers), latent=C, rope=int(k_pe.shape[-1]),
                  index_dim=d, extra=dict(extra or {}))
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    save_file(tensors, str(tmp), metadata=meta.to_meta())
    os.replace(tmp, path)
    return meta


class KvFile:
    """An exported cache file, read layer by layer (memory-mapped)."""

    def __init__(self, path: str | Path) -> None:
        from safetensors import safe_open

        self.path = str(path)
        self._f = safe_open(self.path, framework="pt", device="cpu")
        self.meta = KvMeta.from_meta(self._f.metadata() or {})

    def mla(self, layer: int, start: int, end: int) -> tuple[Tensor, Tensor]:
        """(latent [n, C], k_pe [n, r]) of positions [start, end) of ``layer``."""
        return self._f.get_slice("latent")[layer, start:end], self._f.get_slice("k_pe")[layer, start:end]

    def index(self, layer: int, start: int, end: int) -> Tensor:
        """Indexer keys [n, D] of positions [start, end) of model layer ``layer`` (one of ``index_layers``)."""
        return self._f.get_slice("index")[self.meta.index_layers.index(layer), start:end]

    def close(self) -> None:
        self._f = None   # type: ignore[assignment]


# ------------------------------------------------------------------------------------------------- captured rows
def save_rows(path: str | Path, rows: Mapping[str, Sequence[Tensor | None]], *, n: int | None = None,
              extra: Mapping[str, str] | None = None) -> int:
    """Write per-slot, per-layer rows (kvt's ``cache_rows`` convention) atomically as tensors ``<slot>.<layer>``;
    returns n. Rows are [n, width]; with ``n`` given, at most n each (a cache that keeps tails / block rows)."""
    from safetensors.torch import save_file

    live = {f"{s}.{i}": x.contiguous() for s, per in rows.items() for i, x in enumerate(per) if x is not None}
    ns = {int(x.shape[0]) for x in live.values()}
    if n is None and len(ns) != 1:
        raise ValueError(f"rows must share one length, got {sorted(ns)}")
    if n is not None and max(ns, default=0) > n:
        raise ValueError(f"rows of an {n}-token prefix hold up to {max(ns)} rows")
    n = ns.pop() if n is None else int(n)
    layers = max(len(per) for per in rows.values())
    meta = {"format": ROWS_FORMAT, "n": str(n), "layers": str(layers), "slots": ",".join(rows),
            "extra": json.dumps(dict(extra or {}))}
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    save_file(live, str(tmp), metadata=meta)
    os.replace(tmp, path)
    return n


class RowsFile:
    """A captured-rows file, read slot by slot, layer by layer (memory-mapped)."""

    def __init__(self, path: str | Path) -> None:
        from safetensors import safe_open

        self.path = str(path)
        self._f = safe_open(self.path, framework="pt", device="cpu")
        m = self._f.metadata() or {}
        if m.get("format") != ROWS_FORMAT:
            raise ValueError(f"{path}: not a {ROWS_FORMAT} file (format {m.get('format')!r})")
        self.n, self.layers, self.slots = int(m["n"]), int(m["layers"]), tuple(m["slots"].split(","))
        self.extra: dict[str, str] = json.loads(m.get("extra", "{}"))
        self._keys = set(self._f.keys())

    def has(self, slot: str, layer: int) -> bool:
        return f"{slot}.{layer}" in self._keys

    def get(self, slot: str, layer: int, start: int, end: int) -> Tensor | None:
        """Rows [start, end) of ``slot`` on ``layer`` (None where the layer has no such slot)."""
        key = f"{slot}.{layer}"
        return self._f.get_slice(key)[start:end] if key in self._keys else None

    def close(self) -> None:
        self._f = None   # type: ignore[assignment]


# ------------------------------------------------------------------------------------------------- hidden states
def save_hidden(path: str | Path, hidden: Tensor, *, start: int, n: int, extra: Mapping[str, str] | None = None) -> None:
    """Write a request's final hidden states [n - start, d] (prompt positions [start, n)) atomically."""
    from safetensors.torch import save_file

    if int(hidden.shape[0]) != n - start:
        raise ValueError(f"{hidden.shape[0]} hidden rows for prompt positions [{start}, {n})")
    meta = {"format": HIDDEN_FORMAT, "start": str(start), "n": str(n), "extra": json.dumps(dict(extra or {}))}
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    save_file({"hidden": hidden.contiguous()}, str(tmp), metadata=meta)
    os.replace(tmp, path)


def load_hidden(path: str | Path) -> tuple[Tensor, dict[str, Any]]:
    """(hidden [n - start, d], {"start", "n", "extra"}) of a :func:`save_hidden` file."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        m = f.metadata() or {}
        if m.get("format") != HIDDEN_FORMAT:
            raise ValueError(f"{path}: not a {HIDDEN_FORMAT} file (format {m.get('format')!r})")
        return f.get_tensor("hidden"), {"start": int(m["start"]), "n": int(m["n"]), "extra": json.loads(m["extra"])}
