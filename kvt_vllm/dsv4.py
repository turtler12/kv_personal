"""The ``dsv4`` cache plugin (DeepSeek-V4): kvt writes ``Dsv4Adapter.cache_rows`` (RoPE'd sliding tail, block rows and
indexer keys, raw compressor kv | gate tails or none = masked); the connector writes vLLM's per-layer V4 caches:
sliding / compressed rows bf16 or fp8_ds_mla (per block: tokens' 448 fp8 + 64 bf16 dims, then their 7 ue8m0 bytes +
1 pad), indexer keys fp8 or MXFP4, compressor states fp32 [kv | gate + ape[pos % rate]] (``ape`` from the served
model); a source's rows are captured back in the same form. The cache is replicated over TP ranks (rank 0 dumps).
Imports torch and safetensors."""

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

from kvt_vllm.layout import FP8_MAX, SCALE_FLOOR, layer_of, tp_rank_world

log = logging.getLogger(__name__)
FORMAT = "kvt-vllm-dsv4-v1"
"""Format tag of a DeepSeek-V4 cache file (safetensors metadata ``format``)."""
DS_GROUP = 64
"""fp8_ds_mla: nope dims per ue8m0 exponent (``kQuantBlock`` of the insert kernel)."""
INDEX_FP8_GROUP = 128
"""fp8 indexer keys: dims per fp32 scale (``DeepseekV4Indexer.quant_block_size``)."""
MXFP4_GROUP = 32
"""MXFP4 indexer keys: dims per ue8m0 byte (``MXFP4_BLOCK_SIZE``)."""
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
"""FP4 e2m1 magnitudes of codes 0..7 (bit 3 = sign)."""
FP4_FLOOR = 6.0 * 2.0 ** -126
"""Smallest amax the MXFP4 quantiser divides by (``_quantize_mxfp4_pair``)."""
SLOTS = {"swa": ("swa", "swa_main"), "kv": ("csa", "hca"), "index": ("csa_index",), "state": ("csa_state", "hca_state"),
         "istate": ("idx_state",)}
"""File kind -> the kvt ``cache_rows`` slots it holds (one per layer)."""
STATE_KINDS = ("state", "istate")
MASKED_GATE = -1e30
"""Gate of a masked compressor-state row (a file without state rows, ``extra["states"] = "masked"``): softmax weight
exactly 0, so its kv (0) never reaches a pooled block."""
SUFFIX = (("istate", ".attn.indexer.compressor.state_cache"), ("state", ".attn.compressor.state_cache"),
          ("index", ".attn.indexer.k_cache"), ("swa", ".attn.swa_cache"), ("kv", ".attn"))
"""vLLM cache layer-name suffix -> kind (longest first)."""


# ------------------------------------------------------------------------------------------------- geometry
def text_of(cfg: Any) -> Any:
    get = getattr(cfg, "get_text_config", None)
    return get() if get is not None else cfg


def layer_rates(cfg: Any) -> tuple[int, ...]:
    """Compression rate per decoder layer (1 = sliding only) from ``compress_ratios`` (DeepSeek / vLLM config) or
    ``layer_types`` + ``compress_rates`` (transformers' ``DeepseekV4Config``)."""
    n = int(cfg.num_hidden_layers)
    if getattr(cfg, "compress_ratios", None) is not None:
        return tuple(max(1, int(r)) for r in list(cfg.compress_ratios)[:n])
    rates = {"sliding_attention": 1, **{k: int(v) for k, v in dict(cfg.compress_rates).items()}}
    return tuple(rates[str(t)] for t in list(cfg.layer_types)[:n])


def overlap(rate: int) -> bool:
    """CSA layers (rate 4) pool overlapping windows and own an indexer (vLLM's ``compress_ratio == 4`` rule)."""
    return rate == 4


def state_rows(rate: int, n: int) -> int:
    """Compressor-state positions of an ``n``-token prefix a later block close reads: the open block, and for an
    overlapping (CSA) layer the last closed one too."""
    nb = n // rate
    return n - rate * max(nb - (1 if overlap(rate) else 0), 0)


# ------------------------------------------------------------------------------------------------- the file
@dataclass(frozen=True)
class Dsv4Meta:
    """A DeepSeek-V4 cache file: per layer ``kinds`` ("s" sliding, "c" CSA, "h" HCA); rows end at the request's
    ``n_ctx`` (sliding / state tails) or are every closed block (``kv`` / ``index``)."""

    kinds: str
    extra: Mapping[str, str]

    def to_meta(self) -> dict[str, str]:
        return {"format": FORMAT, "kinds": self.kinds, "extra": json.dumps(dict(self.extra))}

    @classmethod
    def from_meta(cls, m: Mapping[str, str]) -> Dsv4Meta:
        if m.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file (format {m.get('format')!r})")
        return cls(kinds=m["kinds"], extra=json.loads(m.get("extra", "{}")))


def save_dsv4(path: str | Path, tensors: Mapping[str, Tensor], kinds: str,
              extra: Mapping[str, str] | None = None) -> Dsv4Meta:
    """Write ``<kind>.<layer>`` rows [n, width] atomically (empty ones skipped)."""
    from safetensors.torch import save_file

    meta = Dsv4Meta(kinds=kinds, extra=dict(extra or {}))
    live = {k: v.contiguous() for k, v in tensors.items() if v.shape[0]}
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    save_file(live, str(tmp), metadata=meta.to_meta())
    os.replace(tmp, path)
    return meta


class Dsv4File:
    """A DeepSeek-V4 cache file, read per kind and layer (memory-mapped)."""

    def __init__(self, path: str | Path) -> None:
        from safetensors import safe_open

        self.path = str(path)
        self._f = safe_open(self.path, framework="pt", device="cpu")
        self.meta = Dsv4Meta.from_meta(self._f.metadata() or {})
        self._keys = set(self._f.keys())

    def rows(self, kind: str, layer: int) -> int:
        key = f"{kind}.{layer}"
        return int(self._f.get_slice(key).get_shape()[0]) if key in self._keys else 0

    def get(self, kind: str, layer: int, lo: int = 0, hi: int | None = None) -> Tensor:
        """Rows [lo, hi) of ``kind`` on ``layer``."""
        key = f"{kind}.{layer}"
        if key not in self._keys:
            raise ValueError(f"{self.path}: no {kind} rows on layer {layer}")
        return self._f.get_slice(key)[lo:hi]

    def cache_rows(self) -> dict[str, list[Tensor | None]]:
        """The file as kvt's ``cache_rows`` (slot -> per layer [n, width]; absent rows of an owned slot are [0, ?])."""
        kinds = self.meta.kinds
        out: dict[str, list[Tensor | None]] = {}
        for kind, slots in SLOTS.items():
            for i, k in enumerate(kinds):
                slot = _slot_of(kind, k, slots)
                if slot is None:
                    continue
                key = f"{kind}.{i}"
                x = self._f.get_tensor(key) if key in self._keys else None
                out.setdefault(slot, [None] * len(kinds))[i] = x
        return out

    def close(self) -> None:
        self._f = None   # type: ignore[assignment]


def _slot_of(kind: str, layer_kind: str, slots: tuple[str, ...]) -> str | None:
    """The kvt slot of file ``kind`` on a layer of kind "s" / "c" / "h" (None: that layer has none)."""
    if kind == "swa":
        return slots[1] if layer_kind == "s" else slots[0]
    if layer_kind == "s" or (kind in ("index", "istate") and layer_kind != "c"):
        return None
    if kind in ("kv", "state"):
        return slots[0] if layer_kind == "c" else slots[1]
    return slots[0]


# ------------------------------------------------------------------------------------------------- quantisers
def pow2(e: Tensor) -> Tensor:
    """``2 ** e`` in float32 for integer-valued ``e``, exact, from the exponent bits (torch's ``exp2`` is a jiterated
    CUDA kernel whose nvrtc may not know the GPU: B300 sm_103 under torch cu128)."""
    e = e.to(torch.int32)

    def bits(x: Tensor) -> Tensor:
        return ((x + 127).clamp(0, 255) << 23).view(torch.float32)

    return torch.where(e < -126, bits(e + 64) * 2.0 ** -64, bits(e))     # below -126: subnormal, exact via 2^-64


def ue8m0_exponent(amax: Tensor, top: float) -> Tensor:
    """``ceil(log2(amax / top))`` in float32 (the kernels' power-of-two scale exponent)."""
    return torch.ceil(torch.log2(amax.float() / top))


def ds_quant(x: Tensor, group: int) -> tuple[Tensor, Tensor]:
    """fp8_ds_mla nope bytes: (fp8 e4m3 values as uint8 [n, d], ue8m0 exponent bytes [n, d / group]) of ``x`` [n, d]
    rounded to bf16 first."""
    n, d = x.shape
    g = x.to(torch.bfloat16).float().reshape(n, d // group, group)
    e = ue8m0_exponent(g.abs().amax(-1).clamp_min(SCALE_FLOOR), FP8_MAX)
    vals = (g * pow2(-e)[..., None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return vals.view(torch.uint8).reshape(n, d), (e + 127).clamp(0, 255).to(torch.uint8)


def ds_dequant(vals: Tensor, exps: Tensor, group: int) -> Tensor:
    """Inverse of :func:`ds_quant` in float32 [n, d]."""
    n, d = vals.shape
    v = vals.contiguous().view(torch.float8_e4m3fn).float().reshape(n, d // group, group)
    return (v * pow2(exps.float() - 127)[..., None]).reshape(n, d)


def fp8_quant(x: Tensor, group: int) -> tuple[Tensor, Tensor]:
    """fp8 indexer keys: (fp8 values as uint8 [n, d], float32 power-of-two scales [n, d / group])."""
    n, d = x.shape
    g = x.to(torch.bfloat16).float().reshape(n, d // group, group)
    scale = pow2(ue8m0_exponent(g.abs().amax(-1).clamp_min(SCALE_FLOOR), FP8_MAX))
    vals = (g / scale[..., None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return vals.view(torch.uint8).reshape(n, d), scale


def e2m1_codes(x: Tensor) -> Tensor:
    """FP4 e2m1 codes (uint8, bit 3 = sign) of float32 ``x``: round to nearest, ties to the even code, saturate at 6
    (``cvt.rn.satfinite.e2m1x2.f32``)."""
    mag = x.abs()
    mids = torch.tensor([(a + b) / 2 for a, b in zip(E2M1, E2M1[1:], strict=False)], dtype=torch.float32, device=x.device)
    code = (mag[..., None] > mids).sum(-1)
    tie = (mag[..., None] == mids).any(-1) & (code % 2 == 1)
    code = code + tie.long()
    return (code + 8 * torch.signbit(x).long()).to(torch.uint8)


def e2m1_values(codes: Tensor) -> Tensor:
    table = torch.tensor(E2M1, dtype=torch.float32, device=codes.device)
    v = table[(codes & 7).long()]
    return torch.where((codes & 8) > 0, -v, v)


def fp4_quant(x: Tensor, group: int) -> tuple[Tensor, Tensor]:
    """MXFP4 indexer keys: (packed e2m1 pairs uint8 [n, d / 2], element 2k in the low nibble; ue8m0 bytes
    [n, d / group]) of ``x`` [n, d] rounded to bf16 first."""
    n, d = x.shape
    g = x.to(torch.bfloat16).float().reshape(n, d // group, group)
    e = ue8m0_exponent(g.abs().amax(-1).clamp_min(FP4_FLOOR), 6.0).clamp(-127, 127)
    codes = e2m1_codes(g * pow2(-e)[..., None]).reshape(n, d // 2, 2)
    return codes[..., 0] | (codes[..., 1] << 4), (e + 127).to(torch.uint8)


def fp4_dequant(packed: Tensor, exps: Tensor, group: int) -> Tensor:
    n, half = packed.shape
    codes = torch.stack([packed & 15, packed >> 4], dim=-1).reshape(n, 2 * half // group, group)
    return (e2m1_values(codes) * pow2(exps.float() - 127)[..., None]).reshape(n, 2 * half)


# ------------------------------------------------------------------------------------------------- paged caches
def cells(kv: Tensor) -> Tensor:
    """A layer's cache view as [blocks, cells per block, width] (vLLM's [B, H = 1, N, C] with H dropped)."""
    t = kv.squeeze(1) if kv.dim() == 4 and kv.shape[1] == 1 else kv
    if t.dim() != 3:
        raise ValueError(f"cache shape {tuple(kv.shape)} is not [blocks, 1, cells, width]")
    return t


def block_bytes(c: Tensor) -> Tensor:
    """A uint8 cache [B, N, C] as [B, N * C] bytes per block (blocks may be padded / strided apart)."""
    if c.dtype != torch.uint8 or c.stride(-1) != 1 or c.stride(-2) != c.shape[-1]:
        raise ValueError(f"cache {tuple(c.shape)} {c.dtype} is not uint8 with dense [cells, width] blocks")
    return c.as_strided((c.shape[0], c.shape[1] * c.shape[2]), (c.stride(0), 1))


def _put(flat: Tensor, blk: Tensor, base: Tensor, width: int, data: Tensor) -> None:
    flat[blk[:, None], base[:, None] + torch.arange(width, device=flat.device)] = data.to(flat.device)


def _take(flat: Tensor, blk: Tensor, base: Tensor, width: int) -> Tensor:
    return flat[blk[:, None], base[:, None] + torch.arange(width, device=flat.device)]


def write_ds(c: Tensor, cell: Tensor, rows: Tensor, rope: int, group: int) -> None:
    """Rows [n, nope + rope] into fp8_ds_mla pages at cells ``cell``: token data [nope fp8 | rope bf16] at
    ``off * (nope + 2 rope)``, exponents [nope / group | 1 pad] after every token's data."""
    flat, N = block_bytes(c), c.shape[1]
    nope = rows.shape[1] - rope
    tok, sb = nope + 2 * rope, nope // group + 1
    s = cell.to(flat.device)
    blk, off = s // N, s % N
    vals, exps = ds_quant(rows[:, :nope], group)
    pe = rows[:, nope:].to(torch.bfloat16).contiguous().view(torch.uint8)
    _put(flat, blk, off * tok, tok, torch.cat([vals, pe], dim=1))
    _put(flat, blk, N * tok + off * sb, sb, torch.cat([exps, exps.new_zeros(len(s), 1)], dim=1))


def read_ds(c: Tensor, cell: Tensor, head: int, rope: int, group: int) -> Tensor:
    """bf16 rows [n, head] at cells ``cell`` of fp8_ds_mla pages (inverse of :func:`write_ds`)."""
    flat, N = block_bytes(c), c.shape[1]
    nope = head - rope
    tok, sb = nope + 2 * rope, nope // group + 1
    s = cell.to(flat.device)
    blk, off = s // N, s % N
    data = _take(flat, blk, off * tok, tok)
    exps = _take(flat, blk, N * tok + off * sb, sb)[:, :nope // group]
    pe = data[:, nope:].contiguous().view(torch.bfloat16)
    return torch.cat([ds_dequant(data[:, :nope], exps, group).to(torch.bfloat16), pe], dim=1)


def ds_width(head: int, rope: int, group: int) -> int:
    """Bytes per token of an fp8_ds_mla row (584 for V4)."""
    return head + rope + (head - rope) // group + 1


def write_index(c: Tensor, cell: Tensor, k: Tensor, fmt: str, group: int) -> None:
    """Indexer keys [n, d] at cells ``cell``: values of every token, then every token's scales (fp8: float32 per
    ``group`` dims; mxfp4: one ue8m0 byte per ``group``)."""
    flat, N = block_bytes(c), c.shape[1]
    d = k.shape[1]
    s = cell.to(flat.device)
    blk, off = s // N, s % N
    if fmt == "fp8":
        vals, scale = fp8_quant(k, group)
        sbytes = scale.contiguous().view(torch.uint8).reshape(len(s), -1)
    else:
        vals, sbytes = fp4_quant(k, group)
    vw, sw = vals.shape[1], sbytes.shape[1]
    if (vw + sw, d) != (c.shape[2], k.shape[1]):
        raise ValueError(f"indexer cache width {c.shape[2]} != {vw} + {sw} for {fmt} keys of {d} dims")
    _put(flat, blk, off * vw, vw, vals)
    _put(flat, blk, N * vw + off * sw, sw, sbytes)


def read_index(c: Tensor, cell: Tensor, d: int, fmt: str, group: int) -> Tensor:
    """Dequantised float32 indexer keys [n, d] (inverse of :func:`write_index`)."""
    flat, N = block_bytes(c), c.shape[1]
    s = cell.to(flat.device)
    blk, off = s // N, s % N
    vw = d if fmt == "fp8" else d // 2
    sw = c.shape[2] - vw
    vals, sb = _take(flat, blk, off * vw, vw), _take(flat, blk, N * vw + off * sw, sw)
    if fmt == "fp8":
        v = vals.contiguous().view(torch.float8_e4m3fn).float().reshape(len(s), d // group, group)
        return (v * sb.contiguous().view(torch.float32)[..., None]).reshape(len(s), d)
    return fp4_dequant(vals, sb, group)


def index_format(width: int, d: int, fp8_group: int, fp4_group: int) -> str:
    """"fp8" or "mxfp4" from an indexer cache's bytes per token."""
    if width == d + d // fp8_group * 4:
        return "fp8"
    if width == d // 2 + d // fp4_group:
        return "mxfp4"
    raise ValueError(f"indexer cache width {width} is neither fp8 ({d + d // fp8_group * 4}) nor MXFP4 "
                     f"({d // 2 + d // fp4_group}) for {d}-dim keys")


# ------------------------------------------------------------------------------------------------- the plugin
class Dsv4:
    """The plugin (``kvt_vllm.arch.Plugin``). ``served``: kvt serves a bf16 cache (FlashInfer sparse backend); the
    fp8_ds_mla layout is filled too, for servers launched with ``--kv-cache-dtype fp8_ds_mla``."""

    name = "dsv4"
    kvt_kinds = ("dsv4",)
    model_types = ("deepseek_v4",)
    served: Mapping[str, str] = {"kv": "bf16", "indexer": "fp8-ue8m0", "state": "fp32"}
    captured = ("swa", "swa_main", "csa", "csa_index", "hca", "csa_state", "idx_state", "hca_state")
    """Source slots ``capture`` returns, as the rows the cache keeps (``csa_index`` dequantised from its fp8 / MXFP4
    keys)."""
    quantised = ("csa_index",)
    """Captured slots vLLM stores below bf16 (source gates report them apart)."""
    replicated = True
    """Every TP rank holds every row (one K=V head): a server of any TP degree captures, rank 0 writes."""
    step_slots = ("swa", "swa_main")
    """Captured slots a finished request keeps only inside the window: a strided capture reads them in the prefill step
    that writes them (``Dsv4Cache.step_rows``)."""
    block_slots = ("csa", "csa_index", "hca")
    """Captured slots the cache keeps whole (every closed block)."""

    def save(self, path: str | Path, rows: Mapping[str, Sequence[Tensor | None]], *,
             extra: Mapping[str, str] | None = None) -> int:
        """Write kvt cache rows (``Dsv4Adapter.cache_rows``) as a cache file; returns its bytes. Rows without any
        state slot (a masked-state map) give a file whose state tails are filled masked."""
        n_layers = max(len(per) for per in rows.values())
        kinds = []
        for i in range(n_layers):
            has = {s for s, per in rows.items() if i < len(per) and per[i] is not None}
            kinds.append("c" if "csa" in has else "h" if "hca" in has else "s")
        masked = not any(s in rows for k in STATE_KINDS for s in SLOTS[k])
        if masked:
            extra = {**(extra or {}), "states": "masked"}
        tensors = {}
        for kind, slots in SLOTS.items():
            if masked and kind in STATE_KINDS:
                continue
            for i, k in enumerate(kinds):
                slot = _slot_of(kind, k, slots)
                x = None if slot is None or slot not in rows else rows[slot][i]
                if slot is not None and x is None:
                    raise ValueError(f"layer {i} ({k}): no {slot} rows")
                if x is not None:
                    tensors[f"{kind}.{i}"] = x
        save_dsv4(path, tensors, "".join(kinds), extra)
        return Path(path).stat().st_size

    def file_bytes(self, receiver: Any, n: int, *, states: bool = True) -> int:
        """Tensor bytes of ``save``'s file for an ``n``-token prefix: the sliding tail, every closed block and (unless
        masked: ``states`` False) the compressor-state tails of each layer (``Dsv4Adapter._stored_rows``)."""
        lay, c = receiver.lay, receiver.cache
        w = {s.name: s.width for s in c.slots}
        total = 0
        for i, t in enumerate(lay.types):
            total += min(n, lay.keep) * w["swa_main" if t == "sliding_attention" else "swa"]
            if t == "sliding_attention":
                continue
            r = lay.rate(i)
            csa = t == "compressed_sparse_attention"
            blocks = ("csa", "csa_index") if csa else ("hca",)
            tails = ("csa_state", "idx_state") if csa else ("hca_state",)
            total += (n // r) * sum(w[s] for s in blocks) + state_rows(r, n) * sum(w[s] for s in tails) * states
        return total * receiver.dtype.itemsize

    def round_trip(self, slot: str, x: Tensor) -> Tensor:
        """Rows ``x`` [..., w] of a ``quantised`` slot through the served quantiser (fp8 indexer keys), in x's dtype."""
        if slot not in self.quantised:
            raise ValueError(f"slot {slot!r} is served in bf16 or wider")
        flat = x.reshape(-1, x.shape[-1])
        vals, scale = fp8_quant(flat, INDEX_FP8_GROUP)
        v = vals.view(torch.float8_e4m3fn).float().reshape(len(flat), -1, INDEX_FP8_GROUP) * scale[..., None]
        return v.reshape(x.shape).to(x.dtype)

    def cache(self, hf_config: Any, cache_dtype: str) -> Dsv4Cache:
        return Dsv4Cache(hf_config, cache_dtype)


class Dsv4Cache:
    """vLLM side: registers every V4 cache of a worker (module docstring), fills a request's rows from a file, dumps
    them back (states without ``ape``). ``ds_group`` / ``index_group`` / ``fp4_group`` are the kernels' quantisation
    groups (tiny test geometries pass their own)."""

    def __init__(self, cfg: Any, cache_dtype: str, *, ds_group: int = DS_GROUP, index_group: int = INDEX_FP8_GROUP,
                 fp4_group: int = MXFP4_GROUP) -> None:
        if cache_dtype not in ("bfloat16", "fp8_ds_mla"):
            raise ValueError(f"KvtInjectConnector fills a bf16 or fp8_ds_mla DeepSeek-V4 cache; kv_cache_dtype is "
                             f"{cache_dtype!r}")
        t = text_of(cfg)
        self.dtype = cache_dtype
        self.rates = layer_rates(t)
        self.n_layers = len(self.rates)
        self.head, self.rope, self.index_dim = int(t.head_dim), int(t.qk_rope_head_dim), int(t.index_head_dim)
        self.window = int(t.sliding_window)
        self.ds_group, self.index_group, self.fp4_group = ds_group, index_group, fp4_group
        self.layers: dict[str, tuple[str, int, int]] = {}   # name -> (kind, layer, group)
        self.ape: dict[tuple[str, int], Tensor] = {}       # (state kind, layer) -> [rate, coff * width]
        self.index_fmt = "fp8"
        self._modules: Mapping[str, Any] | None = None
        self._block_sizes: Mapping[str, int] = {}

    # ---------------------------------------------------------------------------------------------- registration
    def bind(self, modules: Mapping[str, Any], block_sizes: Mapping[str, int]) -> None:
        """The served model's attention modules by prefix (vLLM's ``static_forward_context``: the compressors' ``ape``)
        and each cache layer's block size in tokens; before :meth:`register`."""
        self._modules, self._block_sizes = modules, block_sizes

    def kinds_of(self, layer: int) -> tuple[str, ...]:
        r = self.rates[layer]
        return ("swa",) if r == 1 else ("swa", "kv", "state", "index", "istate") if overlap(r) else \
            ("swa", "kv", "state")

    def _width(self, kind: str, layer: int) -> int | None:
        r = self.rates[layer]
        coff = 2 if overlap(r) else 1
        if kind in ("swa", "kv"):
            return self.head if self.dtype == "bfloat16" else ds_width(self.head, self.rope, self.ds_group)
        if kind == "state":
            return 2 * coff * self.head
        if kind == "istate":
            return 4 * self.index_dim
        return None

    def register(self, kv_caches: Mapping[str, Tensor], group_of: Mapping[str, int]) -> None:
        if self._modules is None:
            raise ValueError("KvtInjectConnector: bind() the model's modules before registering DeepSeek-V4 caches")
        layers: dict[str, tuple[str, int, int]] = {}
        for name in kv_caches:
            kind = next((k for k, suf in SUFFIX if name.endswith(suf)), None)
            if kind is None:
                raise ValueError(f"KvtInjectConnector: unexpected DeepSeek-V4 cache layer {name!r}")
            layers[name] = (kind, layer_of(name), group_of[name])
        have = sorted((i, k) for k, i, _ in layers.values())
        want = sorted((i, k) for i in range(self.n_layers) for k in self.kinds_of(i))
        if have != want:
            raise ValueError(f"KvtInjectConnector: caches {have} != the config's {want}")
        fmts = set()
        for name, (kind, i, _) in layers.items():
            c = cells(kv_caches[name])
            r = self.rates[i]
            if kind == "index":
                fmts.add(index_format(int(c.shape[2]), self.index_dim, self.index_group, self.fp4_group))
                ok = c.dtype == torch.uint8
            else:
                dt = {"state": torch.float32, "istate": torch.float32}.get(
                    kind, torch.bfloat16 if self.dtype == "bfloat16" else torch.uint8)
                ok = c.dtype == dt and c.shape[2] == self._width(kind, i)
            if not ok:
                raise ValueError(f"KvtInjectConnector: {name} cache {tuple(c.shape)} {c.dtype} does not hold "
                                 f"{kind} rows of a {self.dtype} DeepSeek-V4 cache")
            bs = self._block_sizes.get(name)
            per = r if kind in ("kv", "index") else 1
            if bs is None or bs % (int(c.shape[1]) * per):
                raise ValueError(f"KvtInjectConnector: {name}: block size {bs} tokens is not a multiple of "
                                 f"{c.shape[1]} cells x {per} tokens")
            if kind in ("state", "istate"):
                self.ape[(kind, i)] = self._ape(name, kind, i)
        if len(fmts) > 1:
            raise ValueError(f"KvtInjectConnector: indexer caches mix formats {sorted(fmts)}")
        self.index_fmt = fmts.pop() if fmts else "fp8"
        self.layers = layers
        log.info("KvtInjectConnector: %d DeepSeek-V4 caches registered (%s rows, %s indexer keys)", len(layers),
                 self.dtype, self.index_fmt)

    def _ape(self, name: str, kind: str, layer: int) -> Tensor:
        suffix = dict(SUFFIX)[kind]
        prefix = name[: len(name) - len(suffix)] + ".attn"
        attn = (self._modules or {}).get(prefix)
        comp = None if attn is None else (attn.indexer.compressor if kind == "istate" else attn.compressor)
        ape = None if comp is None else getattr(comp, "ape", None)
        r = self.rates[layer]
        width = self._width(kind, layer) // 2   # type: ignore[operator]
        if ape is None or tuple(ape.shape) != (r, width):
            raise ValueError(f"KvtInjectConnector: {prefix}: no compressor ape [{r}, {width}] for {kind} "
                             f"(found {None if ape is None else tuple(ape.shape)})")
        return ape.detach().float()

    # ---------------------------------------------------------------------------------------------- fill / dump
    def _need(self, kind: str, layer: int, n: int) -> int:
        r = self.rates[layer]
        if kind == "swa":
            return min(n, self.window - 1)
        return n // r if kind in ("kv", "index") else state_rows(r, n)

    def _put_rows(self, kind: str, layer: int, c: Tensor, cell: Tensor, x: Tensor, pos: Tensor) -> None:
        if kind == "index":
            write_index(c, cell, x, self.index_fmt, self.index_group if self.index_fmt == "fp8" else self.fp4_group)
        elif kind in ("state", "istate"):
            ape = self.ape[(kind, layer)].to(c.device)
            h = x.shape[1] // 2
            x = x.to(c.device).float()
            c[cell // c.shape[1], cell % c.shape[1]] = torch.cat([x[:, :h], x[:, h:] + ape[pos % ape.shape[0]]], 1)
        elif self.dtype == "bfloat16":
            c[cell // c.shape[1], cell % c.shape[1]] = x.to(c.device, torch.bfloat16)
        else:
            write_ds(c, cell, x, self.rope, self.ds_group)

    def _get_rows(self, kind: str, layer: int, c: Tensor, cell: Tensor, pos: Tensor) -> Tensor:
        if kind == "index":
            g = self.index_group if self.index_fmt == "fp8" else self.fp4_group
            return read_index(c, cell, self.index_dim, self.index_fmt, g).to(torch.bfloat16)
        if kind in ("state", "istate"):
            ape = self.ape[(kind, layer)].to(c.device)
            x = c[cell // c.shape[1], cell % c.shape[1]].float()
            h = x.shape[1] // 2
            return torch.cat([x[:, :h], x[:, h:] - ape[pos % ape.shape[0]]], 1)
        if self.dtype == "bfloat16":
            return c[cell // c.shape[1], cell % c.shape[1]].clone()
        return read_ds(c, cell, self.head, self.rope, self.ds_group)

    def _cells(self, kind: str, layer: int, slots: Tensor, start: int, positions: Tensor) -> Tensor:
        """Cell ids of ``positions`` (tokens; block ``j`` of a compressed cache = its first token ``j * rate``)."""
        s = slots[positions - start]
        return s // self.rates[layer] if kind in ("kv", "index") else s

    def fill(self, kv_caches: Mapping[str, Tensor], path: str, start: int, end: int, slots: Sequence[Tensor]) -> None:
        """Rows of file ``path`` for a request whose prefix is [0, ``end``) into the positions [start, end) the cache
        keeps (sliding / state tails, every block closed in it); ``slots`` = token slots per cache group."""
        f = Dsv4File(path)
        want = "".join("s" if r == 1 else "c" if overlap(r) else "h" for r in self.rates)
        if f.meta.kinds != want:
            raise ValueError(f"{path}: layer kinds {f.meta.kinds} != the served model's {want}")
        masked = f.meta.extra.get("states") == "masked"
        for name, kv in kv_caches.items():
            kind, i, g = self.layers[name]
            n = self._need(kind, i, end)
            if masked and kind in STATE_KINDS:
                pos = torch.arange(max(start, end - n), end)
                if len(pos):
                    c = cells(kv)
                    cell = self._cells(kind, i, slots[g].cpu(), start, pos).to(c.device)
                    h = int(c.shape[2]) // 2
                    c[cell // c.shape[1], cell % c.shape[1]] = torch.cat(
                        [c.new_zeros(len(pos), h), c.new_full((len(pos), h), MASKED_GATE)], 1)
                continue
            if f.rows(kind, i) != n:
                raise ValueError(f"{path}: layer {i} holds {f.rows(kind, i)} {kind} rows, a {end}-token prefix "
                                 f"keeps {n}")
            r = self.rates[i]
            if kind in ("kv", "index"):
                if start % r and start // r < n:
                    raise ValueError(f"{path}: layer {i}: a fill from position {start} starts inside compressed block "
                                     f"{start // r}, which closes in the injected rows (no one would write it)")
                j0 = -(-start // r)
                pos, lo = torch.arange(j0, n) * r, j0
            else:
                pos = torch.arange(max(start, end - n), end)
                lo = n - len(pos)
            if not len(pos):
                continue
            c = cells(kv)
            self._put_rows(kind, i, c, self._cells(kind, i, slots[g].cpu(), start, pos).to(c.device),
                           f.get(kind, i, lo), pos)
        f.close()

    def dump(self, kv_caches: Mapping[str, Tensor], path: str, slots: Sequence[Tensor]) -> None:
        """Save a request's rows at token ``slots`` (positions [0, n)) as a cache file: what a decode at position n
        reads, dequantised (bf16), states fp32 without ``ape`` (TP rank 0; the cache is replicated)."""
        if tp_rank_world()[0] != 0:
            return
        n = int(slots[0].shape[0])
        tensors = {}
        for name, kv in kv_caches.items():
            kind, i, g = self.layers[name]
            m = self._need(kind, i, n)
            r = self.rates[i]
            pos = torch.arange(m) * r if kind in ("kv", "index") else torch.arange(n - m, n)
            c = cells(kv)
            tensors[f"{kind}.{i}"] = self._get_rows(kind, i, c, self._cells(kind, i, slots[g].cpu(), 0, pos).to(
                c.device), pos).cpu()
        kinds = "".join("s" if r == 1 else "c" if overlap(r) else "h" for r in self.rates)
        save_dsv4(path, tensors, kinds, {"dump": "vllm"})

    def capture(self, kv_caches: Mapping[str, Tensor], slots: Sequence[Tensor],
                kinds: Sequence[str] | None = None) -> dict[str, list[Tensor | None]]:
        """A finished source request's rows at token ``slots`` (positions [0, n)) as kvt's ``cache_rows``: what
        :meth:`dump` saves (sliding tail, every closed block, dequantised indexer keys, states without ``ape``), slot ->
        per layer [m, width] on CPU (the cache is replicated: any rank's rows are whole); ``kinds``: file kinds only."""
        n = int(slots[0].shape[0])
        kinds_of = "".join("s" if r == 1 else "c" if overlap(r) else "h" for r in self.rates)
        out: dict[str, list[Tensor | None]] = {}
        for name, kv in kv_caches.items():
            kind, i, g = self.layers[name]
            slot = _slot_of(kind, kinds_of[i], SLOTS[kind])
            if slot is None or (kinds is not None and kind not in kinds):
                continue
            m = self._need(kind, i, n)
            pos = torch.arange(m) * self.rates[i] if kind in ("kv", "index") else torch.arange(n - m, n)
            c = cells(kv)
            x = self._get_rows(kind, i, c, self._cells(kind, i, slots[g].cpu(), 0, pos).to(c.device), pos)
            out.setdefault(slot, [None] * self.n_layers)[i] = x.cpu()
        return out

    def block_rows(self, kv_caches: Mapping[str, Tensor], slots: Sequence[Tensor]) -> dict[str, list[Tensor | None]]:
        """:meth:`capture` of the slots the cache keeps whole (``Dsv4.block_slots``: closed blocks, indexer keys)."""
        return self.capture(kv_caches, slots, kinds=("kv", "index"))

    def step_rows(self, kv_caches: Mapping[str, Tensor], slots: Sequence[Tensor], positions: Tensor
                  ) -> dict[str, list[Tensor | None]]:
        """Sliding rows (``swa`` / ``swa_main``, RoPE'd as stored) at ``positions`` [p] whose token slots per cache
        group are ``slots`` [p]; read right after the step that wrote them, slot -> per layer [p, width] on CPU."""
        kinds_of = "".join("s" if r == 1 else "c" if overlap(r) else "h" for r in self.rates)
        pos = torch.as_tensor(positions).long().cpu()
        out: dict[str, list[Tensor | None]] = {}
        for name, kv in kv_caches.items():
            kind, i, g = self.layers[name]
            if kind != "swa":
                continue
            c = cells(kv)
            x = self._get_rows(kind, i, c, slots[g].cpu().to(c.device), pos)
            out.setdefault(_slot_of(kind, kinds_of[i], SLOTS[kind]), [None] * self.n_layers)[i] = x.cpu()
        return out
