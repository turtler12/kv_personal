"""The ``qwen3_5`` cache plugin (Qwen3.5 / 3.8 Gated-DeltaNet hybrids): kvt writes the attention layers' cached k / v
[kv heads, T, head_dim] bf16 and each DeltaNet layer's conv state [conv dim, kernel - 1] bf16 and S [v heads, dk, dv]
float32 as of the prefix's last position; the connector writes a TP rank's share into vLLM's paged attention caches
and into the request's state block of each DeltaNet layer (conv (kernel - 1, dim) or (dim, kernel - 1), S [v heads,
dv, dk]). Imports torch and safetensors (vllm only for the TP rank and the conv layout)."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from kvt_vllm.layout import layer_of, tp_rank_world

log = logging.getLogger(__name__)
FORMAT = "kvt-vllm-gdn-v1"
"""Format tag of a Qwen3.5 cache file (safetensors metadata ``format``)."""
LINEAR, FULL = "linear_attention", "full_attention"


def text_of(cfg: Any) -> Any:
    """The text config of a (VLM) Qwen3.5 config."""
    get = getattr(cfg, "get_text_config", None)
    return get(decoder=True) if get is not None else getattr(cfg, "text_config", None) or cfg


def conv_layout() -> str:
    """vLLM's conv state layout: ``SD`` = (kernel - 1, dim) per block (vLLM's default), ``DS`` = (dim, kernel - 1)."""
    try:
        from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout

        return str(get_conv_state_layout())
    except ImportError:
        return os.environ.get("VLLM_SSM_CONV_STATE_LAYOUT") or "SD"


@dataclass(frozen=True)
class Geometry:
    """A Qwen3.5 text config's cache geometry (whole model)."""

    n_layers: int
    attn: tuple[int, ...]
    delta: tuple[int, ...]
    n_kv: int
    head_dim: int
    k_heads: int
    v_heads: int
    dk: int
    dv: int
    kernel: int

    @classmethod
    def of(cls, cfg: Any) -> Geometry:
        t = text_of(cfg)
        types = list(t.layer_types)
        if len(types) != int(t.num_hidden_layers) or set(types) - {LINEAR, FULL}:
            raise ValueError(f"qwen3_5 plugin: layer_types {sorted(set(types))} (x{len(types)})")
        return cls(n_layers=len(types), attn=tuple(i for i, x in enumerate(types) if x == FULL),
                   delta=tuple(i for i, x in enumerate(types) if x == LINEAR), n_kv=int(t.num_key_value_heads),
                   head_dim=int(t.head_dim), k_heads=int(t.linear_num_key_heads),
                   v_heads=int(t.linear_num_value_heads), dk=int(t.linear_key_head_dim),
                   dv=int(t.linear_value_head_dim), kernel=int(t.linear_conv_kernel_dim))

    @property
    def key_dim(self) -> int:
        return self.k_heads * self.dk

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.v_heads * self.dv

    def to_meta(self) -> dict[str, str]:
        return {"layers": str(self.n_layers), "attn": ",".join(map(str, self.attn)),
                "delta": ",".join(map(str, self.delta)), "kv_heads": str(self.n_kv), "head_dim": str(self.head_dim),
                "k_heads": str(self.k_heads), "v_heads": str(self.v_heads), "dk": str(self.dk), "dv": str(self.dv),
                "kernel": str(self.kernel)}

    @classmethod
    def from_meta(cls, m: Mapping[str, str]) -> Geometry:
        ints = lambda s: tuple(int(x) for x in s.split(",") if x)   # noqa: E731
        return cls(n_layers=int(m["layers"]), attn=ints(m["attn"]), delta=ints(m["delta"]), n_kv=int(m["kv_heads"]),
                   head_dim=int(m["head_dim"]), k_heads=int(m["k_heads"]), v_heads=int(m["v_heads"]),
                   dk=int(m["dk"]), dv=int(m["dv"]), kernel=int(m["kernel"]))


@dataclass(frozen=True)
class Share:
    """TP rank ``rank`` of ``world``'s share: kv heads, conv channels (q, k, v blocks each cut alike), v heads."""

    geo: Geometry
    rank: int
    world: int

    @property
    def kv_heads(self) -> slice:
        n = self.geo.n_kv
        local = max(1, n // self.world)
        h0 = self.rank * local if self.world <= n else self.rank // (self.world // n)
        return slice(h0, h0 + local)

    @property
    def v_heads(self) -> slice:
        n = self.geo.v_heads // self.world
        return slice(self.rank * n, (self.rank + 1) * n)

    @property
    def channels(self) -> Tensor:
        g, w, r = self.geo, self.world, self.rank
        kd, vd = g.key_dim // w, g.v_heads * g.dv // w
        k0, v0 = g.key_dim, 2 * g.key_dim
        return torch.cat([torch.arange(r * kd, (r + 1) * kd), torch.arange(k0 + r * kd, k0 + (r + 1) * kd),
                          torch.arange(v0 + r * vd, v0 + (r + 1) * vd)])

    def check(self) -> None:
        g, w = self.geo, self.world
        if g.k_heads % w or g.v_heads % w:
            raise ValueError(f"qwen3_5 plugin: TP {w} does not divide {g.k_heads} key / {g.v_heads} value heads")


# ------------------------------------------------------------------------------------------------- the file
def save_gdn(path: str | Path, geo: Geometry, rows: Mapping[str, Sequence[Tensor | None]], *, rank: int = 0,
             world: int = 1, extra: Mapping[str, str] | None = None) -> int:
    """Write ``rows`` (``k`` / ``v`` per attention layer, ``conv`` / ``ssm`` per DeltaNet layer; TP rank ``rank``'s
    share of ``world``) atomically; returns n_ctx."""
    from safetensors.torch import save_file

    tensors: dict[str, Tensor] = {}
    for name, layers in (("k", geo.attn), ("v", geo.attn), ("conv", geo.delta), ("ssm", geo.delta)):
        per = rows[name]
        if len(per) != geo.n_layers or any(per[i] is None for i in layers):
            raise ValueError(f"a qwen3_5 cache file needs {name} rows on layers {layers}")
        for i in layers:
            tensors[f"{name}.{i}"] = per[i].contiguous()   # type: ignore[union-attr]
    ns = {int(tensors[f"k.{i}"].shape[1]) for i in geo.attn} | {int(tensors[f"v.{i}"].shape[1]) for i in geo.attn}
    if len(ns) != 1:
        raise ValueError(f"attention rows of unequal lengths {sorted(ns)}")
    n = ns.pop()
    meta = {"format": FORMAT, "n_ctx": str(n), "rank": str(rank), "world": str(world), **geo.to_meta(),
            "extra": json.dumps(dict(extra or {}))}
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    save_file(tensors, str(tmp), metadata=meta)
    os.replace(tmp, path)
    return n


class GdnFile:
    """A qwen3_5 cache file, read per layer (memory-mapped)."""

    def __init__(self, path: str | Path) -> None:
        from safetensors import safe_open

        self.path = str(path)
        self._f = safe_open(self.path, framework="pt", device="cpu")
        m = self._f.metadata() or {}
        if m.get("format") != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} file (format {m.get('format')!r})")
        self.geo, self.n_ctx = Geometry.from_meta(m), int(m["n_ctx"])
        self.rank, self.world = int(m["rank"]), int(m["world"])
        self.extra: dict[str, str] = json.loads(m.get("extra", "{}"))

    def kv(self, layer: int, heads: slice, start: int, end: int) -> tuple[Tensor, Tensor]:
        """(k, v) [heads, end - start, head_dim] of attention ``layer`` (file head indices)."""
        return self._f.get_slice(f"k.{layer}")[heads, start:end], self._f.get_slice(f"v.{layer}")[heads, start:end]

    def conv(self, layer: int) -> Tensor:
        """[conv dim, kernel - 1] of DeltaNet ``layer`` (the file's channels)."""
        return self._f.get_tensor(f"conv.{layer}")

    def ssm(self, layer: int) -> Tensor:
        """S [v heads, dk, dv] of DeltaNet ``layer`` (the file's heads)."""
        return self._f.get_tensor(f"ssm.{layer}")

    def close(self) -> None:
        self._f = None   # type: ignore[assignment]


class Gdn:
    """The plugin (``kvt_vllm.arch.Plugin``)."""

    name = "qwen3_5"
    kvt_kinds = ("qwen3_5",)
    model_types = ("qwen3_5", "qwen3_5_text")
    served: Mapping[str, str] = {"kv": "bf16", "conv": "bf16", "ssm": "float32"}

    def save(self, path: str | Path, rows: Mapping[str, Sequence[Tensor | None]], *,
             extra: Mapping[str, str] | None = None) -> int:
        """Write kvt cache rows (``Qwen35Adapter.cache_rows``) as a cache file; returns its bytes."""
        n = len(rows["k"])
        attn = tuple(i for i in range(n) if rows["k"][i] is not None)
        delta = tuple(i for i in range(n) if rows["ssm"][i] is not None)
        k0, s0 = rows["k"][attn[0]], rows["ssm"][delta[0]]
        c0 = rows["conv"][delta[0]]
        assert k0 is not None and s0 is not None and c0 is not None
        v_heads, dk, dv = (int(x) for x in s0.shape)
        conv_dim = int(c0.shape[0])
        key_dim = (conv_dim - v_heads * dv) // 2
        geo = Geometry(n_layers=n, attn=attn, delta=delta, n_kv=int(k0.shape[0]), head_dim=int(k0.shape[2]),
                       k_heads=key_dim // dk, v_heads=v_heads, dk=dk, dv=dv, kernel=int(c0.shape[1]) + 1)
        save_gdn(path, geo, rows, extra=extra)
        return Path(path).stat().st_size

    def cache(self, hf_config: Any, cache_dtype: str) -> GdnCache:
        return GdnCache(hf_config, cache_dtype)


class GdnCache:
    """vLLM side: bf16 attention caches [blocks, local kv heads, block size, K | V] and per DeltaNet layer raw state
    pages [blocks, 1, 1, bytes] (conv then S, ``MambaBase.bind_kv_cache``); :meth:`bind` precedes :meth:`register`."""

    def __init__(self, cfg: Any, cache_dtype: str) -> None:
        if cache_dtype != "bfloat16":
            raise ValueError(f"KvtInjectConnector writes a bf16 attention cache; kv_cache_dtype is {cache_dtype!r} "
                             "(pin 'bfloat16')")
        self.geo = Geometry.of(cfg)
        self.share = Share(self.geo, 0, 1)
        self.layout = conv_layout()
        self.specs: dict[str, Any] = {}
        self.modules: Mapping[str, Any] = {}
        self.layers: dict[str, tuple[int, int]] = {}    # name -> (layer, group)
        self.states: dict[str, tuple[Tensor, Tensor]] = {}

    def bind(self, specs: Mapping[str, Any], modules: Mapping[str, Any]) -> None:
        """The DeltaNet layers' ``MambaSpec`` (state shapes / dtypes, block size, cache mode) and vLLM's layer modules
        (their bound state views are checked against this plugin's)."""
        self.specs = {n: s for n, s in specs.items() if hasattr(s, "shapes")}
        self.modules = modules

    def _state_shapes(self, w: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        g = self.geo
        conv = (g.kernel - 1, g.conv_dim // w) if self.layout == "SD" else (g.conv_dim // w, g.kernel - 1)
        return conv, (g.v_heads // w, g.dv, g.dk)

    def register(self, kv_caches: Mapping[str, Tensor], group_of: Mapping[str, int]) -> None:
        g = self.geo
        layers = {name: (layer_of(name), group_of[name]) for name in kv_caches}
        attn = sorted(i for n, (i, _) in layers.items() if n not in self.specs)
        delta = sorted(i for n, (i, _) in layers.items() if n in self.specs)
        if tuple(attn) != g.attn or tuple(delta) != g.delta:
            raise ValueError(f"KvtInjectConnector: attention caches {attn} / DeltaNet states {delta} != the config's "
                             f"{g.attn} / {g.delta} (states need bind() with their MambaSpec first)")
        rank, world = tp_rank_world()
        share = Share(g, rank, world)
        share.check()
        local = share.kv_heads.stop - share.kv_heads.start
        want = self._state_shapes(world)
        states: dict[str, tuple[Tensor, Tensor]] = {}
        for name, kv in kv_caches.items():
            if name not in self.specs:
                if kv.dim() != 4 or kv.shape[1] != local or kv.shape[3] != 2 * g.head_dim or kv.dtype != torch.bfloat16:
                    raise ValueError(f"KvtInjectConnector: {name} cache {tuple(kv.shape)} {kv.dtype} is not bf16 "
                                     f"[blocks, {local}, block_size, {2 * g.head_dim}] (TP {world})")
                continue
            spec = self.specs[name]
            shapes, dtypes = tuple(tuple(int(x) for x in s) for s in spec.shapes), tuple(spec.dtypes)
            if shapes != want or dtypes != (torch.bfloat16, torch.float32):
                raise ValueError(f"KvtInjectConnector: {name} states {shapes} {dtypes} are not conv {want[0]} bf16 + S "
                                 f"{want[1]} float32 (pin mamba_ssm_cache_dtype float32; conv layout "
                                 f"{self.layout}, TP {world})")
            if getattr(spec, "mamba_cache_mode", "none") != "none" or getattr(spec, "num_speculative_blocks", 0):
                raise ValueError(f"KvtInjectConnector: {name} needs mamba cache mode 'none' without speculative "
                                 f"blocks (prefix caching off, no MTP), got {spec.mamba_cache_mode!r} / "
                                 f"{spec.num_speculative_blocks}")
            states[name] = unpack_states(kv, shapes, dtypes)
            mod = self.modules.get(name)
            bound = getattr(mod, "kv_cache", None)
            if bound and not all(_same_view(a, b) for a, b in zip(states[name], bound, strict=False)):
                raise ValueError(f"KvtInjectConnector: {name} state views differ from the layer's bound kv_cache")
        self.layers, self.states, self.share = layers, states, share
        log.info("KvtInjectConnector: %d attention caches + %d DeltaNet states registered (conv %s), kv heads %s, "
                 "v heads %s (TP rank %d of %d)", len(attn), len(delta), self.layout, share.kv_heads, share.v_heads,
                 rank, world)

    def _block(self, name: str, slots: Sequence[Tensor]) -> int:
        """The state block of a request whose slots in this layer's group are ``slots[group]`` (its last position's)."""
        _, grp = self.layers[name]
        s = slots[grp]
        if not len(s):
            raise ValueError(f"{name}: no slots for the request's state")
        return int(s[-1]) // int(self.specs[name].block_size)

    def fill(self, kv_caches: Mapping[str, Tensor], path: str, start: int, end: int, slots: Sequence[Tensor]) -> None:
        """Attention positions [start, end) and the DeltaNet states as of ``end`` = the file's n_ctx (this rank's
        share) into the request's slots (one tensor per cache group)."""
        f = GdnFile(path)
        if f.geo != self.geo or f.world != 1 or f.n_ctx != end:
            raise ValueError(f"{path}: {f.geo} (TP {f.world}, n_ctx {f.n_ctx}) does not serve {self.geo} states as "
                             f"of position {end}")
        sh = self.share
        ch = sh.channels
        for name, kv in kv_caches.items():
            layer, g = self.layers[name]
            if name in self.states:
                conv, ssm = self.states[name]
                b = self._block(name, slots)
                c = f.conv(layer)[ch]                                   # [local dim, kernel - 1]
                conv[b] = (c.t() if self.layout == "SD" else c).to(conv.device, conv.dtype)
                ssm[b] = f.ssm(layer)[sh.v_heads].transpose(-1, -2).to(ssm.device, ssm.dtype)
                continue
            k, v = f.kv(layer, sh.kv_heads, start, end)
            s = slots[g].to(kv.device)
            bs = kv.shape[2]
            kv[s // bs, :, s % bs] = torch.cat([k, v], dim=-1).to(kv.device, kv.dtype).transpose(0, 1)
        f.close()

    def rows(self, kv_caches: Mapping[str, Tensor], slots: Sequence[Tensor]) -> dict[str, list[Tensor | None]]:
        """This rank's share of a request's rows at ``slots`` and its states, in the file's orientation, on CPU."""
        n = self.geo.n_layers
        out: dict[str, list[Tensor | None]] = {s: [None] * n for s in ("k", "v", "conv", "ssm")}
        for name, kv in kv_caches.items():
            layer, g = self.layers[name]
            if name in self.states:
                conv, ssm = self.states[name]
                b = self._block(name, slots)
                c = conv[b].cpu()
                out["conv"][layer] = (c.t() if self.layout == "SD" else c).contiguous()
                out["ssm"][layer] = ssm[b].transpose(-1, -2).cpu().contiguous()
                continue
            s = slots[g].to(kv.device)
            bs = kv.shape[2]
            r = kv[s // bs, :, s % bs].transpose(0, 1).cpu()   # [local heads, n, 2 * head_dim]
            out["k"][layer], out["v"][layer] = r[..., :self.geo.head_dim], r[..., self.geo.head_dim:]
        return out

    def dump(self, kv_caches: Mapping[str, Tensor], path: str, slots: Sequence[Tensor]) -> None:
        """Save :meth:`rows` as a cache file (``<path>.tp<rank>`` under TP: that rank's share)."""
        sh = self.share
        out = path if sh.world == 1 else f"{path}.tp{sh.rank}"
        local = Geometry(**{**self.geo.__dict__, "n_kv": sh.kv_heads.stop - sh.kv_heads.start,
                            "k_heads": self.geo.k_heads // sh.world, "v_heads": self.geo.v_heads // sh.world})
        save_gdn(out, local, self.rows(kv_caches, slots), rank=sh.rank, world=sh.world, extra={"dump": "vllm"})


def unpack_states(raw: Tensor, shapes: Sequence[Sequence[int]], dtypes: Sequence[torch.dtype]) -> tuple[Tensor, ...]:
    """Per-state views [blocks, *shape] of a raw [blocks, 1, 1, bytes] state page view (``MambaBase.bind_kv_cache``);
    a tuple of state tensors passes through."""
    if isinstance(raw, (tuple, list)):
        return tuple(raw)
    pages = raw.squeeze(2).squeeze(1)
    out, offset = [], 0
    for shape, dtype in zip(shapes, dtypes, strict=True):
        nbytes = prod(shape) * torch.empty((), dtype=dtype).element_size()
        out.append(pages[:, offset:offset + nbytes].view(dtype).view(-1, *shape))
        offset += nbytes
    if offset > pages.shape[1]:
        raise ValueError(f"state page of {pages.shape[1]} bytes holds no {offset} bytes of states")
    return tuple(out)


def _same_view(a: Tensor, b: Tensor) -> bool:
    return (a.data_ptr(), tuple(a.shape), a.stride(), a.dtype) == (b.data_ptr(), tuple(b.shape), b.stride(), b.dtype)
