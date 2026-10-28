"""The ``mla_dsa`` cache plugin (GLM-5.3: MLA + DSA indexer) and ``mla`` (GLM-4.7-Flash: MLA alone): kvt writes bf16
latent / k_pe rows and bf16 indexer keys (rope dims in vLLM's pair order, :mod:`kvt_vllm.layout` file); the connector
writes bf16 MLA rows [latent | k_pe], quantises indexer keys to fp8 ue8m0 (``ops.indexer_k_quant_and_cache``, or its
torch reference with ``KVT_INDEX_WRITER=torch``) and captures a source request's MLA rows (``capture``). Imports torch
and safetensors (vllm only inside a fill)."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from kvt_vllm.layout import (
    KvFile,
    blocks3d,
    hf_to_vllm_rope,
    layer_of,
    read_index,
    read_mla,
    save_kv,
    tp_rank_world,
    vllm_index_layers,
    vllm_to_hf_rope,
    write_index,
    write_mla,
)

log = logging.getLogger(__name__)
INDEXER_SUFFIX = ".indexer.k_cache"
MLA_SUFFIX = ".attn"


class MlaDsa:
    """The plugin (``kvt_vllm.arch.Plugin``)."""

    name = "mla_dsa"
    kvt_kinds = ("mla_dsa",)
    model_types = ("glm_moe_dsa", "deepseek_v32")
    served: Mapping[str, str] = {"kv": "bf16", "indexer": "fp8-ue8m0"}
    captured = ("latent", "rope_k")
    """Source slots ``capture`` returns (the indexer keys stay fp8 in vLLM: never captured)."""

    def save(self, path: str | Path, rows: Mapping[str, Sequence[Tensor | None]], *,
             extra: Mapping[str, str] | None = None) -> int:
        """Write kvt cache rows (``latent`` / ``rope_k`` / ``index``, RoPE applied, HF de-interleaved rope dims) as a
        cache file; returns its bytes."""
        rope = int(next(x for x in rows["rope_k"] if x is not None).shape[-1])
        lat = torch.stack(list(rows["latent"]))   # type: ignore[arg-type]
        kpe = hf_to_vllm_rope(torch.stack(list(rows["rope_k"])), rope)   # type: ignore[arg-type]
        index = list(rows.get("index") or ())
        layers = tuple(i for i, x in enumerate(index) if x is not None)
        ix = torch.stack([hf_to_vllm_rope(index[i], rope) for i in layers]) if layers else None   # type: ignore[arg-type]
        save_kv(path, lat, kpe, ix, index_layers=layers, extra=extra)
        return Path(path).stat().st_size

    def file_bytes(self, receiver: Any, n: int) -> int:
        """Tensor bytes of ``save``'s file for an ``n``-token prefix: every position of every slot (bf16)."""
        return int(n) * receiver.cache.bytes_per_token()

    def cache(self, hf_config: Any, cache_dtype: str) -> MlaDsaCache:
        return MlaDsaCache(hf_config, cache_dtype)


class Mla(MlaDsa):
    """The ``mla`` plugin: MLA without an indexer (GLM-4.7-Flash); the ``mla_dsa`` file and cache code, no index
    layers."""

    name = "mla"
    kvt_kinds = ()
    model_types = ("glm4_moe_lite",)
    served: Mapping[str, str] = {"kv": "bf16"}

    def cache(self, hf_config: Any, cache_dtype: str) -> MlaDsaCache:
        return MlaDsaCache(hf_config, cache_dtype, indexer=False)


class MlaDsaCache:
    """vLLM side: the worker's bf16 MLA caches (``...attn``) and uint8 fp8 indexer caches (``...indexer.k_cache``;
    none with ``indexer=False``)."""

    def __init__(self, cfg: Any, cache_dtype: str, *, indexer: bool = True) -> None:
        if cache_dtype != "bfloat16":
            raise ValueError(f"KvtInjectConnector writes a bf16 MLA cache; kv_cache_dtype is {cache_dtype!r} "
                             "(pin 'bfloat16')")
        self.n_layers = int(cfg.num_hidden_layers)
        self.latent, self.rope = int(cfg.kv_lora_rank), int(cfg.qk_rope_head_dim)
        self.index_dim = int(cfg.index_head_dim) if indexer else 0
        self.index_layers = vllm_index_layers(self.n_layers, getattr(cfg, "index_topk_freq", 1),
                                              getattr(cfg, "index_skip_topk_offset", 2),
                                              getattr(cfg, "index_topk_pattern", None)) if indexer else ()
        self.layers: dict[str, tuple[str, int, int]] = {}   # name -> (kind, layer, group)

    def register(self, kv_caches: Mapping[str, Tensor], group_of: Mapping[str, int]) -> None:
        layers: dict[str, tuple[str, int, int]] = {}
        for name in kv_caches:
            kind = "index" if name.endswith(INDEXER_SUFFIX) else "mla" if name.endswith(MLA_SUFFIX) else None
            if kind is None:
                raise ValueError(f"KvtInjectConnector: unexpected KV cache layer {name!r}")
            layers[name] = (kind, layer_of(name), group_of[name])
        mla = sorted(i for k, i, _ in layers.values() if k == "mla")
        index = tuple(sorted(i for k, i, _ in layers.values() if k == "index"))
        if mla != list(range(self.n_layers)):
            raise ValueError(f"KvtInjectConnector: MLA cache layers {mla} != 0..{self.n_layers - 1}")
        if index != self.index_layers:
            raise ValueError(f"KvtInjectConnector: indexer caches on {index}, the config rule gives "
                             f"{self.index_layers}")
        self.layers = layers
        log.info("KvtInjectConnector: %d MLA + %d indexer caches registered", len(mla), len(index))

    def _index_width(self) -> int:
        return self.index_dim + self.index_dim // 128 * 4

    def fill(self, kv_caches: Mapping[str, Tensor], path: str, start: int, end: int, slots: Sequence[Tensor]) -> None:
        """Positions [start, end) of file ``path`` into the slots (one tensor per cache group)."""
        f = KvFile(path)
        m = f.meta
        if (m.layers, m.latent, m.rope) != (self.n_layers, self.latent, self.rope) or m.n_ctx < end:
            raise ValueError(f"{path}: {m} does not serve {self.n_layers} layers x [{self.latent} | {self.rope}] "
                             f"up to position {end}")
        if m.index_layers != self.index_layers or (m.index_layers and m.index_dim != self.index_dim):
            raise ValueError(f"{path}: indexer layers {m.index_layers} / dim {m.index_dim} != vLLM's "
                             f"{self.index_layers} / {self.index_dim}")
        for name, kv in kv_caches.items():
            kind, layer, g = self.layers[name]
            s = slots[g].to(kv.device)
            if kind == "mla":
                lat, kpe = f.mla(layer, start, end)
                write_mla(blocks3d(kv, self.latent + self.rope), s, lat, kpe)
            else:
                k = f.index(layer, start, end).to(kv.device, torch.bfloat16).contiguous()
                cache = blocks3d(kv, self._index_width())
                if os.environ.get("KVT_INDEX_WRITER") == "torch":
                    write_index(cache, s, k)
                else:
                    from vllm import _custom_ops as ops

                    ops.indexer_k_quant_and_cache(k, cache, s, 128, "ue8m0")
        f.close()

    def dump(self, kv_caches: Mapping[str, Tensor], path: str, slots: Sequence[Tensor]) -> None:
        """Save a request's rows at ``slots`` (one tensor per cache group) as a cache file (TP rank 0; the MLA cache
        is replicated)."""
        if tp_rank_world()[0] != 0:
            return
        lat: list[Tensor | None] = [None] * self.n_layers
        kpe: list[Tensor | None] = [None] * self.n_layers
        ix: dict[int, Tensor] = {}
        for name, kv in kv_caches.items():
            kind, layer, g = self.layers[name]
            if kind == "mla":
                a, b = read_mla(blocks3d(kv, self.latent + self.rope), slots[g], self.latent)
                lat[layer], kpe[layer] = a.cpu(), b.cpu()
            else:
                ix[layer] = read_index(blocks3d(kv, self._index_width()), slots[g], self.index_dim).to(
                    torch.bfloat16).cpu()
        index = torch.stack([ix[i] for i in self.index_layers]) if self.index_layers else None
        save_kv(path, torch.stack(lat), torch.stack(kpe), index, index_layers=self.index_layers,   # type: ignore[arg-type]
                extra={"dump": "vllm"})

    def capture(self, kv_caches: Mapping[str, Tensor], slots: Sequence[Tensor]) -> dict[str, list[Tensor | None]]:
        """A request's rows at ``slots`` (one tensor per cache group) as the HF adapter's ``cache_rows``: ``latent`` and
        ``rope_k`` (HF rope order, :func:`vllm_to_hf_rope`) per layer [n, width], bf16 on CPU; never the fp8 indexer
        keys."""
        out: dict[str, list[Tensor | None]] = {"latent": [None] * self.n_layers, "rope_k": [None] * self.n_layers}
        for name, kv in kv_caches.items():
            kind, layer, g = self.layers[name]
            if kind != "mla":
                continue
            a, b = read_mla(blocks3d(kv, self.latent + self.rope), slots[g], self.latent)
            out["latent"][layer], out["rope_k"][layer] = a.cpu(), vllm_to_hf_rope(b, self.rope).cpu()
        return out
