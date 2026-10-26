"""KvtInjectConnector: a vLLM v1 KV connector that loads a request's document prefix [0, n_ctx) from an exported
kvt cache file (``kvt_vllm.layout``) instead of prefilling it; vLLM prefills the rest of the prompt itself. Request
params (``SamplingParams.extra_args["kv_transfer_params"]``): ``kvt_kv`` (file), ``kvt_n_ctx``, ``kvt_row``. Imports
torch, safetensors and vllm only. Debug: ``kvt_dump`` (file) saves a request's own cache rows [0, kvt_dump_n) after the
step that scheduled it (the prompt must fit one step)."""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from kvt_vllm.layout import (
    KvFile,
    blocks3d,
    layer_of,
    read_index,
    read_mla,
    save_kv,
    slots_for,
    vllm_index_layers,
    write_index,
    write_mla,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

log = logging.getLogger(__name__)
INDEXER_SUFFIX = ".indexer.k_cache"
MLA_SUFFIX = ".attn"


@dataclass(frozen=True)
class Fill:
    """Write positions [start, end) of file ``path`` into a request's blocks (``block_ids[g]`` per cache group)."""

    path: str
    start: int
    end: int
    block_ids: tuple[tuple[int, ...], ...]
    row: str


@dataclass(frozen=True)
class Dump:
    """Save positions [0, n) of a request's cache rows to ``path`` after its step."""

    path: str
    n: int
    block_ids: tuple[tuple[int, ...], ...]


@dataclass
class KvtInjectMetadata(KVConnectorMetadata):
    fills: dict[str, Fill] = field(default_factory=dict)
    dumps: dict[str, Dump] = field(default_factory=dict)


def matched_tokens(params: dict[str, Any] | None, num_computed: int, num_prompt: int) -> int:
    """External tokens of a request: ``n_ctx - num_computed`` when it carries a kvt file, else 0."""
    if not params or "kvt_kv" not in params:
        return 0
    n_ctx = int(params["kvt_n_ctx"])
    if not 0 < n_ctx < num_prompt:
        raise ValueError(f"{params.get('kvt_row')}: n_ctx {n_ctx} must be in (0, prompt {num_prompt})")
    return max(0, n_ctx - num_computed)


def plan_fill(params: dict[str, Any], block_ids: tuple[list[int], ...], local: int, external: int) -> Fill:
    """The fill of a request whose ``local`` first tokens are computed and ``external`` come from its file; raises
    unless local + external == n_ctx."""
    n_ctx = int(params["kvt_n_ctx"])
    if local + external != n_ctx:
        raise ValueError(f"{params.get('kvt_row')}: local {local} + injected {external} != n_ctx {n_ctx}")
    return Fill(path=str(params["kvt_kv"]), start=local, end=n_ctx, block_ids=tuple(tuple(b) for b in block_ids),
                row=str(params.get("kvt_row", "")))


class KvtInjectConnector(KVConnectorBase_V1, SupportsHMA):
    """Scheduler: reports [num_computed, n_ctx) as externally loaded and records the blocks; worker: writes the bf16
    MLA rows [latent | k_pe] and the fp8 ue8m0 indexer keys into them before the step's forward."""

    def __init__(self, vllm_config: VllmConfig, role: KVConnectorRole, kv_cache_config: KVCacheConfig) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        par = vllm_config.parallel_config
        if par.decode_context_parallel_size != 1 or getattr(par, "prefill_context_parallel_size", 1) != 1 \
                or par.pipeline_parallel_size != 1:
            raise ValueError("KvtInjectConnector serves tensor parallelism only (no DCP / PCP / PP)")
        if vllm_config.cache_config.cache_dtype != "bfloat16":
            raise ValueError(f"KvtInjectConnector writes a bf16 MLA cache; kv_cache_dtype is "
                             f"{vllm_config.cache_config.cache_dtype!r} (pin 'bfloat16')")
        cfg = vllm_config.model_config.hf_config
        self.n_layers = int(cfg.num_hidden_layers)
        self.latent, self.rope = int(cfg.kv_lora_rank), int(cfg.qk_rope_head_dim)
        self.index_dim = int(cfg.index_head_dim)
        self.index_layers = vllm_index_layers(self.n_layers, getattr(cfg, "index_topk_freq", 1),
                                              getattr(cfg, "index_skip_topk_offset", 2),
                                              getattr(cfg, "index_topk_pattern", None))
        self.groups = [(tuple(g.layer_names), int(g.kv_cache_spec.block_size)) for g in kv_cache_config.kv_cache_groups]
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config
        self.log_path: str | None = extra.get("log")
        self._asked: dict[str, int] = {}
        self._pending: dict[str, Fill] = {}
        self._dumps: dict[str, Dump] = {}
        self._dump_now: dict[str, Dump] = {}
        self._lock = threading.Lock()
        self.kv_caches: dict[str, torch.Tensor] | None = None
        self._layers: dict[str, tuple[str, int, int]] = {}   # name -> (kind, layer, group)

    # ---------------------------------------------------------------------------------------------- scheduler
    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int, bool]:
        n = matched_tokens(request.kv_transfer_params, num_computed_tokens, request.num_prompt_tokens)
        if n:
            self._asked[request.request_id] = num_computed_tokens
        return n, False

    def update_state_after_alloc(self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int) -> None:
        p = request.kv_transfer_params
        ids = tuple([b.block_id for b in g] for g in blocks.blocks)
        if p and "kvt_dump" in p:
            self._dumps[request.request_id] = Dump(str(p["kvt_dump"]), int(p["kvt_dump_n"]),
                                                   tuple(tuple(b) for b in ids))
        if not num_external_tokens or not p or "kvt_kv" not in p:
            return
        local = self._asked.pop(request.request_id)
        fill = plan_fill(p, ids, local, num_external_tokens)
        self._pending[request.request_id] = fill
        self._log({"req": request.request_id, "row": fill.row, "local": local, "injected": num_external_tokens,
                   "n_ctx": fill.end, "prompt": request.num_prompt_tokens})

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        meta = KvtInjectMetadata(fills=dict(self._pending), dumps=dict(self._dumps))
        self._pending.clear()
        self._dumps.clear()
        return meta

    def request_finished(self, request: Request, block_ids: list[int]) -> tuple[bool, dict[str, Any] | None]:
        self._asked.pop(request.request_id, None)
        return False, None

    def request_finished_all_groups(self, request: Request, block_ids: tuple[list[int], ...]
                                    ) -> tuple[bool, dict[str, Any] | None]:
        self._asked.pop(request.request_id, None)
        return False, None

    def _log(self, rec: dict[str, Any]) -> None:
        if self.log_path:
            with self._lock, open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    # ---------------------------------------------------------------------------------------------- worker
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        group_of = {n: g for g, (names, _) in enumerate(self.groups) for n in names}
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
        self.kv_caches, self._layers = kv_caches, layers
        log.info("KvtInjectConnector: %d MLA + %d indexer caches registered", len(mla), len(index))

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        meta = self._get_connector_metadata()
        assert isinstance(meta, KvtInjectMetadata)
        for fill in meta.fills.values():
            self._fill(fill)
        self._dump_now = dict(meta.dumps)

    def _fill(self, fill: Fill) -> None:
        from vllm import _custom_ops as ops

        assert self.kv_caches is not None, "KV caches must be registered before a fill"
        f = KvFile(fill.path)
        m = f.meta
        if (m.layers, m.latent, m.rope) != (self.n_layers, self.latent, self.rope) or m.n_ctx < fill.end:
            raise ValueError(f"{fill.path}: {m} does not serve {self.n_layers} layers x [{self.latent} | {self.rope}] "
                             f"up to position {fill.end}")
        if m.index_layers != self.index_layers or (m.index_layers and m.index_dim != self.index_dim):
            raise ValueError(f"{fill.path}: indexer layers {m.index_layers} / dim {m.index_dim} != vLLM's "
                             f"{self.index_layers} / {self.index_dim}")
        slots = [slots_for(ids, bs, fill.start, fill.end) for ids, (_, bs) in zip(fill.block_ids, self.groups,
                                                                                    strict=True)]
        for name, kv in self.kv_caches.items():
            kind, layer, g = self._layers[name]
            s = slots[g].to(kv.device)
            if kind == "mla":
                lat, kpe = f.mla(layer, fill.start, fill.end)
                write_mla(blocks3d(kv, self.latent + self.rope), s, lat, kpe)
            else:
                k = f.index(layer, fill.start, fill.end).to(kv.device, torch.bfloat16).contiguous()
                cache = blocks3d(kv, self.index_dim + self.index_dim // 128 * 4)
                if os.environ.get("KVT_INDEX_WRITER") == "torch":
                    write_index(cache, s, k)
                else:
                    ops.indexer_k_quant_and_cache(k, cache, s, 128, "ue8m0")
        f.close()

    def wait_for_layer_load(self, layer_name: str) -> None:
        return None

    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor, attn_metadata: AttentionMetadata,
                      **kwargs: Any) -> None:
        return None

    def wait_for_save(self) -> None:
        """Write the debug dumps of this step (rank 0), after its forward wrote the rows."""
        dumps, self._dump_now = self._dump_now, {}
        if not dumps:
            return
        from vllm.distributed import get_tensor_model_parallel_rank

        if get_tensor_model_parallel_rank() != 0:
            return
        assert self.kv_caches is not None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        for d in dumps.values():
            slots = [slots_for(ids, bs, 0, d.n) for ids, (_, bs) in zip(d.block_ids, self.groups, strict=True)]
            lat, kpe, ix = [None] * self.n_layers, [None] * self.n_layers, {}
            for name, kv in self.kv_caches.items():
                kind, layer, g = self._layers[name]
                if kind == "mla":
                    a, b = read_mla(blocks3d(kv, self.latent + self.rope), slots[g], self.latent)
                    lat[layer], kpe[layer] = a.cpu(), b.cpu()
                else:
                    cache = blocks3d(kv, self.index_dim + self.index_dim // 128 * 4)
                    ix[layer] = read_index(cache, slots[g], self.index_dim).to(torch.bfloat16).cpu()
            index = torch.stack([ix[i] for i in self.index_layers]) if self.index_layers else None
            save_kv(d.path, torch.stack(lat), torch.stack(kpe), index, index_layers=self.index_layers,
                    extra={"dump": "vllm"})
