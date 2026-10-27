"""KvtInjectConnector: a vLLM v1 KV connector that loads a request's document prefix [0, n_ctx) from an exported
kvt cache file instead of prefilling it (the model's cache layout = a ``kvt_vllm.arch`` plugin); vLLM prefills the rest
itself. Request params (``kv_transfer_params``): ``kvt_kv`` (file), ``kvt_n_ctx``, ``kvt_row``; the reply's params carry
``kvt_fills`` (local / injected / n_ctx per schedule). Debug: ``kvt_dump`` (file) saves a request's cache rows
[0, kvt_dump_n) after the step that scheduled it (the prompt must fit one step). Imports torch, safetensors, vllm."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from kvt_vllm.arch import for_model_type
from kvt_vllm.layout import slots_for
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
    """Scheduler: reports [num_computed, n_ctx) as externally loaded and records the blocks; worker: the model's cache
    plugin writes the file's rows into them before the step's forward."""

    def __init__(self, vllm_config: VllmConfig, role: KVConnectorRole, kv_cache_config: KVCacheConfig) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        par = vllm_config.parallel_config
        if par.decode_context_parallel_size != 1 or getattr(par, "prefill_context_parallel_size", 1) != 1 \
                or par.pipeline_parallel_size != 1:
            raise ValueError("KvtInjectConnector serves tensor parallelism only (no DCP / PCP / PP)")
        cfg = vllm_config.model_config.hf_config
        self.layout = for_model_type(str(cfg.model_type)).cache(cfg, str(vllm_config.cache_config.cache_dtype))
        self.groups = [(tuple(g.layer_names), int(g.kv_cache_spec.block_size)) for g in kv_cache_config.kv_cache_groups]
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config
        self.log_path: str | None = extra.get("log")
        self._asked: dict[str, int] = {}
        self._fills: dict[str, list[dict[str, int]]] = {}   # request -> its fills, returned when it finishes
        self._pending: dict[str, Fill] = {}
        self._dumps: dict[str, Dump] = {}
        self._dump_now: dict[str, Dump] = {}
        self._lock = threading.Lock()
        self.kv_caches: dict[str, torch.Tensor] | None = None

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
        self._fills.setdefault(request.request_id, []).append({"local": local, "injected": num_external_tokens,
                                                               "n_ctx": fill.end})
        self._log({"req": request.request_id, "row": fill.row, "local": local, "injected": num_external_tokens,
                   "n_ctx": fill.end, "prompt": request.num_prompt_tokens})

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        meta = KvtInjectMetadata(fills=dict(self._pending), dumps=dict(self._dumps))
        self._pending.clear()
        self._dumps.clear()
        return meta

    def request_finished(self, request: Request, block_ids: list[int]) -> tuple[bool, dict[str, Any] | None]:
        return self._finished(request)

    def request_finished_all_groups(self, request: Request, block_ids: tuple[list[int], ...]
                                    ) -> tuple[bool, dict[str, Any] | None]:
        return self._finished(request)

    def _finished(self, request: Request) -> tuple[bool, dict[str, Any] | None]:
        """Blocks are freed at once; a kvt request's reply carries its fills (``kvt_fills``)."""
        self._asked.pop(request.request_id, None)
        fills = self._fills.pop(request.request_id, None)
        return False, None if fills is None else {"kvt_fills": fills}

    def _log(self, rec: dict[str, Any]) -> None:
        if self.log_path:
            with self._lock, open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    # ---------------------------------------------------------------------------------------------- worker
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        group_of = {n: g for g, (names, _) in enumerate(self.groups) for n in names}
        self.layout.register(kv_caches, group_of)
        self.kv_caches = kv_caches

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        meta = self._get_connector_metadata()
        assert isinstance(meta, KvtInjectMetadata)
        for fill in meta.fills.values():
            self._fill(fill)
        self._dump_now = dict(meta.dumps)

    def _fill(self, fill: Fill) -> None:
        assert self.kv_caches is not None, "KV caches must be registered before a fill"
        slots = [slots_for(ids, bs, fill.start, fill.end) for ids, (_, bs) in zip(fill.block_ids, self.groups,
                                                                                    strict=True)]
        self.layout.fill(self.kv_caches, fill.path, fill.start, fill.end, slots)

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
            self.layout.dump(self.kv_caches, d.path, slots)
