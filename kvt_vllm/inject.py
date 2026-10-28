"""KvtInjectConnector: a vLLM v1 KV connector that loads a request's document prefix [0, n_ctx) from an exported
kvt cache file instead of prefilling it (the model's cache layout = a ``kvt_vllm.arch`` plugin); vLLM prefills the rest
itself. Request params (``kv_transfer_params``): ``kvt_kv`` (file), ``kvt_n_ctx``, ``kvt_row``; the reply's params carry
``kvt_fills`` (local / injected / n_ctx per schedule). Capture (TP 1): ``kvt_capture`` (file) + ``kvt_capture_n`` write
the request's rows [0, n) as kvt's ``cache_rows`` once it finished (the plugin's ``capture``; blocks held until saved,
``<file>.err`` on failure).
Debug: ``kvt_dump`` saves rows [0, kvt_dump_n) after the step that scheduled it (``kvt_dump_at = "fill"``: right after
the fill, before the forward advances recurrent states). Imports torch, safetensors, vllm."""

from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)

from kvt_vllm import code_digest, revision_of
from kvt_vllm.arch import for_model_type
from kvt_vllm.layout import save_rows, slots_for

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
    """Save positions [0, n) of a request's cache rows to ``path`` after its step (``at_fill``: after its fill)."""

    path: str
    n: int
    block_ids: tuple[tuple[int, ...], ...]
    at_fill: bool = False


@dataclass(frozen=True)
class Capture:
    """Write positions [0, n) of a finished request's rows (``block_ids[g]`` per cache group) to ``path``."""

    path: str
    n: int
    block_ids: tuple[tuple[int, ...], ...]


@dataclass
class KvtInjectMetadata(KVConnectorMetadata):
    fills: dict[str, Fill] = field(default_factory=dict)
    dumps: dict[str, Dump] = field(default_factory=dict)
    captures: dict[str, Capture] = field(default_factory=dict)


def capture_refusal(tp: int, prefix_caching: bool) -> str | None:
    """Why this server cannot capture (a TP rank holds only its heads; cached blocks are not this request's
    prefill), or None."""
    if tp != 1:
        return f"capture needs a TP 1 server, this one runs TP {tp}"
    return "capture needs prefix caching off" if prefix_caching else None


def plan_capture(params: dict[str, Any] | None, num_computed: int, block_ids: tuple[list[int], ...],
                 refusal: str | None) -> tuple[Capture | None, dict[str, Any]]:
    """(the capture of a finished request, its reply params); none when it asked none, the server refuses
    (``refusal``) or it holds fewer than ``kvt_capture_n`` computed rows (the reply says why)."""
    if not params or "kvt_capture" not in params:
        return None, {}
    path, n = str(params["kvt_capture"]), int(params["kvt_capture_n"])
    if refusal is not None:
        return None, {"kvt_capture": path, "kvt_capture_error": refusal}
    if not 0 < n <= num_computed:
        return None, {"kvt_capture": path, "kvt_capture_error": f"{num_computed} computed rows, {n} asked"}
    return Capture(path, n, tuple(tuple(b) for b in block_ids)), {"kvt_capture": path}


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
        self.refusal = capture_refusal(int(par.tensor_parallel_size),
                                       bool(getattr(vllm_config.cache_config, "enable_prefix_caching", False)))
        self.file_meta = {"capture": "vllm", "revision": revision_of(vllm_config.model_config.model),
                          "connector": code_digest()}
        cfg = vllm_config.model_config.hf_config
        cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg   # the decoder of a wrapped model
        self.layout = for_model_type(str(cfg.model_type)).cache(cfg, str(vllm_config.cache_config.cache_dtype))
        self.groups = [(tuple(g.layer_names), int(g.kv_cache_spec.block_size)) for g in kv_cache_config.kv_cache_groups]
        self.specs = {n: getattr(g.kv_cache_spec, "kv_cache_specs", {}).get(n, g.kv_cache_spec)
                      for g in kv_cache_config.kv_cache_groups for n in g.layer_names}
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config
        self.log_path: str | None = extra.get("log")
        self._asked: dict[str, int] = {}
        self._fills: dict[str, list[dict[str, int]]] = {}   # request -> its fills, returned when it finishes
        self._pending: dict[str, Fill] = {}
        self._dumps: dict[str, Dump] = {}
        self._dump_now: dict[str, Dump] = {}
        self._captures: dict[str, Capture] = {}     # scheduler: finished requests to save, for the next metadata
        self._capture_now: dict[str, Capture] = {}  # worker: this step's saves
        self._saved: set[str] = set()               # worker: saved, reported by get_finished
        self._writer: ThreadPoolExecutor | None = None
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
                                                   tuple(tuple(b) for b in ids), p.get("kvt_dump_at") == "fill")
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
        meta = KvtInjectMetadata(fills=dict(self._pending), dumps=dict(self._dumps), captures=dict(self._captures))
        self._pending.clear()
        self._dumps.clear()
        self._captures.clear()
        return meta

    def request_finished(self, request: Request, block_ids: list[int]) -> tuple[bool, dict[str, Any] | None]:
        return self._finished(request, (block_ids,))

    def request_finished_all_groups(self, request: Request, block_ids: tuple[list[int], ...]
                                    ) -> tuple[bool, dict[str, Any] | None]:
        return self._finished(request, block_ids)

    def _finished(self, request: Request, block_ids: tuple[list[int], ...]) -> tuple[bool, dict[str, Any] | None]:
        """A kvt request's reply carries its fills (``kvt_fills``); a capture holds the blocks until the workers saved
        them (``get_finished``), others free them at once."""
        self._asked.pop(request.request_id, None)
        fills = self._fills.pop(request.request_id, None)
        cap, out = plan_capture(request.kv_transfer_params, int(request.num_computed_tokens), block_ids, self.refusal)
        if cap is not None:
            self._captures[request.request_id] = cap
            self._log({"req": request.request_id, "capture": cap.path, "n": cap.n})
        if fills is not None:
            out["kvt_fills"] = fills
        return cap is not None, out or None

    def _log(self, rec: dict[str, Any]) -> None:
        if self.log_path:
            with self._lock, open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    # ---------------------------------------------------------------------------------------------- worker
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        group_of = {n: g for g, (names, _) in enumerate(self.groups) for n in names}
        bind = getattr(self.layout, "bind", None)   # plugins with non-paged layers: their specs and vLLM's modules
        if bind is not None:
            comp = getattr(self._vllm_config, "compilation_config", None)
            bind(self.specs, getattr(comp, "static_forward_context", None) or {})
        self.layout.register(kv_caches, group_of)
        self.kv_caches = kv_caches

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        meta = self._get_connector_metadata()
        assert isinstance(meta, KvtInjectMetadata)
        for fill in meta.fills.values():
            self._fill(fill)
        now = {r: d for r, d in meta.dumps.items() if d.at_fill}
        if now:
            assert self.kv_caches is not None
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            for d in now.values():
                self.layout.dump(self.kv_caches, d.path, self._slots(d.block_ids, d.n))
        self._dump_now = {r: d for r, d in meta.dumps.items() if not d.at_fill}
        self._capture_now = dict(meta.captures)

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
        """Write this step's debug dumps after its forward wrote the rows (the plugin picks the ranks) and copy each
        capture's rows to host memory for the writer thread (captures run at TP 1), then report them saved."""
        dumps, self._dump_now = self._dump_now, {}
        caps, self._capture_now = self._capture_now, {}
        if not dumps and not caps:
            return
        assert self.kv_caches is not None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        for d in dumps.values():
            self.layout.dump(self.kv_caches, d.path, self._slots(d.block_ids, d.n))
        for c in caps.values():
            self._capture(c)
        self._saved.update(caps)

    def _slots(self, block_ids: tuple[tuple[int, ...], ...], n: int) -> list[torch.Tensor]:
        return [slots_for(ids, bs, 0, n) for ids, (_, bs) in zip(block_ids, self.groups, strict=True)]

    def _capture(self, c: Capture) -> None:
        """Copy ``c``'s rows to host memory now (its blocks are freed once reported) and save them in the writer
        thread; a failure leaves ``<path>.err`` for the client."""
        assert self.kv_caches is not None
        try:
            capture = getattr(self.layout, "capture", None)
            if capture is None:
                raise NotImplementedError(f"the {type(self.layout).__name__} cache plugin does not capture rows")
            rows = capture(self.kv_caches, self._slots(c.block_ids, c.n))
        except Exception as e:  # noqa: BLE001 - the client fails on the .err file instead of waiting
            log.exception("kvt capture %s failed", c.path)
            _error(c.path, e)
            return
        if self._writer is None:
            self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-capture")
        self._writer.submit(_save_capture, c.path, rows, self.file_meta)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str] | None, set[str] | None]:
        """Captures saved (rows copied) since the last call: their blocks may be freed."""
        done, self._saved = self._saved, set()
        return done or None, None

    def shutdown(self) -> None:
        if self._writer is not None:
            self._writer.shutdown(wait=True)


def _error(path: str, e: BaseException) -> None:
    with open(path + ".err", "w") as f:
        f.write(f"{type(e).__name__}: {e}\n")


def _save_capture(path: str, rows: dict[str, list[torch.Tensor | None]], meta: dict[str, str]) -> None:
    """The captured-rows file (:func:`kvt_vllm.layout.save_rows`; ``meta`` = model revision, connector digest)."""
    try:
        save_rows(path, rows, extra=meta)
    except Exception as e:  # noqa: BLE001
        log.exception("kvt capture %s failed", path)
        _error(path, e)
