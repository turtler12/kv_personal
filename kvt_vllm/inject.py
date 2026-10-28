"""KvtInjectConnector: a vLLM v1 KV connector that loads a request's document prefix [0, n_ctx) from an exported
kvt cache file instead of prefilling it (the model's cache layout = a ``kvt_vllm.arch`` plugin); vLLM prefills the rest
itself. Request params (``kv_transfer_params``): ``kvt_kv`` (file), ``kvt_n_ctx``, ``kvt_row``; the reply's params carry
``kvt_fills``. Capture (TP 1, any TP for a ``replicated`` plugin): ``kvt_capture`` + ``kvt_capture_n`` write the finished
request's rows [0, n) as ``cache_rows`` (``<file>.err`` on failure); with ``kvt_capture_at`` (positions) the plugin's
``step_slots`` hold those positions only, read in each prefill step. ``kvt_hidden`` + ``kvt_hidden_start``: final hidden
states of prompt positions [start, n) (a worker patch, ``install_hidden_hook``). Debug: ``kvt_dump``."""

from __future__ import annotations

import bisect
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
from kvt_vllm.layout import save_hidden, save_rows, slots_for, tp_rank_world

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


@dataclass(frozen=True)
class Capture:
    """Write positions [0, n) of a finished request's rows (``block_ids[g]`` per cache group) to ``path``; ``at`` > 0:
    a strided capture whose ``step_slots`` rows the steps read at ``at`` positions."""

    path: str
    n: int
    block_ids: tuple[tuple[int, ...], ...]
    at: int = 0


@dataclass(frozen=True)
class StepRead:
    """Read a strided capture's ``step_slots`` rows at ``at`` (positions this step computes; ``slots[g]`` per group)."""

    at: tuple[int, ...]
    slots: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Hidden:
    """Save a request's final hidden states at prompt positions [start, n) to ``path``."""

    path: str
    start: int
    n: int


@dataclass
class KvtInjectMetadata(KVConnectorMetadata):
    fills: dict[str, Fill] = field(default_factory=dict)
    dumps: dict[str, Dump] = field(default_factory=dict)
    captures: dict[str, Capture] = field(default_factory=dict)
    steps: dict[str, StepRead] = field(default_factory=dict)
    hiddens: dict[str, Hidden] = field(default_factory=dict)
    drops: set[str] = field(default_factory=set)


def capture_refusal(tp: int, prefix_caching: bool, replicated: bool = False) -> str | None:
    """Why this server cannot capture (a TP rank holds only its heads unless the plugin's cache is ``replicated``;
    cached blocks are not this request's prefill), or None."""
    if tp != 1 and not replicated:
        return f"capture needs a TP 1 server, this one runs TP {tp}"
    return "capture needs prefix caching off" if prefix_caching else None


def capture_positions(params: dict[str, Any]) -> tuple[int, ...]:
    """``kvt_capture_at`` of a strided capture: increasing positions in [0, ``kvt_capture_n``); else a ValueError."""
    at, n = tuple(int(p) for p in params["kvt_capture_at"]), int(params["kvt_capture_n"])
    if not at or at[0] < 0 or at[-1] >= n or any(b <= a for a, b in zip(at, at[1:], strict=False)):
        raise ValueError(f"kvt_capture_at must be increasing positions in [0, {n}), got {len(at)} from "
                         f"{at[:3]}...")
    return at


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
    try:
        at = len(capture_positions(params)) if "kvt_capture_at" in params else 0
    except ValueError as e:
        return None, {"kvt_capture": path, "kvt_capture_error": str(e)}
    return Capture(path, n, tuple(tuple(b) for b in block_ids), at), {"kvt_capture": path}


def step_read(at: tuple[int, ...], computed: int, scheduled: int, tables: list[list[int]],
              block_sizes: list[int]) -> StepRead | None:
    """The :class:`StepRead` of positions ``at`` in [computed, computed + scheduled) (block ids ``tables[g]`` per
    group), None when the step computes none of them."""
    lo, hi = bisect.bisect_left(at, computed), bisect.bisect_left(at, computed + scheduled)
    if lo == hi:
        return None
    pos = at[lo:hi]
    return StepRead(pos, tuple(tuple(ids[p // bs] * bs + p % bs for p in pos)
                               for ids, bs in zip(tables, block_sizes, strict=True)))


def join_steps(parts: list[tuple[tuple[int, ...], dict[str, list[torch.Tensor | None]]]], count: int
               ) -> dict[str, list[torch.Tensor | None]]:
    """The steps' rows (``(positions, slot -> per layer [p, w])`` each, a recomputed position's last read kept) as
    slot -> per layer [count, w] in position order; a ValueError unless they hold ``count`` positions."""
    last: dict[int, int] = {}     # position -> row of the concatenated reads
    flat = 0
    for pos, _rows in parts:
        for j, q in enumerate(pos):
            last[q] = flat + j
        flat += len(pos)
    if len(last) != count:
        raise ValueError(f"the prefill steps read {len(last)} of the {count} capture positions")
    idx = torch.tensor([last[q] for q in sorted(last)], dtype=torch.long)
    out: dict[str, list[torch.Tensor | None]] = {}
    for slot, per in (parts[0][1] if parts else {}).items():
        out[slot] = [None if x is None else torch.cat([r[slot][i] for _pos, r in parts])[idx]
                     for i, x in enumerate(per)]
    return out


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
        self.file_meta = {"capture": "vllm", "revision": revision_of(vllm_config.model_config.model),
                          "connector": code_digest()}
        cfg = vllm_config.model_config.hf_config
        cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg   # the decoder of a wrapped model
        plugin = for_model_type(str(cfg.model_type))
        self.refusal = capture_refusal(int(par.tensor_parallel_size),
                                       bool(getattr(vllm_config.cache_config, "enable_prefix_caching", False)),
                                       bool(getattr(plugin, "replicated", False)))
        self.layout = plugin.cache(cfg, str(vllm_config.cache_config.cache_dtype))
        self.groups = [(tuple(g.layer_names), int(g.kv_cache_spec.block_size)) for g in kv_cache_config.kv_cache_groups]
        self.modules = getattr(getattr(vllm_config, "compilation_config", None), "static_forward_context", None) or {}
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
        self._strided: dict[str, tuple[tuple[int, ...], list[list[int]]]] = {}   # scheduler: positions, block tables
        self._fresh: set[str] = set()               # scheduler: tables set from this step's allocation
        self._hidden_new: dict[str, Hidden] = {}    # scheduler: for the next metadata
        self._drops: set[str] = set()               # scheduler: finished strided / hidden requests
        self._bad: dict[str, str] = {}              # scheduler: a strided capture's bad positions
        self._step_now: dict[str, StepRead] = {}    # worker: this step's reads
        self._stepped: dict[str, list[tuple[tuple[int, ...], dict[str, list[torch.Tensor | None]]]]] = {}
        self.hidden: dict[str, tuple[Hidden, dict[int, torch.Tensor]]] = {}   # worker: requests, rows per chunk start
        self._writer: ThreadPoolExecutor | None = None
        self._lock = threading.Lock()
        self.kv_caches: dict[str, torch.Tensor] | None = None
        if role == KVConnectorRole.WORKER:
            install_hidden_hook(self)

    # ---------------------------------------------------------------------------------------------- scheduler
    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int, bool]:
        n = matched_tokens(request.kv_transfer_params, num_computed_tokens, request.num_prompt_tokens)
        if n:
            self._asked[request.request_id] = num_computed_tokens
        return n, False

    def update_state_after_alloc(self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int) -> None:
        p = request.kv_transfer_params
        ids = tuple([b.block_id for b in g] for g in blocks.blocks)
        if p and "kvt_hidden" in p:
            self._hidden_new[request.request_id] = Hidden(str(p["kvt_hidden"]), int(p.get("kvt_hidden_start", 0)),
                                                          int(request.num_prompt_tokens))
        if p and "kvt_capture_at" in p and self.refusal is None:
            try:
                self._strided[request.request_id] = (capture_positions(p), [list(g) for g in ids])
                self._fresh.add(request.request_id)
            except ValueError as e:
                self._bad[request.request_id] = str(e)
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
        meta = KvtInjectMetadata(fills=dict(self._pending), dumps=dict(self._dumps), captures=dict(self._captures),
                                 steps=self._step_reads(scheduler_output), hiddens=dict(self._hidden_new),
                                 drops=set(self._drops))
        for d in (self._pending, self._dumps, self._captures, self._hidden_new, self._drops):
            d.clear()
        return meta

    def _step_reads(self, out: SchedulerOutput | None) -> dict[str, StepRead]:
        """This step's reads of every strided capture it prefills (block tables follow the scheduled requests)."""
        reads: dict[str, StepRead] = {}
        if out is None or not self._strided:
            self._fresh.clear()
            return reads
        computed = {r.req_id: int(r.num_computed_tokens) for r in out.scheduled_new_reqs}
        cached = out.scheduled_cached_reqs
        resumed = set(getattr(cached, "resumed_req_ids", ()) or ())
        for k, rid in enumerate(cached.req_ids):
            computed[rid] = int(cached.num_computed_tokens[k])
            st, new = self._strided.get(rid), cached.new_block_ids[k]
            if st is None or rid in self._fresh or new is None:
                continue
            if rid in resumed:
                st[1][:] = [list(g) for g in new]
            else:
                for g, b in enumerate(new):
                    st[1][g].extend(b)
        bs = [b for _, b in self.groups]
        for rid, (at, tables) in list(self._strided.items()):
            n = int(out.num_scheduled_tokens.get(rid, 0))
            if not n or rid not in computed:
                continue
            try:
                r = step_read(at, computed[rid], n, tables, bs)
            except IndexError:           # never expected: fail this capture, not the engine
                self._bad[rid] = f"no block for positions [{computed[rid]}, {computed[rid] + n})"
                del self._strided[rid]
                continue
            if r is not None:
                reads[rid] = r
        self._fresh.clear()
        return reads

    def request_finished(self, request: Request, block_ids: list[int]) -> tuple[bool, dict[str, Any] | None]:
        return self._finished(request, (block_ids,))

    def request_finished_all_groups(self, request: Request, block_ids: tuple[list[int], ...]
                                    ) -> tuple[bool, dict[str, Any] | None]:
        return self._finished(request, block_ids)

    def _finished(self, request: Request, block_ids: tuple[list[int], ...]) -> tuple[bool, dict[str, Any] | None]:
        """A kvt request's reply carries its fills (``kvt_fills``); a capture holds the blocks until the workers saved
        them (``get_finished``), others free them at once."""
        rid = request.request_id
        self._asked.pop(rid, None)
        fills = self._fills.pop(rid, None)
        p = request.kv_transfer_params or {}
        if self._strided.pop(rid, None) is not None or "kvt_hidden" in p:
            self._drops.add(rid)
        self._hidden_new.pop(rid, None)
        bad = self._bad.pop(rid, None)
        cap, out = plan_capture(p, int(request.num_computed_tokens), block_ids, self.refusal if bad is None else bad)
        if "kvt_hidden" in p:
            out["kvt_hidden"] = str(p["kvt_hidden"])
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
        bind = getattr(self.layout, "bind", None)
        if bind is not None:   # plugins that read model weights (DeepSeek-V4 compressor ape) or group block sizes
            bind(self.modules, {n: bs for names, bs in self.groups for n in names})
        self.layout.register(kv_caches, group_of)
        self.kv_caches = kv_caches

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        """Before the step's forward: register its hidden-state requests (the runner hook reads them), forget finished
        ones."""
        super().bind_connector_metadata(connector_metadata)
        if isinstance(connector_metadata, KvtInjectMetadata):
            for rid, h in connector_metadata.hiddens.items():
                self.hidden[rid] = (h, {})
            for rid in connector_metadata.drops:
                self.hidden.pop(rid, None)
                if rid not in connector_metadata.captures:      # a capture this step reads its steps' rows
                    self._stepped.pop(rid, None)

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        meta = self._get_connector_metadata()
        assert isinstance(meta, KvtInjectMetadata)
        for fill in meta.fills.values():
            self._fill(fill)
        self._dump_now = dict(meta.dumps)
        self._capture_now = dict(meta.captures)
        self._step_now = dict(meta.steps)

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
        """After the step's forward wrote its rows: debug dumps (the plugin picks the ranks), the strided captures'
        reads of this step, each finished capture's rows copied to host memory for the writer thread (TP rank 0;
        every rank reports them saved)."""
        dumps, self._dump_now = self._dump_now, {}
        caps, self._capture_now = self._capture_now, {}
        steps, self._step_now = self._step_now, {}
        if not dumps and not caps and not steps:
            return
        assert self.kv_caches is not None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        for d in dumps.values():
            self.layout.dump(self.kv_caches, d.path, self._slots(d.block_ids, d.n))
        main = tp_rank_world()[0] == 0
        for rid, r in steps.items():
            if main:
                self._step(rid, r)
        for rid, c in caps.items():
            if main:
                self._capture(c, self._stepped.pop(rid, None))
        self._saved.update(caps)

    def _step(self, rid: str, r: StepRead) -> None:
        """Copy a strided capture's ``step_slots`` rows at this step's positions to host memory."""
        assert self.kv_caches is not None
        try:
            got = self.layout.step_rows(self.kv_caches, [torch.tensor(s, dtype=torch.long) for s in r.slots],
                                        torch.tensor(r.at, dtype=torch.long))
        except Exception:  # noqa: BLE001 - the capture reports the missing positions
            log.exception("kvt strided read of %s failed", rid)
            return
        self._stepped.setdefault(rid, []).append((r.at, got))

    def _slots(self, block_ids: tuple[tuple[int, ...], ...], n: int) -> list[torch.Tensor]:
        return [slots_for(ids, bs, 0, n) for ids, (_, bs) in zip(block_ids, self.groups, strict=True)]

    def _capture(self, c: Capture, steps: list[tuple[tuple[int, ...], dict[str, list[torch.Tensor | None]]]] | None
                 = None) -> None:
        """Copy ``c``'s rows to host memory now (its blocks are freed once reported; a strided capture: the blocks the
        cache keeps whole plus its ``steps``' rows) and save them in the writer thread; a failure leaves
        ``<path>.err`` for the client."""
        assert self.kv_caches is not None
        try:
            capture = getattr(self.layout, "block_rows" if c.at else "capture", None)
            if capture is None:
                raise NotImplementedError(f"the {type(self.layout).__name__} cache plugin does not capture rows"
                                          + (" per step" if c.at else ""))
            rows = capture(self.kv_caches, self._slots(c.block_ids, c.n))
            if c.at:
                rows.update(join_steps(steps or [], c.at))
        except Exception as e:  # noqa: BLE001 - the client fails on the .err file instead of waiting
            log.exception("kvt capture %s failed", c.path)
            _error(c.path, e)
            return
        if self._writer is None:
            self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-capture")
        self._writer.submit(_save_capture, c.path, rows, c.n, self.file_meta)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str] | None, set[str] | None]:
        """Captures saved (rows copied) since the last call: their blocks may be freed."""
        done, self._saved = self._saved, set()
        return done or None, None

    def take_hidden(self, spans: list[tuple[str, int, int, int]], hidden_states: torch.Tensor) -> None:
        """Keep the step's final hidden rows of its hidden-state requests (``spans``: request, first position, tokens,
        first row in ``hidden_states``) at positions >= start; a request whose rows reach its prompt end is written
        (TP rank 0; the rows are the same on every rank)."""
        if tp_rank_world()[0] != 0:
            return
        for rid, first, n, row in spans:
            got = self.hidden.get(rid)
            if got is None:
                continue
            try:
                self._take(rid, got, first, n, row, hidden_states)
            except Exception as e:  # noqa: BLE001 - fail this request, not the engine
                log.exception("kvt hidden states of %s failed", rid)
                self.hidden.pop(rid, None)
                _error(got[0].path, e)

    def _take(self, rid: str, got: tuple[Hidden, dict[int, torch.Tensor]], first: int, n: int, row: int,
              hidden_states: torch.Tensor) -> None:
        """Keep one request's rows of positions [first, first + n) (from ``row`` on); write them once complete."""
        h, parts = got
        lo, hi = max(first, h.start), min(first + n, h.n)
        for k in [k for k in parts if k >= lo]:     # a recomputed prefill (preemption) replaces later rows
            del parts[k]
        if lo < hi:
            parts[lo] = hidden_states[row + lo - first: row + hi - first].detach().to("cpu")
        if sum(int(x.shape[0]) for x in parts.values()) != h.n - h.start or min(parts, default=h.start) != h.start:
            return
        del self.hidden[rid]
        rows = torch.cat([parts[k] for k in sorted(parts)]) if parts else hidden_states.new_zeros(0, 0).cpu()
        if self._writer is None:
            self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-capture")
        self._writer.submit(_save_hidden, h, rows, self.file_meta)

    def shutdown(self) -> None:
        if self._writer is not None:
            self._writer.shutdown(wait=True)


_WORKER: list[KvtInjectConnector] = []
"""The worker's connector, read by the runner patches of :func:`install_hidden_hook`."""


def _spans_v1(runner: Any, num_scheduled_tokens: dict[str, int], want: Any) -> list[tuple[str, int, int, int]]:
    return [(rid, int(runner.requests[rid].num_computed_tokens), int(n),
             int(runner.query_start_loc.np[runner.input_batch.req_id_to_index[rid]]))
            for rid, n in num_scheduled_tokens.items() if rid in want]


def _spans_v2(batch: Any, want: Any) -> list[tuple[str, int, int, int]]:
    return [(rid, int(batch.num_computed_prefill_tokens_np[i]), int(batch.num_scheduled_tokens[i]),
             int(batch.query_start_loc_np[i])) for i, rid in enumerate(batch.req_ids) if rid in want]


def install_hidden_hook(connector: KvtInjectConnector) -> list[str]:
    """Patch the runners' per-step prompt-logprobs entry points (reached every step with the final hidden states;
    no prompt logprobs needed) to hand ``connector`` its requests' rows; returns the runners patched."""
    _WORKER[:] = [connector]
    done = []
    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    except Exception:  # noqa: BLE001 - no such runner in this vLLM (or not importable here)
        GPUModelRunner = None  # noqa: N806
    if GPUModelRunner is not None:
        base = GPUModelRunner._get_prompt_logprobs_dict
        if not getattr(base, "_kvt", False):
            def v1(self: Any, hidden_states: torch.Tensor, num_scheduled_tokens: dict[str, int]) -> Any:
                w = _WORKER[0] if _WORKER else None
                if w is not None and w.hidden:
                    w.take_hidden(_spans_v1(self, num_scheduled_tokens, w.hidden), hidden_states)
                return base(self, hidden_states, num_scheduled_tokens)
            v1._kvt = True   # type: ignore[attr-defined]
            GPUModelRunner._get_prompt_logprobs_dict = v1
        done.append("v1")
    try:
        from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker
    except Exception:  # noqa: BLE001 - no such runner in this vLLM (or not importable here)
        PromptLogprobsWorker = None  # noqa: N806
    if PromptLogprobsWorker is not None:
        base2 = PromptLogprobsWorker.compute_prompt_logprobs
        if not getattr(base2, "_kvt", False):
            def v2(self: Any, logits_fn: Any, hidden_states: torch.Tensor, input_batch: Any, *a: Any, **k: Any) -> Any:
                w = _WORKER[0] if _WORKER else None
                if w is not None and w.hidden:
                    w.take_hidden(_spans_v2(input_batch, w.hidden), hidden_states)
                return base2(self, logits_fn, hidden_states, input_batch, *a, **k)
            v2._kvt = True   # type: ignore[attr-defined]
            PromptLogprobsWorker.compute_prompt_logprobs = v2
        done.append("v2")
    return done


def _error(path: str, e: BaseException) -> None:
    with open(path + ".err", "w") as f:
        f.write(f"{type(e).__name__}: {e}\n")


def _save_hidden(h: Hidden, rows: torch.Tensor, meta: dict[str, str]) -> None:
    """The hidden-states file of ``h`` (:func:`kvt_vllm.layout.save_hidden`)."""
    try:
        save_hidden(h.path, rows, start=h.start, n=h.n, extra=meta)
    except Exception as e:  # noqa: BLE001
        log.exception("kvt hidden states %s failed", h.path)
        _error(h.path, e)


def _save_capture(path: str, rows: dict[str, list[torch.Tensor | None]], n: int, meta: dict[str, str]) -> None:
    """The captured-rows file of an ``n``-token prefix (:func:`kvt_vllm.layout.save_rows`; ``meta`` = model revision,
    connector digest)."""
    try:
        save_rows(path, rows, n=n, extra=meta)
    except Exception as e:  # noqa: BLE001
        log.exception("kvt capture %s failed", path)
        _error(path, e)
