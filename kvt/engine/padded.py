"""Continuous batching on an adapter's static decode state (``ModelAdapter.new_decode_state``), eager decode: the
engine of multi-device and MLA models (``ModelAdapter.engine == "padded"``) and the core that ``kvt/engine/ring.py``
extends with CUDA graphs. Port of the old ``kvt/reason.generate`` loop (and ``glm5.generate``), with the storage
behind the ``DecodeState`` protocol: no per-step cache copies, no rebuild when a row ends.

One pass (:meth:`PaddedEngine.generate`):

1. **Plan** (:func:`plan_buckets`). The requests still to run are grouped by their need ``len(prompt_ids) +
   max_new`` (power-of-two classes, all needs up to :data:`BUCKET_MIN` in one class), longest first. A class joins
   the bucket before it when that bucket, at its larger capacity, still runs at least as many rows at once as the
   class would alone (a step costs each slot's filled length, not its capacity, so the merge only saves a drain
   tail); otherwise it opens its own bucket. Each bucket gets one decode state with ``capacity`` = the longest need
   IN THAT BUCKET (sized from this pass's items, never from the longest prompt of the bench) rounded up to a
   multiple of :data:`BUCKET_MIN`, and ``slots`` = the fixed ``SpeedConfig.ring_slots`` (one bucket), or ``"auto"``:
   as many as the KV memory budget (:func:`kv_budget_bytes`) holds at that capacity, at most
   :data:`AUTO_MAX_SLOTS`; then the bucket's request count rounded up to a power of two, if fewer. The rounding makes
   decode-state shapes repeat across buckets, passes and processes, so the ring engine's per-shape CUDA-graph compile
   is reused (in process, and from the on-disk Inductor cache across processes). Requests keep their input order
   inside a bucket.
2. **Decode.** ``slots`` rows decode together; a row that ends is refilled at once with the next request of the
   bucket. A request starts with its prompt: without a ``prefix`` the whole prompt is prefilled natively
   (``adapter.prefill``) and copied into the slot (``insert``); with a ``PrefixProvider`` the document prefix is built
   once per consecutive run of requests with the same ``prefix.key`` (one prefix held at a time, as the old per-document
   cache), copied into the slot, and the rest of the prompt runs on top (``extend``). Requests keep their order inside
   a bucket, so callers that order by document reuse each prefix.
3. **Sampling.** Token i of a row is drawn with ``u(i)`` of the row's own stream ``UniformStream(req.seed)``
   (``kvt.engine.base.pick``; greedy when ``req.sampling`` is None), so a row's tokens depend only on its seed and its
   logits, never on the slot, the slot count or the other rows. Rows with different ``Sampling`` share a step and are
   picked per sampling group (``pick`` is row-wise, so grouping does not change any draw).
4. **Ends.** A row ends on a stop id (kept; ``finish = "stop"``), at ``max_new`` tokens (``"length"`` = out of
   budget) or, when the request asks for it (``stop_loops``), early on a loop (:func:`is_looping` with the globals
   ``[loop]`` rule, checked every ``loop.check_every`` of the row's own tokens; ``"length"`` with fewer than
   ``max_new`` tokens; the old eval behaviour). Finished rows stream to ``sink`` as they end; rows in ``done`` are
   skipped.

Async prefill of the next request is NOT done: the adapters' decode states switch the shared model's attention
implementation for their own forwards (``kvt.models.gqa._attn_impl``), so a concurrent native prefill on another
stream would run with the wrong kernel. Prefill and decode alternate on one stream, as in the old engine.
"""

from __future__ import annotations

import gc
import logging
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor

from kvt.config.schema import LoopConfig, Sampling
from kvt.engine.base import UniformStream, pick
from kvt.gen.base import Finish, GenRequest, GenResult
from kvt.models.base import DecodeState, ModelAdapter, NativeCache
from kvt.models.placement import free_bytes

__all__ = ["AUTO_MAX_SLOTS", "BUCKET_MIN", "Bucket", "PaddedEngine", "is_looping", "kv_budget_bytes", "plan_buckets"]

log = logging.getLogger(__name__)

AUTO_MAX_SLOTS = 128         # "auto" slot cap per bucket (8B, 4.6k: 128 slots step 15.7 ms vs 64 slots 11.5 ms)
BUCKET_MIN = 1024            # needs up to this share one bucket; capacities are multiples of it (shapes repeat)
FREE_FRACTION = 0.9          # of a device's free memory usable for decode-state KV
DEVICE_RESERVE = 4 << 30     # bytes per device kept free for activations, logits and allocator slack
PREFILL_COPIES = 3           # transient prefix caches of one prefill (old reason.auto_batch reserve: 3 x prefix KV)


def is_looping(tokens: Sequence[int], loop: LoopConfig) -> bool:
    """The tail is one block of p tokens repeated >= ``loop.repeats`` times back to back (``min_period <= p <=
    max_period``), a degenerate generation (old ``kvt.reason.is_looping``)."""
    n = len(tokens)
    seq = list(tokens)
    for p in range(loop.min_period, min(loop.max_period, n // loop.repeats) + 1):
        block = seq[n - p:]
        if all(seq[n - (r + 1) * p:n - r * p] == block for r in range(1, loop.repeats)):
            return True
    return False


# ------------------------------------------------------------------------------------------------- planning
@dataclass(frozen=True)
class Bucket:
    """One decode state of a pass: ``capacity`` tokens per slot, ``slots`` rows, the requests it runs (in order)."""

    capacity: int
    slots: int
    reqs: tuple[GenRequest, ...]


def need_of(req: GenRequest) -> int:
    """Decode-state tokens one request occupies: its whole prompt plus its budget."""
    return len(req.prompt_ids) + req.max_new


def _size_class(need: int) -> int:
    c = BUCKET_MIN
    while c < need:
        c *= 2
    return c


def plan_buckets(reqs: Sequence[GenRequest], *, bytes_per_token: int, budget_bytes: int | None,
                 slots: int | None, max_slots: int = AUTO_MAX_SLOTS) -> list[Bucket]:
    """Length buckets of ``reqs`` (module doc, step 1). ``slots`` = a fixed slot count (``SpeedConfig.ring_slots``),
    else ``budget_bytes`` sizes them: ``budget // (bytes_per_token * capacity)`` clamped to [1, ``max_slots``]."""
    if slots is None and budget_bytes is None:
        raise ValueError("plan_buckets needs a fixed slot count or a memory budget")

    def n_slots(capacity: int, n_reqs: int) -> int:
        if slots is not None:
            room = slots
        else:
            assert budget_bytes is not None
            room = max(1, min(max_slots, int(budget_bytes // (bytes_per_token * capacity))))
        return min(room, 1 << (min(room, n_reqs) - 1).bit_length())

    def capacity(group: list[GenRequest]) -> int:
        return -(-max(map(need_of, group)) // BUCKET_MIN) * BUCKET_MIN

    classes: dict[int, list[GenRequest]] = {}
    for r in reqs:
        classes.setdefault(_size_class(need_of(r)), []).append(r)
    groups: list[tuple[int, list[GenRequest]]] = []   # (capacity, requests), longest first
    for c in sorted(classes, reverse=True):
        group = classes[c]
        if groups:
            cap, prev = groups[-1]
            if n_slots(cap, len(prev) + len(group)) >= n_slots(capacity(group), len(group)):
                prev.extend(group)
                continue
        groups.append((capacity(group), list(group)))
    order = {id(r): i for i, r in enumerate(reqs)}
    return [Bucket(capacity=cap, slots=n_slots(cap, len(g)), reqs=tuple(sorted(g, key=lambda r: order[id(r)])))
            for cap, g in groups]


def kv_budget_bytes(adapter: ModelAdapter, longest_prompt: int) -> int:
    """Bytes of decode-state KV the adapter's devices can hold now ("auto" slots): per device,
    ``FREE_FRACTION * placement.free_bytes(device) - DEVICE_RESERVE - PREFILL_COPIES`` prefix caches of the longest
    prompt (its layer share), divided by its layer share; the smallest over devices. KV bytes per token:
    ``CacheSpec.bytes_per_token`` (bf16 caches)."""
    bpt = adapter.cache.bytes_per_token()
    devs = list(adapter.layer_devices)
    per = []
    for d in set(devs):
        share = devs.count(d) / len(devs)
        room = FREE_FRACTION * free_bytes(d) - DEVICE_RESERVE - PREFILL_COPIES * bpt * share * longest_prompt
        per.append(room / share)
    return max(0, int(min(per)))


# ------------------------------------------------------------------------------------------------- rows
@dataclass
class _Row:
    """One running request; ``loop`` = the loop rule when the request stops loops (eval rows), else None (answer
    sets and student rollouts keep their loops, old ``stop_loops=False``)."""

    req: GenRequest
    stream: UniformStream | None
    loop: LoopConfig | None
    out: list[int] = field(default_factory=list)
    finish: Finish | None = None

    def push(self, t: int) -> bool:
        """Append one token; True when the row ends (stop id, budget, or a loop when the request stops loops)."""
        self.out.append(t)
        if t in self.req.stop_ids:
            self.finish = "stop"
            return True
        n = len(self.out)
        if n >= self.req.max_new:
            self.finish = "length"
            return True
        if self.loop is not None and n % self.loop.check_every == 0 and is_looping(self.out, self.loop):
            self.finish = "length"
            return True
        return False


def _check(req: GenRequest) -> None:
    if req.max_new < 1:
        raise ValueError(f"{req.row_id}: max_new must be >= 1, got {req.max_new}")
    if not req.prompt_ids:
        raise ValueError(f"{req.row_id}: empty prompt")
    if req.prefix is not None and not 0 < req.prefix.length < len(req.prompt_ids):
        raise ValueError(f"{req.row_id}: prefix of {req.prefix.length} tokens must be shorter than the prompt "
                         f"({len(req.prompt_ids)} tokens): the request's logits come from the tokens after it")


# ------------------------------------------------------------------------------------------------- engine
class PaddedEngine:
    """Eager continuous batching over ``adapter.new_decode_state`` (module doc). ``slots`` =
    ``SpeedConfig.ring_slots``; ``loop`` = the globals ``[loop]`` rule (rows of ``stop_loops`` requests); ``served`` =
    the provenance written into every result (``GenResult.served``)."""

    def __init__(self, adapter: ModelAdapter, *, loop: LoopConfig, slots: int | Literal["auto"] = "auto",
                 served: Mapping[str, str] | None = None) -> None:
        if slots != "auto" and int(slots) < 1:
            raise ValueError(f"slots must be >= 1 or 'auto', got {slots}")
        self.adapter = adapter
        self.loop = loop
        self.slots = slots
        self.served = dict(served or {})
        self._prefix: tuple[str, NativeCache] | None = None
        self.stats: dict[str, float] = {}

    # -- planning ---------------------------------------------------------------------------------------------------
    def plan(self, reqs: Sequence[GenRequest]) -> list[Bucket]:
        if not reqs:
            return []
        fixed = None if self.slots == "auto" else int(self.slots)
        budget = None if fixed is not None else kv_budget_bytes(self.adapter, max(len(r.prompt_ids) for r in reqs))
        return plan_buckets(reqs, bytes_per_token=self.adapter.cache.bytes_per_token(), budget_bytes=budget,
                            slots=fixed)

    # -- hooks for the ring engine ----------------------------------------------------------------------------------
    def _new_state(self, bucket: Bucket) -> DecodeState:
        return self.adapter.new_decode_state(bucket.slots, bucket.capacity)

    def _step(self, state: DecodeState, ids: Tensor, active: Tensor) -> Tensor:
        return state.step(ids, active)

    # -- one pass ---------------------------------------------------------------------------------------------------
    def generate(self, reqs: Sequence[GenRequest], sink: Callable[[GenResult], None], *,
                 done: frozenset[str]) -> None:
        todo = [r for r in reqs if r.row_id not in done]
        seen: set[str] = set()
        for r in todo:
            _check(r)
            if r.row_id in seen:
                raise ValueError(f"duplicate row id {r.row_id!r} in one pass")
            seen.add(r.row_id)
        self.stats = {"rows": 0, "steps": 0, "live_row_steps": 0, "prefills": 0, "prefix_builds": 0}
        try:
            for bucket in self.plan(todo):
                log.info("engine bucket: %d requests, %d slots x %d tokens", len(bucket.reqs), bucket.slots,
                         bucket.capacity)
                state = self._new_state(bucket)
                try:
                    self._decode(state, bucket, sink)
                finally:
                    del state
                    gc.collect()   # a decode state is only freed by the cyclic GC (two at once -> OOM)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        finally:
            self._prefix = None

    def _start(self, state: DecodeState, slot: int, req: GenRequest) -> Tensor:
        """Put ``req``'s prompt into ``slot``; return the next-token logits [V] fp32 after the prompt."""
        a = self.adapter
        ids = torch.tensor(req.prompt_ids, dtype=torch.long, device=a.input_device)
        self.stats["prefills"] += 1
        with torch.no_grad():
            if req.prefix is None:
                self._prefix = None   # a prefix is reused only across CONSECUTIVE requests of one document
                out = a.prefill(ids[None])
                state.insert(slot, out.cache, ids.numel())
                return out.logits[0, -1].float()
            if self._prefix is None or self._prefix[0] != req.prefix.key:
                self._prefix = None   # free the previous document's prefix before building the next
                self._prefix = (req.prefix.key, req.prefix.build(a))
                self.stats["prefix_builds"] += 1
            n = req.prefix.length
            state.insert(slot, self._prefix[1], n)
            return state.extend(slot, ids[n:]).float()

    def _result(self, row: _Row) -> GenResult:
        assert row.finish is not None
        text = self.adapter.tok.decode(row.out, skip_special_tokens=False)
        n = len(row.req.prompt_ids)
        return GenResult(row_id=row.req.row_id, ids=tuple(row.out), text=text, finish=row.finish, prompt_tokens=n,
                         prompt_tokens_local=n, gen_tokens=len(row.out), served=dict(self.served))

    def _decode(self, state: DecodeState, bucket: Bucket, sink: Callable[[GenResult], None]) -> None:
        n_slots = state.n_slots
        queue = deque(bucket.reqs)
        rows: list[_Row | None] = [None] * n_slots
        feed = torch.zeros(n_slots, dtype=torch.long)

        def finish(row: _Row) -> None:
            self.stats["rows"] += 1
            sink(self._result(row))

        def place(slot: int) -> None:
            """Fill ``slot`` with the next request (again if it ends on its first token); free it when none is left."""
            rows[slot] = None
            while queue:
                req = queue.popleft()
                logits = self._start(state, slot, req)
                row = _Row(req, None if req.sampling is None else UniformStream(req.seed),
                           self.loop if req.stop_loops else None)
                if row.push(_pick(logits[None], [row])[0]):
                    finish(row)
                    continue
                rows[slot], feed[slot] = row, row.out[-1]
                return
            state.evict(slot)

        for s in range(n_slots):
            place(s)
        while any(r is not None for r in rows):
            active = torch.tensor([r is not None for r in rows])
            logits = self._step(state, feed, active)
            live = [i for i, r in enumerate(rows) if r is not None]
            toks = _pick(logits[live], [rows[i] for i in live])   # type: ignore[misc]
            self.stats["steps"] += 1
            self.stats["live_row_steps"] += len(live)
            for i, t in zip(live, toks, strict=True):
                row = rows[i]
                assert row is not None
                if row.push(t):
                    finish(row)
                    place(i)
                else:
                    feed[i] = t


def _pick(logits: Tensor, rows: Sequence[_Row]) -> list[int]:
    """Next token of each row from ``logits`` [n, V]: per sampling group, each row's next uniform of its own stream
    (greedy rows: argmax)."""
    groups: dict[Sampling | None, list[int]] = {}
    for j, r in enumerate(rows):
        groups.setdefault(r.req.sampling, []).append(j)
    out = [0] * len(rows)
    for sampling, idx in groups.items():
        sub = logits[idx] if len(idx) < len(rows) else logits
        u = None
        if sampling is not None:
            u = torch.tensor([rows[j].stream.u(len(rows[j].out)) for j in idx],   # type: ignore[union-attr]
                             dtype=torch.float64)
        for j, t in zip(idx, pick(sub, u, sampling)[:, 0].tolist(), strict=True):
            out[j] = int(t)
    return out
