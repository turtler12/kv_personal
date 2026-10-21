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
2. **Refill.** ``slots`` rows decode together; slots whose rows ended get the next requests of the bucket once
   ``n_slots //`` :data:`REFILL_SHARE` of them are free (or the queue fits, or no row is left): an eager prompt
   forward costs about the same host launch time for 30 tokens as for 300 (16 ms on a 1.7B), so refills are batched
   (waiting costs a few idle slot-steps). Prompts are written straight into the slots' columns, with no separate
   prefill cache: without a ``prefix`` from column 0; with a ``PrefixProvider`` after the document prefix, built once
   per consecutive run of requests with the same ``prefix.key`` (one prefix held at a time, as the old per-document
   cache) and copied into each slot (``insert``). The prompts (or the tails after one prefix) of a refill share
   right-padded ``DecodeState.fill`` forwards (:func:`fill_groups`); one prompt longer than ``prefill_chunk``
   ``extend``s in pieces. Requests keep their order inside a bucket, so callers that order by document reuse
   each prefix.
3. **Sampling on the device, one step ahead of the host.** Token i of a row is drawn with u[i] of the row's own
   stream ``uniforms(req.seed, max_new)`` (``kvt.engine.base.sample``; greedy when ``req.sampling`` is None), so a
   row's tokens depend only on its seed and its logits, never on the slot, the slot count or the other rows. The
   per-slot streams, sampling parameters, feed tokens and active flags live on the device (:class:`_SlotDraws`):
   a step and its draw are launched without any host sync, the step's input tokens are copied to pinned host memory
   asynchronously, and the host reads step t's tokens (row ends, loop checks, refills) while step t+1 runs. So a
   finished row runs up to two more steps before the host sees its end (the steps fed its last two drawn tokens):
   the first writes the slot's next column (decode states are sized ``capacity +`` :data:`LOOKAHEAD`), the second
   the state's scratch column (writes clamp to it), and the refill resets the slot. A refill's first
   token is drawn on the device into the slot's feed and reaches the host with the next step's inputs.
4. **Ends.** A row ends on a stop id (kept; ``finish = "stop"``), at ``max_new`` tokens (``"length"`` = out of
   budget) or, when the request asks for it (``stop_loops``), early on a loop (:func:`is_looping` with the globals
   ``[loop]`` rule, checked every ``loop.check_every`` of the row's own tokens; ``"length"`` with fewer than
   ``max_new`` tokens; the old eval behaviour). Finished rows stream to ``sink`` as they end; rows in ``done`` are
   skipped.

Refills run on the decode stream between steps (not concurrently): the adapters' decode states switch the shared
model's attention implementation for their own forwards (``kvt.models.gqa._attn_impl``).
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

from kvt.config.schema import LoopConfig
from kvt.engine.base import sample, uniforms
from kvt.gen.base import Finish, GenRequest, GenResult
from kvt.models.base import DecodeState, ModelAdapter, NativeCache
from kvt.models.placement import free_bytes, on_device

__all__ = ["AUTO_MAX_SLOTS", "BUCKET_MIN", "LOOKAHEAD", "Bucket", "PaddedEngine", "fill_groups", "fill_limits",
           "is_looping", "kv_budget_bytes", "plan_buckets"]

log = logging.getLogger(__name__)

AUTO_MAX_SLOTS = 128         # "auto" slot cap per bucket (8B, 4.6k: 128 slots step 15.7 ms vs 64 slots 11.5 ms)
BUCKET_MIN = 1024            # needs up to this share one bucket; capacities are multiples of it (shapes repeat)
FREE_FRACTION = 0.9          # of a device's free memory usable for decode-state KV
DEVICE_RESERVE = 4 << 30     # bytes per device kept free for activations, logits and allocator slack
PREFILL_COPIES = 3           # transient prefix caches of one prefill (old reason.auto_batch reserve: 3 x prefix KV)
LOOKAHEAD = 1                # extra columns for the steps a finished row still runs (the 2nd hits scratch; doc, 3)
FILL_SHARE = 0.5             # of the free memory at a refill one batched refill forward may hold (fill_limits)
KEY_COPIES = 4               # transient copies of one layer's KV per key of a batched refill (fill_limits)
REFILL_SHARE = 16            # refill once n_slots // REFILL_SHARE slots are free (module doc, 2)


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


class _SlotDraws:
    """Per-slot device state of one decode state (module doc, step 3): ``feed`` = each slot's next input token,
    ``active``, ``drawn`` = tokens drawn by the slot's row, ``u`` = its uniform stream (fp32, as ``sample`` compares
    it), ``params`` = (temperature, top_p, top_k, greedy) per slot. ``k_max`` / ``greedy`` / the stream width come from
    the bucket's requests, so a bucket without sampled (or greedy) rows skips that path."""

    def __init__(self, reqs: Sequence[GenRequest], n_slots: int, device: torch.device) -> None:
        self.k_max = max((r.sampling.top_k for r in reqs if r.sampling is not None), default=0)
        self.greedy = any(r.sampling is None for r in reqs)
        self.width = max(r.max_new for r in reqs) if self.k_max else 1
        self.feed = torch.zeros(n_slots, dtype=torch.long, device=device)
        self.active = torch.zeros(n_slots, dtype=torch.bool, device=device)
        self.drawn = torch.zeros(n_slots, dtype=torch.long, device=device)
        self.u = torch.zeros(n_slots, self.width, dtype=torch.float32, device=device)
        self.params = torch.ones(n_slots, 4, dtype=torch.float32, device=device)

    def load(self, slots: Sequence[int], reqs: Sequence[GenRequest]) -> Tensor:
        """Give ``slots`` to ``reqs`` (sampling parameters, streams; host-to-device copies, no sync); returns the
        slots as a device index."""
        dev = self.feed.device
        idx = on_device(torch.tensor(list(slots)), dev)
        params = [[1.0, 1.0, 1.0, 1.0] if r.sampling is None else
                  [r.sampling.temperature, r.sampling.top_p, float(r.sampling.top_k), 0.0] for r in reqs]
        self.params[idx] = on_device(torch.tensor(params), dev)
        if self.k_max:
            u = torch.zeros(len(reqs), self.width, dtype=torch.float32)
            for j, r in enumerate(reqs):
                if r.sampling is not None:
                    u[j, :r.max_new] = uniforms(r.seed, r.max_new)
            self.u[idx] = on_device(u, dev)
        self.drawn.index_fill_(0, idx, 0)   # fills, not scalar assignments: those sync with the host
        self.active.index_fill_(0, idx, True)
        return idx

    def draw(self, logits: Tensor, rows: Tensor | slice) -> None:
        """Draw the next token of the slots ``rows`` from their ``logits`` [n, V] into ``feed`` (on the device)."""
        p = self.params[rows]
        tok = None
        if self.k_max:
            u = self.u[rows].gather(1, self.drawn[rows].clamp(max=self.width - 1)[:, None])[:, 0]
            tok = sample(logits, u, p[:, 0], p[:, 1], p[:, 2].long(), self.k_max)
        if self.greedy:
            best = logits.float().argmax(-1)
            tok = best if tok is None else torch.where(p[:, 3] > 0, best, tok)
        self.drawn[rows] += 1
        self.feed[rows] = tok


def fill_limits(adapter: ModelAdapter) -> tuple[int, int]:
    """(new tokens, rows x keys) one batched refill forward may hold, from the free memory left now (the shared
    ``placement.free_bytes``, smallest over the layer devices): :data:`FILL_SHARE` of it, half for the new tokens'
    activations (``CacheSpec.bytes_per_token`` each: a token's KV over ALL layers, above one layer's activations) and
    half for the per-row key windows (:data:`KEY_COPIES` copies of one layer's KV per key: the expanded or gathered
    prefix and its fp32 upcast). New tokens stay within ``prefill_chunk`` when the model sets one (the chunk that
    bounds its own prefill transients, e.g. the fp32 scores of absorbed MLA). Sizing only: rows are independent."""
    bpt = adapter.cache.bytes_per_token()
    half = FILL_SHARE * min(free_bytes(d) for d in set(adapter.layer_devices)) / 2
    tokens = max(1, int(half // bpt))
    keys = max(1, int(half // (KEY_COPIES * bpt / adapter.cache.n_layers)))
    return (min(tokens, adapter.prefill_chunk) if adapter.prefill_chunk else tokens), keys


def fill_groups(lens: Sequence[int], start: int, limits: tuple[int, int]) -> list[list[int]]:
    """Indices of ``lens`` (prompt tails after a shared ``start``-column prefix) in ``fill`` forwards: shortest
    first, a forward holds at most ``limits`` = (padded new tokens, keys per row times rows) (:func:`fill_limits`;
    the prefix every row of a multi-row fill attends to is expanded per row); a longer tail runs alone."""
    max_tokens, max_keys = limits
    groups: list[list[int]] = []
    width = 0
    for i in sorted(range(len(lens)), key=lambda i: lens[i]):
        width_i = max(width, lens[i])
        k = len(groups[-1]) + 1 if groups else 1
        if groups and k * width_i <= max_tokens and k * (start + width_i) <= max_keys:
            groups[-1].append(i)
            width = width_i
        else:
            groups.append([i])
            width = lens[i]
    return groups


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
    """Continuous batching over ``adapter.new_decode_state`` (module doc); eager decode steps (the ring engine
    graphs them). ``slots`` = ``SpeedConfig.ring_slots``; ``loop`` = the globals ``[loop]`` rule (rows of
    ``stop_loops`` requests); ``served`` = the provenance written into every result (``GenResult.served``)."""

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

    def _new_state(self, bucket: Bucket) -> DecodeState:
        """The bucket's decode state (the ring engine graphs its step)."""
        return self.adapter.new_decode_state(bucket.slots, bucket.capacity + LOOKAHEAD)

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

    def _fill(self, state: DecodeState, slots: Sequence[int], reqs: Sequence[GenRequest]) -> Tensor:
        """Write each request's prompt into its slot (module doc, step 2); returns the next-token logits [k, V] fp32.
        Requests start from column 0 (no prefix) or after their document prefix (built once per consecutive run of
        one ``prefix.key``, inserted into each slot); each run's prompts go through ``fill`` forwards of rows with
        similar lengths (:func:`fill_groups`); a single prompt longer than ``prefill_chunk`` ``extend``s in chunks."""
        a = self.adapter
        out: list[Tensor | None] = [None] * len(reqs)
        chunk = a.prefill_chunk
        limits = fill_limits(a)
        runs: list[tuple[int, list[int]]] = [(0, [j for j, r in enumerate(reqs) if r.prefix is None])]
        for j, r in enumerate(reqs):
            if r.prefix is not None:
                if runs[-1][0] == 0 or reqs[runs[-1][1][-1]].prefix.key != r.prefix.key:   # type: ignore[union-attr]
                    runs.append((r.prefix.length, []))
                runs[-1][1].append(j)
        with torch.no_grad():
            for start, run in runs:
                prefix = reqs[run[0]].prefix if run else None
                if prefix is not None:
                    if self._prefix is None or self._prefix[0] != prefix.key:
                        self._prefix = None   # free the previous document's prefix before building the next
                        self._prefix = (prefix.key, prefix.build(a))
                        self.stats["prefix_builds"] += 1
                    for j in run:
                        state.insert(slots[j], self._prefix[1], start)
                tails = [torch.tensor(reqs[j].prompt_ids[start:], dtype=torch.long) for j in run]
                lens = [len(t) for t in tails]
                for g in fill_groups(lens, start, limits):
                    if len(g) > 1 or not chunk or lens[g[0]] <= chunk:
                        logits = state.fill([slots[run[i]] for i in g], [tails[i] for i in g], start)
                    else:   # one prompt longer than the prefill chunk
                        if prefix is None:
                            state.evict(slots[run[g[0]]])
                        logits = self._extend(state, slots[run[g[0]]], tails[g[0]])[None]
                    for i, row in zip(g, logits, strict=True):
                        out[run[i]] = row
        self.stats["prefills"] += len(reqs)
        return torch.stack([t.float() for t in out])   # type: ignore[union-attr]

    def _extend(self, state: DecodeState, slot: int, ids: Tensor) -> Tensor:
        """``ids`` on top of ``slot`` in ``prefill_chunk`` pieces; the last token's logits [V]."""
        ids = on_device(ids, self.adapter.input_device)
        step = self.adapter.prefill_chunk or len(ids)
        for i in range(0, len(ids), step):
            logits = state.extend(slot, ids[i:i + step])
        return logits

    def _result(self, row: _Row) -> GenResult:
        assert row.finish is not None
        text = self.adapter.tok.decode(row.out, skip_special_tokens=False)
        n = len(row.req.prompt_ids)
        return GenResult(row_id=row.req.row_id, ids=tuple(row.out), text=text, finish=row.finish, prompt_tokens=n,
                         prompt_tokens_local=n, gen_tokens=len(row.out), served=dict(self.served))

    def _decode(self, state: DecodeState, bucket: Bucket, sink: Callable[[GenResult], None]) -> None:
        n_slots = state.n_slots
        dev = torch.device(self.adapter.input_device)
        draws = _SlotDraws(bucket.reqs, n_slots, dev)
        queue = deque(bucket.reqs)
        rows: list[_Row | None] = [None] * n_slots
        free = list(range(n_slots))
        refill_at = max(1, n_slots // REFILL_SHARE)
        cuda = dev.type == "cuda"
        host = [torch.zeros(n_slots, dtype=torch.long, pin_memory=cuda) for _ in range(2)]   # step inputs, alternating

        def refill() -> None:
            """Start queued requests in the free slots (their first tokens are drawn into the slots' feeds); slots
            left over are evicted."""
            take = [free.pop(0) for _ in range(min(len(free), len(queue)))]
            reqs = [queue.popleft() for _ in take]
            for s in free:
                state.evict(s)
            free.clear()
            if take:
                logits = self._fill(state, take, reqs)
                draws.draw(logits, draws.load(take, reqs))
                for s, r in zip(take, reqs, strict=True):
                    rows[s] = _Row(r, self.loop if r.stop_loops else None)

        refill()
        pending: tuple[Tensor, torch.cuda.Event | None, list[_Row | None]] | None = None
        while pending is not None or any(r is not None for r in rows):
            launched = None
            if any(r is not None for r in rows):
                buf = host[int(self.stats["steps"]) % 2]
                buf.copy_(draws.feed, non_blocking=True)   # this step's inputs = each row's latest token
                ev = torch.cuda.Event() if cuda else None
                if ev is not None:
                    ev.record()
                logits = state.step(draws.feed, draws.active)
                draws.draw(logits, slice(None))
                del logits   # a CUDA-graph output is overwritten by the next replay
                launched = (buf, ev, list(rows))
                self.stats["steps"] += 1
                self.stats["live_row_steps"] += sum(r is not None for r in rows)
            if pending is not None:
                buf, ev, snap = pending
                if ev is not None:
                    ev.synchronize()
                for i, (row, t) in enumerate(zip(snap, buf.tolist(), strict=True)):
                    if row is not None and row.finish is None and row.push(t):
                        self.stats["rows"] += 1
                        sink(self._result(row))
                        rows[i] = None
                        draws.active[i].fill_(False)
                        free.append(i)
                if free and (len(free) >= refill_at or len(queue) <= len(free) or all(r is None for r in rows)):
                    refill()
            pending = launched
