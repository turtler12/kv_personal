"""The local generation engine: continuous batching of every request of a call in ONE stream over an adapter's decode
state, with the whole decode step (and its draw) replayed as a CUDA graph where the state allows it.

Decode states (``ModelAdapter.new_decode_state``):

* **Paged** (adapters with ``paged_decode``, GQA: :mod:`kvt.models.gqa_decode`, Gemma-4:
  :mod:`kvt.models.gemma4_decode`, whose sliding rings are a per-slot cost, ``decode_bytes``): one KV pool of pages
  sized from free memory (:func:`kv_budget_bytes`: the device's room less what the call computes next to the pool). A
  slot takes pages as its row grows and returns them when the row ends, so short and long rows share one state: there are no
  length buckets, a follow-up request (an out-of-budget retry) joins the same stream, and a document prefix is
  written straight into pages, piece by piece, once (``PrefixProvider.pieces``; the whole prefix cache never exists
  next to the pool) and shared by every question that starts with it (cached until its pages are needed again).
  ``"auto"`` slots: the largest power of two whose rows, at the call's mean need (prompt and budget, a shared prefix
  counted once), fit the pool, so a larger device runs wider steps. Admission: a queued request starts when a slot is
  free and the pool, after it, keeps one page per live row for growth. When a row's next token needs a page and none
  is left, the youngest row is preempted: its pages return to the pool and it goes back to the front of the queue, to
  be redrawn from u[0] of its own stream (the same tokens). The step runs on the first ``w`` slots only: ``w`` is a
  power of two that follows the live and queued rows (rows are compacted into the first slots when ``w`` halves), so
  a drain tail runs narrow steps.
* **Fixed** (MLA, test fakes): per-slot capacity. The queue is cut into length buckets (:func:`plan_buckets`, the
  longest first); each bucket's state runs its requests and the follow-ups that fit its capacity, the rest wait for a
  later bucket. A document prefix is copied into each slot (``insert``).

One stream:

1. **Refill.** Slots whose rows ended get the next queued requests once ``width //`` :data:`REFILL_SHARE` of them are
   free (or the queue fits, or no row is left): an eager prompt forward costs about the same host launch time for 30
   tokens as for 300, so refills are batched. Prompts are written straight into the slots (``DecodeState.fill``,
   right-padded forwards grouped by :func:`fill_groups`); after a document prefix, built once per run of requests
   with the same ``prefix.key`` unless the state still holds it. One prompt (or prefix) longer than a forward may
   hold (:func:`fill_limits`, at most ``prefill_chunk``) goes in pieces of that size.
2. **Sampling on the device, one step ahead of the host.** Token i of a row is drawn with u[i] of the row's own
   stream ``uniforms(req.seed, max_new)`` (``kvt.engine.base.sample``, after ``penalize`` with the row's presence
   penalty over its own generated ids; greedy when ``req.sampling`` is None), so a row's tokens depend only on its
   seed and its logits, never on the slot, the width or the other rows. The per-slot streams, sampling parameters,
   generated-id masks, feed tokens and active flags live on the device (:class:`_SlotDraws`); the step's
   input tokens are copied to pinned host memory asynchronously and the host reads step t's tokens (row ends, loop
   checks, refills) while step t+1 runs. A finished row so runs up to two more steps before the host sees its end;
   their writes land past the row's need (paged: the scratch page; fixed: ``capacity +`` :data:`LOOKAHEAD`, then the
   scratch column).
3. **Ends.** A row ends on a stop id (kept; ``finish = "stop"``), at ``max_new`` tokens (``"length"`` = out of
   budget) or, when the request asks for it (``stop_loops``), early on a loop (:func:`is_looping` with the globals
   ``[loop]`` rule, checked every ``loop.check_every`` of the row's own tokens). Finished rows stream to ``sink`` as
   they end; ``sink`` may return follow-up requests, which join the queue at its front.

**Graphs.** Where the state is capturable (``graphable``; ``SpeedConfig.cuda_graphs``), the step and its draw are one
raw CUDA graph per (width, shared-prefix groups on), captured on first use after a warm-up on inactive slots: no
whole-model compile and no per-step launches. A capture the device cannot do (``RuntimeError``) switches this process
to eager steps on that device (``kvt.models.kernels``, logged).

**Pool memory.** Before a state is sized, the adapter's one-time decode preparation runs (``prepare_decode``: GQA
fuses q / k / v, which allocates the fused weights) and the allocator's free segments go back to the driver
(``empty_cache``: a freed state's pool becomes free memory again), so the budget sees what the state can really
take; it is also capped by the device's FREE memory (less ``HEADROOM`` and :data:`POOL_RESERVE`), since cached
blocks inside segments that still hold live tensors (freed weight copies) cannot back a pool. A pool allocation that
still fails is retried once at half the pages (every rank alike).

**Out of memory** (one GPU, not tensor parallel): an OOM in a refill, a prefix build, a decode step or a graph capture
drops the decode state, puts its unfinished rows back at the front of the queue (they rerun from token 0 of their own
streams: the same tokens; finished rows have already streamed out), halves the engine's memory scale (the pool
budget, the refill limits and a fixed slot count) and opens a new state; below :data:`MIN_SCALE` the OOM is raised.
Under tensor parallelism an OOM is raised (a rank cannot leave its peers mid all-reduce).

:meth:`PaddedEngine.next_logprobs` writes prompts the same way and reads their next-token log-probabilities (choice
scoring), with no decoding.

Refills run on the decode stream between steps (not concurrently): the adapters' decode states switch the shared
model's attention implementation for their own forwards (``kvt.models.gqa._attn_impl``).

**Tensor parallelism** (``docs/TP.md``; a head-sharded receiver, one engine per rank): every rank runs this same loop
in lockstep, as every step's all-reduces require. The pools hold the rank's LOCAL KV heads; every size derived from
local memory (the pool's pages, the bucket budget, the refill limits, a failed pool allocation) is the minimum over
the ranks (``tp.agree_min``), and so is whether steps run as CUDA graphs (a capture that fails on any rank switches
every rank to eager steps). The logits are identical on every rank (replicated head after the all-reduces); the draws
are also broadcast from rank 0, on the device, so every rank's host sees the same tokens and takes the same decisions
(row ends, loops, refills, preemptions, follow-ups). Each graph replay is reported (``tp.graph_launched``): NCCL runs
without graph mixing support (``kvt.dist.group``), so the next eager collective (a refill's prefill, a capture's
warm-up) first waits for the replayed graph. Rank 0 alone logs. At world 1 every collective is the identity: today's
path.
"""

from __future__ import annotations

import gc
import logging
import math
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import Tensor

from kvt.config.schema import LoopConfig
from kvt.dist import tp
from kvt.engine.base import penalize, sample, uniforms
from kvt.gen.base import Finish, GenRequest, GenResult
from kvt.models import fuse, kernels
from kvt.models.base import ModelAdapter
from kvt.models.paged import PAGE
from kvt.models.placement import HEADROOM, free_bytes, is_oom, on_device, room, sync_all
from kvt.train.batching import vocab_size

__all__ = ["BUCKET_MIN", "LOOKAHEAD", "Bucket", "PaddedEngine", "Sink", "fill_groups", "fill_limits", "is_looping",
           "kv_budget_bytes", "plan_buckets"]

log = logging.getLogger(__name__)

BUCKET_MIN = 1024            # fixed-capacity states: needs up to this share one bucket; capacities are multiples of it
LOOKAHEAD = 1                # tokens past a row's need for the steps a finished row still runs (module doc, 2)
KEY_COPIES = 4               # transient copies of one layer's KV per key of a batched refill (fill_limits)
REFILL_SHARE = 16            # refill once n_slots // REFILL_SHARE slots are free (module doc, 1)
POOL_RESERVE = 1 << 30       # bytes of FREE memory a decode state's budget leaves (NCCL / cuBLAS workspaces, graphs)
MIN_SCALE = 1 / 16           # the smallest memory scale an in-process OOM recovery goes down to (module doc)

Sink = Callable[[GenResult], "Iterable[GenRequest] | None"]
"""Receives each finished row; may return follow-up requests (they join the same stream)."""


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
    """One fixed-capacity decode state: ``capacity`` tokens per slot, ``slots`` rows, its requests (in order)."""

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


def _pow2(n: int) -> int:
    return 1 << (max(1, n) - 1).bit_length()


def plan_buckets(reqs: Sequence[GenRequest], *, bytes_per_token: int,
                 budget_bytes: int | Callable[[Sequence[GenRequest]], int] | None, slots: int | None,
                 slot_bytes: int = 0) -> list[Bucket]:
    """Length buckets of ``reqs`` for fixed-capacity states: needs in power-of-two classes (all up to
    :data:`BUCKET_MIN` in one), longest first; a class joins the bucket before it when that bucket, at its larger
    capacity, still runs at least as many rows at once. Capacity = the bucket's longest need rounded up to
    :data:`BUCKET_MIN`; ``slots`` = a fixed slot count (``SpeedConfig.ring_slots``), else ``budget_bytes //
    (bytes_per_token * capacity + slot_bytes)`` (at least 1; ``slot_bytes`` = a slot's fixed state,
    :meth:`ModelAdapter.decode_bytes`), then the request count rounded up to a power of two when fewer. A callable
    ``budget_bytes`` is the budget of the requests a bucket would hold (:func:`kv_budget_bytes`: it depends on their
    document prefixes), asked for each candidate group, so one eval's long document (e.g. a 256k-token MRCR prefix
    whose build leaves no room) sizes only the bucket it is in, never the other evals' buckets of a shared stream.
    Requests keep their input order inside a bucket."""
    if slots is None and budget_bytes is None:
        raise ValueError("plan_buckets needs a fixed slot count or a memory budget")

    def n_slots(capacity: int, group: Sequence[GenRequest]) -> int:
        if slots is not None:
            room = slots
        else:
            assert budget_bytes is not None
            budget = budget_bytes(group) if callable(budget_bytes) else budget_bytes
            room = max(1, int(budget // (bytes_per_token * capacity + slot_bytes)))
        return min(room, _pow2(min(room, len(group))))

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
            if n_slots(cap, prev + group) >= n_slots(capacity(group), group):
                prev.extend(group)
                continue
        groups.append((capacity(group), list(group)))
    order = {id(r): i for i, r in enumerate(reqs)}
    return [Bucket(capacity=cap, slots=n_slots(cap, g), reqs=tuple(sorted(g, key=lambda r: order[id(r)])))
            for cap, g in groups]


def by_prefix(reqs: Sequence[GenRequest]) -> list[GenRequest]:
    """``reqs`` with each document prefix's requests back to back (stable, first-appearance order)."""
    first: dict[str, int] = {}
    keys = [r.prefix.key if r.prefix is not None else f"row:{r.row_id}" for r in reqs]
    for k in keys:
        first.setdefault(k, len(first))
    return [r for _, r in sorted(zip(keys, reqs, strict=True), key=lambda kr: first[kr[0]])]


def kv_budget_bytes(adapter: ModelAdapter, reqs: Sequence[GenRequest], slots: int) -> int:
    """Bytes of decode-state KV (all layers) the adapter's devices give a call of ``reqs`` on ``slots`` slots: per
    device, its room (``placement.room``: the available memory less the shared headroom) less what the call
    computes next to the state (the step's logits at ``slots`` rows: the logits, their fp32 copy and the sampler's;
    the largest prefix build's memory outside the state, ``PrefixProvider.build_bytes``, plus for a fixed-capacity
    state the built cache and its copy), over the device's layer share; the smallest over devices. The room is at
    most the device's free memory less ``HEADROOM`` and :data:`POOL_RESERVE` (module doc, pool memory). Refill
    forwards size themselves from what is left (:func:`fill_limits`)."""
    devs = [torch.device(d) for d in adapter.layer_devices]
    step = slots * vocab_size(adapter) * (adapter.dtype.itemsize + 8)
    paged = bool(getattr(adapter, "paged_decode", False))
    held: dict[torch.device, int] = {}
    for p in {r.prefix.key: r.prefix for r in reqs if r.prefix is not None}.values():
        built = 0 if paged else 2 * p.length * adapter.cache.bytes_per_token()
        for d in set(devs):
            held[d] = max(held.get(d, 0), p.build_bytes().get(d, 0) + built * devs.count(d) // len(devs))
    per = [(_pool_room(d) - step - held.get(d, 0)) * len(devs) / devs.count(d) for d in sorted(set(devs), key=str)]
    return max(0, int(min(per)))


def _pool_room(device: torch.device) -> int:
    """``room(device)``, on CUDA at most the free memory less ``HEADROOM`` and :data:`POOL_RESERVE`."""
    r = room(device)
    return r if device.type != "cuda" else min(r, int((1 - HEADROOM) * free_bytes(device)) - POOL_RESERVE)


def fill_limits(adapter: ModelAdapter) -> tuple[int, int]:
    """(new tokens, rows x keys) one batched refill forward may hold, from the room left now (``room``: the pool
    plan leaves the shared headroom and the step's share; smallest over the layer devices): half for the new tokens'
    activations (``ModelAdapter.capture_bytes``: one decoder layer's live activations per token; the token's KV over
    all layers when the adapter does not say) and half for the per-row key windows (:data:`KEY_COPIES` copies of one
    layer's KV per key: the expanded or gathered prefix and its fp32 upcast). New tokens stay within ``prefill_chunk``
    when the model sets one (the chunk that bounds its own prefill transients, e.g. the fp32 scores of absorbed MLA).
    Sizing only: rows are independent, and a longer prompt or prefix goes in pieces of the token limit (exact: causal
    attention on the growing cache)."""
    bpt = adapter.cache.bytes_per_token()
    half = min(room(d) for d in set(adapter.layer_devices)) / 2
    tokens = max(1, int(half // (adapter.capture_bytes()[1] or bpt)))
    keys = max(1, int(half // (KEY_COPIES * bpt / adapter.cache.n_layers)))
    return (min(tokens, adapter.prefill_chunk) if adapter.prefill_chunk else tokens), keys


def fill_groups(lens: Sequence[int], start: int, limits: tuple[int, int]) -> list[list[int]]:
    """Indices of ``lens`` (prompt tails after a shared ``start``-token prefix) in ``fill`` forwards: shortest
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


# ------------------------------------------------------------------------------------------------- rows
@dataclass(eq=False)
class _Row:
    """One running request; ``loop`` = the loop rule when the request stops loops (eval rows), else None (answer
    sets and student rollouts keep their loops, old ``stop_loops=False``). ``slot`` = its slot now, ``held`` = the
    tokens its slot holds on the device once the steps launched so far have run, ``order`` = admission order
    (preemption takes the youngest), ``dropped`` = preempted (its in-flight tokens are ignored)."""

    req: GenRequest
    loop: LoopConfig | None
    slot: int = 0
    held: int = 0
    order: int = 0
    out: list[int] = field(default_factory=list)
    finish: Finish | None = None
    dropped: bool = False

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
    """Per-slot device state (module doc, 2): ``feed`` = each slot's next input token, ``active``, ``drawn`` = tokens
    drawn by the slot's row, ``u`` = its uniform stream (fp32, as ``sample`` compares it), ``params`` = (temperature,
    top_p, top_k, greedy, presence_penalty, log min_p) per slot, ``seen`` [n_slots, V] bool = the token ids each
    slot's row has generated (presence penalty; reset when a slot gets a row). ``k_max`` / ``greedy`` / ``penalize``
    / the stream width cover the requests seen so far (:meth:`cover` widens them for a follow-up, reallocating the
    buffers), so a stream without sampled (greedy, penalised) rows skips that path."""

    def __init__(self, reqs: Iterable[GenRequest], n_slots: int, device: torch.device) -> None:
        self.n_slots, self.device = n_slots, device
        self.k_max, self.greedy, self.penalize, self.width, self.vocab = 0, False, False, 1, 0
        self.feed = torch.zeros(n_slots, dtype=torch.long, device=device)
        self.active = torch.zeros(n_slots, dtype=torch.bool, device=device)
        self.drawn = torch.zeros(n_slots, dtype=torch.long, device=device)
        self.params = torch.ones(n_slots, 6, dtype=torch.float32, device=device)
        self.u = torch.zeros(n_slots, 1, dtype=torch.float32, device=device)
        self.seen: Tensor | None = None   # allocated once a penalised row and the vocabulary width are known
        self.true = torch.ones(1, dtype=torch.bool, device=device)
        self.cover(reqs)

    def cover(self, reqs: Iterable[GenRequest]) -> bool:
        """Widen ``k_max`` / ``greedy`` / ``penalize`` / the stream width for ``reqs``; True when the buffers were
        reallocated (a captured step must be captured again)."""
        reqs = list(reqs)
        sampled = [r.sampling for r in reqs if r.sampling is not None]
        k_max = max([self.k_max, *(s.top_k for s in sampled)])
        greedy = self.greedy or len(sampled) < len(reqs)
        pen = self.penalize or any(s.presence_penalty != 0 for s in sampled)
        width = max([self.width, *(r.max_new for r in reqs)]) if k_max else 1
        if (k_max, greedy, pen, width) == (self.k_max, self.greedy, self.penalize, self.width):
            return False
        self.k_max, self.greedy, self.penalize = k_max, greedy, pen
        self._alloc_seen()   # a follow-up's first penalised row (the width is known from the stream's first draw)
        if width != self.width:
            u = torch.zeros(self.n_slots, width, dtype=torch.float32, device=self.device)
            u[:, :self.width] = self.u
            self.u, self.width = u, width
        return True

    def _alloc_seen(self) -> None:
        if self.penalize and self.seen is None and self.vocab:
            self.seen = torch.zeros(self.n_slots, self.vocab, dtype=torch.bool, device=self.device)

    def load(self, slots: Sequence[int], reqs: Sequence[GenRequest]) -> Tensor:
        """Give ``slots`` to ``reqs`` (sampling parameters, streams; host-to-device copies, no sync); returns the
        slots as a device index."""
        dev = self.device
        idx = on_device(torch.tensor(list(slots)), dev)
        params = [[1.0, 1.0, 1.0, 1.0, 0.0, -math.inf] if (s := r.sampling) is None else
                  [s.temperature, s.top_p, float(s.top_k), 0.0, s.presence_penalty,
                   math.log(s.min_p) if s.min_p > 0 else -math.inf] for r in reqs]
        self.params[idx] = on_device(torch.tensor(params), dev)
        if self.k_max:
            u = torch.zeros(len(reqs), self.width, dtype=torch.float32)
            for j, r in enumerate(reqs):
                if r.sampling is not None:
                    u[j, :r.max_new] = uniforms(r.seed, r.max_new)
            self.u[idx] = on_device(u, dev)
        self.drawn.index_fill_(0, idx, 0)   # fills, not scalar assignments: those sync with the host
        self.active.index_fill_(0, idx, True)
        if self.seen is not None:
            self.seen.index_fill_(0, idx, False)
        return idx

    def move(self, src: Sequence[int], dst: Sequence[int]) -> None:
        if not src:
            return
        s, d = (on_device(torch.tensor(list(x), dtype=torch.long), self.device) for x in (src, dst))
        for t in (self.feed, self.active, self.drawn, self.params, self.u, self.seen):
            if t is not None:
                t.index_copy_(0, d, t.index_select(0, s))
        self.active.index_fill_(0, s, False)

    def draw(self, logits: Tensor, rows: Tensor | slice) -> None:
        """Draw the next token of the slots ``rows`` from their ``logits`` [n, V] into ``feed`` (on the device). The
        first draw of a stream is a refill's (eager), so ``seen`` is never allocated inside a captured graph. A model
        over several GPUs computes ``logits`` on its last one (the output head): they come to the draws' device (a
        multi-device state is never captured)."""
        if logits.device != self.device:
            logits = logits.to(self.device, non_blocking=True)
        self.vocab = logits.shape[-1]
        self._alloc_seen()
        p = self.params[rows]
        if self.seen is not None:
            logits = penalize(logits, self.seen[rows], p[:, 4])
        tok = None
        if self.k_max:
            u = self.u[rows].gather(1, self.drawn[rows].clamp(max=self.width - 1)[:, None])[:, 0]
            tok = sample(logits, u, p[:, 0], p[:, 1], p[:, 2].long(), self.k_max, p[:, 5])
        if self.greedy:
            best = logits.float().argmax(-1)
            tok = best if tok is None else torch.where(p[:, 3] > 0, best, tok)
        if tp.world > 1:   # rank 0's draws on every rank (module doc: one control flow)
            tok = tp.broadcast(tok.contiguous())
        self.drawn[rows] += 1
        self.feed[rows] = tok
        if self.seen is not None:
            at = torch.arange(rows.start, rows.stop, device=self.device) if isinstance(rows, slice) else rows
            self.seen.index_put_((at, tok), self.true)


# ------------------------------------------------------------------------------------------------- states
class _Fixed:
    """A fixed-capacity decode state (MLA, fakes) behind the paged-state calls of the engine: a slot holds up to
    ``capacity`` tokens, so the pool never runs short; the latest document prefix is built whole (``build(adapter,
    chunk)``: a mapped prefix from the source's capture in ranges of a refill forward's memory, never the source's
    slots of the whole prefix), kept and copied into each slot that starts with it (``insert``); the width is the slot
    count."""

    graphable = False
    mode = False

    def __init__(self, state: Any, adapter: ModelAdapter) -> None:
        self._s, self._adapter = state, adapter
        self.n_slots, self.capacity = state.n_slots, state.capacity
        self._prefix: tuple[str, Any, int] | None = None

    def __getattr__(self, name: str) -> Any:   # fill / step / extend / evict / lengths
        return getattr(self._s, name)

    def available(self, keep: frozenset[str] = frozenset()) -> int:
        return 1 << 62

    def has_prefix(self, key: str) -> bool:
        return self._prefix is not None and self._prefix[0] == key

    def build_prefix(self, slot: int, prefix: Any, chunk: int) -> None:
        self._prefix = None   # free the previous document's prefix first
        self._prefix = (prefix.key, prefix.build(self._adapter, chunk), prefix.length)

    def share(self, slot: int, key: str) -> int:
        assert self._prefix is not None and self._prefix[0] == key
        self._s.insert(slot, self._prefix[1], self._prefix[2])
        return self._prefix[2]

    def reserve(self, slot: int, tokens: int) -> bool:
        return tokens <= self.capacity

    def prepare(self) -> None:
        return None

    def move(self, src: Sequence[int], dst: Sequence[int]) -> None:
        raise NotImplementedError("fixed decode states keep their width")


def _pages(tokens: int) -> int:
    return -(-tokens // PAGE)


# ------------------------------------------------------------------------------------------------- engine
class PaddedEngine:
    """Continuous batching over ``adapter.new_decode_state`` (module doc). ``slots`` = ``SpeedConfig.ring_slots`` (a
    fixed count = a fixed width); ``cuda_graphs`` = ``SpeedConfig.cuda_graphs`` (``"auto"``: graph the step where the
    state is capturable, ``True``: the same with a note otherwise, ``False``: eager); ``loop`` = the globals
    ``[loop]`` rule (rows of ``stop_loops`` requests); ``served`` = the provenance in every result."""

    def __init__(self, adapter: ModelAdapter, *, loop: LoopConfig | None, slots: int | Literal["auto"] = "auto",
                 cuda_graphs: bool | Literal["auto"] = "auto", served: Mapping[str, str] | None = None) -> None:
        if slots != "auto" and int(slots) < 1:
            raise ValueError(f"slots must be >= 1 or 'auto', got {slots}")
        self.adapter, self.loop, self.slots, self.cuda_graphs = adapter, loop, slots, cuda_graphs
        self.served = dict(served or {})
        self.paged = bool(getattr(adapter, "paged_decode", False))
        self.stats: dict[str, float] = {}
        self.scale = 1.0   # halved by each recovered OOM (module doc)
        self._t0 = 0.0     # the current call's start (stats line)

    # -- one call ---------------------------------------------------------------------------------------------------
    def generate(self, reqs: Sequence[GenRequest], sink: Sink, *, done: frozenset[str]) -> None:
        """Run ``reqs`` (minus ``done`` row ids) and every follow-up ``sink`` returns, streaming finished rows."""
        queue = self._start([r for r in reqs if r.row_id not in done])
        while queue:   # a freed state stays in the caching allocator (:func:`room`): the next one reuses it
            state, run = self._open(queue)
            why = None
            try:
                self._decode(state, run, queue, sink)
            except Exception as e:
                if not self._recoverable(e):
                    raise
                queue.extendleft(reversed(run))   # the state's unfinished rows first
                why = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
            finally:
                del state
                if not self.paged:
                    gc.collect()   # a fixed state is only freed by the cyclic GC (two at once -> OOM)
            if why is not None:
                self._shrink(why)
        self._report("generate")

    def next_logprobs(self, reqs: Sequence[GenRequest], ids: Callable[[GenRequest], Sequence[int]],
                      sink: Callable[[GenRequest, Tensor], None]) -> None:
        """Hand ``sink`` each request with the fp32 log-probabilities [len(ids(req))] of the tokens ``ids(req)`` right
        after its prompt, with no decoding (choice scoring): the prompts are written into a decode state as refills
        are (as many per forward as the slots and pages hold; document prefixes built once and shared), then evicted.
        Rows are independent."""
        queue = self._start(reqs)
        prefixes = {r.prefix.key: r.prefix.length for r in queue if r.prefix is not None}
        cap = sum(_pages(len(r.prompt_ids) + 1) for r in queue) + sum(map(_pages, prefixes.values()))   # all at once
        while queue:
            state, run = self._open(queue, cap)
            why = None
            try:
                while run:
                    take = self._take(state, run, state.n_slots, 0)
                    try:
                        logp = self._fill(state, list(range(len(take))), take).log_softmax(-1)
                    except Exception:
                        run.extendleft(reversed(take))
                        raise
                    want = [list(ids(r)) for r in take]
                    got = torch.cat([logp[s, w] for s, w in enumerate(want)]).cpu().split([len(w) for w in want])
                    for s, (r, x) in enumerate(zip(take, got, strict=True)):
                        state.evict(s)
                        sink(r, x)
            except Exception as e:
                if not self._recoverable(e):
                    raise
                queue.extendleft(reversed(run))
                why = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
            finally:
                del state
                if not self.paged:
                    gc.collect()
            if why is not None:
                self._shrink(why)
        self._report("next_logprobs")

    def _recoverable(self, e: BaseException) -> bool:
        """Whether ``e`` is an OOM this engine recovers from in-process (one GPU, scale above :data:`MIN_SCALE`)."""
        return tp.world == 1 and is_oom(e) and self.scale / 2 >= MIN_SCALE

    def _shrink(self, why: str) -> None:
        """Halve the memory scale after a recovered OOM (the state is already dropped)."""
        self.scale /= 2
        self.stats["oom_retries"] = self.stats.get("oom_retries", 0) + 1
        gc.collect()
        log.warning("%s: out of memory in the decode engine (%s): rows requeued, memory scale %g",
                    self.adapter.spec.name, why, self.scale)

    def _report(self, call: str) -> None:
        """One line of the call's ``stats`` (rank 0)."""
        if not tp.is_main:
            return
        st = self.stats
        log.info("engine %s: %d rows, %d prefills, %d steps (mean occupancy %.1f), %d prefix builds, %d preempted, "
                 "%d graphs, %d OOM retries, %.1f s", call, st["rows"], st["prefills"], st["steps"],
                 st["live_row_steps"] / max(1, st["steps"]), st["prefix_builds"], st["preempted"], st["graphs"],
                 st.get("oom_retries", 0), time.monotonic() - self._t0)

    def _start(self, reqs: Iterable[GenRequest]) -> deque[GenRequest]:
        """A new call: its queue (checked, unique row ids) and fresh ``stats``."""
        self._seen: set[str] = set()
        self._t0 = time.monotonic()
        self.stats = dict.fromkeys(("rows", "steps", "live_row_steps", "prefills", "prefix_builds", "preempted",
                                    "graphs"), 0)
        queue: deque[GenRequest] = deque()
        self._admit(queue, reqs)
        return queue

    def _admit(self, queue: deque[GenRequest], reqs: Iterable[GenRequest], *, front: bool = False) -> None:
        new = []
        for r in reqs:
            _check(r)
            if r.row_id in self._seen:
                raise ValueError(f"duplicate row id {r.row_id!r} in one call")
            self._seen.add(r.row_id)
            new.append(r)
        if front:
            queue.extendleft(reversed(new))
        else:
            queue.extend(new)

    def _open(self, queue: deque[GenRequest], cap: int | None = None) -> tuple[Any, deque[GenRequest]]:
        """The next decode state and the requests it runs (taken off ``queue``): paged = everything queued, at the
        model's context, its slots and pool from the free memory (:meth:`_pool`; at most ``cap`` pages); fixed = the
        longest bucket (:func:`plan_buckets`)."""
        a = self.adapter
        fixed = None if self.slots == "auto" else max(1, int(int(self.slots) * self.scale))
        self._prepare()
        if not self.paged:
            def budget(group: Sequence[GenRequest]) -> int:   # each candidate bucket's own prefixes and logits
                return tp.agree_min(int(kv_budget_bytes(a, group, _pow2(len(group))) * self.scale))

            per_token, per_slot = a.decode_bytes()   # Qwen3.5: + each slot's fixed DeltaNet conv / S state
            bucket = plan_buckets(list(queue), bytes_per_token=per_token, slot_bytes=per_slot,
                                  budget_bytes=None if fixed else budget, slots=fixed)[0]
            taken = {id(r) for r in bucket.reqs}
            rest = [r for r in queue if id(r) not in taken]
            queue.clear()
            queue.extend(rest)
            if tp.is_main:
                log.info("engine bucket: %d requests, %d slots x %d tokens", len(bucket.reqs), bucket.slots,
                         bucket.capacity)
            return (_Fixed(a.new_decode_state(bucket.slots, bucket.capacity + LOOKAHEAD), a),
                    deque(by_prefix(bucket.reqs)))   # a document's requests together: its prefix built once
        run = deque(queue)
        queue.clear()
        capacity = max(a.spec.context_max, max(map(need_of, run))) + LOOKAHEAD
        state, pages, longest = None, 0, max(map(need_of, run))
        for attempt in (0, 1):
            n_slots, pages = self._pool(run, capacity, fixed,
                                        cap if not attempt else max(_pages(longest + LOOKAHEAD), pages // 2))
            if pages < _pages(longest + LOOKAHEAD):   # an OOM (every rank alike: pages are agreed): the runner halves
                free = min(free_bytes(torch.device(d)) for d in set(a.layer_devices)) / 2**30
                raise torch.OutOfMemoryError(
                    f"{a.spec.name}: CUDA out of memory: the free memory ({free:.1f} GiB on the fullest device) holds "
                    f"{pages} KV pages, fewer than the longest request needs ({_pages(longest + LOOKAHEAD)})")
            if tp.is_main:
                log.info("engine: %d requests, %d slots, %d KV pages", len(run), n_slots, pages)
            tp.lockstep("engine pool", (n_slots, pages))
            why = None
            try:
                state = a.new_decode_state(n_slots, capacity, pool_pages=pages)   # type: ignore[call-arg]
            except torch.OutOfMemoryError as e:   # cached memory split by other blocks: return it, half the pages
                if attempt and tp.world == 1:
                    raise
                why = str(e).splitlines()[0][:200] if str(e) else "out of memory"
            if tp.agree_min(why is None):   # every rank holds its pool
                break
            state = None
            if attempt:
                raise torch.OutOfMemoryError(why or "decode-state pool: out of memory on another tensor-parallel rank")
            self._prepare()
        return state, run

    def _prepare(self) -> None:
        """Before a decode state is sized (module doc, pool memory): the adapter's one-time decode preparation, then
        this process's free allocator segments back to the driver (its devices synchronised first: cross-device
        copies may still read freed blocks)."""
        a = self.adapter
        prep = getattr(a, "prepare_decode", None)
        if prep is not None:
            prep()
        devs = {torch.device(d) for d in a.layer_devices}
        if any(d.type == "cuda" for d in devs):
            sync_all([str(d) for d in devs])
            torch.cuda.empty_cache()

    def _pool(self, run: Sequence[GenRequest], capacity: int, fixed: int | None, cap: int | None) -> tuple[int, int]:
        """(slots, KV pages) of a paged state for ``run``: the pages :func:`kv_budget_bytes` gives (at most ``cap`` and
        what the slots can fill); ``"auto"`` slots = the largest power of two whose rows at the run's mean need fit
        those pages (a request's prompt and budget, its shared prefix counted once per document), at most the run's
        size rounded up (a follow-up starts as the row before it ends)."""
        per_token, per_slot = self.adapter.decode_bytes()   # GQA: every slot's bytes per token, 0 per slot
        page_bytes = per_token * PAGE
        prefixes = {r.prefix.key: r.prefix.length for r in run if r.prefix is not None}
        mean = (sum(_pages(need_of(r)) - (r.prefix.length // PAGE if r.prefix is not None else 0) for r in run)
                + sum(map(_pages, prefixes.values()))) / len(run)
        n = fixed or _pow2(len(run))
        for _ in range(64):   # the step's logits (and a per-slot cost: Gemma-4's sliding rings) follow the slots:
            budget = int(kv_budget_bytes(self.adapter, run, n) * self.scale)   # shrink until the slot count is stable
            pages = tp.agree_min(min(max(0, budget - n * per_slot) // page_bytes, n * _pages(capacity + 1),
                                     cap or 1 << 62))
            if fixed:
                break
            fit = (pages * page_bytes + n * per_slot) / (mean * page_bytes + per_slot)   # = pages / mean without
            m = min(n, 1 << max(0, int(fit).bit_length() - 1))
            if m == n:
                break
            n = m
        return n, pages

    # -- refills ----------------------------------------------------------------------------------------------------
    def _cost(self, state: Any, req: GenRequest, planned: set[str]) -> int:
        """Pages ``req``'s prompt (and first step) takes from the pool (the prefix's full pages are shared)."""
        if not self.paged:
            return 0
        n = _pages(len(req.prompt_ids) + 1)
        p = req.prefix
        if p is None:
            return n
        shared = p.length // PAGE   # the prefix's full pages, shared
        extra = 0 if (state.has_prefix(p.key) or p.key in planned) else _pages(p.length)
        planned.add(p.key)
        return n - shared + extra

    def _take(self, state: Any, run: deque[GenRequest], n_free: int, n_live: int) -> list[GenRequest]:
        """The queued requests that start now in ``n_free`` free slots (taken off ``run``, in order) while the pool
        keeps a page per live row after them; the first one always when no row is live."""
        planned: set[str] = set()
        keep = frozenset(r.prefix.key for r in list(run)[:n_free] if r.prefix is not None)
        room = state.available(keep) - n_live
        out: list[GenRequest] = []
        while run and len(out) < n_free:
            c = self._cost(state, run[0], planned)
            if c > room and (out or n_live):
                break
            room -= c
            out.append(run.popleft())
        return out

    def _fill(self, state: Any, slots: Sequence[int], reqs: Sequence[GenRequest]) -> Tensor:
        """Write each request's prompt into its slot (module doc, 1); returns the next-token logits [k, V] fp32.
        Requests start from token 0 (no prefix) or after their document prefix (built unless the state holds it,
        shared into each slot); each run's prompts go through ``fill`` forwards of rows with similar lengths
        (:func:`fill_groups`); a prefix, or a single prompt, longer than a forward may hold (:func:`fill_limits`) goes
        in pieces of that size."""
        out: list[Tensor | None] = [None] * len(reqs)
        limits = fill_limits(self.adapter)
        limits = (max(1, int(limits[0] * self.scale)), max(1, int(limits[1] * self.scale)))
        if tp.world > 1:
            limits = (tp.agree_min(limits[0]), tp.agree_min(limits[1]))
        chunk = limits[0]
        runs: list[tuple[int, list[int]]] = [(0, [j for j, r in enumerate(reqs) if r.prefix is None])]
        for j, r in enumerate(reqs):
            if r.prefix is not None:
                if runs[-1][0] == 0 or reqs[runs[-1][1][-1]].prefix.key != r.prefix.key:   # type: ignore[union-attr]
                    runs.append((r.prefix.length, []))
                runs[-1][1].append(j)
        # prefixes the state holds first: sharing them takes a reference, so building the others cannot reclaim them
        runs.sort(key=lambda sr: bool(sr[1]) and sr[0] > 0 and not state.has_prefix(reqs[sr[1][0]].prefix.key))   # type: ignore[union-attr]
        with torch.no_grad():
            for start, run in runs:
                prefix = reqs[run[0]].prefix if run else None
                if prefix is not None:
                    if not state.has_prefix(prefix.key):
                        state.build_prefix(slots[run[0]], prefix, chunk)
                        self.stats["prefix_builds"] += 1
                    for j in run:
                        state.share(slots[j], prefix.key)
                tails = [torch.tensor(reqs[j].prompt_ids[start:], dtype=torch.long) for j in run]
                lens = [len(t) for t in tails]
                for g in fill_groups(lens, start, limits):
                    if len(g) > 1 or lens[g[0]] <= chunk:
                        logits = state.fill([slots[run[i]] for i in g], [tails[i] for i in g], start)
                    else:   # one prompt longer than a forward may hold
                        if prefix is None:
                            state.evict(slots[run[g[0]]])
                        logits = self._extend(state, slots[run[g[0]]], tails[g[0]], chunk)[None]
                    for i, row in zip(g, logits, strict=True):
                        out[run[i]] = row
        self.stats["prefills"] += len(reqs)
        return torch.stack([t.float() for t in out])   # type: ignore[union-attr]

    def _extend(self, state: Any, slot: int, ids: Tensor, chunk: int) -> Tensor:
        """``ids`` on top of ``slot`` in ``chunk``-token pieces; the last token's logits [V]."""
        ids = on_device(ids, self.adapter.input_device)
        for i in range(0, len(ids), chunk):
            logits = state.extend(slot, ids[i:i + chunk])
        return logits

    def _result(self, row: _Row) -> GenResult:
        assert row.finish is not None
        text = self.adapter.tok.decode(row.out, skip_special_tokens=False)
        n = len(row.req.prompt_ids)
        return GenResult(row_id=row.req.row_id, ids=tuple(row.out), text=text, finish=row.finish, prompt_tokens=n,
                         prompt_tokens_local=n, gen_tokens=len(row.out), served=dict(self.served))

    # -- one stream -------------------------------------------------------------------------------------------------
    def _decode(self, state: Any, run: deque[GenRequest], overflow: deque[GenRequest], sink: Sink) -> None:
        n_slots = state.n_slots
        dev = torch.device(self.adapter.input_device)
        cuda = dev.type == "cuda"
        auto = self.paged and self.slots == "auto"
        graphs_on = (self.cuda_graphs is not False and state.graphable and cuda
                     and not kernels.failed("cuda graphs", dev))
        if tp.world > 1:
            graphs_on = bool(tp.agree_min(graphs_on))
        if self.cuda_graphs is True and not state.graphable and tp.is_main:
            log.warning("%s: decode state is not CUDA-graph capturable (multi-device, MoE or CPU): eager decode",
                        self.adapter.spec.name)
        draws = _SlotDraws(run, n_slots, dev)
        rows: list[_Row | None] = [None] * n_slots
        width = _pow2(min(n_slots, len(run))) if auto else n_slots
        host = [torch.zeros(n_slots, dtype=torch.long, pin_memory=cuda) for _ in range(2)]   # step inputs
        graphs: dict[tuple[int, bool], Any] = {}
        pools: list[Any] = []   # one memory pool shared by the captured widths (a new one after the graphs are dropped)
        order = 0

        def live() -> list[_Row]:
            return [r for r in rows[:width] if r is not None]

        def drop(row: _Row) -> None:
            """Preempt ``row``: its pages return to the pool, its request goes back to the front of the queue."""
            row.dropped = True
            rows[row.slot] = None
            draws.active[row.slot].fill_(False)
            state.evict(row.slot)
            run.appendleft(row.req)
            self.stats["preempted"] += 1

        def resize(target: int) -> None:
            nonlocal width
            if target < width:
                movers = [r for r in rows[target:width] if r is not None]
                free = [s for s in range(target) if rows[s] is None]
                src, dst = [r.slot for r in movers], free[:len(movers)]
                state.move(src, dst)
                draws.move(src, dst)
                for r, d in zip(movers, dst, strict=True):
                    rows[r.slot], rows[d] = None, r
                    r.slot = d
            width = target

        def refill() -> None:
            """Start queued requests in the free slots of the first ``width`` (their first tokens are drawn into the
            slots' feeds), while the pool keeps a page per live row."""
            nonlocal order
            free = [s for s in range(width) if rows[s] is None]
            reqs = self._take(state, run, len(free), len(live()))
            take = free[:len(reqs)]
            if take:
                try:
                    draws.draw(self._fill(state, take, reqs), draws.load(take, reqs))
                except Exception:
                    run.extendleft(reversed(reqs))
                    raise
                for s, r in zip(take, reqs, strict=True):
                    order += 1
                    rows[s] = _Row(r, self.loop if r.stop_loops else None, slot=s, held=len(r.prompt_ids),
                                   order=order)

        def grow() -> None:
            """Pages for every live row's next token, preempting the youngest rows when the pool is short."""
            for row in sorted(live(), key=lambda r: r.order):
                if row.dropped or row.held >= need_of(row.req):
                    continue
                while not state.reserve(row.slot, row.held + 1):
                    victims = [r for r in live() if r is not row]
                    if not victims:
                        raise RuntimeError(f"{row.req.row_id}: the KV pool cannot hold this row")
                    drop(max(victims, key=lambda r: r.order))

        def capture(w: int) -> Any:
            """The step + draw of the first ``w`` slots as a CUDA graph (warmed up first on inactive slots)."""
            state.prepare()
            side = torch.cuda.Stream(dev)
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side):
                state.step(torch.zeros(w, dtype=torch.long, device=dev), torch.zeros(w, dtype=torch.bool, device=dev))
            torch.cuda.current_stream(dev).wait_stream(side)
            g = torch.cuda.CUDAGraph()
            if not graphs:
                pools[:] = [torch.cuda.graph_pool_handle()]
            # thread-local capture under TP: the NCCL watchdog thread queries earlier collectives' events meanwhile
            mode = {"capture_error_mode": "thread_local"} if tp.world > 1 else {}
            with torch.cuda.graph(g, pool=pools[0], **mode):
                draws.draw(state.step(draws.feed[:w], draws.active[:w]), slice(0, w))
            self.stats["graphs"] += 1
            return g

        pending: tuple[Tensor, Any, list[_Row | None]] | None = None
        try:
            refill()
            while pending is not None or live():
                launched = None
                if live():
                    grow()
                    w = width
                    buf = host[int(self.stats["steps"]) % 2]
                    buf[:w].copy_(draws.feed[:w], non_blocking=True)   # this step's inputs = each row's latest token
                    ev = torch.cuda.Event() if cuda else None
                    if ev is not None:
                        ev.record()
                    key = (w, state.mode)   # a width and whether shared-prefix groups run (one graph each)
                    if graphs_on and key not in graphs:
                        why = None
                        try:
                            graphs[key] = capture(w)
                        except RuntimeError as e:   # this device cannot capture the step: eager steps from now on
                            if self._recoverable(e):
                                raise
                            why = f"capture failed: {str(e).splitlines()[0][:200]}"
                        if tp.world > 1 and not tp.agree_min(why is None):   # failed on some rank: eager on all
                            why = why or "capture failed on another tensor-parallel rank"
                        if why is not None:
                            graphs_on = False
                            graphs.clear()
                            torch.cuda.synchronize(dev)
                            kernels.record("cuda graphs", dev, why)
                    if graphs_on:
                        state.prepare()
                        graphs[key].replay()
                        tp.graph_launched()   # the next eager collective (a refill, a capture) waits for it first
                    else:
                        with fuse.eager():   # one-token eager steps: dispatch outweighs fusion (kvt.models.fuse)
                            draws.draw(state.step(draws.feed[:w], draws.active[:w]), slice(0, w))
                    snap = list(rows[:w])
                    for r in snap:
                        if r is not None:
                            r.held += 1
                    launched = (buf, ev, snap)
                    self.stats["steps"] += 1
                    self.stats["live_row_steps"] += sum(r is not None for r in snap)
                if pending is not None:
                    buf, ev, snap = pending
                    if ev is not None:
                        ev.synchronize()
                    tp.lockstep("engine step", buf[:len(snap)])
                    for row, t in zip(snap, buf[:len(snap)].tolist(), strict=True):
                        if row is None or row.dropped or row.finish is not None or not row.push(t):
                            continue
                        self.stats["rows"] += 1
                        rows[row.slot] = None
                        draws.active[row.slot].fill_(False)
                        state.evict(row.slot)
                        more = list(sink(self._result(row)) or ())
                        tp.lockstep("engine follow-ups", [r.row_id for r in more])
                        if more:
                            fits = [r for r in more if need_of(r) + LOOKAHEAD <= state.capacity]
                            self._admit(run, fits, front=True)
                            self._admit(overflow, [r for r in more if need_of(r) + LOOKAHEAD > state.capacity])
                            if draws.cover(fits):   # new buffers: drop the graphs (after the one in flight)
                                if cuda:
                                    torch.cuda.synchronize(dev)
                                graphs.clear()
                    if auto:   # the width follows the live and queued rows
                        target = _pow2(min(n_slots, len(live()) + len(run)))
                        if target > width or target <= width // 2:
                            resize(target)
                    n_free = sum(r is None for r in rows[:width])
                    if run and n_free and (n_free >= max(1, width // REFILL_SHARE) or len(run) <= n_free
                                           or not live()):
                        refill()
                pending = launched
        except Exception as e:
            if self._recoverable(e):   # the unfinished rows rerun on the next state (module doc, out of memory)
                run.extendleft(r.req for r in sorted((r for r in rows if r is not None and not r.dropped),
                                                     key=lambda r: r.order, reverse=True))
            raise
        finally:
            graphs.clear()
