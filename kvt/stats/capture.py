"""Stage-1 capture with both models resident and no capture store: each train doc is captured on the source and the
receiver (``ModelAdapter.capture_slots``: RoPE-free slots of one chunked prefill at the capture stride) and streamed
into a :class:`~kvt.stats.moments.MomentAccumulator`; the moments are checkpointed every
``SpeedConfig.moments_checkpoint_docs`` docs, so a re-run continues from the last checkpoint with bit-identical sums
(``glm5_map.capture_moments``). Every write of the sums (the checkpoints and the durable stats file) is a host
snapshot (pinned, reused) written by ONE background writer (:func:`write_behind`) while the GPU goes on: the write +
sha256 of tens of GiB would otherwise stall it for ~25-45 s per file. :func:`join_writes` waits for the durable
writes (a failed write raises). rwridge instead keeps a hot per-doc :class:`HotCaptureSet` (strided slots of both
models + the receiver's retrieval attention mass), resumable per doc.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from kvt import paths
from kvt.config.keys import h16
from kvt.config.schema import SpeedConfig
from kvt.data.base import Doc, DocSet
from kvt.models.base import ModelAdapter, Routing, Slots
from kvt.models.placement import host_copy, sync_all
from kvt.stats.base import FeatureGroup, Moments
from kvt.stats.moments import MomentAccumulator, accumulator_bytes, moments_device, round_features, with_tensors
from kvt.store import atomic
from kvt.store.checkpoint import Checkpoint

CKPT_NAME = "moments"
CAPTURE_FORMAT = "kvt-captures-v1"

_PENDING: list[Future[Any]] = []


@functools.cache
def _writer() -> ThreadPoolExecutor:
    """The one background writer of stage-1 artifacts (writes land in submission order)."""
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvt-stage1-writer")


def write_behind(fn: Callable[..., Any], /, *args: Any) -> Future[Any]:
    """Run ``fn(*args)`` on the one background writer of stage-1 artifacts (in submission order)."""
    fut = _writer().submit(fn, *args)
    _PENDING.append(fut)
    return fut


def join_writes() -> None:
    """Wait for every :func:`write_behind` so far; the first failure raises once all have finished."""
    errors = []
    while _PENDING:
        try:
            _PENDING.pop(0).result()
        except Exception as e:  # noqa: BLE001 - re-raised below
            errors.append(e)
    if errors:
        raise errors[0]


def doc_slots(adapter: ModelAdapter, ids: Tensor, *, stride: int) -> Slots:
    """RoPE-free slots of positions 0, stride, ... of unpadded ``ids`` [B, T] (``ModelAdapter.capture_slots``)."""
    with torch.no_grad():
        return adapter.capture_slots(ids.to(adapter.input_device), stride=stride)


def row(slots: Slots, b: int) -> Slots:
    """Batch row ``b`` of slots ([1, T, w] per layer)."""
    return {s: [None if t is None else t[b:b + 1] for t in per] for s, per in slots.items()}


def free_device_memory() -> None:
    """Release the captured doc's GPU memory before the next doc."""
    if torch.cuda.is_available():
        sync_all()  # features were copied off the model GPUs; finish before their memory is released
        torch.cuda.empty_cache()


def _batches(docs: Sequence[Doc], start: int, every: int, per_forward: int) -> Iterator[tuple[int, int]]:
    """[i, j) runs of consecutive equal-length docs, at most ``per_forward`` long, never crossing a checkpoint
    boundary (multiples of ``every``), from doc ``start``."""
    i = start
    while i < len(docs):
        j = i + 1
        while (j < len(docs) and j - i < per_forward and j % every != 0
               and len(docs[j].ids) == len(docs[i].ids)):
            j += 1
        yield i, j
        i = j


def docs_per_forward(speed: SpeedConfig) -> int:
    """``speed.capture_docs_per_forward``; ``"auto"`` = 1: the 32k prefill is compute-bound, so two docs per forward
    measured exactly 2x one doc on an H200 while adding a second doc's memory. Sizing only: batched docs give the same
    sums (each doc's rows are still added on their own, in doc order)."""
    return 1 if speed.capture_docs_per_forward == "auto" else int(speed.capture_docs_per_forward)


def _snapshot(tensors: Mapping[str, Tensor], into: dict[str, Tensor] | None) -> dict[str, Tensor]:
    """Host copies of ``tensors`` in the buffers ``into`` (allocated on first use; pinned for GPU sources, so the copy
    runs at DMA speed)."""
    into = into or {}
    for k, t in tensors.items():
        into[k] = host_copy(t, pin=t.is_cuda, into=into.get(k))
    return into


def capture_moments(src: ModelAdapter, tgt: ModelAdapter, docs: DocSet, route: Routing,
                    groups: tuple[FeatureGroup, ...], *, stride: int, target_cov: bool, ckpt: Checkpoint,
                    speed: SpeedConfig, log: Callable[[str], None],
                    save: Callable[[Moments], object] | None = None) -> Moments:
    """Moments of ``docs.train`` (held-out docs are re-prefilled later by select_k / NRMSE). Resumes from
    ``ckpt`` (name ``"moments"``, state ``{"docs_done", "n", "docs_sha", "stride"}``) and saves every
    ``speed.moments_checkpoint_docs`` docs in the background (module doc); not after the last doc: ``save`` = the
    durable write of the result, handed to the background writer with a host snapshot (in the checkpoint buffers), so
    the caller's solves overlap it (:func:`join_writes`). Returns once every checkpoint save has finished (a failed
    save raises). Consecutive equal-length docs share one forward, up to :func:`docs_per_forward`."""
    every = int(speed.moments_checkpoint_docs)
    if every < 1:
        raise ValueError("moments_checkpoint_docs must be >= 1")
    train = docs.train
    per_forward = docs_per_forward(speed)
    dev = moments_device(speed, accumulator_bytes(groups, route, tgt.cache, target_cov=target_cov))
    acc = MomentAccumulator(groups, route, tgt.cache, target_cov=target_cov, device=dev)
    start = 0
    got = ckpt.load(CKPT_NAME)
    if got is not None:
        tensors, state = got
        if state.get("docs_sha") != docs.sha or state.get("stride") != stride:
            raise ValueError(f"moment checkpoint of other docs / stride ({state.get('docs_sha')}, "
                             f"{state.get('stride')}) under the same job key")
        acc.load_state(tensors, state)
        start = int(state["docs_done"])  # type: ignore[arg-type]
        log(f"stage-1 capture resumed after {start}/{len(train)} docs")
        del tensors, got
    t0 = time.time()
    snap: dict[str, Tensor] | None = None
    pending: Future[Any] | None = None
    try:
        for i, j in _batches(train, start, every, per_forward):
            ids = torch.tensor([list(d.ids) for d in train[i:j]], dtype=torch.long)
            s_slots = doc_slots(src, ids, stride=stride)
            t_slots = doc_slots(tgt, ids, stride=stride)
            for b in range(j - i):
                acc.add(row(s_slots, b), row(t_slots, b))
            del s_slots, t_slots
            free_device_memory()
            if j // 10 > i // 10 or j == len(train):      # about every 10 docs
                log(f"stage-1 capture {j}/{len(train)} docs, {time.time() - t0:.0f}s")
            if j % every == 0 and j < len(train):
                if pending is not None:
                    pending.result()                       # the snapshot buffers are free again
                tensors, state = acc.state()
                snap = _snapshot(tensors, snap)
                pending = _writer().submit(ckpt.save, CKPT_NAME, snap,     # awaited here, not by join_writes
                                           {**state, "docs_done": j, "docs_sha": docs.sha, "stride": stride})
    finally:                                                 # also on a crash: the last checkpoint lands
        if pending is not None:
            pending.result()
    m = acc.result(docs_sha=docs.sha, stride=stride, n_docs=len(train))
    if save is not None:
        write_behind(save, with_tensors(m, _snapshot(acc.state()[0], snap)))
    return m


# ------------------------------------------------------------------------------------------------- rwridge captures
class HotCaptureSet:
    """Per-doc captures on hot disk (:class:`kvt.stats.base.CaptureSet`): ``<root>/doc<i>.safetensors`` holds
    ``src.<slot>.<layer>`` / ``tgt.<slot>.<layer>`` [T', w] bf16 (stride-subsampled, RoPE-free; bf16 = the stage-1
    feature rounding) and ``mass`` [L, heads, T'] fp32, metadata ``{"doc_id"}``; ``header.json`` names the payload
    the directory is keyed by."""

    def __init__(self, root: Path, doc_ids: Sequence[str], n_layers: tuple[int, int]) -> None:
        self.root = Path(root)
        self._ids = tuple(doc_ids)
        self._n_layers = n_layers

    def __len__(self) -> int:
        return len(self._ids)

    def __iter__(self) -> Iterator[int]:
        return iter(range(len(self._ids)))

    def doc_ids(self) -> tuple[str, ...]:
        return self._ids

    def path(self, i: int) -> Path:
        return self.root / f"doc{i:06d}.safetensors"

    def _load(self, i: int) -> dict[str, Tensor]:
        tensors, meta = atomic.load_safetensors(self.path(i))
        if meta.get("doc_id") != self._ids[i]:
            raise ValueError(f"{self.path(i)}: doc id {meta.get('doc_id')!r} != {self._ids[i]!r}")
        return tensors

    def _slots(self, i: int, side: str) -> Slots:
        n_layers = self._n_layers[0 if side == "src" else 1]
        out: Slots = {}
        for name, t in self._load(i).items():
            parts = name.split(".")
            if parts[0] != side:
                continue
            per = out.setdefault(parts[1], [None] * n_layers)
            per[int(parts[2])] = t[None]
        return out

    def source(self, i: int) -> Slots:
        return self._slots(i, "src")

    def target(self, i: int) -> Slots:
        return self._slots(i, "tgt")

    def attention_mass(self, i: int) -> Tensor:
        return self._load(i)["mass"]


def capture_set(src: ModelAdapter, tgt: ModelAdapter, docs: DocSet, *, stride: int, query_every: int, min_gap: int,
                sinks: int, speed: SpeedConfig, log: Callable[[str], None]) -> HotCaptureSet:
    """rwridge's per-doc captures of ``docs.train`` under ``paths.captures_dir()/<h16 of (identities, docs sha,
    stride, query geometry)>``: written atomically doc by doc (a re-run skips docs already on disk). The mass is the
    receiver's ``attention_mass`` of the same doc on the same stride grid (``speed.rw_query_block`` queries per
    softmax block, a memory bound only)."""
    payload = {"format": CAPTURE_FORMAT, "source": src.spec.identity(), "receiver": tgt.spec.identity(),
               "docs_sha": docs.sha, "stride": stride, "query_every": query_every, "min_gap": min_gap,
               "sinks": sinks}
    root = paths.captures_dir() / h16(payload)
    root.mkdir(parents=True, exist_ok=True)
    header = root / "header.json"
    if not header.exists():
        atomic.write_json_atomic(header, payload)
    cs = HotCaptureSet(root, [d.id for d in docs.train], (src.cache.n_layers, tgt.cache.n_layers))
    todo = [i for i in cs if not cs.path(i).exists()]
    if len(todo) < len(cs):
        log(f"rwridge captures: {len(cs) - len(todo)}/{len(cs)} docs already on hot disk")
    t0 = time.time()
    for n_done, i in enumerate(todo, 1):
        ids = torch.tensor([list(docs.train[i].ids)], dtype=torch.long)
        tensors: dict[str, Tensor] = {}
        for side, adapter in (("src", src), ("tgt", tgt)):
            for slot, per in doc_slots(adapter, ids, stride=stride).items():
                for layer, t in enumerate(per):
                    if t is not None:
                        tensors[f"{side}.{slot}.{layer}"] = round_features(t[0]).cpu()
        with torch.no_grad():
            tensors["mass"] = tgt.attention_mass(ids.to(tgt.input_device), query_every=query_every, min_gap=min_gap,
                                                 sinks=sinks, stride=stride,
                                                 query_block=int(speed.rw_query_block)).float().cpu()
        atomic.save_safetensors_atomic(cs.path(i), tensors, {"doc_id": docs.train[i].id})
        free_device_memory()
        if n_done % 10 == 0 or n_done == len(todo):
            log(f"rwridge captures {n_done}/{len(todo)} docs, {time.time() - t0:.0f}s")
    return cs
