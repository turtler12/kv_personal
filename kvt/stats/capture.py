"""Stage-1 capture with both models resident and no capture store: each train doc is captured on the source and the
receiver (``ModelAdapter.capture_slots``: RoPE-free slots of one chunked prefill at the capture stride) and streamed
into a :class:`~kvt.stats.moments.MomentAccumulator`; the moments are checkpointed every
``SpeedConfig.moments_checkpoint_docs`` docs, so a re-run continues from the last checkpoint with bit-identical sums
(``glm5_map.capture_moments``). A checkpoint is a host snapshot (pinned, reused) written by a background thread while
capture goes on: the write + sha256 of tens of GiB would otherwise stall capture for ~45 s per save. rwridge instead keeps a hot per-doc :class:`HotCaptureSet` (strided slots of both
models + the receiver's retrieval attention mass), resumable per doc.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import torch
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from kvt import paths
from kvt.config.keys import h16
from kvt.config.schema import SpeedConfig
from kvt.data.base import Doc, DocSet
from kvt.models.base import ModelAdapter, Routing, Slots
from kvt.models.placement import host_copy, sync_all
from kvt.stats.base import FeatureGroup, Moments
from kvt.stats.moments import MomentAccumulator, accumulator_bytes, moments_device, round_features
from kvt.store import atomic
from kvt.store.checkpoint import Checkpoint

CKPT_NAME = "moments"
CAPTURE_FORMAT = "kvt-captures-v1"
# SDPA backend order of the stage-1 prefills: cuDNN's fused attention first (about 1.9x flash at 32k causal GQA on
# Hopper); a shape or mask it refuses falls through to flash, mem-efficient, math. The same causal softmax with another
# tiling: slots agree to bf16 rounding (tests/perf_eq/stage1_r2_gpu_check.py).
SDPA_ORDER = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


def doc_slots(adapter: ModelAdapter, ids: Tensor, *, stride: int) -> Slots:
    """RoPE-free slots of positions 0, stride, ... of unpadded ``ids`` [B, T] (``ModelAdapter.capture_slots``), the
    prefill on :data:`SDPA_ORDER`."""
    with torch.no_grad(), sdpa_kernel(SDPA_ORDER, set_priority=True):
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
                    speed: SpeedConfig, log: Callable[[str], None]) -> Moments:
    """Moments of ``docs.train`` (held-out docs are re-prefilled later by select_k / NRMSE). Resumes from
    ``ckpt`` (name ``"moments"``, state ``{"docs_done", "n", "docs_sha", "stride"}``) and saves every
    ``speed.moments_checkpoint_docs`` docs in the background (module doc); not after the last doc, since the caller
    writes the durable stats file next. Returns once every save has finished (a failed save raises). Consecutive
    equal-length docs share one forward, up to :func:`docs_per_forward`."""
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
    pending: Future[None] | None = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="moments-ckpt") as writer:  # exit waits for the save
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
                pending = writer.submit(ckpt.save, CKPT_NAME, snap,
                                        {**state, "docs_done": j, "docs_sha": docs.sha, "stride": stride})
        if pending is not None:
            pending.result()
    return acc.result(docs_sha=docs.sha, stride=stride, n_docs=len(train))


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
