"""Arms: a job's arm grammar resolved to ``ArmId``s per eval, and the document prefix each arm decodes on
(adapter-generic ``PrefixProvider``s).

Grammar (``JobConfig.arms``, DECISIONS #25): ``native:source|receiver|<model>`` and ``qonly:<same>`` (the model's
backend: the pair's ``BackendsConfig.natives``, else the job's ``natives``, on generate evals; choice evals always
score natives on local ``hf``: :func:`native_backend`), ``map:<name or glob>``,
``control:<name or glob>`` (over the job's maps / controls). A mapped arm decodes on the receiver from the source's
mapped prefix; a control arm is the source with its LoRA / FT weights, decoding alone. A map / control arm runs on the
job's evals its entry's ``evals`` scope allows (``kvt.config.validate.scope_evals``: ``selection``, ``own_task`` = its
bench with its training data's thinking flag, or a list; DECISIONS #21).

Prefixes (``PrefixProvider.build(receiver, chunk)`` -> a batch-1 cache at positions [0, length); ``pieces(receiver,
chunk)`` -> the same prefix in pieces that a paged decode state writes straight into its pages, so the whole cache
never exists next to the pool; ``build_bytes()`` -> what a piecewise build holds outside those pages):

* :class:`NativePrefix`: the decoding model prefills the prefix ids itself (native, qonly, control arms); its pieces
  are the ids, prefilled on top of the pages so far.
* :class:`MappedPrefix`: the source's prefill mapped into the receiver (``kvt.maps.bridge.mapped_prefix`` at the
  eval's ``map_dtype``; old ``arm.bridged_prefix_cache`` with ``bridge="mapped"``); its pieces are the mapped caches
  of consecutive token ranges, the source prefilling them on its own growing cache.

Mapping protocol (D27, docs/CANONICAL_RECIPE.md section 2): in every mapped arm the receiver's cache rows of the
prompt's leading chat head (``MappedPrefix.head``: the receiver format's ``head_for(flag)`` ids, or a raw prompt's
``seq_prefix``, which every prompt must open with: refused otherwise) are the receiver's own native prefill of those
ids (``kvt.maps.bridge.HeadRows``), computed once per receiver and head; only the context is mapped, the question
piece is native (the prompt's split). An empty head (a raw prompt of a model without ``seq_prefix``, e.g. Qwen3
choice evals) leaves nothing native in the prefix.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from kvt.config.schema import BackendId, EvalRegistry, EvalSpec, JobConfig, MapDtype, OpenRouterEndpoint, PairConfig
from kvt.config.validate import scope_evals
from kvt.evals.base import ArmId, ArmRef
from kvt.maps import tokfeat
from kvt.maps.artifact import SlotMap
from kvt.maps.bridge import head_rows, mapped_cache, mapped_prefix
from kvt.models.base import ModelAdapter, NativeCache, PrefixProvider

__all__ = ["MAP_DTYPES", "ArtifactRef", "MappedPrefix", "NativePrefix", "native_backend", "prefix_provider",
           "resolve_arms"]

MAP_DTYPES: dict[str, torch.dtype] = {"bf16": torch.bfloat16, "fp32": torch.float32}


@dataclass(frozen=True)
class ArtifactRef:
    """Where a fitted map / trained control lives and what it is: ``key`` = its directory key (``run_key``, a legacy
    ``rc-<hash>``, or ``control_key``; path only) and ``digest`` (keyed into result_key)."""

    key: str
    digest: str


def _native_backend(pair: PairConfig, natives: Mapping[str, str], model: str,
                    endpoints: Mapping[str, OpenRouterEndpoint]) -> BackendId:
    if model not in natives:
        raise ValueError(f"{pair.name}: a native arm needs a backend (the pair's backends.natives or the job's "
                         f"natives) for {model!r}")
    return BackendId.parse(natives[model], endpoints)


def native_backend(configured: BackendId, spec: EvalSpec) -> BackendId:
    """The backend a native / qonly arm of ``spec`` runs on: the configured one on generate evals; local ``hf`` on
    CHOICE evals whatever is configured (option NLL needs prompt logprobs, which OpenRouter does not return; agent
    default 2026-10-24, docs/CANONICAL_RECIPE.md decision log, open for review)."""
    return BackendId(kind="hf") if spec.mode == "choice" else configured


def resolve_arms(pair: PairConfig, job: JobConfig, spec: EvalSpec, *, maps: Mapping[str, ArtifactRef],
                 controls: Mapping[str, ArtifactRef], endpoints: Mapping[str, OpenRouterEndpoint],
                 evals: EvalRegistry) -> tuple[ArmId, ...]:
    """The job's arms on eval ``spec`` of ``pair``, in config order (a glob expands in the job's map / control order).
    ``maps`` / ``controls`` = the fitted artifacts by name (every job map / control in scope must be present); entries
    whose scope (over the job's evals) leaves ``spec`` out are skipped, and qonly arms on every eval whose dataset is not
    long-input (``EvalSpec.input``: dropping a short prompt's "context" drops the question itself, e.g. a MATH-500
    problem). Natives of choice evals run locally (:func:`native_backend`)."""
    if spec.mode == "traces":
        raise ValueError(f"{spec.id}: traces evals have no pair arms (they are receiver rows for stage 2 / controls)")
    selection = job.eval_ids(evals)
    natives = {**pair.backends.natives, **job.natives}
    out: dict[str, ArmId] = {}
    for text in job.arms:
        ref = ArmRef.parse(text)
        if ref.kind in ("native", "qonly"):
            if ref.kind == "qonly" and spec.input != "long":
                continue        # the qonly floor is a long-context control: only on long-input datasets
            model = {"source": pair.source, "receiver": pair.receiver}.get(ref.name, ref.name)
            backend = native_backend(_native_backend(pair, natives, model, endpoints), spec)
            out.setdefault(text, ArmId(kind=ref.kind, label=text, model=model, backend=backend))
            continue
        entries = pair.maps if ref.kind == "map" else pair.controls
        names = [n for n in (job.maps if ref.kind == "map" else job.controls) if n in entries and ref.matches(n)]
        if not names:
            raise ValueError(f"{pair.name}: arm {text} matches no {ref.kind} of the job")
        for name in names:
            if spec.id not in scope_evals(entries[name], selection, evals):
                continue
            label = ref.label(name)
            if ref.kind == "map":
                if name not in maps:
                    raise KeyError(f"{pair.name}: map {name!r} has no fitted artifact")
                arm = ArmId(kind="mapped", label=label, model=pair.receiver, backend=BackendId(kind="hf"),
                            source=pair.source, pair=pair.name, map_digest=maps[name].digest,
                            map_dtype=spec.map_dtype, map_run_key=maps[name].key)
            else:
                if name not in controls:
                    raise KeyError(f"{pair.name}: control {name!r} has no trained checkpoint")
                arm = ArmId(kind="control", label=label, model=pair.source, backend=BackendId(kind="hf"),
                            pair=pair.name, ckpt_digest=controls[name].digest, control_key=controls[name].key)
            out.setdefault(label, arm)
    return tuple(out.values())


# ------------------------------------------------------------------------------------------------- prefixes
@dataclass
class NativePrefix:
    """The decoding model's own prefill of ``ids`` (``key`` groups requests sharing one document prefix)."""

    key: str
    ids: tuple[int, ...]

    @property
    def length(self) -> int:
        return len(self.ids)

    def build(self, receiver: ModelAdapter, chunk: int | None = None) -> NativeCache:
        """The receiver's prefill of the ids (in its own ``prefill_chunk`` forwards; ``chunk`` is not needed: the
        prefill holds no more than its cache)."""
        with torch.inference_mode():
            ids = torch.tensor([self.ids], dtype=torch.long, device=receiver.input_device)
            return receiver.prefill(ids).cache

    def pieces(self, receiver: ModelAdapter, chunk: int) -> Iterator[Tensor]:
        """The prefix ids, ``chunk`` at a time (the receiver prefills each on top of the ones before)."""
        yield from torch.tensor(self.ids, dtype=torch.long).split(chunk)

    def build_bytes(self) -> dict[torch.device, int]:
        """Nothing outside the receiver's pages: the pieces are prefilled into them."""
        return {}


@dataclass
class MappedPrefix:
    """The source's prefill of ``ids`` mapped into the receiver (module doc). ``head`` = the receiver's chat head ids
    (``ids`` open with them; those rows are the receiver's own, D27); None / empty = all mapped."""

    key: str
    ids: tuple[int, ...]
    source: ModelAdapter
    slot_map: SlotMap
    map_dtype: MapDtype
    head: tuple[int, ...] | None = None

    @property
    def length(self) -> int:
        return len(self.ids)

    def build(self, receiver: ModelAdapter, chunk: int | None = None) -> NativeCache:
        """The whole mapped cache (``mapped_prefix``). ``chunk`` = the receiver forward tokens the caller's memory
        plan allows (the padded engine's ``fill_limits``): the source then prefills in ranges sized as for
        :meth:`pieces` and each range is mapped as it comes, so the source's slots of the whole prefix never exist
        (nor, on a receiver with ``from_slot_stream``, the mapped slots of the whole prefix: ``mapped_prefix``; equal
        to the one-prefill build, None, up to the float noise of a chunked source prefill)."""
        src, step = (None, None) if chunk is None else self._sizes(receiver, chunk)
        with torch.inference_mode():
            return mapped_prefix(self.source, receiver, self.slot_map, torch.tensor([self.ids], dtype=torch.long),
                                 map_dtype=MAP_DTYPES[self.map_dtype], head=self.head, source_chunk=src,
                                 map_chunk=step)

    def _sizes(self, receiver: ModelAdapter, chunk: int, rows: int | None = None) -> tuple[int, int]:
        """(source tokens per forward, mapped tokens per map application) within the memory of a ``chunk``-token
        receiver forward (:meth:`pieces`): as many source tokens as their activations and slots fit (at most the
        source's ``prefill_chunk``), then as many mapped tokens as fit next to ``rows`` (default that many) source
        slots, counting their receiver cache and the mapped slots in the map dtype."""
        kv, act = self.source.capture_bytes()
        t = receiver.cache.bytes_per_token()
        dtype = MAP_DTYPES[self.map_dtype]
        budget = chunk * (receiver.capture_bytes()[1] or t)
        src = max(1, budget // (kv + act))
        src = min(src, self.source.prefill_chunk or src)
        m = src if rows is None else rows
        return src, max(1, (budget - m * kv) // (t + t * dtype.itemsize // receiver.dtype.itemsize))

    def pieces(self, receiver: ModelAdapter, chunk: int) -> Iterator[NativeCache]:
        """The mapped cache of consecutive token ranges, within the memory of a ``chunk``-token receiver forward: the
        source prefills as many tokens per forward as their activations and slots fit (all of a prefix that fits:
        one forward, as :meth:`build`; else ranges on its own growing cache, ``capture_chunks``), then the map and
        the receiver's RoPE run on sub-ranges of those slots (the mapped slots in the map dtype and their receiver
        cache per token; :meth:`_sizes`). Equal to :meth:`build` up to the float noise of a chunked source prefill
        (the map is row-wise). Runs under the caller's grad mode."""
        src, _ = self._sizes(receiver, chunk)
        dtype = MAP_DTYPES[self.map_dtype]
        ids = torch.tensor([self.ids], dtype=torch.long, device=self.source.input_device)
        head = head_rows(receiver, ids, self.head)
        start = 0
        for part in self.source.capture_chunks(ids, stride=1, chunk=src):
            m = int(next(x for per in part.values() for x in per if x is not None).shape[1])
            part = tokfeat.attach(part, self.source, ids, start=start, rows=m)   # switched on: id lookups
            step = self._sizes(receiver, chunk, rows=m)[1]
            for a in range(0, m, step):
                sub = {k: [None if x is None else x[:, a:a + step] for x in per] for k, per in part.items()}
                yield mapped_cache(sub, self.slot_map, receiver, map_dtype=dtype, frozen=False,
                                   positions=torch.arange(start + a, start + min(a + step, m)), head=head)
            start += m

    def build_bytes(self) -> dict[torch.device, int]:
        """The source's cache of the prefix, per source device: a piecewise build holds it until its last piece."""
        kv = self.source.capture_bytes()[0]
        devs = [torch.device(d) for d in self.source.layer_devices]
        return {d: self.length * kv * devs.count(d) // len(devs) for d in set(devs)}


def prefix_provider(arm: ArmId, key: str, ids: tuple[int, ...], *, source: ModelAdapter | None,
                    slot_map: SlotMap | None, head: tuple[int, ...] | None = None) -> PrefixProvider:
    """The prefix of ``ids`` under ``arm``: mapped arms need the loaded ``source`` and ``slot_map`` (at the arm's
    ``map_dtype``, the eval's) and the receiver's ``head`` ids of this prompt (:func:`kvt.evals.protocol.head_ids`;
    ``()`` = none); every other arm prefills natively on the decoding model (control arms: the adapted source passed
    to ``build``)."""
    if arm.kind == "mapped":
        if source is None or slot_map is None or arm.map_dtype is None:
            raise ValueError(f"{arm.label}: a mapped prefix needs the source adapter and the map")
        if head is None:
            raise ValueError(f"{arm.label}: a mapped prefix needs the receiver's head ids (D27; () = none)")
        return MappedPrefix(key=key, ids=ids, source=source, slot_map=slot_map, map_dtype=arm.map_dtype, head=head)
    return NativePrefix(key=key, ids=ids)
