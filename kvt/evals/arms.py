"""Arms: a job's arm grammar resolved to ``ArmId``s per eval, and the document prefix each arm decodes on.

Grammar: ``native:<model>``, ``qonly:<model>``, ``map:<name|glob>``, ``control:<name|glob>``. In every mapped arm the
receiver's own native prefill serves the prompt's leading chat head; only the context is mapped and the question is
native (docs/CANONICAL_RECIPE.md section 2).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from kvt.config.schema import (
    BackendId,
    EvalRegistry,
    EvalSpec,
    JobConfig,
    MapDtype,
    OpenRouterEndpoint,
    PairConfig,
    VllmServer,
)
from kvt.config.validate import job_natives, scope_evals
from kvt.evals.base import ArmId, ArmRef, gain_label, gain_layers_label, oracle_label, rerun_label
from kvt.maps import tokfeat
from kvt.maps.artifact import SlotMap
from kvt.maps.bridge import head_rows, mapped_cache, mapped_prefix
from kvt.models.base import ModelAdapter, NativeCache, PrefixProvider

__all__ = ["MAP_DTYPES", "ArtifactRef", "MappedPrefix", "NativePrefix", "native_backend", "prefix_provider",
           "resolve_arms"]

MAP_DTYPES: dict[str, torch.dtype] = {"bf16": torch.bfloat16, "fp32": torch.float32}
BUILD_RANGE = 4096
"""Most source tokens per range of a mapped prefix built on a fixed decode state (sizing only)."""


@dataclass(frozen=True)
class ArtifactRef:
    """Where a fitted map / trained control lives: ``key`` = directory key (path only); ``digest`` enters result_key."""

    key: str
    digest: str


def _native_backend(pair: PairConfig, natives: Mapping[str, str], model: str,
                    endpoints: Mapping[str, OpenRouterEndpoint],
                    servers: Mapping[str, VllmServer] | None = None) -> BackendId:
    if model not in natives:
        raise ValueError(f"{pair.name}: a native arm needs a backend (the pair's backends.natives or the job's "
                         f"natives) for {model!r}")
    return BackendId.parse(natives[model], endpoints, servers)


def native_backend(configured: BackendId, spec: EvalSpec) -> BackendId:
    """Backend of a native / qonly / mapped arm: the configured one on generate evals; local ``hf`` on choice evals
    (option NLL needs prompt logprobs)."""
    return BackendId(kind="hf") if spec.mode == "choice" else configured


def resolve_arms(pair: PairConfig, job: JobConfig, spec: EvalSpec, *, maps: Mapping[str, ArtifactRef],
                 controls: Mapping[str, ArtifactRef], endpoints: Mapping[str, OpenRouterEndpoint],
                 evals: EvalRegistry, servers: Mapping[str, VllmServer] | None = None) -> tuple[ArmId, ...]:
    """The job's arms on eval ``spec`` of ``pair``, in config order; skips out-of-scope entries and qonly arms on
    datasets that are not long-input."""
    if spec.mode == "traces":
        raise ValueError(f"{spec.id}: traces evals have no pair arms (they are receiver rows for stage 2 / controls)")
    selection = job.eval_ids(evals)
    natives = job_natives(pair, job)
    mapped = native_backend(BackendId.parse(job.mapped or pair.backends.mapped, endpoints, servers), spec)
    src = BackendId.parse(job.source_backend or pair.backends.source, endpoints, servers)
    out: dict[str, ArmId] = {}
    for text in job.arms:
        ref = ArmRef.parse(text)
        if ref.kind in ("native", "qonly"):
            if ref.kind == "qonly" and spec.input != "long":
                continue  # qonly is a long-context control
            model = {"source": pair.source, "receiver": pair.receiver}.get(ref.name, ref.name)
            backend = native_backend(_native_backend(pair, natives, model, endpoints, servers), spec)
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
                arm = ArmId(kind="mapped", label=label, model=pair.receiver, backend=mapped,
                            source=pair.source, pair=pair.name, map_digest=maps[name].digest,
                            map_dtype=spec.map_dtype, map_run_key=maps[name].key,
                            source_backend=None if src.kind == "hf" else src)
                if job.oracle_native:
                    out.setdefault(label, arm)
                    mix = None if job.oracle_mix == 1.0 else float(job.oracle_mix)
                    op = None if job.oracle_op == "blend" else job.oracle_op
                    tau = (None if job.oracle_tau is None or (job.oracle_tau == 1.0 and job.oracle_swap != "scale")
                           else float(job.oracle_tau))
                    label = oracle_label(label, job.oracle_native, mix, op, tau, blend=job.oracle_blend,
                                         swap=job.oracle_swap)
                    arm = replace(arm, label=label, native_slots=tuple(job.oracle_native), native_mix=mix,
                                  native_op=op, native_tau=tau, native_blend=job.oracle_blend,
                                  native_swap=job.oracle_swap)
                elif job.rerun_tag is not None:   # experiment-only: replaces the plain arm with a fresh result key
                    label = rerun_label(label, job.rerun_tag)
                    arm = replace(arm, label=label, rerun_tag=job.rerun_tag)
                else:   # experiment-only map-side knobs: the plain arm, plus the overlay THEN the gain applied on top
                    if job.map_overlay or job.map_gain != 1.0 or job.map_gain_layers:
                        out.setdefault(label, arm)
                    if job.map_overlay:   # map overlay: map:<name>+kgmlp@<sha8>
                        from kvt.maps.overlay import overlay_label, overlay_sha

                        sha = overlay_sha(job.map_overlay)
                        label = overlay_label(label, sha)
                        arm = replace(arm, label=label, map_overlay=sha, map_overlay_path=str(job.map_overlay))
                    if job.map_gain_layers:   # per-layer gains: ...*<slots>@xL<hash6>
                        lay = tuple(sorted((int(k), float(g)) for k, g in job.map_gain_layers.items()))
                        label = gain_layers_label(label, tuple(job.map_gain_slots), lay)
                        arm = replace(arm, label=label, map_gain_slots=tuple(job.map_gain_slots), map_gain_layers=lay)
                    elif job.map_gain != 1.0:   # scalar gain: ...*<slots>@x<g>
                        label = gain_label(label, tuple(job.map_gain_slots), float(job.map_gain))
                        arm = replace(arm, label=label, map_gain=float(job.map_gain),
                                      map_gain_slots=tuple(job.map_gain_slots))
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
        """The receiver's prefill of the ids in forwards of at most ``chunk`` and its ``prefill_chunk`` tokens."""
        step = min((c for c in (chunk, receiver.prefill_chunk) if c), default=None)
        with torch.inference_mode():
            ids = torch.tensor([self.ids], dtype=torch.long, device=receiver.input_device)
            return receiver.prefill(ids, chunk=step).cache

    def pieces(self, receiver: ModelAdapter, chunk: int) -> Iterator[Tensor]:
        """The prefix ids, ``chunk`` at a time (the receiver prefills each on top of the ones before)."""
        yield from torch.tensor(self.ids, dtype=torch.long).split(chunk)

    def build_bytes(self, receiver: ModelAdapter) -> dict[torch.device, int]:
        """Nothing outside the receiver's cache: its ``chunk``-token forwards live in the fill memory."""
        return {}


@dataclass
class MappedPrefix:
    """The source's prefill of ``ids`` mapped into the receiver; ``head`` rows (the receiver's chat head) stay
    native."""

    key: str
    ids: tuple[int, ...]
    source: ModelAdapter
    slot_map: SlotMap
    map_dtype: MapDtype
    head: tuple[int, ...] | None = None
    native: tuple[str, ...] | None = None
    """Experiment-only oracle (``ArmId.native_slots``): these receiver slots come from the receiver's own prefill."""
    blend: float | None = None
    """With ``native`` (``ArmId.native_blend``): those slots are ``native + blend * (mapped - native)``."""
    swap: str | None = None
    """With ``native`` (``ArmId.native_swap``): one property of each mapped row swapped native (``bridge.swap_rows``)."""
    mix: float | None = None
    """Oracle blend (``ArmId.native_mix``): those slots = mapped + mix * (native - mapped); None = native."""
    op: str | None = None
    """Oracle swap op (``ArmId.native_op``, ``kvt.maps.bridge._put_native``); None = blend."""
    tau: float | None = None
    """Op or swap ``scale`` (``ArmId.native_tau``): those slots = tau * mapped."""
    gain: float | None = None
    """Map-side gain (``ArmId.map_gain``): mapped rows of ``gain_slots`` * gain; native head rows unscaled."""
    gain_slots: tuple[str, ...] | None = None
    gain_layers: tuple[tuple[int, float], ...] | None = None
    """Per-layer map-side gains (``ArmId.map_gain_layers``) of ``gain_slots``; unlisted layers unscaled."""

    @property
    def length(self) -> int:
        return len(self.ids)

    def build(self, receiver: ModelAdapter, chunk: int | None = None) -> NativeCache:
        """The whole mapped cache, built in :meth:`build_range` source ranges mapped in one application each; equal
        to a one-prefill build up to float noise."""
        src = None if chunk is None and not self.native else self.build_range(receiver, chunk)
        with torch.inference_mode():
            return mapped_prefix(self.source, receiver, self.slot_map, torch.tensor([self.ids], dtype=torch.long),
                                 map_dtype=MAP_DTYPES[self.map_dtype], head=self.head, source_chunk=src,
                                 native=self.native, mix=self.mix, op=self.op, tau=self.tau,
                                 blend=self.blend, swap=self.swap,
                                 gain=self.gain, gain_slots=self.gain_slots, gain_layers=self.gain_layers)

    def build_range(self, receiver: ModelAdapter, chunk: int | None = None) -> int:
        """Source tokens per :meth:`build` range: at most :data:`BUILD_RANGE` and the source's ``prefill_chunk``,
        and with ``chunk`` within a ``chunk``-token receiver forward's memory."""
        cap = min(self.length, BUILD_RANGE, self.source.prefill_chunk or BUILD_RANGE)
        if chunk is None:
            return cap
        budget = chunk * (receiver.capture_bytes()[1] or receiver.cache.bytes_per_token())
        return max(1, min(cap, budget // self.range_bytes(receiver)))

    def range_bytes(self, receiver: ModelAdapter) -> int:
        """Peak bytes per source token of a :meth:`build` range: its capture piece plus the larger of the source
        forward's activations (unknown: the piece again) and its mapped slots (map-dtype output and its cast) with
        one layer map's input and intermediates."""
        kv, act = self.source.capture_bytes()
        dtype = MAP_DTYPES[self.map_dtype]
        out = 0
        for s in receiver.cache.mapped_slots:
            n = s.width * len(s.layers)
            cast = s.rope is None and dtype != receiver.dtype
            out += n * dtype.itemsize + (n * receiver.dtype.itemsize if cast else 0)
        layer = max((m.d_in + 2 * m.d_out + (2 * m.mlp.hidden * m.mlp.depth if m.mlp is not None else 0)
                     for m in self.slot_map.layers), default=0)
        return kv + max(act or kv, out + layer * dtype.itemsize)

    def _sizes(self, receiver: ModelAdapter, chunk: int, rows: int | None = None) -> tuple[int, int]:
        """(source tokens per forward, mapped tokens per map application) that fit the memory of a ``chunk``-token
        receiver forward."""
        kv, act = self.source.capture_bytes()
        t = receiver.cache.bytes_per_token()
        dtype = MAP_DTYPES[self.map_dtype]
        budget = chunk * (receiver.capture_bytes()[1] or t)
        src = max(1, budget // (kv + act))
        src = min(src, self.source.prefill_chunk or src)
        m = src if rows is None else rows
        return src, max(1, (budget - m * kv) // (t + t * dtype.itemsize // receiver.dtype.itemsize))

    def pieces(self, receiver: ModelAdapter, chunk: int) -> Iterator[NativeCache]:
        """Mapped cache of consecutive token ranges within a ``chunk``-token receiver forward's memory; equals
        :meth:`build` up to float noise. Runs under the caller's grad mode."""
        if self.native:
            raise ValueError("native_slots: the pieces() build does not splice native slots (build() does)")
        src, _ = self._sizes(receiver, chunk)
        dtype = MAP_DTYPES[self.map_dtype]
        ids = torch.tensor([self.ids], dtype=torch.long, device=self.source.input_device)
        head = head_rows(receiver, ids, self.head)
        start = 0
        for part in self.source.capture_chunks(ids, stride=1, chunk=src):
            m = int(next(x for per in part.values() for x in per if x is not None).shape[1])
            part = tokfeat.attach(part, self.source, ids, start=start, rows=m)
            step = self._sizes(receiver, chunk, rows=m)[1]
            for a in range(0, m, step):
                sub = {k: [None if x is None else x[:, a:a + step] for x in per] for k, per in part.items()}
                yield mapped_cache(sub, self.slot_map, receiver, map_dtype=dtype, frozen=False,
                                   positions=torch.arange(start + a, start + min(a + step, m)), head=head,
                                   gain=self.gain, gain_slots=self.gain_slots, gain_layers=self.gain_layers)
            start += m

    def build_bytes(self, receiver: ModelAdapter) -> dict[torch.device, int]:
        """Per source device: the source's cache of the prefix (held until the last piece), plus on a fixed decode
        state one :meth:`build` range."""
        held = self.source.stream_bytes(self.length)
        if not getattr(receiver, "paged_decode", False):
            held += self.build_range(receiver) * self.range_bytes(receiver)
        if self.native:   # the oracle's receiver capture (its cache: windowed on sliding layers), the whole built
            # cache (build(), copied into a paged state's pages), plus one recorded piece
            nat = min(receiver.stream_bytes(self.length), receiver.cache_bytes(self.length))
            kept = receiver.dtype.itemsize * sum(s.width * len(s.layers) for s in receiver.cache.slots
                                                 if s.name in self.native)   # the recorded piece keeps these slots
            held += 2 * nat + self.build_range(receiver) * (kept + receiver.capture_bytes()[1])
            # its source capture holds its (windowed) cache too, not every slot at full length (oracle sizing only)
            held -= self.source.stream_bytes(self.length) - min(self.source.stream_bytes(self.length),
                                                                self.source.cache_bytes(self.length))
        devs = [torch.device(d) for d in self.source.layer_devices]
        return {d: held * devs.count(d) // len(devs) for d in set(devs)}


def prefix_provider(arm: ArmId, key: str, ids: tuple[int, ...], *, source: ModelAdapter | None,
                    slot_map: SlotMap | None, head: tuple[int, ...] | None = None) -> PrefixProvider:
    """The prefix of ``ids`` under ``arm``: mapped arms need ``source``, ``slot_map`` and the receiver's ``head`` ids;
    others prefill natively."""
    if arm.kind == "mapped":
        if source is None or slot_map is None or arm.map_dtype is None:
            raise ValueError(f"{arm.label}: a mapped prefix needs the source adapter and the map")
        if head is None:
            raise ValueError(f"{arm.label}: a mapped prefix needs the receiver's head ids (D27; () = none)")
        return MappedPrefix(key=key, ids=ids, source=source, slot_map=slot_map, map_dtype=arm.map_dtype, head=head,
                            native=arm.native_slots, mix=arm.native_mix, op=arm.native_op, tau=arm.native_tau,
                            blend=arm.native_blend, swap=arm.native_swap,
                            gain=arm.map_gain, gain_slots=arm.map_gain_slots, gain_layers=arm.map_gain_layers)
    return NativePrefix(key=key, ids=ids)
