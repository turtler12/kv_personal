"""Arms: the pair's arm grammar resolved to ``ArmId``s per eval, and the document prefix each arm decodes on
(adapter-generic ``PrefixProvider``s).

Grammar (``PairConfig.arms``, DECISIONS #25): ``native:source|receiver|<model>`` and ``qonly:<same>`` (the model's
declared backend, ``BackendsConfig.natives``; a model with a declared ``legacy`` native set resolves to that read-only
multi-provider backend), ``map:<name or glob>``, ``control:<name or glob>``. A mapped arm decodes on the receiver from
the source's mapped prefix; a control arm is the source with its LoRA / FT weights, decoding alone. A map / control
arm runs on the evals its entry's ``evals`` scope allows (``kvt.config.validate.scope_evals``: ``selection``,
``own_task`` = its bench with its training data's thinking flag, or a list; DECISIONS #21).

Prefixes (``PrefixProvider.build(receiver)`` -> a batch-1 cache at positions [0, length)):

* :class:`NativePrefix`: the decoding model prefills the prefix ids itself (native, qonly, control arms).
* :class:`MappedPrefix`: the source's prefill mapped into the receiver (``kvt.maps.bridge.mapped_prefix`` at the
  eval's ``map_dtype``; old ``arm.bridged_prefix_cache`` with ``bridge="mapped"``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from kvt.config.schema import BackendId, EvalRegistry, EvalSpec, MapDtype, OpenRouterEndpoint, PairConfig
from kvt.config.validate import scope_evals
from kvt.evals.base import ArmId, ArmRef
from kvt.maps.artifact import SlotMap
from kvt.maps.bridge import mapped_prefix
from kvt.models.base import ModelAdapter, NativeCache, PrefixProvider

__all__ = ["MAP_DTYPES", "ArtifactRef", "MappedPrefix", "NativePrefix", "prefix_provider", "resolve_arms"]

MAP_DTYPES: dict[str, torch.dtype] = {"bf16": torch.bfloat16, "fp32": torch.float32}


@dataclass(frozen=True)
class ArtifactRef:
    """Where a fitted map / trained control lives and what it is: ``key`` = its directory key (``run_key``, a legacy
    ``rc-<hash>``, or ``control_key``; path only) and ``digest`` (keyed into result_key)."""

    key: str
    digest: str


def _native_backend(pair: PairConfig, model: str, endpoints: Mapping[str, OpenRouterEndpoint]) -> BackendId:
    legacy = pair.backends.legacy.get(f"native:{model}")
    if legacy:
        return BackendId.legacy_set(legacy, endpoints)
    if model not in pair.backends.natives:
        raise ValueError(f"{pair.name}: a native arm needs a backends.natives entry for {model!r}")
    return BackendId.parse(pair.backends.natives[model], endpoints)


def resolve_arms(pair: PairConfig, spec: EvalSpec, *, maps: Mapping[str, ArtifactRef],
                 controls: Mapping[str, ArtifactRef], endpoints: Mapping[str, OpenRouterEndpoint],
                 evals: EvalRegistry) -> tuple[ArmId, ...]:
    """The pair's arms on eval ``spec``, in config order (a glob expands in the pair's map / control order). ``maps``
    / ``controls`` = the fitted artifacts by name (every configured map / control in scope must be present); entries
    whose scope leaves ``spec`` out are skipped, and qonly arms on evals without a context split. Choice evals run
    locally only (an OpenRouter native is refused)."""
    if spec.mode == "traces":
        raise ValueError(f"{spec.id}: traces evals have no pair arms (they are receiver rows for stage 2 / controls)")
    selection = pair.evals.resolve(evals.suites)
    out: dict[str, ArmId] = {}
    for text in pair.arms:
        ref = ArmRef.parse(text)
        if ref.kind in ("native", "qonly"):
            if ref.kind == "qonly" and spec.split != "ctx":
                continue        # no context to drop (short QA): the qonly floor is a long-context control
            model = {"source": pair.source, "receiver": pair.receiver}.get(ref.name, ref.name)
            backend = _native_backend(pair, model, endpoints)
            if spec.mode == "choice" and backend.kind != "hf":
                raise ValueError(f"{spec.id}: choice evals run locally; {text} is on {backend.spec_str()}")
            out.setdefault(text, ArmId(kind=ref.kind, label=text, model=model, backend=backend))
            continue
        entries = pair.maps if ref.kind == "map" else pair.controls
        names = [n for n in entries if ref.matches(n)]
        if not names:
            raise ValueError(f"{pair.name}: arm {text} matches no {ref.kind}")
        for name in names:
            if spec.id not in scope_evals(entries[name], selection, evals):
                continue
            label = f"{ref.kind}:{name}"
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

    def build(self, receiver: ModelAdapter) -> NativeCache:
        with torch.inference_mode():
            ids = torch.tensor([self.ids], dtype=torch.long, device=receiver.input_device)
            return receiver.prefill(ids).cache


@dataclass
class MappedPrefix:
    """The source's prefill of ``ids`` mapped into the receiver (module doc)."""

    key: str
    ids: tuple[int, ...]
    source: ModelAdapter
    slot_map: SlotMap
    map_dtype: MapDtype

    @property
    def length(self) -> int:
        return len(self.ids)

    def build(self, receiver: ModelAdapter) -> NativeCache:
        with torch.inference_mode():
            return mapped_prefix(self.source, receiver, self.slot_map, torch.tensor([self.ids], dtype=torch.long),
                                 map_dtype=MAP_DTYPES[self.map_dtype])


def prefix_provider(arm: ArmId, key: str, ids: tuple[int, ...], *, source: ModelAdapter | None,
                    slot_map: SlotMap | None) -> PrefixProvider:
    """The prefix of ``ids`` under ``arm``: mapped arms need the loaded ``source`` and ``slot_map`` (at the arm's
    ``map_dtype``, the eval's); every other arm prefills natively on the decoding model (control arms: the adapted
    source passed to ``build``)."""
    if arm.kind == "mapped":
        if source is None or slot_map is None or arm.map_dtype is None:
            raise ValueError(f"{arm.label}: a mapped prefix needs the source adapter and the map")
        return MappedPrefix(key=key, ids=ids, source=source, slot_map=slot_map, map_dtype=arm.map_dtype)
    return NativePrefix(key=key, ids=ids)
