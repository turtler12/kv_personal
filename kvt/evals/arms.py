"""Arms: the pair's arm grammar resolved to ``ArmId``s, the own-task rule, and the document prefix each arm decodes
on (adapter-generic ``PrefixProvider``s).

Grammar (``PairConfig.evals.arms``): ``native:source|receiver|<model>`` and ``qonly:<same>`` (the model's declared
backend, ``BackendsConfig.natives``), ``map:<name or glob>``, ``control:<name or glob>``. A mapped arm decodes on the
receiver from the source's mapped prefix; a control arm is the source with its LoRA / FT weights, decoding alone.

**Own task** (DECISIONS #21, as in the 1013 plots): a task-specific map (trace stage 2 or ``task:<bench>`` stage-1
docs) or control runs only on the evals of ITS bench with the thinking flag of its training traces / prompts eval
(e.g. ``task_quality`` on ``quality_think``, not on ``quality_off``); generic maps run on every eval.

Prefixes (``PrefixProvider.build(receiver)`` -> a batch-1 cache at positions [0, length)):

* :class:`NativePrefix`: the decoding model prefills the prefix ids itself (native, qonly, control arms).
* :class:`MappedPrefix`: the source prefills, ``to_slots`` (RoPE-free), ``SlotMap.apply`` at the eval's
  ``map_dtype``, then ``receiver.from_slots`` re-applies the receiver's RoPE in the receiver's dtype (old
  ``arm.bridged_prefix_cache`` with ``bridge="mapped"``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from kvt.config.schema import (
    BackendId,
    ControlConfig,
    EvalRegistry,
    EvalSpec,
    LoraKLControl,
    MapDtype,
    MethodConfig,
    OpenRouterEndpoint,
    PairConfig,
    TraceData,
)
from kvt.evals.base import ArmId, ArmRef
from kvt.maps.artifact import SlotMap
from kvt.models.base import ModelAdapter, NativeCache, PrefixProvider

__all__ = ["ArtifactRef", "MappedPrefix", "NativePrefix", "TaskScope", "adapter_dtype", "control_scope", "map_scope",
           "prefix_provider", "resolve_arms", "torch_dtype"]


@dataclass(frozen=True)
class ArtifactRef:
    """Where a fitted map / trained control lives and what it is: ``key`` = its directory key (``run_key``, a legacy
    ``rc-<hash>``, or ``control_key``; path only) and ``digest`` (keyed into result_key)."""

    key: str
    digest: str


@dataclass(frozen=True)
class TaskScope:
    """The evals a task-specific arm runs on: ``bench`` with thinking flag ``thinking``."""

    bench: str
    thinking: bool

    def admits(self, spec: EvalSpec) -> bool:
        return spec.bench == self.bench and spec.thinking == self.thinking


def _traces_thinking(evals: EvalRegistry, bench: str, traces_eval: str | None) -> bool:
    if traces_eval is not None:
        return evals.evals[traces_eval].thinking
    found = [e for e in evals.evals.values() if e.mode == "traces" and e.bench == bench]
    if len(found) != 1:
        raise ValueError(f"task bench {bench!r}: expected one traces eval, found {[e.id for e in found]}")
    return found[0].thinking


def map_scope(method: MethodConfig, evals: EvalRegistry) -> TaskScope | None:
    """The own-task scope of a map recipe, None for a generic map. Task = the trace stage-2 data's bench, else the
    ``task`` stage-1 doc source; thinking = its traces eval's (the bench's one traces eval for stage-1-only maps)."""
    s2 = method.stage2
    if s2 is not None and isinstance(s2.data, TraceData):
        return TaskScope(s2.data.task, _traces_thinking(evals, s2.data.task, s2.data.traces_eval))
    docs = method.stage1.docs
    if docs.source == "task":
        return TaskScope(docs.name, _traces_thinking(evals, docs.name, None))
    return None


def control_scope(control: ControlConfig, evals: EvalRegistry) -> TaskScope:
    """Controls are task-specific: A+LoRA = its traces eval's bench / thinking; A+FT = its prompts eval's."""
    if isinstance(control, LoraKLControl):
        return TaskScope(control.task, _traces_thinking(evals, control.task, control.data.traces_eval))
    spec = evals.evals[control.prompts_eval]
    return TaskScope(spec.bench, spec.thinking)


def _model_of(pair: PairConfig, who: str) -> str:
    return pair.source if who == "source" else pair.receiver if who == "receiver" else who


def resolve_arms(pair: PairConfig, spec: EvalSpec, *, maps: Mapping[str, ArtifactRef],
                 controls: Mapping[str, ArtifactRef], endpoints: Mapping[str, OpenRouterEndpoint],
                 evals: EvalRegistry) -> tuple[ArmId, ...]:
    """The pair's arms on eval ``spec``, in config order (a glob expands in the pair's map / control order). ``maps``
    / ``controls`` = the fitted artifacts by name (every configured map / control an arm names must be present);
    own-task arms outside their scope are left out, and qonly arms on evals without a context split. Choice evals run
    locally only (an OpenRouter native is refused)."""
    if spec.mode == "traces":
        raise ValueError(f"{spec.id}: traces evals have no pair arms (they are receiver rows for stage 2 / controls)")
    out: list[ArmId] = []
    seen: set[str] = set()

    def add(arm: ArmId) -> None:
        if arm.label not in seen:
            seen.add(arm.label)
            out.append(arm)

    for text in pair.evals.arms:
        ref = ArmRef.parse(text)
        if ref.kind in ("native", "qonly"):
            if ref.kind == "qonly" and spec.split != "ctx":
                continue        # no context to drop (short QA): the qonly floor is a long-context control
            model = _model_of(pair, ref.name)
            if model not in pair.backends.natives:
                raise ValueError(f"{pair.name}: arm {text} needs a backends.natives entry for {model!r}")
            backend = BackendId.parse(pair.backends.natives[model], endpoints)
            if spec.mode == "choice" and backend.kind != "hf":
                raise ValueError(f"{spec.id}: choice evals run locally; {text} is on {backend.spec_str()}")
            add(ArmId(kind=ref.kind, label=text, model=model, backend=backend))
        elif ref.kind == "map":
            names = [n for n in pair.maps if ref.matches(n)]
            if not names:
                raise ValueError(f"{pair.name}: arm {text} matches no map")
            for name in names:
                scope = map_scope(pair.maps[name].method, evals)
                if scope is not None and not scope.admits(spec):
                    continue
                if name not in maps:
                    raise KeyError(f"{pair.name}: map {name!r} has no fitted artifact")
                add(ArmId(kind="mapped", label=f"map:{name}", model=pair.receiver, backend=BackendId(kind="hf"),
                          source=pair.source, pair=pair.name, map_digest=maps[name].digest, map_dtype=spec.map_dtype,
                          map_run_key=maps[name].key))
        else:
            names = [n for n in pair.controls if ref.matches(n)]
            if not names:
                raise ValueError(f"{pair.name}: arm {text} matches no control")
            for name in names:
                if not control_scope(pair.controls[name], evals).admits(spec):
                    continue
                if name not in controls:
                    raise KeyError(f"{pair.name}: control {name!r} has no trained checkpoint")
                add(ArmId(kind="control", label=f"control:{name}", model=pair.source, backend=BackendId(kind="hf"),
                          pair=pair.name, ckpt_digest=controls[name].digest, control_key=controls[name].key))
    return tuple(out)


# ------------------------------------------------------------------------------------------------- prefixes
_DTYPES: dict[str, torch.dtype] = {"bf16": torch.bfloat16, "fp32": torch.float32}


def torch_dtype(map_dtype: MapDtype) -> torch.dtype:
    return _DTYPES[map_dtype]


def adapter_dtype(adapter: ModelAdapter) -> torch.dtype:
    """The compute dtype of a loaded model: the adapter's ``dtype`` when it has one, else its embedding weights'."""
    dt = getattr(adapter, "dtype", None)
    if isinstance(dt, torch.dtype):
        return dt
    emb = adapter.model.get_input_embeddings()
    return emb.weight.dtype


def _ids_tensor(ids: Sequence[int], adapter: ModelAdapter) -> torch.Tensor:
    return torch.tensor([list(ids)], dtype=torch.long, device=adapter.input_device)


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
            return receiver.prefill(_ids_tensor(self.ids, receiver)).cache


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
            cache = self.source.prefill(_ids_tensor(self.ids, self.source)).cache
            slots = self.source.to_slots(cache)
            del cache
            mapped = self.slot_map.apply(slots, dtype=torch_dtype(self.map_dtype))
            del slots
            positions = torch.arange(self.length, dtype=torch.long, device=receiver.input_device)
            return receiver.from_slots(mapped, positions=positions, dtype=adapter_dtype(receiver), frozen=False)


def prefix_provider(arm: ArmId, key: str, ids: tuple[int, ...], *, source: ModelAdapter | None,
                    slot_map: SlotMap | None, spec: EvalSpec) -> PrefixProvider:
    """The prefix of ``ids`` under ``arm``: mapped arms need the loaded ``source`` and ``slot_map``; every other arm
    prefills natively on the decoding model (control arms: the adapted source passed to ``build``)."""
    if arm.kind == "mapped":
        if source is None or slot_map is None:
            raise ValueError(f"{arm.label}: a mapped prefix needs the source adapter and the map")
        if arm.map_dtype != spec.map_dtype:
            raise ValueError(f"{arm.label}: arm map_dtype {arm.map_dtype} != eval {spec.map_dtype}")
        return MappedPrefix(key=key, ids=ids, source=source, slot_map=slot_map, map_dtype=spec.map_dtype)
    return NativePrefix(key=key, ids=ids)
