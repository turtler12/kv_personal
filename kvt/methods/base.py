"""Method plug-ins: the Stage1 / Stage2 protocols, their contexts, registries and the capability check.
Owner: phase 1. Plug-ins: ``reldepth_ridge``, ``topk_ridge``, ``recolor``, ``rwridge`` (agent C), ``kl_distill``
(agent D), ``attn_calib`` (agent E). ``kvt/fit.py`` runs stage 1 -> stage 2 -> save SlotMap + record.

A plug-in class declares ``kind`` (= its config's ``kind``), ``Config`` (its config dataclass in
``kvt.config.schema``), ``requires`` (receiver capabilities) and is registered with ``@register_stage1`` /
``@register_stage2``. Any stage-1 x stage-2 combination is legal when :func:`check_capabilities` passes.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, TypeVar

from kvt.config.schema import ConfigError, MethodConfig
from kvt.models.base import Capability, CapabilityError, ModelAdapter, route_table, routing

if TYPE_CHECKING:
    from kvt.config.schema import ModelSpec, PairConfig, SpeedConfig
    from kvt.data.base import DocSet, Example
    from kvt.maps.artifact import SlotMap
    from kvt.models.base import CacheSpec, Routing
    from kvt.stats.base import CaptureSet, FeatureGroup, Moments
    from kvt.store.checkpoint import Checkpoint
    from kvt.train.base import Stage2Data, StopSignal, TeacherMemo

Record = Mapping[str, object]
"""JSON-serialisable record a stage returns (k decision, NRMSE, curves, selected step...), stored in record.json."""


@dataclass
class Stage1Context:
    """Everything a stage-1 fit may use; heavy parts are lazy (called only by plug-ins that need them).

    ``moments()`` restores the durable stats (``stats/<pair>/<stats_key>``) or computes them (resumable);
    ``captures()`` = hot per-doc captures (rwridge); ``models()`` loads (source, receiver) adapters on the fit layout
    (select_k, NRMSE, rwridge attention mass); ``docs()`` = the stage-1 DocSet (held-out docs = ``select``)."""

    pair: PairConfig
    map_name: str
    method: MethodConfig
    src_spec: ModelSpec
    tgt_spec: ModelSpec
    src_cache: CacheSpec
    tgt_cache: CacheSpec
    routing: Routing
    groups: tuple[FeatureGroup, ...]
    docs: Callable[[], DocSet]
    moments: Callable[[], Moments]
    captures: Callable[[], CaptureSet]
    models: Callable[[], tuple[ModelAdapter, ModelAdapter]]
    ckpt: Checkpoint
    speed: SpeedConfig
    log: Callable[[str], None]


@dataclass
class Stage2Context:
    """Loaded models (fit layout), resolved data, the teacher memo, resume state, speed knobs and the stop signal.

    ``rollout(base, prompts)`` = student continuations (``cont.source`` / ``heldout_source`` = ``student``): the
    receiver decoding over ``base``'s mapped prefix of each prompt-only example (``cont`` empty), through a local
    generator on the already loaded models (``LocalGenerator.from_adapter``), sampling = the receiver's
    ``ModelSpec.sampling.for_thinking`` of the example's thinking flag, budget = ``cont.length`` minus the
    assistant-open tail, seed rule = the answer set's (item_seed of the example's seed index). Returns the examples
    with ``cont`` = tail + rollout ids, in input order. Plug-ins that never use student continuations ignore it."""

    pair: PairConfig
    map_name: str
    method: MethodConfig
    src: ModelAdapter
    tgt: ModelAdapter
    data: Stage2Data
    teacher: TeacherMemo
    rollout: Callable[[SlotMap, Sequence[Example]], tuple[Example, ...]]
    ckpt: Checkpoint
    speed: SpeedConfig
    stop: StopSignal
    log: Callable[[str], None]


class Stage1(Protocol):
    """A closed-form base fit: moments (or captures) -> SlotMap. Plug-ins that fit a k grid (topk_ridge, rwridge)
    call ``kvt.methods.select_k.select`` (canonical rule, resumable per (k, doc)); NRMSE is diagnostic only."""

    kind: ClassVar[str]
    Config: ClassVar[type]
    requires: ClassVar[Capability]
    stats: ClassVar[Literal["moments", "captures"]]
    target_cov: ClassVar[bool]

    def fit(self, cfg: object, ctx: Stage1Context) -> tuple[SlotMap, Record]: ...


class Stage2(Protocol):
    """A learned stage on top of the stage-1 map; returns the folded SlotMap (best checkpoint by held-out forward KL)
    and its record. Resume through ``ctx.ckpt``; honour ``ctx.stop``."""

    kind: ClassVar[str]
    Config: ClassVar[type]
    requires: ClassVar[Capability]

    def train(self, cfg: object, base: SlotMap, ctx: Stage2Context) -> tuple[SlotMap, Record]: ...


STAGE1: dict[str, type[Stage1]] = {}
STAGE2: dict[str, type[Stage2]] = {}
_PLUGIN_MODULES = ("reldepth_ridge", "topk_ridge", "recolor", "rwridge", "kl_distill", "attn_calib")

_S1 = TypeVar("_S1", bound=type)
_S2 = TypeVar("_S2", bound=type)


def register_stage1(cls: _S1) -> _S1:
    """Class decorator: add a Stage1 plug-in under ``cls.kind``."""
    kind = cls.kind  # type: ignore[attr-defined]
    if kind in STAGE1 and STAGE1[kind] is not cls:
        raise ValueError(f"stage-1 kind {kind!r} registered twice")
    STAGE1[kind] = cls  # type: ignore[assignment]
    return cls


def register_stage2(cls: _S2) -> _S2:
    """Class decorator: add a Stage2 plug-in under ``cls.kind``."""
    kind = cls.kind  # type: ignore[attr-defined]
    if kind in STAGE2 and STAGE2[kind] is not cls:
        raise ValueError(f"stage-2 kind {kind!r} registered twice")
    STAGE2[kind] = cls  # type: ignore[assignment]
    return cls


def load_plugins() -> None:
    """Import every plug-in module (registration is an import side effect)."""
    for name in _PLUGIN_MODULES:
        importlib.import_module(f"kvt.methods.{name}")


def stage1_plugin(kind: str) -> type[Stage1]:
    load_plugins()
    if kind not in STAGE1:
        raise ConfigError(f"unknown stage-1 kind {kind!r} (have {sorted(STAGE1)})")
    return STAGE1[kind]


def stage2_plugin(kind: str) -> type[Stage2]:
    load_plugins()
    if kind not in STAGE2:
        raise ConfigError(f"unknown stage-2 kind {kind!r} (have {sorted(STAGE2)})")
    return STAGE2[kind]


def required_capabilities(m: MethodConfig) -> dict[str, Capability]:
    """Receiver capabilities the method needs, by reason: the stage-1 and stage-2 plug-ins' ``requires`` and, for
    ``kl_distill``, ``ATTENTION_PROBS`` when any per-layer loss term (attn_out / attn_map / hidden) is on
    (critic #16)."""
    need: dict[str, Capability] = {}
    s1 = stage1_plugin(m.stage1.kind)
    if s1.requires != Capability.NONE:
        need[f"stage1 {s1.kind}"] = s1.requires
    if m.stage2 is not None:
        s2 = stage2_plugin(m.stage2.kind)
        if s2.requires != Capability.NONE:
            need[f"stage2 {s2.kind}"] = s2.requires
        loss = getattr(m.stage2, "loss", None)
        if loss is not None and loss.per_layer:
            need["per-layer loss terms (attn_out / attn_map / hidden)"] = Capability.ATTENTION_PROBS
    return need


def check_capabilities(m: MethodConfig, src: type[ModelAdapter], tgt: type[ModelAdapter],
                       src_cache: CacheSpec | None = None, tgt_cache: CacheSpec | None = None) -> None:
    """Refuse (on CPU, at DAG build) a method the pair's adapters cannot run: pairs without a routing table
    (:func:`kvt.models.base.route_table`), and every required receiver capability, e.g. "stage2 attn_calib requires
    ATTENTION_OUTPUT; MlaDsaAdapter lacks it". With both cache specs given, routing is resolved too (slot coverage,
    spans, rope_interleave)."""
    if src_cache is not None and tgt_cache is not None:
        routing(src, tgt, src_cache, tgt_cache)
    else:
        route_table(src, tgt)
    for why, cap in required_capabilities(m).items():
        if not tgt.has(cap):
            raise CapabilityError(tgt, cap, f"{why} requires it")
