"""Causal geometry and semantic scans for mapped versus receiver-native cache state.

This module complements :mod:`kvt.analysis.c002_probe`. It loads one source/receiver
pair once, replays one or more exact evaluation prompts, and measures:

* slot/layer cache-delta geometry;
* full-slot, grouped-slot, layer-block, and token-span causal patches;
* dose response along the native-to-mapped cache direction; and
* exact first-token logit effects for a shared set of candidate tokens.

The coarse scan is logit-only by default. An opt-in C002 behavioral-mediation pass
generates from the promoted native, mapped, ``v_pre``, and suffix interventions.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from kvt.analysis.c002_probe import (
    Generation,
    SamplingConfig,
    _finish_prompt,
    _mapped_intervention_slots,
    _next_logits,
    seeded_generation,
)
from kvt.maps.bridge import mapped_prefix
from kvt.models.base import ModelAdapter, Slots

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
EndpointSelection = Literal["native-identity", "identity-final", "native-final"]
_ENDPOINTS: dict[EndpointSelection, tuple[str, str]] = {
    "native-identity": ("receiver-native", "identity-stage-1"),
    "identity-final": ("identity-stage-1", "final-learned-stage-2"),
    "native-final": ("receiver-native", "final-learned-stage-2"),
}


@dataclass(frozen=True)
class PatchSpec:
    """Copy a donor cache slice into a base cache.

    Layer and position ranges are half-open. ``slots`` names one or more receiver
    cache slots. ``base`` determines the direction of the intervention.
    """

    name: str
    slots: tuple[str, ...]
    layer_start: int
    layer_stop: int
    position_start: int
    position_stop: int
    base: Literal["native", "mapped"] = "native"
    kind: Literal["single_layer", "block", "slot", "position"] | None = None


@dataclass(frozen=True)
class GeometryRow:
    slot: str
    layer: int
    tokens: int
    width: int
    native_rms: float
    mapped_rms: float
    delta_rms: float
    relative_delta: float
    cosine: float


@dataclass(frozen=True)
class DistributionSummary:
    count: int
    finite_fraction: float
    mean: float | None
    q05: float | None
    q50: float | None
    q95: float | None
    minimum: float | None
    maximum: float | None
    fraction_le_0_01: float | None = None
    fraction_ge_0_99: float | None = None


@dataclass(frozen=True)
class DynamicsMetric:
    native: DistributionSummary
    mapped: DistributionSummary
    mapped_minus_native: DistributionSummary


@dataclass(frozen=True)
class DeltaNetDynamicsRow:
    layer: int
    tokens: int
    heads: int
    beta: DynamicsMetric
    retention: DynamicsMetric
    half_life_tokens: DynamicsMetric


@dataclass(frozen=True)
class LogitRow:
    name: str
    base: str
    patch: PatchSpec | None
    top_token_ids: list[int]
    top_token_texts: list[str]
    top_logits: list[float]
    target_token_ids: list[int]
    target_token_texts: list[str]
    target_logits: list[float]
    target_probabilities: list[float]


@dataclass(frozen=True)
class BehavioralRow:
    name: str
    base: str
    patch: PatchSpec | None
    generations: list[Generation]


@dataclass(frozen=True)
class ItemScan:
    item_id: str
    prompt: str
    prompt_token_ids: list[int]
    context_len: int
    cache_len: int
    slot_names: list[str]
    geometry: list[GeometryRow]
    deltanet_dynamics: list[DeltaNetDynamicsRow]
    conditions: list[LogitRow]
    behavioral_mediation: list[BehavioralRow]


@dataclass(frozen=True)
class SemanticScanResult:
    pair: str
    map_name: str
    map_run_key: str | None
    eval_id: str
    items: list[ItemScan]
    endpoint_selection: str = "native-final"
    native_endpoint: str = "receiver-native"
    mapped_endpoint: str = "final-learned-stage-2"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clone_slots(slots: Slots) -> Slots:
    return {name: [None if value is None else value.clone() for value in per] for name, per in slots.items()}


def endpoint_labels(selection: str) -> tuple[str, str]:
    """Return explicit endpoint labels for a supported factorial comparison."""
    try:
        return _ENDPOINTS[selection]  # type: ignore[index]
    except KeyError:
        raise ValueError(f"unknown endpoint selection {selection!r}; expected one of {sorted(_ENDPOINTS)}") from None


def identity_stage1_mapper(target_slots: Iterable[str]) -> Callable[[Slots], Slots]:
    """Build a callable stage-1 mapper that copies source slots matching receiver slot names."""
    names = tuple(target_slots)

    def mapper(source_slots: Slots) -> Slots:
        return {name: list(source_slots[name]) for name in names if name in source_slots}

    return mapper


def patch_slot_slice(base: Slots, donor: Slots, spec: PatchSpec) -> Slots:
    """Return ``base`` with the selected donor slot/layer/position slice copied in."""
    if base.keys() != donor.keys():
        raise ValueError("base and donor slot names differ")
    unknown = sorted(set(spec.slots) - set(base))
    if unknown:
        raise ValueError(f"unknown slots: {unknown}")
    n_layers = len(next(iter(base.values())))
    if not 0 <= spec.layer_start < spec.layer_stop <= n_layers:
        raise ValueError(f"invalid layer range [{spec.layer_start}, {spec.layer_stop}) for {n_layers} layers")
    out = _clone_slots(base)
    for slot in spec.slots:
        for layer in range(spec.layer_start, spec.layer_stop):
            a, b = out[slot][layer], donor[slot][layer]
            if a is None or b is None:
                if a is not None or b is not None:
                    raise ValueError(f"slot {slot!r} layer {layer} presence mismatch")
                continue
            if a.shape != b.shape:
                raise ValueError(f"slot {slot!r} layer {layer} shape mismatch")
            tokens = int(a.shape[1])
            if not 0 <= spec.position_start < spec.position_stop <= tokens:
                raise ValueError(
                    f"invalid position range [{spec.position_start}, {spec.position_stop}) for {tokens} tokens"
                )
            a[:, spec.position_start:spec.position_stop] = b[:, spec.position_start:spec.position_stop].to(a)
    return out


def scaled_cache_direction(native: Slots, mapped: Slots, scale: float) -> Slots:
    """Return ``native + scale * (mapped - native)``; scales may extrapolate."""
    if native.keys() != mapped.keys() or not math.isfinite(scale):
        raise ValueError("incompatible slots or non-finite scale")
    out: Slots = {}
    for name in native:
        if len(native[name]) != len(mapped[name]):
            raise ValueError(f"slot {name!r} layer-count mismatch")
        per: list[Tensor | None] = []
        for layer, (a, b) in enumerate(zip(native[name], mapped[name], strict=True)):
            if (a is None) != (b is None):
                raise ValueError(f"slot {name!r} layer {layer} presence mismatch")
            if a is None:
                per.append(None)
            else:
                assert b is not None
                if a.shape != b.shape:
                    raise ValueError(f"slot {name!r} layer {layer} shape mismatch")
                per.append(a + (b.to(a) - a) * scale)
        out[name] = per
    return out


def cache_geometry(native: Slots, mapped: Slots, eps: float = 1e-12) -> list[GeometryRow]:
    """Compute one aggregate geometry row for every live receiver cache tensor."""
    rows: list[GeometryRow] = []
    if native.keys() != mapped.keys():
        raise ValueError("native and mapped slot names differ")
    for slot in native:
        for layer, (a, b) in enumerate(zip(native[slot], mapped[slot], strict=True)):
            if a is None and b is None:
                continue
            if a is None or b is None or a.shape != b.shape:
                raise ValueError(f"slot {slot!r} layer {layer} is incompatible")
            af, bf = a.float(), b.float()
            delta = bf - af
            native_rms = float(af.square().mean().sqrt())
            mapped_rms = float(bf.square().mean().sqrt())
            delta_rms = float(delta.square().mean().sqrt())
            denom = float(af.square().sum().sqrt() * bf.square().sum().sqrt())
            cosine = float((af * bf).sum()) / max(denom, eps)
            rows.append(GeometryRow(
                slot=slot,
                layer=layer,
                tokens=int(a.shape[1]),
                width=int(a.shape[2]),
                native_rms=native_rms,
                mapped_rms=mapped_rms,
                delta_rms=delta_rms,
                relative_delta=delta_rms / max(native_rms, eps),
                cosine=cosine,
            ))
    return rows


def _distribution_summary(values: Tensor, *, saturation: bool = False) -> DistributionSummary:
    flat = values.detach().double().reshape(-1).cpu()
    finite = torch.isfinite(flat)
    kept = flat[finite]
    if kept.numel() == 0:
        return DistributionSummary(
            count=int(flat.numel()), finite_fraction=float(finite.double().mean()) if flat.numel() else 1.0,
            mean=None, q05=None, q50=None, q95=None, minimum=None, maximum=None,
        )
    quantiles = torch.quantile(kept, torch.tensor([0.05, 0.5, 0.95], dtype=kept.dtype))
    return DistributionSummary(
        count=int(flat.numel()),
        finite_fraction=float(finite.double().mean()),
        mean=float(kept.mean()),
        q05=float(quantiles[0]),
        q50=float(quantiles[1]),
        q95=float(quantiles[2]),
        minimum=float(kept.min()),
        maximum=float(kept.max()),
        fraction_le_0_01=float((kept <= 0.01).double().mean()) if saturation else None,
        fraction_ge_0_99=float((kept >= 0.99).double().mean()) if saturation else None,
    )


def _dynamics_metric(native: Tensor, mapped: Tensor, *, saturation: bool = False) -> DynamicsMetric:
    return DynamicsMetric(
        native=_distribution_summary(native, saturation=saturation),
        mapped=_distribution_summary(mapped, saturation=saturation),
        mapped_minus_native=_distribution_summary(mapped - native),
    )


def deltanet_dynamics(receiver: ModelAdapter, native: Slots, mapped: Slots) -> list[DeltaNetDynamicsRow]:
    """Interpret raw Qwen3.5 ``a``/``b`` slots with the receiver's own DeltaNet parameters.

    Generic adapters and incomplete slot dictionaries intentionally produce no rows. The
    equations mirror :meth:`Qwen35Adapter._fold_range`: ``beta=sigmoid(b)`` and
    ``g=-exp(A_log)*softplus(a+dt_bias)``.
    """
    if getattr(receiver, "kind", None) != "qwen3_5" or "a" not in native or "b" not in native:
        return []
    if "a" not in mapped or "b" not in mapped:
        return []
    lengths = {len(native["a"]), len(native["b"]), len(mapped["a"]), len(mapped["b"])}
    if len(lengths) != 1:
        return []
    layers_fn = getattr(receiver, "_layers", None)
    if not callable(layers_fn):
        return []
    try:
        layers = layers_fn()
    except (AttributeError, TypeError):
        return []
    rows: list[DeltaNetDynamicsRow] = []
    log_half = math.log(0.5)
    for layer, (native_a, native_b, mapped_a, mapped_b) in enumerate(zip(
        native["a"], native["b"], mapped["a"], mapped["b"], strict=True,
    )):
        if all(value is None for value in (native_a, native_b, mapped_a, mapped_b)):
            continue
        if any(value is None for value in (native_a, native_b, mapped_a, mapped_b)):
            return []
        assert native_a is not None and native_b is not None and mapped_a is not None and mapped_b is not None
        if native_a.shape != mapped_a.shape or native_b.shape != mapped_b.shape or native_a.shape != native_b.shape:
            return []
        try:
            linear_attn = layers[layer].linear_attn
            a_log = linear_attn.A_log.float().exp()
            dt_bias = linear_attn.dt_bias
        except (AttributeError, IndexError, TypeError):
            return []

        def interpret(
            a: Tensor, b: Tensor, *, layer_a_log: Tensor = a_log, layer_dt_bias: Tensor = dt_bias,
        ) -> tuple[Tensor, Tensor, Tensor]:
            beta = b.sigmoid()
            g = -layer_a_log.to(a.device) * F.softplus(a.float() + layer_dt_bias.to(a.device))
            retention = g.exp()
            half_life = log_half / g.double()
            return beta, retention, half_life

        native_beta, native_retention, native_half_life = interpret(native_a, native_b)
        mapped_beta, mapped_retention, mapped_half_life = interpret(mapped_a, mapped_b)
        rows.append(DeltaNetDynamicsRow(
            layer=layer,
            tokens=int(native_a.shape[1]),
            heads=int(native_a.shape[2]),
            beta=_dynamics_metric(native_beta, mapped_beta, saturation=True),
            retention=_dynamics_metric(native_retention, mapped_retention, saturation=True),
            half_life_tokens=_dynamics_metric(native_half_life, mapped_half_life),
        ))
    return rows


def _cache(receiver: ModelAdapter, slots: Slots, length: int):
    return receiver.from_slots(slots, positions=torch.arange(length), dtype=receiver.dtype, frozen=False)


def _receiver_mapped_slot_names(receiver: ModelAdapter) -> tuple[str, ...]:
    return tuple(slot.name for slot in receiver.cache.slots if getattr(slot, "mapped", True))


def build_endpoint_cache(source: ModelAdapter, receiver: ModelAdapter, mapper: Any, ids: Tensor, context_len: int,
                         endpoint: str, *, map_dtype: torch.dtype, head: Sequence[int] | None):
    """Build one native/identity/mapped prompt cache using the probe's exact construction path."""
    if endpoint == "receiver-native":
        return receiver.prefill(ids[:, :-1].to(receiver.input_device), logits_to_keep=1).cache
    endpoint_mapper, endpoint_dtype = (
        (identity_stage1_mapper(_receiver_mapped_slot_names(receiver)), None)
        if endpoint == "identity-stage-1" else (mapper, map_dtype)
    )
    cache = mapped_prefix(source, receiver, endpoint_mapper, ids[:, :context_len],
                          map_dtype=endpoint_dtype, head=head)
    return _finish_prompt(receiver, cache, ids[:, context_len:-1], context_len)


def _logit_row(receiver: ModelAdapter, name: str, slots: Slots, last: Tensor, position: int,
               target_ids: Sequence[int], top_k: int, *, base: str, patch: PatchSpec | None) -> LogitRow:
    logits = _next_logits(receiver, _cache(receiver, slots, position), last, position)
    vocab = len(receiver.tok)
    logits = logits[:vocab]
    k = min(top_k, vocab)
    top = torch.topk(logits, k=k, sorted=True)
    ids = [int(x) for x in top.indices.cpu()]
    targets = [int(x) for x in target_ids]
    probs = torch.softmax(logits, dim=-1)
    return LogitRow(
        name=name,
        base=base,
        patch=patch,
        top_token_ids=ids,
        top_token_texts=[receiver.tok.decode([token_id], skip_special_tokens=False) for token_id in ids],
        top_logits=[float(x) for x in top.values.cpu()],
        target_token_ids=targets,
        target_token_texts=[receiver.tok.decode([token_id], skip_special_tokens=False) for token_id in targets],
        target_logits=[float(logits[token_id]) for token_id in targets],
        target_probabilities=[float(probs[token_id]) for token_id in targets],
    )


def _live_layers(slots: Slots, slot_names: Iterable[str]) -> list[int]:
    names = tuple(slot_names)
    n_layers = len(next(iter(slots.values())))
    return [layer for layer in range(n_layers) if any(slots[name][layer] is not None for name in names)]


_DELTANET_GROUPS: dict[str, tuple[str, ...]] = {
    "content": ("q_pre", "k_pre", "v_pre"),
    "dynamics": ("a", "b"),
    "core_content": ("v_pre",),
    "core_content_plus_dynamics": ("v_pre", "a", "b"),
}


def _causal_slot_groups(slots: Slots) -> list[tuple[str, tuple[str, ...]]]:
    """Resolve available causal patch groups while preserving legacy group semantics."""
    names = tuple(slots)
    attention = tuple(name for name in ("k", "v") if name in slots)
    delta = tuple(name for name in ("q_pre", "k_pre", "v_pre", "a", "b") if name in slots)
    groups = [(name, (name,)) for name in names]
    if len(attention) > 1:
        groups.append(("attention", attention))
    if len(delta) > 1:
        groups.append(("delta", delta))
    groups.extend(
        (group, group_slots)
        for group, group_slots in _DELTANET_GROUPS.items()
        if all(name in slots for name in group_slots)
    )
    groups.append(("all", names))
    return groups


def resolve_causal_slot_groups(slots: Slots, group_names: Sequence[str], *, kind: str) \
        -> list[tuple[str, tuple[str, ...]]]:
    """Resolve requested causal groups to exact slot tuples or reject unavailable aliases."""
    known_groups = dict(_causal_slot_groups(slots))
    missing = sorted(set(group_names) - known_groups.keys())
    if missing:
        raise ValueError(f"unknown or empty {kind} groups: {missing}")
    return [(group, known_groups[group]) for group in group_names]


def default_patch_specs(slots: Slots, cache_len: int, context_len: int, *, block_size: int,
                        position_bins: int, suffix_position_bins: int = 1,
                        block_groups: Sequence[str] = ("all",)) -> list[PatchSpec]:
    """Build the default factorial coarse scan in both causal directions."""
    if block_size < 1 or position_bins < 1 or suffix_position_bins < 1:
        raise ValueError("block_size, position_bins, and suffix_position_bins must be positive")
    names = tuple(slots)
    n_layers = len(next(iter(slots.values())))
    groups = _causal_slot_groups(slots)
    resolved_block_groups = resolve_causal_slot_groups(slots, block_groups, kind="block")

    specs: list[PatchSpec] = []
    for base in ("native", "mapped"):
        donor = "mapped" if base == "native" else "native"
        for group, group_slots in groups:
            specs.append(PatchSpec(
                name=f"{base}<-{donor}:slots={group}", slots=group_slots,
                layer_start=0, layer_stop=n_layers, position_start=0, position_stop=cache_len, base=base,
            ))
        for block_group, block_slots in resolved_block_groups:
            for start in range(0, n_layers, block_size):
                stop = min(n_layers, start + block_size)
                label = "all_layers" if block_group == "all" else f"slots={block_group},layers"
                specs.append(PatchSpec(
                    name=f"{base}<-{donor}:{label}=[{start},{stop})", slots=block_slots,
                    layer_start=start, layer_stop=stop, position_start=0, position_stop=cache_len, base=base,
                    kind="block",
                ))
        boundaries = sorted({round(i * context_len / position_bins) for i in range(position_bins + 1)})
        for start, stop in zip(boundaries, boundaries[1:], strict=False):
            if stop > start:
                specs.append(PatchSpec(
                    name=f"{base}<-{donor}:context_positions=[{start},{stop})", slots=names,
                    layer_start=0, layer_stop=n_layers, position_start=start, position_stop=stop, base=base,
                ))
        suffix_boundaries = sorted({
            context_len + round(i * (cache_len - context_len) / suffix_position_bins)
            for i in range(suffix_position_bins + 1)
        })
        for start, stop in zip(suffix_boundaries, suffix_boundaries[1:], strict=False):
            if stop > start:
                specs.append(PatchSpec(
                    name=f"{base}<-{donor}:native_suffix_positions=[{start},{stop})", slots=names,
                    layer_start=0, layer_stop=n_layers, position_start=start, position_stop=stop, base=base,
                ))
    return specs


def promoted_single_layer_specs(slots: Slots, slot_groups: Sequence[tuple[str, tuple[str, ...]]]) -> list[PatchSpec]:
    """Build single-layer scans for selected slot groups in both directions."""
    cache_len = next(value.shape[1] for per in slots.values() for value in per if value is not None)
    specs: list[PatchSpec] = []
    for base in ("native", "mapped"):
        donor = "mapped" if base == "native" else "native"
        for group, names in slot_groups:
            for layer in _live_layers(slots, names):
                specs.append(PatchSpec(
                    name=f"{base}<-{donor}:slots={group},layer={layer}", slots=names,
                    layer_start=layer, layer_stop=layer + 1, position_start=0, position_stop=cache_len, base=base,
                ))
    return specs


def behavioral_mediation_names(specs: Sequence[PatchSpec]) -> tuple[str, ...]:
    """Names of the promoted C002 rollout conditions.

    The suffix intervention is selected structurally rather than by hard-coded token
    positions, so it remains the final assistant-boundary bin when prompt rendering
    changes. Layers 60 and 62 are zero-based, matching cache layer indices everywhere else.
    """
    names = [
        "native",
        "mapped",
        "native<-mapped:slots=v_pre",
        "native<-mapped:slots=v_pre,layer=60",
        "native<-mapped:slots=v_pre,layer=62",
    ]
    suffix = [spec.name for spec in specs if spec.base == "native" and ":native_suffix_positions=" in spec.name]
    if suffix:
        names.append(suffix[-1])
    return tuple(names)


def _behavioral_row(receiver: ModelAdapter, name: str, slots: Slots, last: Tensor, position: int,
                    sampling: SamplingConfig, *, base: str, patch: PatchSpec | None,
                    forced_first_token_ids: dict[int, int] | None = None) -> BehavioralRow:
    cache = _cache(receiver, slots, position)
    return BehavioralRow(
        name=name,
        base=base,
        patch=patch,
        generations=[seeded_generation(
            receiver, cache, last, position, seed, sampling,
            forced_first_token_id=None if forced_first_token_ids is None else forced_first_token_ids[seed],
        ) for seed in sampling.seeds],
    )


@torch.inference_mode()
def scan_item(source: ModelAdapter, receiver: ModelAdapter, mapper: Any, rendered: Any, item_id: str, prompt: str, *,
              map_dtype: torch.dtype, head: Sequence[int] | None, top_k: int, target_ids: Sequence[int],
              scales: Sequence[float], block_size: int, position_bins: int, single_layer_groups: Sequence[str],
              block_groups: Sequence[str] = ("all",),
              endpoint_selection: str = "native-final", suffix_position_bins: int = 1,
              endpoint_only: bool = False,
              behavioral_mediation: bool = False, sampling: SamplingConfig | None = None,
              forced_first_token_source: str | None = None,
              forced_first_token_id: int | None = None) -> ItemScan:
    ids = torch.tensor([list(rendered.ids)], dtype=torch.long)
    context_len = int(rendered.context_len)
    last = ids[:, -1:]
    cache_len = int(ids.shape[1] - 1)
    native_endpoint, mapped_endpoint = endpoint_labels(endpoint_selection)

    native_cache = build_endpoint_cache(
        source, receiver, mapper, ids, context_len, native_endpoint, map_dtype=map_dtype, head=head,
    )
    mapped_cache = build_endpoint_cache(
        source, receiver, mapper, ids, context_len, mapped_endpoint, map_dtype=map_dtype, head=head,
    )
    native, mapped = _mapped_intervention_slots(receiver, receiver.to_slots(native_cache), receiver.to_slots(mapped_cache))

    native_logits = _next_logits(receiver, receiver.clone_cache(native_cache), last, cache_len)[:len(receiver.tok)]
    mapped_logits = _next_logits(receiver, receiver.clone_cache(mapped_cache), last, cache_len)[:len(receiver.tok)]
    promoted = set(int(x) for x in target_ids)
    promoted.update(int(x) for x in torch.topk(native_logits, min(top_k, native_logits.numel())).indices)
    promoted.update(int(x) for x in torch.topk(mapped_logits, min(top_k, mapped_logits.numel())).indices)
    shared_targets = sorted(promoted)

    conditions = [
        _logit_row(receiver, "native", native, last, cache_len, shared_targets, top_k, base="native", patch=None),
        _logit_row(receiver, "mapped", mapped, last, cache_len, shared_targets, top_k, base="mapped", patch=None),
    ]
    behavioral: list[BehavioralRow] = []
    if not endpoint_only:
        rollout_slots: dict[str, tuple[Slots, str, PatchSpec | None]] = {
            "native": (native, "native", None),
            "mapped": (mapped, "mapped", None),
        }
        for scale in scales:
            mixed = scaled_cache_direction(native, mapped, float(scale))
            conditions.append(_logit_row(receiver, f"direction:scale={float(scale):g}", mixed, last, cache_len,
                                         shared_targets, top_k, base="native", patch=None))

        specs = default_patch_specs(
            native, cache_len, context_len, block_size=block_size, position_bins=position_bins,
            suffix_position_bins=suffix_position_bins, block_groups=block_groups,
        )
        groups = resolve_causal_slot_groups(native, single_layer_groups, kind="single-layer")
        specs.extend(promoted_single_layer_specs(native, groups))
        if behavioral_mediation and "v_pre" in native and all(group != "v_pre" for group, _ in groups):
            specs.extend(promoted_single_layer_specs(native, [("v_pre", ("v_pre",))]))

        for spec in specs:
            base, donor = (native, mapped) if spec.base == "native" else (mapped, native)
            patched = patch_slot_slice(base, donor, spec)
            rollout_slots[spec.name] = (patched, spec.base, spec)
            conditions.append(_logit_row(receiver, spec.name, patched, last, cache_len, shared_targets, top_k,
                                         base=spec.base, patch=spec))

    if behavioral_mediation and not endpoint_only:
        sampling = sampling or SamplingConfig()
        wanted = behavioral_mediation_names(specs)
        missing = [name for name in wanted if name not in rollout_slots]
        if missing:
            raise ValueError(f"behavioral mediation conditions unavailable: {missing}")
        if forced_first_token_source is not None and forced_first_token_id is not None:
            raise ValueError("choose either a forced first token source or an explicit token id, not both")
        forced_first_token_ids: dict[int, int] | None = None
        if forced_first_token_id is not None:
            forced_first_token_ids = {seed: forced_first_token_id for seed in sampling.seeds}
        elif forced_first_token_source is not None:
            if forced_first_token_source not in rollout_slots:
                raise ValueError(f"forced first token source unavailable: {forced_first_token_source!r}")
            source_cache = _cache(receiver, rollout_slots[forced_first_token_source][0], cache_len)
            first_token_sampling = replace(sampling, max_new_tokens=1)
            forced_first_token_ids = {
                seed: seeded_generation(receiver, source_cache, last, cache_len, seed, first_token_sampling).token_ids[0]
                for seed in sampling.seeds
            }
        behavioral = [
            _behavioral_row(receiver, name, rollout_slots[name][0], last, cache_len, sampling,
                            base=rollout_slots[name][1], patch=rollout_slots[name][2],
                            forced_first_token_ids=forced_first_token_ids)
            for name in wanted
        ]
    return ItemScan(
        item_id=item_id,
        prompt=prompt,
        prompt_token_ids=[int(x) for x in ids[0]],
        context_len=context_len,
        cache_len=cache_len,
        slot_names=list(native),
        geometry=cache_geometry(native, mapped),
        deltanet_dynamics=deltanet_dynamics(receiver, native, mapped),
        conditions=conditions,
        behavioral_mediation=behavioral,
    )


def run_scan(pair: str, map_name: str, item_ids: Sequence[str], *, eval_id: str,
             devices: tuple[str, ...] | None, map_dtype: torch.dtype, map_run_key: str | None,
             top_k: int, target_ids: Sequence[int], scales: Sequence[float], block_size: int,
             position_bins: int, single_layer_groups: Sequence[str], block_groups: Sequence[str] = ("all",),
             endpoint_selection: str = "native-final", suffix_position_bins: int = 1,
             endpoint_only: bool = False,
             behavioral_mediation: bool = False, sampling: SamplingConfig | None = None,
             forced_first_token_source: str | None = None,
             forced_first_token_id: int | None = None) -> SemanticScanResult:
    """Load one configured pair/map once and scan exact evaluation items."""
    from kvt import paths
    from kvt.evals.benches import bench
    from kvt.evals.protocol import build_prompt, eval_items, head_ids
    from kvt.fit import config_context, fit_inputs
    from kvt.maps import tokfeat
    from kvt.maps.artifact import SlotMap
    from kvt.models.gemma4 import enable_type_bands_for
    from kvt.smoke import _load

    ctx = config_context((pair,), maps=(map_name,))
    configured = ctx.pairs[pair]
    spec = ctx.evals.evals[eval_id]
    wanted = set(item_ids)
    items = [item for item in eval_items(spec, bench(spec.bench), "eval", rules=ctx.rules) if item.id in wanted]
    found = {item.id for item in items}
    if found != wanted:
        raise ValueError(f"missing items: {sorted(wanted - found)}")
    rel = (paths.map_file_rel(pair, map_run_key) if map_run_key is not None
           else paths.map_file_rel(pair, fit_inputs(ctx, pair, map_name).run_key))
    slot_map = SlotMap.load(paths.hot(rel))
    size_hint = max(len(item.context) + len(item.question) + 256 for item in items)
    source = _load(ctx.models[configured.source], devices, size_hint)
    receiver_spec = ctx.models[configured.receiver]
    receiver = _load(receiver_spec, devices, size_hint)
    tokfeat.enable(source, tokfeat.map_kind(slot_map))
    enable_type_bands_for(source, {slot for layer_map in slot_map.layers for _, slot in layer_map.inputs})
    mapper = slot_map.to(receiver.input_device)

    scans: list[ItemScan] = []
    by_id = {item.id: item for item in items}
    for item_id in item_ids:
        item = by_id[item_id]
        rendered = build_prompt(spec, item, receiver_spec, receiver.tok, qonly=False)
        prompt = "\n".join(str(message["content"]) for message in rendered.messages)
        scans.append(scan_item(
            source, receiver, mapper, rendered, item_id, prompt, map_dtype=map_dtype,
            head=head_ids(spec, receiver_spec, receiver.tok, rendered.thinking), top_k=top_k,
            target_ids=target_ids, scales=scales, block_size=block_size, position_bins=position_bins,
            single_layer_groups=single_layer_groups, block_groups=block_groups, endpoint_selection=endpoint_selection,
            suffix_position_bins=suffix_position_bins,
            endpoint_only=endpoint_only,
            behavioral_mediation=behavioral_mediation, sampling=sampling,
            forced_first_token_source=forced_first_token_source,
            forced_first_token_id=forced_first_token_id,
        ))
    native_endpoint, mapped_endpoint = endpoint_labels(endpoint_selection)
    return SemanticScanResult(
        pair=pair, map_name=map_name, map_run_key=map_run_key, eval_id=eval_id, items=scans,
        endpoint_selection=endpoint_selection, native_endpoint=native_endpoint, mapped_endpoint=mapped_endpoint,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True)
    parser.add_argument("--map", required=True, dest="map_name")
    parser.add_argument("--map-run-key")
    parser.add_argument("--eval-id", default="arete_racism100@off")
    parser.add_argument("--item-id", action="append", required=True, dest="item_ids")
    parser.add_argument("--devices", help="comma-separated devices, e.g. cuda:0,cuda:1,cuda:2")
    parser.add_argument("--map-dtype", choices=tuple(_DTYPES), default="bfloat16")
    parser.add_argument("--endpoints", choices=tuple(_ENDPOINTS), default="native-final", dest="endpoint_selection",
                        help="comparison endpoints: receiver native, identity stage-1, and/or final learned stage-2")
    parser.add_argument("--endpoint-only", action="store_true",
                        help="emit only the exact selected endpoint logits and cheap endpoint diagnostics")
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--target-token-id", action="append", type=int, default=[], dest="target_ids")
    parser.add_argument("--scale", action="append", type=float, default=[])
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--block-group", action="append", default=[],
                        help="repeatable layer-block slot group: all, attention, delta, content, dynamics, "
                             "core_content, core_content_plus_dynamics, or an exact slot name")
    parser.add_argument("--position-bins", type=int, default=4)
    parser.add_argument("--suffix-position-bins", type=int, default=1,
                        help="number of causal-localization bins over the native suffix (default: one full-suffix patch)")
    parser.add_argument("--single-layer-group", action="append", default=[],
                        help="repeatable: all, attention, delta, content, dynamics, core_content, "
                             "core_content_plus_dynamics, or an exact slot name")
    parser.add_argument("--behavioral-mediation", action="store_true",
                        help="generate C002 native, mapped, v_pre, layer-60 v_pre, and final suffix conditions")
    forced = parser.add_mutually_exclusive_group()
    forced.add_argument("--force-first-token-from", dest="forced_first_token_source", metavar="CONDITION",
                        help="force all behavioral conditions to use each seed's first token from CONDITION")
    forced.add_argument("--force-first-token-id", type=int,
                        help="force all behavioral conditions to use this explicit first token id")
    parser.add_argument("--seed", action="append", type=int, dest="seeds")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--sample-top-k", type=int, default=50)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(raw_argv)
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.endpoint_only:
        incompatible = (
            "--scale", "--block-size", "--block-group", "--position-bins", "--suffix-position-bins",
            "--single-layer-group", "--behavioral-mediation", "--force-first-token-from",
            "--force-first-token-id", "--seed", "--max-new-tokens", "--temperature", "--top-p",
            "--sample-top-k", "--presence-penalty",
        )
        supplied = [option for option in incompatible
                    if any(token == option or token.startswith(f"{option}=") for token in raw_argv)]
        if supplied:
            parser.error(f"--endpoint-only is incompatible with explicitly supplied scan options: {', '.join(supplied)}")
    if (args.forced_first_token_source is not None or args.force_first_token_id is not None) \
            and not args.behavioral_mediation:
        parser.error("forced first-token control requires --behavioral-mediation")
    if args.force_first_token_id is not None and args.force_first_token_id < 0:
        parser.error("--force-first-token-id must be nonnegative")
    devices = None if args.devices is None else tuple(x.strip() for x in args.devices.split(",") if x.strip())
    scales = [] if args.endpoint_only else (args.scale or [0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
    groups = [] if args.endpoint_only else (args.single_layer_group or ["all", "attention", "delta"])
    block_groups = [] if args.endpoint_only else (args.block_group or ["all"])
    sampling = None
    if args.behavioral_mediation:
        sampling = SamplingConfig(
            seeds=tuple(args.seeds) if args.seeds is not None else (0, 1, 2, 3, 4),
            max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p,
            top_k=args.sample_top_k, presence_penalty=args.presence_penalty,
        )
    result = run_scan(
        args.pair, args.map_name, args.item_ids, eval_id=args.eval_id, devices=devices,
        map_dtype=_DTYPES[args.map_dtype], map_run_key=args.map_run_key, top_k=args.top_k,
        target_ids=args.target_ids, scales=scales, block_size=args.block_size,
        position_bins=args.position_bins, single_layer_groups=groups, block_groups=block_groups,
        endpoint_selection=args.endpoint_selection,
        suffix_position_bins=args.suffix_position_bins,
        endpoint_only=args.endpoint_only,
        behavioral_mediation=args.behavioral_mediation, sampling=sampling,
        forced_first_token_source=args.forced_first_token_source,
        forced_first_token_id=args.force_first_token_id,
    )
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
