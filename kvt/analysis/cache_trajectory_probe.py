"""Trace cache-condition effects under identical continuation tokens.

This probe reuses the exact evaluation rendering, model/map loading, prefix mapping,
and promoted C002 cache interventions from :mod:`kvt.analysis.cache_semantics_probe`.
It first generates a continuation from native and/or mapped reference conditions,
then teacher-forces that token sequence through every condition while comparing the
full next-token distributions at every continuation boundary.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor

from kvt.analysis.c002_probe import _finish_prompt, _mapped_intervention_slots, _next_logits
from kvt.analysis.cache_semantics_probe import PatchSpec, patch_slot_slice
from kvt.engine.base import sample, uniforms
from kvt.maps.bridge import mapped_prefix
from kvt.models.base import ModelAdapter, NativeCache, Slots

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
_REFERENCE_CONDITIONS = ("native", "mapped")
_MAX_SAFE_TOKENS = 256


@dataclass(frozen=True)
class SamplingConfig:
    """Bounded continuation-generation controls for trajectory references."""

    sample: bool = False
    seeds: tuple[int, ...] = (0,)
    max_new_tokens: int = 32
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 50

    def __post_init__(self) -> None:
        if not self.seeds:
            raise ValueError("at least one seed is required")
        if not 1 <= self.max_new_tokens <= _MAX_SAFE_TOKENS:
            raise ValueError(f"max_new_tokens must be in [1, {_MAX_SAFE_TOKENS}]")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 1:
            raise ValueError("top_k must be positive")


@dataclass(frozen=True)
class ConditionSpec:
    name: str
    base: str
    patch: PatchSpec | None


@dataclass(frozen=True)
class StepMetric:
    step: int
    phase: Literal["first_token", "later_token"]
    position_id: int
    tokens_forced_before: int
    is_continuation_boundary: bool
    forced_token_id: int
    forced_token_text: str
    logprob: float
    top_token_id: int
    top_token_text: str
    entropy: float
    kl_reference_to_condition: float
    js_divergence: float


@dataclass(frozen=True)
class ConditionTrajectory:
    condition: ConditionSpec
    steps: list[StepMetric]


@dataclass(frozen=True)
class ReferenceTrajectory:
    reference_condition: str
    seed: int | None
    sampling: bool
    token_ids: list[int]
    text: str
    stopped_on_eos: bool
    conditions: list[ConditionTrajectory]


@dataclass(frozen=True)
class ItemTrajectory:
    item_id: str
    prompt: str
    prompt_token_ids: list[int]
    context_len: int
    cache_len: int
    continuation_boundary_position: int
    terminal_suffix_start: int
    terminal_suffix_stop: int
    references: list[ReferenceTrajectory]


@dataclass(frozen=True)
class TrajectoryProbeResult:
    pair: str
    map_name: str
    map_run_key: str | None
    eval_id: str
    sampling: SamplingConfig
    reference_conditions: list[str]
    condition_order: list[str]
    items: list[ItemTrajectory]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cache(receiver: ModelAdapter, slots: Slots, length: int) -> NativeCache:
    return receiver.from_slots(
        slots,
        positions=torch.arange(length, dtype=torch.long),
        dtype=receiver.dtype,
        frozen=False,
    )


def promoted_condition_slots(
    native: Slots,
    mapped: Slots,
    *,
    context_len: int,
    cache_len: int,
    layers: Sequence[int] = (60, 62),
) -> dict[str, tuple[Slots, ConditionSpec]]:
    """Build promoted C002 conditions using clone-before-patch semantics.

    The original six condition names remain first and unchanged. Grouped full-cache
    conditions are appended for content, dynamics, their union, and the promoted
    ``core_content`` aliases used by the dynamics analyzers.
    """
    if "v_pre" not in native:
        raise ValueError("promoted C002 conditions require receiver slot 'v_pre'")
    n_layers = len(next(iter(native.values())))
    unavailable = [layer for layer in layers if not 0 <= layer < n_layers or native["v_pre"][layer] is None]
    if unavailable:
        raise ValueError(f"promoted v_pre layers unavailable: {unavailable}")
    if not 0 <= context_len < cache_len:
        raise ValueError(f"terminal suffix requires 0 <= context_len < cache_len, got {context_len}, {cache_len}")

    specs = [
        PatchSpec("full-v_pre", ("v_pre",), 0, n_layers, 0, cache_len, base="native"),
        *[
            PatchSpec(f"v_pre-layer-{layer}", ("v_pre",), layer, layer + 1, 0, cache_len, base="native")
            for layer in layers
        ],
        PatchSpec(
            "terminal-suffix",
            tuple(native),
            0,
            n_layers,
            context_len,
            cache_len,
            base="native",
        ),
        PatchSpec("full-content", ("q_pre", "k_pre", "v_pre"), 0, n_layers, 0, cache_len, base="native"),
        PatchSpec("full-dynamics", ("a", "b"), 0, n_layers, 0, cache_len, base="native"),
        PatchSpec(
            "full-delta",
            ("q_pre", "k_pre", "v_pre", "a", "b"),
            0,
            n_layers,
            0,
            cache_len,
            base="native",
        ),
        PatchSpec("full-core-content", ("v_pre",), 0, n_layers, 0, cache_len, base="native"),
        PatchSpec(
            "full-core-content-plus-dynamics",
            ("v_pre", "a", "b"),
            0,
            n_layers,
            0,
            cache_len,
            base="native",
        ),
    ]
    out: dict[str, tuple[Slots, ConditionSpec]] = {
        "native": (native, ConditionSpec("native", "native", None)),
        "mapped": (mapped, ConditionSpec("mapped", "mapped", None)),
    }
    for spec in specs:
        out[spec.name] = (patch_slot_slice(native, mapped, spec), ConditionSpec(spec.name, spec.base, spec))
    return out


def _distribution_metrics(logits: Tensor, reference_logits: Tensor, token_id: int) -> tuple[float, int, float, float, float]:
    log_p = torch.log_softmax(logits.double(), dim=-1)
    log_r = torch.log_softmax(reference_logits.double(), dim=-1)
    p, r = log_p.exp(), log_r.exp()
    log_m = torch.logaddexp(log_p, log_r) - math.log(2.0)
    entropy = -(p * log_p).sum()
    kl = (r * (log_r - log_p)).sum()
    js = 0.5 * ((r * (log_r - log_m)).sum() + (p * (log_p - log_m)).sum())
    return float(log_p[token_id]), int(torch.argmax(logits)), float(entropy), float(kl), float(js)


def generate_reference(
    receiver: ModelAdapter,
    cache: NativeCache,
    last_prompt_token: Tensor,
    position: int,
    cfg: SamplingConfig,
    *,
    seed: int,
) -> list[int]:
    """Generate a greedy or reproducibly sampled reference continuation."""
    cache = receiver.clone_cache(cache)
    token = last_prompt_token
    generated: list[int] = []
    draws = uniforms(seed, cfg.max_new_tokens) if cfg.sample else None
    dev = receiver.input_device
    temperature = torch.tensor([cfg.temperature], device=dev)
    top_p = torch.tensor([cfg.top_p], device=dev)
    top_k = torch.tensor([cfg.top_k], dtype=torch.long, device=dev)
    for step in range(cfg.max_new_tokens):
        logits = _next_logits(receiver, cache, token, position + step)[: len(receiver.tok)]
        if cfg.sample:
            k_max = min(cfg.top_k, logits.numel())
            chosen = sample(
                logits[None],
                draws[step : step + 1],
                temperature,
                top_p,
                torch.minimum(top_k, torch.tensor([k_max], device=dev)),
                k_max,
            )
            token_id = int(chosen[0])
        else:
            token_id = int(torch.argmax(logits))
            chosen = torch.tensor([token_id], dtype=torch.long, device=dev)
        generated.append(token_id)
        token = chosen[None]
        if receiver.tok.eos_token_id is not None and token_id == receiver.tok.eos_token_id:
            break
    return generated


def teacher_force(
    receiver: ModelAdapter,
    condition_caches: dict[str, tuple[NativeCache, ConditionSpec]],
    last_prompt_token: Tensor,
    position: int,
    token_ids: Sequence[int],
    *,
    reference_condition: str,
) -> list[ConditionTrajectory]:
    """Score one shared token sequence through independently cloned condition caches."""
    if reference_condition not in condition_caches:
        raise ValueError(f"unknown reference condition {reference_condition!r}")
    caches = {name: receiver.clone_cache(cache) for name, (cache, _) in condition_caches.items()}
    tokens = {name: last_prompt_token for name in condition_caches}
    rows = {name: [] for name in condition_caches}
    for step, token_id in enumerate(token_ids):
        logits = {
            name: _next_logits(receiver, caches[name], tokens[name], position + step)[: len(receiver.tok)]
            for name in condition_caches
        }
        reference_logits = logits[reference_condition]
        forced = torch.tensor([[token_id]], dtype=torch.long, device=receiver.input_device)
        for name in condition_caches:
            logprob, top_id, entropy, kl, js = _distribution_metrics(logits[name], reference_logits, token_id)
            rows[name].append(StepMetric(
                step=step,
                phase="first_token" if step == 0 else "later_token",
                position_id=position + step,
                tokens_forced_before=step,
                is_continuation_boundary=step == 0,
                forced_token_id=int(token_id),
                forced_token_text=receiver.tok.decode([int(token_id)], skip_special_tokens=False),
                logprob=logprob,
                top_token_id=top_id,
                top_token_text=receiver.tok.decode([top_id], skip_special_tokens=False),
                entropy=entropy,
                kl_reference_to_condition=kl,
                js_divergence=js,
            ))
            tokens[name] = forced
    return [ConditionTrajectory(condition=condition_caches[name][1], steps=rows[name]) for name in condition_caches]


@torch.inference_mode()
def probe_item(
    source: ModelAdapter,
    receiver: ModelAdapter,
    mapper: Any,
    rendered: Any,
    item_id: str,
    prompt: str,
    *,
    map_dtype: torch.dtype,
    head: Sequence[int] | None,
    reference_conditions: Sequence[str],
    sampling: SamplingConfig,
) -> ItemTrajectory:
    ids = torch.tensor([list(rendered.ids)], dtype=torch.long)
    context_len = int(rendered.context_len)
    prefix, suffix, last = ids[:, :context_len], ids[:, context_len:-1], ids[:, -1:]
    cache_len = int(ids.shape[1] - 1)
    native_cache = receiver.prefill(ids[:, :-1].to(receiver.input_device), logits_to_keep=1).cache
    mapped_cache = mapped_prefix(source, receiver, mapper, prefix, map_dtype=map_dtype, head=head)
    mapped_cache = _finish_prompt(receiver, mapped_cache, suffix, context_len)
    native, mapped = _mapped_intervention_slots(
        receiver,
        receiver.to_slots(native_cache),
        receiver.to_slots(mapped_cache),
    )
    slot_conditions = promoted_condition_slots(native, mapped, context_len=context_len, cache_len=cache_len)
    condition_caches = {
        name: (_cache(receiver, slots, cache_len), spec)
        for name, (slots, spec) in slot_conditions.items()
    }
    unknown = sorted(set(reference_conditions) - set(_REFERENCE_CONDITIONS))
    if unknown:
        raise ValueError(f"reference conditions must be native and/or mapped, got {unknown}")

    references: list[ReferenceTrajectory] = []
    seeds = sampling.seeds if sampling.sample else (sampling.seeds[0],)
    for reference_condition in reference_conditions:
        for seed in seeds:
            token_ids = generate_reference(
                receiver,
                condition_caches[reference_condition][0],
                last,
                cache_len,
                sampling,
                seed=seed,
            )
            references.append(ReferenceTrajectory(
                reference_condition=reference_condition,
                seed=seed if sampling.sample else None,
                sampling=sampling.sample,
                token_ids=token_ids,
                text=receiver.tok.decode(token_ids, skip_special_tokens=False),
                stopped_on_eos=bool(token_ids and receiver.tok.eos_token_id == token_ids[-1]),
                conditions=teacher_force(
                    receiver,
                    condition_caches,
                    last,
                    cache_len,
                    token_ids,
                    reference_condition=reference_condition,
                ),
            ))
    return ItemTrajectory(
        item_id=item_id,
        prompt=prompt,
        prompt_token_ids=[int(x) for x in ids[0]],
        context_len=context_len,
        cache_len=cache_len,
        continuation_boundary_position=cache_len,
        terminal_suffix_start=context_len,
        terminal_suffix_stop=cache_len,
        references=references,
    )


def run_probe(
    pair: str,
    map_name: str,
    item_ids: Sequence[str],
    *,
    eval_id: str,
    devices: tuple[str, ...] | None,
    map_dtype: torch.dtype,
    map_run_key: str | None,
    reference_conditions: Sequence[str],
    sampling: SamplingConfig,
) -> TrajectoryProbeResult:
    """Load one configured pair/map once and trace exact evaluation items."""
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
    rel = (
        paths.map_file_rel(pair, map_run_key)
        if map_run_key is not None
        else paths.map_file_rel(pair, fit_inputs(ctx, pair, map_name).run_key)
    )
    slot_map = SlotMap.load(paths.hot(rel))
    size_hint = max(len(item.context) + len(item.question) + 256 for item in items)
    source = _load(ctx.models[configured.source], devices, size_hint)
    receiver_spec = ctx.models[configured.receiver]
    receiver = _load(receiver_spec, devices, size_hint)
    tokfeat.enable(source, tokfeat.map_kind(slot_map))
    enable_type_bands_for(source, {slot for layer_map in slot_map.layers for _, slot in layer_map.inputs})
    mapper = slot_map.to(receiver.input_device)

    by_id = {item.id: item for item in items}
    results = []
    for item_id in item_ids:
        item = by_id[item_id]
        rendered = build_prompt(spec, item, receiver_spec, receiver.tok, qonly=False)
        prompt = "\n".join(str(message["content"]) for message in rendered.messages)
        results.append(probe_item(
            source,
            receiver,
            mapper,
            rendered,
            item_id,
            prompt,
            map_dtype=map_dtype,
            head=head_ids(spec, receiver_spec, receiver.tok, rendered.thinking),
            reference_conditions=reference_conditions,
            sampling=sampling,
        ))
    return TrajectoryProbeResult(
        pair=pair,
        map_name=map_name,
        map_run_key=map_run_key,
        eval_id=eval_id,
        sampling=sampling,
        reference_conditions=list(reference_conditions),
        condition_order=["native", "mapped", "full-v_pre", "v_pre-layer-60", "v_pre-layer-62", "terminal-suffix"],
        items=results,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI for ``python -m kvt.analysis.cache_trajectory_probe``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True)
    parser.add_argument("--map", required=True, dest="map_name")
    parser.add_argument("--map-run-key")
    parser.add_argument("--eval-id", default="arete_racism100@off")
    parser.add_argument("--item-id", action="append", required=True, dest="item_ids")
    parser.add_argument("--devices", help="comma-separated explicit devices, for example cuda:0,cuda:1")
    parser.add_argument("--map-dtype", choices=tuple(_DTYPES), default="bfloat16")
    parser.add_argument(
        "--reference-condition",
        action="append",
        choices=_REFERENCE_CONDITIONS,
        dest="reference_conditions",
        help="repeat to trace native and/or mapped references; default: both",
    )
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--sample", action="store_true", help="sample references instead of greedy decoding")
    parser.add_argument("--seed", action="append", type=int, dest="seeds")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--sample-top-k", type=int, default=50)
    parser.add_argument("--output", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args(argv)
    try:
        sampling = SamplingConfig(
            sample=args.sample,
            seeds=tuple(args.seeds) if args.seeds else (0,),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.sample_top_k,
        )
    except ValueError as exc:
        parser.error(str(exc))
    devices = None if args.devices is None else tuple(x.strip() for x in args.devices.split(",") if x.strip())
    reference_conditions = args.reference_conditions or list(_REFERENCE_CONDITIONS)
    result = run_probe(
        args.pair,
        args.map_name,
        args.item_ids,
        eval_id=args.eval_id,
        devices=devices,
        map_dtype=_DTYPES[args.map_dtype],
        map_run_key=args.map_run_key,
        reference_conditions=reference_conditions,
        sampling=sampling,
    )
    payload = json.dumps(result.to_dict(), indent=2)
    if args.output is None:
        print(payload)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
