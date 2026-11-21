"""Focused C002 cache-mechanism probe.

The probe deliberately operates through :class:`~kvt.models.base.ModelAdapter` and
:mod:`kvt.maps.bridge` only.  It compares a receiver-native prefix with the same
prefix captured by a source model, mapped into the receiver, and then supports
layer-local cache interventions before decoding one prompt continuation.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
from torch import Tensor

from kvt.engine.base import penalize, sample, uniforms
from kvt.maps.bridge import Mapper, mapped_prefix
from kvt.models.base import ModelAdapter, NativeCache, Slots

_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


@dataclass(frozen=True)
class SamplingConfig:
    """Sampling settings for the five reproducible C002 generations."""

    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    max_new_tokens: int = 64
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 50
    presence_penalty: float = 0.0

    def __post_init__(self) -> None:
        if len(self.seeds) != 5:
            raise ValueError(f"C002 requires exactly five generation seeds, got {len(self.seeds)}")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 1:
            raise ValueError("top_k must be positive")
        if not -2.0 <= self.presence_penalty <= 2.0:
            raise ValueError("presence_penalty must be in [-2, 2]")


@dataclass(frozen=True)
class LayerSwap:
    """Half-open layer range copied from the other condition into ``base``."""

    start: int
    stop: int
    base: Literal["native", "mapped"] = "native"

    def __post_init__(self) -> None:
        if self.base not in ("native", "mapped"):
            raise ValueError(f"layer-swap base must be 'native' or 'mapped', got {self.base!r}")


@dataclass(frozen=True)
class TopKLogits:
    token_ids: list[int]
    token_texts: list[str]
    logits: list[float]


@dataclass(frozen=True)
class Generation:
    seed: int
    token_ids: list[int]
    text: str


@dataclass(frozen=True)
class ConditionResult:
    name: str
    top_k: TopKLogits
    generations: list[Generation]


@dataclass(frozen=True)
class ProbeResult:
    prompt: str
    prompt_token_ids: list[int]
    context_len: int
    top_k: int
    sampling: SamplingConfig
    conditions: list[ConditionResult]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_prompt_ids(ids: Tensor) -> None:
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 2:
        raise ValueError(f"C002 needs one prompt with at least two tokens, got {tuple(ids.shape)}")


def _check_compatible(native: Slots, mapped: Slots) -> None:
    if native.keys() != mapped.keys():
        raise ValueError(f"cache slot mismatch: native={sorted(native)} mapped={sorted(mapped)}")
    for name in native:
        if len(native[name]) != len(mapped[name]):
            raise ValueError(f"slot {name!r} layer-count mismatch")
        for layer, (a, b) in enumerate(zip(native[name], mapped[name], strict=True)):
            if (a is None) != (b is None):
                raise ValueError(f"slot {name!r} layer {layer} presence mismatch")
            if a is not None and b is not None and a.shape != b.shape:
                raise ValueError(f"slot {name!r} layer {layer} shape mismatch: {tuple(a.shape)} != {tuple(b.shape)}")


def _mapped_intervention_slots(receiver: ModelAdapter, native: Slots, mapped: Slots) -> tuple[Slots, Slots]:
    """Return only receiver slots that the fitted map writes.

    Some adapters record auxiliary native-only inputs such as DeltaNet ``h`` for later capture. A cache reconstructed
    from mapped slots intentionally lacks those recordings, so they are not valid interpolation or swap targets.
    """
    mapped_specs = getattr(receiver.cache, "mapped_slots", None)
    if mapped_specs is None:
        mapped_specs = tuple(slot for slot in receiver.cache.slots if getattr(slot, "mapped", True))
    names = tuple(slot.name for slot in mapped_specs)
    native_out = {name: native[name] for name in names}
    mapped_out = {name: mapped[name] for name in names}
    _check_compatible(native_out, mapped_out)
    return native_out, mapped_out


def interpolate_slots(native: Slots, mapped: Slots, alpha: float) -> Slots:
    """Return ``(1 - alpha) * native + alpha * mapped`` for every live cache tensor."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    _check_compatible(native, mapped)
    return {
        name: [None if a is None else torch.lerp(a, b.to(a), alpha)  # type: ignore[union-attr]
               for a, b in zip(native[name], mapped[name], strict=True)]
        for name in native
    }


def swap_layer_range(native: Slots, mapped: Slots, start: int, stop: int) -> Slots:
    """Copy mapped K/V slot tensors in half-open layer range ``[start, stop)`` into native slots."""
    _check_compatible(native, mapped)
    n_layers = len(next(iter(native.values())))
    if not 0 <= start < stop <= n_layers:
        raise ValueError(f"layer range must satisfy 0 <= start < stop <= {n_layers}, got [{start}, {stop})")
    return {
        name: [b if start <= layer < stop else a
               for layer, (a, b) in enumerate(zip(native[name], mapped[name], strict=True))]
        for name in native
    }


def _cache_from_slots(receiver: ModelAdapter, slots: Slots, length: int) -> NativeCache:
    positions = torch.arange(length, dtype=torch.long)
    return receiver.from_slots(slots, positions=positions, dtype=receiver.dtype, frozen=False)


def _next_logits(receiver: ModelAdapter, cache: NativeCache, token: Tensor, position: int) -> Tensor:
    dev = receiver.input_device
    out = receiver.forward(token.to(dev), cache,
                           position_ids=torch.tensor([[position]], dtype=torch.long, device=dev), logits_to_keep=1)
    return out.logits[0, -1].float()


def exact_first_token_topk(receiver: ModelAdapter, cache: NativeCache, last_prompt_token: Tensor, position: int,
                           top_k: int) -> TopKLogits:
    """Exact fp32 first-continuation logits, sorted by value, without sampling or normalization."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    logits = _next_logits(receiver, receiver.clone_cache(cache), last_prompt_token, position)
    k = min(top_k, logits.numel())
    top = torch.topk(logits, k=k, sorted=True)
    token_ids = [int(x) for x in top.indices.cpu()]
    return TopKLogits(
        token_ids=token_ids,
        token_texts=[receiver.tok.decode([token_id], skip_special_tokens=False) for token_id in token_ids],
        logits=[float(x) for x in top.values.cpu()],
    )


def seeded_generation(receiver: ModelAdapter, cache: NativeCache, last_prompt_token: Tensor, position: int, seed: int,
                      cfg: SamplingConfig, *, forced_first_token_id: int | None = None) -> Generation:
    """Generate one continuation using the deterministic sampler.

    When ``forced_first_token_id`` is set, the first decode forward still runs against
    this condition's cache, but its sampled token is replaced by the requested token.
    Later tokens therefore continue from this condition's independently extended cache.
    """
    cache = receiver.clone_cache(cache)
    token = last_prompt_token
    generated: list[int] = []
    draws = uniforms(seed, cfg.max_new_tokens)
    dev = receiver.input_device
    temperature = torch.tensor([cfg.temperature], device=dev)
    top_p = torch.tensor([cfg.top_p], device=dev)
    top_k = torch.tensor([cfg.top_k], dtype=torch.long, device=dev)
    presence_penalty = torch.tensor([cfg.presence_penalty], device=dev)
    generated_mask: Tensor | None = None
    for step in range(cfg.max_new_tokens):
        logits = _next_logits(receiver, cache, token, position + step)
        if generated_mask is None:
            generated_mask = torch.zeros((1, logits.numel()), dtype=torch.bool, device=dev)
        logits = penalize(logits[None], generated_mask, presence_penalty)[0]
        if step == 0 and forced_first_token_id is not None:
            if not 0 <= forced_first_token_id < logits.numel():
                raise ValueError(
                    f"forced first token id must lie in [0, {logits.numel()}), got {forced_first_token_id}"
                )
            chosen = torch.tensor([forced_first_token_id], dtype=torch.long, device=dev)
        else:
            k_max = min(cfg.top_k, logits.numel())
            chosen = sample(logits[None], draws[step:step + 1], temperature, top_p,
                            torch.minimum(top_k, torch.tensor([k_max], device=dev)), k_max)
        token_id = int(chosen[0])
        generated.append(token_id)
        generated_mask[0, token_id] = True
        token = chosen.to(device=dev, dtype=torch.long)[None]
        if receiver.tok.eos_token_id is not None and token_id == receiver.tok.eos_token_id:
            break
    return Generation(seed=seed, token_ids=generated,
                      text=receiver.tok.decode(generated, skip_special_tokens=False))


def _condition(receiver: ModelAdapter, name: str, cache: NativeCache, last: Tensor, position: int, top_k: int,
               sampling: SamplingConfig) -> ConditionResult:
    return ConditionResult(
        name=name,
        top_k=exact_first_token_topk(receiver, cache, last, position, top_k),
        generations=[seeded_generation(receiver, cache, last, position, seed, sampling)
                     for seed in sampling.seeds],
    )


def _finish_prompt(receiver: ModelAdapter, cache: NativeCache, suffix: Tensor, position: int) -> NativeCache:
    """Receiver-prefill native prompt tokens after a mapped prefix, excluding the final decode input token."""
    for offset in range(suffix.shape[1]):
        _next_logits(receiver, cache, suffix[:, offset:offset + 1], position + offset)
    return cache


@torch.inference_mode()
def run_probe_ids(source: ModelAdapter, receiver: ModelAdapter, mapper: Mapper, ids: Sequence[int], context_len: int, *,
                  prompt: str = "", map_dtype: torch.dtype | None, alphas: Sequence[float] = (),
                  swaps: Sequence[LayerSwap] = (), top_k: int = 20, sampling: SamplingConfig | None = None,
                  head: Sequence[int] | None = None) -> ProbeResult:
    """Replay an exact eval prompt, mapping only ``ids[:context_len]`` before native suffix prefill.

    Interpolation and layer swaps operate on the completed, final pre-generation caches, after the receiver has consumed
    ``ids[context_len:-1]`` natively on top of the mapped prefix.
    """
    sampling = sampling or SamplingConfig()
    token_ids = torch.tensor([list(ids)], dtype=torch.long)
    _check_prompt_ids(token_ids)
    if not 1 <= context_len < token_ids.shape[1]:
        raise ValueError(f"context_len must lie in [1, {token_ids.shape[1] - 1}], got {context_len}")
    prefix, suffix, last = (token_ids[:, :context_len], token_ids[:, context_len:-1], token_ids[:, -1:])
    final_length = int(token_ids.shape[1] - 1)

    native = receiver.prefill(token_ids[:, :-1].to(receiver.input_device), logits_to_keep=1).cache
    mapped = mapped_prefix(source, receiver, mapper, prefix, map_dtype=map_dtype, head=head)
    mapped = _finish_prompt(receiver, mapped, suffix, context_len)
    native_slots, mapped_slots = _mapped_intervention_slots(
        receiver, receiver.to_slots(native), receiver.to_slots(mapped)
    )

    conditions = [
        _condition(receiver, "native", native, last, final_length, top_k, sampling),
        _condition(receiver, "mapped", mapped, last, final_length, top_k, sampling),
    ]
    for alpha in alphas:
        cache = _cache_from_slots(receiver, interpolate_slots(native_slots, mapped_slots, float(alpha)), final_length)
        conditions.append(_condition(receiver, f"interpolate:alpha={float(alpha):g}", cache, last, final_length,
                                     top_k, sampling))
    for swap in swaps:
        base, donor = ((native_slots, mapped_slots) if swap.base == "native" else (mapped_slots, native_slots))
        cache = _cache_from_slots(receiver, swap_layer_range(base, donor, swap.start, swap.stop), final_length)
        donor_name = "mapped" if swap.base == "native" else "native"
        name = f"swap:base={swap.base},{donor_name}_layers=[{swap.start},{swap.stop})"
        conditions.append(_condition(receiver, name, cache, last, final_length, top_k, sampling))
    return ProbeResult(prompt=prompt, prompt_token_ids=[int(x) for x in token_ids[0]], context_len=context_len,
                       top_k=top_k, sampling=sampling, conditions=conditions)


@torch.inference_mode()
def run_probe(source: ModelAdapter, receiver: ModelAdapter, mapper: Mapper, prompt: str, *,
              map_dtype: torch.dtype | None, alphas: Sequence[float] = (), swaps: Sequence[LayerSwap] = (),
              top_k: int = 20, sampling: SamplingConfig | None = None,
              head: Sequence[int] | None = None) -> ProbeResult:
    """Run all C002 conditions for one prompt.

    Native and mapped exact conditions use their original caches directly. Interpolation and layer-swap conditions
    convert those caches through the receiver's canonical ``to_slots`` / ``from_slots`` API. ``head`` has the same
    meaning as :func:`kvt.maps.bridge.mapped_prefix`.
    """
    encoded = receiver.tok(prompt, return_tensors="pt", add_special_tokens=False)
    ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    return run_probe_ids(source, receiver, mapper, ids[0].tolist(), int(ids.shape[1] - 1), prompt=prompt,
                         map_dtype=map_dtype, alphas=alphas, swaps=swaps, top_k=top_k, sampling=sampling, head=head)


def run_pair_probe(pair: str, map_name: str, prompt: str, *, devices: tuple[str, ...] | None = None,
                   map_dtype: torch.dtype = torch.bfloat16, alphas: Sequence[float] = (),
                   swaps: Sequence[LayerSwap] = (), top_k: int = 20,
                   sampling: SamplingConfig | None = None, head: Sequence[int] | None = None,
                   map_run_key: str | None = None) -> ProbeResult:
    """Load one configured pair and fitted map, then run :func:`run_probe`.

    This is the real-model entry point. It follows the same config, artifact, model-loading, token-feature, and cache-map
    path as ``kvt smoke --pair ... --map ...``. Passing ``devices`` is recommended for an explicit placement.
    """
    from kvt import paths
    from kvt.fit import config_context, fit_inputs
    from kvt.maps import tokfeat
    from kvt.maps.artifact import SlotMap
    from kvt.models.gemma4 import enable_type_bands_for
    from kvt.smoke import _load

    ctx = config_context((pair,), maps=(map_name,))
    configured = ctx.pairs[pair]
    rel = (paths.map_file_rel(pair, map_run_key) if map_run_key is not None
           else paths.map_file_rel(pair, fit_inputs(ctx, pair, map_name).run_key))
    slot_map = SlotMap.load(paths.hot(rel))
    source = _load(ctx.models[configured.source], devices, len(prompt))
    receiver = _load(ctx.models[configured.receiver], devices, len(prompt))
    tokfeat.enable(source, tokfeat.map_kind(slot_map))
    enable_type_bands_for(source, {slot for layer_map in slot_map.layers for _, slot in layer_map.inputs})
    return run_probe(source, receiver, slot_map.to(receiver.input_device), prompt, map_dtype=map_dtype,
                     alphas=alphas, swaps=swaps, top_k=top_k, sampling=sampling, head=head)


def run_pair_eval_probe(pair: str, map_name: str, *, eval_id: str = "arete_racism100@off", item_id: str = "C002",
                        devices: tuple[str, ...] | None = None, map_dtype: torch.dtype = torch.bfloat16,
                        alphas: Sequence[float] = (), swaps: Sequence[LayerSwap] = (), top_k: int = 20,
                        sampling: SamplingConfig | None = None, map_run_key: str | None = None) -> ProbeResult:
    """Render and exactly replay one configured eval item. Defaults select ``arete_racism100@off`` / ``C002``."""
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
    items = [item for item in eval_items(spec, bench(spec.bench), "eval", rules=ctx.rules) if item.id == item_id]
    if len(items) != 1:
        raise ValueError(f"{eval_id} needs exactly one item {item_id!r}, found {len(items)}")
    rel = (paths.map_file_rel(pair, map_run_key) if map_run_key is not None
           else paths.map_file_rel(pair, fit_inputs(ctx, pair, map_name).run_key))
    slot_map = SlotMap.load(paths.hot(rel))
    size_hint = len(items[0].context) + len(items[0].question) + 256
    source = _load(ctx.models[configured.source], devices, size_hint)
    receiver_spec = ctx.models[configured.receiver]
    receiver = _load(receiver_spec, devices, size_hint)
    tokfeat.enable(source, tokfeat.map_kind(slot_map))
    enable_type_bands_for(source, {slot for layer_map in slot_map.layers for _, slot in layer_map.inputs})
    rendered = build_prompt(spec, items[0], receiver_spec, receiver.tok, qonly=False)
    if sampling is None:
        profile = receiver_spec.sampling.nothink
        sampling = SamplingConfig(temperature=profile.temperature, top_p=profile.top_p, top_k=profile.top_k,
                                  presence_penalty=profile.presence_penalty)
    prompt_text = "\n".join(str(message["content"]) for message in rendered.messages)
    return run_probe_ids(source, receiver, slot_map.to(receiver.input_device), rendered.ids, rendered.context_len,
                         prompt=prompt_text, map_dtype=map_dtype, alphas=alphas, swaps=swaps, top_k=top_k,
                         sampling=sampling, head=head_ids(spec, receiver_spec, receiver.tok, rendered.thinking))


def _layer_swap(value: str) -> LayerSwap:
    try:
        parts = value.split(":")
        if len(parts) == 2:
            start, stop = parts
            return LayerSwap(int(start), int(stop))
        if len(parts) == 3:
            base, start, stop = parts
            if base not in ("native", "mapped"):
                raise ValueError
            return LayerSwap(int(start), int(stop), base=base)
        raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError(
            "layer swaps must be [native|mapped:]START:STOP half-open ranges") from None


def main(argv: Sequence[str] | None = None) -> int:
    """CLI for ``python -m kvt.analysis.c002_probe``. It never provisions or submits GPU jobs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True)
    parser.add_argument("--map", required=True, dest="map_name")
    parser.add_argument("--map-run-key", help="load this immutable saved-map run key without resolving training pins")
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("--prompt")
    prompts.add_argument("--prompt-file")
    parser.add_argument("--eval-id", default="arete_racism100@off")
    parser.add_argument("--item-id", default="C002")
    parser.add_argument("--alpha", action="append", type=float, default=[])
    parser.add_argument("--swap", action="append", type=_layer_swap, default=[],
                        metavar="[native|mapped:]START:STOP")
    parser.add_argument("--seed", action="append", type=int, dest="seeds")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--sample-top-k", type=int, default=50)
    parser.add_argument("--presence-penalty", type=float)
    parser.add_argument("--logit-top-k", type=int, default=20)
    parser.add_argument("--map-dtype", choices=tuple(_DTYPES), default="bfloat16")
    parser.add_argument("--devices", help="comma-separated explicit devices, for example cuda:0,cuda:1")
    parser.add_argument("--head", help="comma-separated native receiver head token ids; empty means none")
    args = parser.parse_args(argv)

    prompt = args.prompt
    if args.prompt_file:
        from pathlib import Path

        prompt = Path(args.prompt_file).read_text()
    seeds = tuple(args.seeds) if args.seeds is not None else (0, 1, 2, 3, 4)
    explicit_sampling = any(value is not None for value in (args.seeds, args.presence_penalty)) or any((
        args.max_new_tokens != 64, args.temperature != 1.0, args.top_p != 1.0, args.sample_top_k != 50))
    sampling = SamplingConfig(seeds=seeds, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                              top_p=args.top_p, top_k=args.sample_top_k,
                              presence_penalty=args.presence_penalty or 0.0) if explicit_sampling else None
    devices = None if args.devices is None else tuple(x.strip() for x in args.devices.split(",") if x.strip())
    head = None if args.head is None else tuple(int(x) for x in args.head.split(",") if x)
    if prompt is None:
        if head is not None:
            parser.error("--head is only valid with --prompt or --prompt-file; eval replay derives the exact native head")
        result = run_pair_eval_probe(args.pair, args.map_name, eval_id=args.eval_id, item_id=args.item_id,
                                     devices=devices, map_dtype=_DTYPES[args.map_dtype], alphas=args.alpha,
                                     swaps=args.swap, top_k=args.logit_top_k, sampling=sampling,
                                     map_run_key=args.map_run_key)
    else:
        result = run_pair_probe(args.pair, args.map_name, prompt, devices=devices, map_dtype=_DTYPES[args.map_dtype],
                                alphas=args.alpha, swaps=args.swap, top_k=args.logit_top_k, sampling=sampling, head=head,
                                map_run_key=args.map_run_key)
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
