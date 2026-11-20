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
from typing import Any

import torch
from torch import Tensor

from kvt.engine.base import sample, uniforms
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


@dataclass(frozen=True)
class LayerSwap:
    """Half-open receiver layer range ``[start, stop)`` copied from mapped cache."""

    start: int
    stop: int


@dataclass(frozen=True)
class TopKLogits:
    token_ids: list[int]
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
    return TopKLogits(token_ids=[int(x) for x in top.indices.cpu()], logits=[float(x) for x in top.values.cpu()])


def seeded_generation(receiver: ModelAdapter, cache: NativeCache, last_prompt_token: Tensor, position: int, seed: int,
                      cfg: SamplingConfig) -> Generation:
    """Generate one continuation using the repository's deterministic uniform stream and sampler."""
    cache = receiver.clone_cache(cache)
    token = last_prompt_token
    generated: list[int] = []
    draws = uniforms(seed, cfg.max_new_tokens)
    dev = receiver.input_device
    temperature = torch.tensor([cfg.temperature], device=dev)
    top_p = torch.tensor([cfg.top_p], device=dev)
    top_k = torch.tensor([cfg.top_k], dtype=torch.long, device=dev)
    for step in range(cfg.max_new_tokens):
        logits = _next_logits(receiver, cache, token, position + step)
        k_max = min(cfg.top_k, logits.numel())
        chosen = sample(logits[None], draws[step:step + 1], temperature, top_p,
                        torch.minimum(top_k, torch.tensor([k_max], device=dev)), k_max)
        token_id = int(chosen[0])
        generated.append(token_id)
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
    sampling = sampling or SamplingConfig()
    encoded = receiver.tok(prompt, return_tensors="pt", add_special_tokens=False)
    ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    _check_prompt_ids(ids)
    prefix, last = ids[:, :-1], ids[:, -1:]
    length = int(prefix.shape[1])

    native = receiver.prefill(prefix.to(receiver.input_device), logits_to_keep=1).cache
    mapped = mapped_prefix(source, receiver, mapper, prefix, map_dtype=map_dtype, head=head)
    native_slots, mapped_slots = receiver.to_slots(native), receiver.to_slots(mapped)
    _check_compatible(native_slots, mapped_slots)

    conditions = [
        _condition(receiver, "native", native, last, length, top_k, sampling),
        _condition(receiver, "mapped", mapped, last, length, top_k, sampling),
    ]
    for alpha in alphas:
        cache = _cache_from_slots(receiver, interpolate_slots(native_slots, mapped_slots, float(alpha)), length)
        conditions.append(_condition(receiver, f"interpolate:alpha={float(alpha):g}", cache, last, length,
                                     top_k, sampling))
    for swap in swaps:
        cache = _cache_from_slots(receiver, swap_layer_range(native_slots, mapped_slots, swap.start, swap.stop), length)
        conditions.append(_condition(receiver, f"swap:layers=[{swap.start},{swap.stop})", cache, last, length,
                                     top_k, sampling))

    return ProbeResult(prompt=prompt, prompt_token_ids=[int(x) for x in ids[0]], top_k=top_k,
                       sampling=sampling, conditions=conditions)


def run_pair_probe(pair: str, map_name: str, prompt: str, *, devices: tuple[str, ...] | None = None,
                   map_dtype: torch.dtype = torch.bfloat16, alphas: Sequence[float] = (),
                   swaps: Sequence[LayerSwap] = (), top_k: int = 20,
                   sampling: SamplingConfig | None = None, head: Sequence[int] | None = None) -> ProbeResult:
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
    rel = paths.map_file_rel(pair, fit_inputs(ctx, pair, map_name).run_key)
    slot_map = SlotMap.load(paths.hot(rel))
    source = _load(ctx.models[configured.source], devices, len(prompt))
    receiver = _load(ctx.models[configured.receiver], devices, len(prompt))
    tokfeat.enable(source, tokfeat.map_kind(slot_map))
    enable_type_bands_for(source, {slot for layer_map in slot_map.layers for _, slot in layer_map.inputs})
    return run_probe(source, receiver, slot_map.to(receiver.input_device), prompt, map_dtype=map_dtype,
                     alphas=alphas, swaps=swaps, top_k=top_k, sampling=sampling, head=head)


def _layer_swap(value: str) -> LayerSwap:
    try:
        start, stop = value.split(":", 1)
        return LayerSwap(int(start), int(stop))
    except ValueError:
        raise argparse.ArgumentTypeError("layer swaps must be START:STOP half-open ranges") from None


def main(argv: Sequence[str] | None = None) -> int:
    """CLI for ``python -m kvt.analysis.c002_probe``. It never provisions or submits GPU jobs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True)
    parser.add_argument("--map", required=True, dest="map_name")
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt")
    prompts.add_argument("--prompt-file")
    parser.add_argument("--alpha", action="append", type=float, default=[])
    parser.add_argument("--swap", action="append", type=_layer_swap, default=[], metavar="START:STOP")
    parser.add_argument("--seed", action="append", type=int, dest="seeds")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--sample-top-k", type=int, default=50)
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
    sampling = SamplingConfig(seeds=seeds, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                              top_p=args.top_p, top_k=args.sample_top_k)
    devices = None if args.devices is None else tuple(x.strip() for x in args.devices.split(",") if x.strip())
    head = None if args.head is None else tuple(int(x) for x in args.head.split(",") if x)
    result = run_pair_probe(args.pair, args.map_name, prompt, devices=devices, map_dtype=_DTYPES[args.map_dtype],
                            alphas=args.alpha, swaps=args.swap, top_k=args.logit_top_k, sampling=sampling, head=head)
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
