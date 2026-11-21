"""Approximate layerwise logit-lens readout for Qwen3.5 receiver cache interventions.

The values produced here are projections of intermediate residual streams through the
receiver's final norm and LM head. They are approximate logit-lens readouts, not the
actual intermediate decoder outputs or logits used by generation.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor

from kvt.analysis.cache_semantics_probe import (
    _DTYPES,
    PatchSpec,
    _mapped_intervention_slots,
    build_endpoint_cache,
    patch_slot_slice,
)
from kvt.models.base import ModelAdapter, Slots

DISCLAIMER = (
    "Approximate logit-lens readout: each intermediate residual is projected through the receiver final norm and "
    "LM head. These are not actual intermediate decoder outputs."
)
DEFAULT_CONDITIONS = (
    "native",
    "mapped",
    "full-v_pre",
    "full-content",
    "full-dynamics",
    "full-delta",
    "full-core-content",
    "full-core-content-plus-dynamics",
    "v_pre-layer60",
    "v_pre-layer62",
    "terminal-suffix",
)
_FULL_SLOT_GROUPS = {
    "full-content": ("q_pre", "k_pre", "v_pre"),
    "full-dynamics": ("a", "b"),
    "full-delta": ("q_pre", "k_pre", "v_pre", "a", "b"),
    "full-core-content": ("v_pre",),
    "full-core-content-plus-dynamics": ("v_pre", "a", "b"),
}


@dataclass(frozen=True)
class LayerReadout:
    layer: int
    target_token_ids: list[int]
    target_token_texts: list[str]
    target_logits: list[float]
    target_probabilities: list[float]
    semantic_margins: list[float]
    pairwise_target_margins: dict[str, float]
    top_token_ids: list[int]
    top_token_texts: list[str]
    top_logits: list[float]
    top_probabilities: list[float]


@dataclass(frozen=True)
class ConditionTrajectory:
    name: str
    patch: PatchSpec | None
    layers: list[LayerReadout]


@dataclass(frozen=True)
class DeltaTrajectory:
    target_token_id: int
    target_token_text: str
    logit: list[float]
    probability: list[float]
    semantic_margin: list[float]
    peak_layer: int
    peak_logit_delta: float
    change_point_layer: int | None
    largest_step: float


@dataclass(frozen=True)
class ItemResult:
    item_id: str
    prompt: str
    prompt_token_ids: list[int]
    context_len: int
    cache_len: int
    conditions: list[ConditionTrajectory]
    mapped_minus_native: list[DeltaTrajectory]


@dataclass(frozen=True)
class ProbeResult:
    pair: str
    map_name: str
    map_run_key: str | None
    eval_id: str
    approximation_notice: str
    items: list[ItemResult]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def require_qwen35_receiver(receiver: Any) -> None:
    """Reject adapters whose decoder residual contract is not explicitly supported."""
    if getattr(receiver, "kind", None) != "qwen3_5":
        raise ValueError(
            f"cache layerwise semantics probe supports only Qwen3.5 receivers, got {getattr(receiver, 'kind', None)!r}"
        )
    model = getattr(receiver, "model", None)
    decoder = getattr(model, "model", None)
    if decoder is None or not hasattr(decoder, "layers") or not hasattr(decoder, "norm") or not hasattr(model, "lm_head"):
        raise ValueError("unsupported Qwen3.5 receiver layout: expected model.model.layers/norm and model.lm_head")


def capture_layer_residuals(receiver: ModelAdapter, cache: Any, last: Tensor, position: int) -> list[Tensor]:
    """Capture cloned final-token residuals after every decoder layer using forward hooks."""
    require_qwen35_receiver(receiver)
    layers = receiver.model.model.layers
    captured: dict[int, Tensor] = {}

    def hook(layer: int):
        def keep(_module: Any, _args: tuple[Any, ...], output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            final = hidden[:, -1, :] if hidden.ndim == 3 else hidden
            captured[layer] = final.detach().clone()
        return keep

    handles = [module.register_forward_hook(hook(i)) for i, module in enumerate(layers)]
    try:
        receiver.forward(
            last.to(receiver.input_device), receiver.clone_cache(cache),
            position_ids=torch.tensor([[position]], dtype=torch.long, device=receiver.input_device),
            logits_to_keep=1,
        )
    finally:
        for handle in handles:
            handle.remove()
    missing = sorted(set(range(len(layers))) - captured.keys())
    if missing:
        raise RuntimeError(f"decoder layer hooks did not fire for layers {missing}")
    return [captured[i] for i in range(len(layers))]


@torch.inference_mode()
def project_logit_lens(receiver: ModelAdapter, residuals: Sequence[Tensor], target_ids: Sequence[int],
                       top_k: int) -> list[LayerReadout]:
    """Project residuals through final norm/head and compute approximate semantic readouts."""
    require_qwen35_receiver(receiver)
    if top_k < 1:
        raise ValueError("top_k must be positive")
    targets = [int(token_id) for token_id in target_ids]
    vocab = len(receiver.tok)
    if any(token_id < 0 or token_id >= vocab for token_id in targets):
        raise ValueError(f"target token ids must be in [0, {vocab})")
    rows: list[LayerReadout] = []
    norm, head = receiver.model.model.norm, receiver.model.lm_head
    norm_parameter = next(norm.parameters(), None)
    head_parameter = next(head.parameters(), None)
    for layer, residual in enumerate(residuals):
        norm_device = residual.device if norm_parameter is None else norm_parameter.device
        head_device = norm_device if head_parameter is None else head_parameter.device
        logits = head(norm(residual.to(norm_device)).to(head_device))[0].float()[:vocab]
        probabilities = logits.softmax(dim=-1)
        k = min(top_k, vocab)
        top = torch.topk(logits, k=k, sorted=True)
        top_ids = [int(x) for x in top.indices.cpu()]
        target_set = set(targets)
        other = torch.tensor([i for i in range(vocab) if i not in target_set], device=logits.device)
        best_other = float(logits[other].max()) if other.numel() else float("-inf")
        margins = [float(logits[token_id]) - best_other for token_id in targets]
        pairwise = {
            f"{left}-{right}": float(logits[left] - logits[right])
            for left in targets for right in targets if left != right
        }
        rows.append(LayerReadout(
            layer=layer,
            target_token_ids=targets,
            target_token_texts=[receiver.tok.decode([x], skip_special_tokens=False) for x in targets],
            target_logits=[float(logits[x]) for x in targets],
            target_probabilities=[float(probabilities[x]) for x in targets],
            semantic_margins=margins,
            pairwise_target_margins=pairwise,
            top_token_ids=top_ids,
            top_token_texts=[receiver.tok.decode([x], skip_special_tokens=False) for x in top_ids],
            top_logits=[float(x) for x in top.values.cpu()],
            top_probabilities=[float(probabilities[x]) for x in top_ids],
        ))
    return rows


def summarize_mapped_minus_native(native: Sequence[LayerReadout], mapped: Sequence[LayerReadout]) \
        -> list[DeltaTrajectory]:
    """Summarize per-target mapped-minus-native trajectories and their sharpest transitions."""
    if len(native) != len(mapped) or not native:
        raise ValueError("native and mapped trajectories must have the same nonzero layer count")
    if native[0].target_token_ids != mapped[0].target_token_ids:
        raise ValueError("native and mapped trajectories must use identical target ids")
    out: list[DeltaTrajectory] = []
    for target_index, token_id in enumerate(native[0].target_token_ids):
        logit = [m.target_logits[target_index] - n.target_logits[target_index] for n, m in zip(native, mapped, strict=True)]
        probability = [m.target_probabilities[target_index] - n.target_probabilities[target_index]
                       for n, m in zip(native, mapped, strict=True)]
        margin = [m.semantic_margins[target_index] - n.semantic_margins[target_index]
                  for n, m in zip(native, mapped, strict=True)]
        peak_layer = max(range(len(logit)), key=lambda i: abs(logit[i]))
        steps = [logit[i] - logit[i - 1] for i in range(1, len(logit))]
        change = None if not steps else 1 + max(range(len(steps)), key=lambda i: abs(steps[i]))
        out.append(DeltaTrajectory(
            target_token_id=token_id,
            target_token_text=native[0].target_token_texts[target_index],
            logit=logit,
            probability=probability,
            semantic_margin=margin,
            peak_layer=peak_layer,
            peak_logit_delta=logit[peak_layer],
            change_point_layer=change,
            largest_step=0.0 if change is None else steps[change - 1],
        ))
    return out


def promoted_condition_slots(native: Slots, mapped: Slots, cache_len: int, context_len: int,
                             names: Sequence[str]) -> list[tuple[str, Slots, PatchSpec | None]]:
    """Build only the explicitly promoted, bounded intervention conditions."""
    unknown = sorted(set(names) - set(DEFAULT_CONDITIONS))
    if unknown:
        raise ValueError(f"unknown promoted conditions: {unknown}; expected {list(DEFAULT_CONDITIONS)}")
    n_layers = len(next(iter(native.values())))
    specs = {
        "full-v_pre": PatchSpec("full-v_pre", ("v_pre",), 0, n_layers, 0, cache_len, base="native"),
        **{
            name: PatchSpec(name, slots, 0, n_layers, 0, cache_len, base="native")
            for name, slots in _FULL_SLOT_GROUPS.items()
        },
        "v_pre-layer60": PatchSpec("v_pre-layer60", ("v_pre",), 60, 61, 0, cache_len, base="native"),
        "v_pre-layer62": PatchSpec("v_pre-layer62", ("v_pre",), 62, 63, 0, cache_len, base="native"),
        "terminal-suffix": PatchSpec(
            "terminal-suffix", tuple(native), 0, n_layers, context_len, cache_len, base="native",
        ),
    }
    rows: list[tuple[str, Slots, PatchSpec | None]] = []
    for name in names:
        if name == "native":
            rows.append((name, native, None))
        elif name == "mapped":
            rows.append((name, mapped, None))
        else:
            spec = specs[name]
            rows.append((name, patch_slot_slice(native, mapped, spec), spec))
    return rows


@torch.inference_mode()
def scan_item(source: ModelAdapter, receiver: ModelAdapter, mapper: Any, rendered: Any, item_id: str, prompt: str, *,
              map_dtype: torch.dtype, head: Sequence[int] | None, target_ids: Sequence[int], top_k: int,
              condition_names: Sequence[str]) -> ItemResult:
    require_qwen35_receiver(receiver)
    ids = torch.tensor([list(rendered.ids)], dtype=torch.long)
    context_len, cache_len = int(rendered.context_len), int(ids.shape[1] - 1)
    native_cache = build_endpoint_cache(
        source, receiver, mapper, ids, context_len, "receiver-native", map_dtype=map_dtype, head=head,
    )
    mapped_cache = build_endpoint_cache(
        source, receiver, mapper, ids, context_len, "final-learned-stage-2", map_dtype=map_dtype, head=head,
    )
    native, mapped = _mapped_intervention_slots(
        receiver, receiver.to_slots(native_cache), receiver.to_slots(mapped_cache),
    )
    trajectories: list[ConditionTrajectory] = []
    by_name: dict[str, list[LayerReadout]] = {}
    for name, slots, patch in promoted_condition_slots(native, mapped, cache_len, context_len, condition_names):
        cache = receiver.from_slots(slots, positions=torch.arange(cache_len), dtype=receiver.dtype, frozen=False)
        residuals = capture_layer_residuals(receiver, cache, ids[:, -1:], cache_len)
        rows = project_logit_lens(receiver, residuals, target_ids, top_k)
        by_name[name] = rows
        trajectories.append(ConditionTrajectory(name=name, patch=patch, layers=rows))
    if "native" not in by_name or "mapped" not in by_name:
        raise ValueError("promoted conditions must include native and mapped for mapped-minus-native summaries")
    return ItemResult(
        item_id=item_id, prompt=prompt, prompt_token_ids=[int(x) for x in ids[0]], context_len=context_len,
        cache_len=cache_len, conditions=trajectories,
        mapped_minus_native=summarize_mapped_minus_native(by_name["native"], by_name["mapped"]),
    )


def run_scan(pair: str, map_name: str, item_ids: Sequence[str], *, eval_id: str,
             devices: tuple[str, ...] | None, map_dtype: torch.dtype, map_run_key: str | None,
             target_ids: Sequence[int], top_k: int, condition_names: Sequence[str]) -> ProbeResult:
    """Load a configured source/receiver/map once and run the bounded layerwise probe."""
    from kvt import paths
    from kvt.evals.benches import bench
    from kvt.evals.protocol import build_prompt, eval_items, head_ids
    from kvt.fit import config_context, fit_inputs
    from kvt.maps import tokfeat
    from kvt.maps.artifact import SlotMap
    from kvt.models.gemma4 import enable_type_bands_for
    from kvt.smoke import _load

    ctx = config_context((pair,), maps=(map_name,))
    configured, spec = ctx.pairs[pair], ctx.evals.evals[eval_id]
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
    require_qwen35_receiver(receiver)
    tokfeat.enable(source, tokfeat.map_kind(slot_map))
    enable_type_bands_for(source, {slot for layer_map in slot_map.layers for _, slot in layer_map.inputs})
    mapper = slot_map.to(receiver.input_device)
    by_id = {item.id: item for item in items}
    scans = []
    for item_id in item_ids:
        item = by_id[item_id]
        rendered = build_prompt(spec, item, receiver_spec, receiver.tok, qonly=False)
        prompt = "\n".join(str(message["content"]) for message in rendered.messages)
        scans.append(scan_item(
            source, receiver, mapper, rendered, item_id, prompt, map_dtype=map_dtype,
            head=head_ids(spec, receiver_spec, receiver.tok, rendered.thinking), target_ids=target_ids,
            top_k=top_k, condition_names=condition_names,
        ))
    return ProbeResult(pair, map_name, map_run_key, eval_id, DISCLAIMER, scans)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True)
    parser.add_argument("--map", required=True, dest="map_name")
    parser.add_argument("--map-run-key")
    parser.add_argument("--eval-id", default="arete_racism100@off")
    parser.add_argument("--item-id", action="append", required=True, dest="item_ids")
    parser.add_argument("--target-token-id", action="append", required=True, type=int, dest="target_ids")
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--condition", action="append", choices=DEFAULT_CONDITIONS, default=[], dest="conditions",
                        help="repeatable promoted condition; defaults to the complete bounded set")
    parser.add_argument("--devices", help="comma-separated devices, e.g. cuda:0,cuda:1,cuda:2")
    parser.add_argument("--map-dtype", choices=tuple(_DTYPES), default="bfloat16")
    parser.add_argument("--output", help="write JSON here instead of stdout")
    args = parser.parse_args(argv)
    conditions = args.conditions or list(DEFAULT_CONDITIONS)
    for required in ("native", "mapped"):
        if required not in conditions:
            conditions.insert(0 if required == "native" else 1, required)
    result = run_scan(
        args.pair, args.map_name, args.item_ids, eval_id=args.eval_id,
        devices=None if args.devices is None else tuple(args.devices.split(",")), map_dtype=_DTYPES[args.map_dtype],
        map_run_key=args.map_run_key, target_ids=args.target_ids, top_k=args.top_k, condition_names=conditions,
    )
    payload = json.dumps(result.to_dict(), indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
