"""The (prefill, decode) arm abstraction: produce boundary logits + decode-model cache.

Generalizes B->B (native target), A->A (native source), and A->B (mapped/direct bridge)
into one clean path. Each arm yields a BoundaryResult that the scorers consume
identically, so eval/latency/fan-out never branch on bridge type.

Cleaned from the research `_boundary_variants`; the prefix/boundary split and the
cross-device cache move are preserved verbatim (load-bearing for correct positions).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from .cache_adapter import to_legacy_cache
from .decode import _torch, decode_boundary, model_device
from .device import cache_to_device, source_cache_rope_for_device
from .mapper import map_source_cache_to_target_cache, nearest_layer_copy

Bridge = Literal["mapped", "direct"]


@dataclass(frozen=True, slots=True)
class BoundaryResult:
    logits: Any  # next-token logits after the full prompt, shape [1, vocab]
    cache: tuple  # legacy KV cache covering the full prompt, on the decode model
    attentions: list[Any] | None = None


class AttentionCapture:
    """Capture each decoder layer's last-position attention output (o_proj input)."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.values: list[Any] = []
        self._handles: list[Any] = []

    def __enter__(self) -> list[Any]:
        layers = self.model.model.layers
        self.values = [None] * len(layers)
        for index, layer in enumerate(layers):

            def hook(_module: Any, args: tuple[Any, ...], *, index: int = index) -> None:
                self.values[index] = args[0][:, -1, :].detach().float().cpu()

            self._handles.append(layer.self_attn.o_proj.register_forward_pre_hook(hook))
        return self.values

    def __exit__(self, *_exc: object) -> None:
        for handle in self._handles:
            handle.remove()


def _detached_legacy(cache: Any) -> tuple:
    return tuple((key.detach(), value.detach()) for key, value in to_legacy_cache(cache))


def run_native(model: Any, prompt_tokens: Any, *, capture_attention: bool = False) -> BoundaryResult:
    """Native arm (prefill == decode == model): full prefill of the prompt."""

    torch = _torch()
    tokens = prompt_tokens.to(model_device(model))
    if capture_attention:
        with AttentionCapture(model) as captured, torch.inference_mode():
            output = model(input_ids=tokens, use_cache=True, logits_to_keep=1)
        attentions = list(captured)
    else:
        with torch.inference_mode():
            output = model(input_ids=tokens, use_cache=True, logits_to_keep=1)
        attentions = None
    return BoundaryResult(
        logits=output.logits[:, -1, :].detach(),
        cache=_detached_legacy(output.past_key_values),
        attentions=attentions,
    )


def bridge_cache(
    prefill_model: Any,
    decode_model: Any,
    artifact: Any,
    source_cache: Any,
    *,
    bridge: Bridge,
    source_rope: Any,
    target_rope: Any,
) -> tuple:
    """Bridge a prefill-model (A) cache covering positions [0, L) into a decode-model (B)
    legacy cache on B's device. Split out of `run_bridged` so a context prefix can be
    prefilled + bridged ONCE and reused across every question that shares it."""

    torch = _torch()
    source_device = model_device(prefill_model)
    target_device = model_device(decode_model)
    layers = cache_to_device(source_cache, target_device)
    source = tuple((layer.keys, layer.values) for layer in layers)

    if bridge == "mapped":
        positions = torch.arange(source[0][0].shape[2], device=target_device)
        mapping_rope = source_cache_rope_for_device(
            source_model=prefill_model,
            target_model=decode_model,
            source_rope=source_rope,
            target_rope=target_rope,
            source_device=str(source_device),
            target_device=str(target_device),
        )
        mapped = map_source_cache_to_target_cache(
            source, artifact, positions=positions,
            source_rope=mapping_rope, target_rope=target_rope,
        )
        return tuple((layer.keys, layer.values) for layer in mapped)
    if bridge == "direct":
        copied = nearest_layer_copy(source, decode_model.config.num_hidden_layers)
        return tuple((layer.keys, layer.values) for layer in copied)
    raise ValueError(f"unknown bridge {bridge!r}")  # pragma: no cover - guarded by typing


def run_bridged(
    prefill_model: Any,
    decode_model: Any,
    artifact: Any,
    prompt_tokens: Any,
    *,
    bridge: Bridge,
    source_rope: Any,
    target_rope: Any,
    prefix_len: int | None = None,
    capture_attention: bool = False,
) -> BoundaryResult:
    """Cross-model arm A->B: prefill the first ``prefix_len`` tokens on A, bridge the cache,
    decode the remaining boundary span on B.

    ``prefix_len`` sets where A hands off to B. Default (None) keeps the historical split --
    all but the last token on A, last token on B. Passing e.g. the context length prefills the
    context on A and runs the tail (question) on B; passing ``len-1`` prefills the whole prompt
    on A so B only decodes the answer. Must satisfy 1 <= prefix_len < prompt length.
    """

    torch = _torch()
    if prompt_tokens.shape[1] < 2:
        raise ValueError("a transfer prompt must contain at least two tokens")
    split = prompt_tokens.shape[1] - 1 if prefix_len is None else prefix_len
    if not 1 <= split < prompt_tokens.shape[1]:
        raise ValueError(
            f"prefix_len must satisfy 1 <= prefix_len < {prompt_tokens.shape[1]}, got {split}"
        )
    source_device = model_device(prefill_model)
    target_device = model_device(decode_model)
    prefix = prompt_tokens[:, :split]
    boundary = prompt_tokens[:, split:].to(target_device)

    with torch.inference_mode():
        # Only the cache is used from A's prefill -> keep 1 logit row (a 15k-token prefix
        # would otherwise materialize ~4.6 GB of full-vocab logits).
        source_output = prefill_model(input_ids=prefix.to(source_device), use_cache=True,
                                      logits_to_keep=1)
    bridged_cache = bridge_cache(
        prefill_model, decode_model, artifact, source_output.past_key_values,
        bridge=bridge, source_rope=source_rope, target_rope=target_rope,
    )

    if capture_attention:
        with AttentionCapture(decode_model) as captured:
            output = decode_boundary(decode_model, boundary, bridged_cache)
        attentions = list(captured)
    else:
        output = decode_boundary(decode_model, boundary, bridged_cache)
        attentions = None
    return BoundaryResult(
        logits=output.logits[:, -1, :].detach(),
        cache=_detached_legacy(output.past_key_values),
        attentions=attentions,
    )
