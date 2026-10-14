"""Detached receiver-cache VJP successor to the frozen v6 runtime.

The model loader, placement, captures, mapper arithmetic, receiver forward,
objective, and optimizer recipe remain v6.  The only changed operation is the
CE/hinge gradient path: receiver-cache tensors are detached leaves during the
receiver forward, their cotangents are moved to CPU after receiver backward,
and the exact canonical mapper-to-cache transform is replayed one layer/chunk
at a time to accumulate mapper gradients.  This prevents one question from
retaining an all-layer mapper graph on GPU 0.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

import canonical_mapper
import long_context_runtime_v3 as implementation
import long_context_runtime_v6 as predecessor
from long_context_runtime_v6 import (  # noqa: F401
    ATTENTION_ALIAS,
    QuestionBatch,
    StreamedObjectiveResult,
    build_mapped_cache_chunked,
    capture_cache_content_cpu,
    capture_training_pair_cpu,
    configure_residual_only,
    contiguous_rebalanced_qwen_device_map,
    hardest_color_hinge,
    prefill_content_cpu,
    qwen_yarn_config,
    register_attention_recompute,
    token_overlap_plan,
)


VJP_POLICY_SCHEMA = "scale72-detached-receiver-cache-vjp/v1"


@dataclass
class _VJPCounters:
    receiver_backward_calls: int = 0
    receiver_leaf_groups: int = 0
    receiver_leaf_tensors: int = 0
    cotangent_tensors_cpu: int = 0
    mapper_replay_chunks: int = 0
    mapper_vjp_calls: int = 0
    live_mapper_chunks: int = 0
    max_live_mapper_chunks: int = 0


_COUNTERS = _VJPCounters()


def vjp_policy() -> dict[str, Any]:
    """Return the stable arithmetic and memory-bound policy for this runtime."""

    return {
        "schema": VJP_POLICY_SCHEMA,
        "receiver_cache": "detached-bf16-key-value-leaves",
        "receiver_backward": "autograd-grad-cache-leaves-only",
        "cotangent_storage": "detached-cpu-original-dtype",
        "mapper_replay": "exact-canonical-mapper-to-kv-transform",
        "replay_order": "reverse-layer-reverse-token-chunk",
        "token_chunk_size": canonical_mapper.CANONICAL_TOKEN_BLOCK,
        "max_live_mapper_chunk_graphs": 1,
        "source_offload": False,
        "model_placement_change": False,
        "native_baseline_change": False,
    }


def reset_vjp_counters() -> None:
    global _COUNTERS
    _COUNTERS = _VJPCounters()


def vjp_counters() -> dict[str, int]:
    return {
        name: int(getattr(_COUNTERS, name))
        for name in _VJPCounters.__dataclass_fields__
    }


def _fresh_detached_cache(
    mapper: nn.Module,
    source: Tensor,
    target: Any,
    *,
    token_chunk_size: int,
) -> tuple[Any, tuple[Tensor, ...]]:
    """Build exact mapped BF16 cache values, detached as receiver leaves."""

    with torch.no_grad():
        mapped = predecessor.build_mapped_cache_chunked(
            mapper,
            source,
            target,
            token_chunk_size=token_chunk_size,
            use_checkpoint=False,
        )
    layers: list[tuple[Tensor, Tensor]] = []
    leaves: list[Tensor] = []
    for layer in mapped.layers:
        key = layer.keys.detach().requires_grad_(True)
        value = layer.values.detach().requires_grad_(True)
        layers.append((key, value))
        leaves.extend((key, value))
    if len(layers) != int(target.config.num_hidden_layers):
        raise AssertionError("detached cache did not contain every receiver layer")
    _COUNTERS.receiver_leaf_groups += len(layers)
    _COUNTERS.receiver_leaf_tensors += len(leaves)
    return implementation._dynamic_from_fresh_layers(layers), tuple(leaves)


def _receiver_cache_cotangents_cpu(
    loss: Tensor, leaves: tuple[Tensor, ...]
) -> tuple[Tensor, ...]:
    """Differentiate the frozen receiver only to its detached cache leaves."""

    gradients = torch.autograd.grad(
        loss,
        leaves,
        retain_graph=False,
        create_graph=False,
        allow_unused=False,
        materialize_grads=False,
    )
    _COUNTERS.receiver_backward_calls += 1
    result: list[Tensor] = []
    for gradient, leaf in zip(gradients, leaves, strict=True):
        if gradient.shape != leaf.shape or gradient.dtype != leaf.dtype:
            raise AssertionError("receiver cache cotangent geometry differs")
        if not bool(torch.isfinite(gradient).all()):
            raise FloatingPointError("nonfinite receiver cache cotangent")
        result.append(gradient.detach().to(device="cpu"))
    _COUNTERS.cotangent_tensors_cpu += len(result)
    return tuple(result)


def _replay_mapper_cache_vjp(
    mapper: nn.Module,
    source: Tensor,
    target: Any,
    cotangents_cpu: tuple[Tensor, ...],
    *,
    token_chunk_size: int,
    use_checkpoint: bool,
) -> None:
    """Accumulate mapper gradients with at most one live chunk graph."""

    if token_chunk_size != canonical_mapper.CANONICAL_TOKEN_BLOCK:
        raise ValueError("mapper VJP replay requires canonical 1024-token chunks")
    layers = int(target.config.num_hidden_layers)
    if len(cotangents_cpu) != 2 * layers:
        raise ValueError("cache cotangents must contain key/value for every layer")
    # The public one-interval helper validates the whole CPU capture.  Doing
    # that for every layer/chunk would rescan terabytes at 64K.  Validate once
    # here, then call the same already-validated canonical arithmetic below.
    canonical_mapper._validate_source_structure(mapper, source)
    canonical_mapper._validate_source_values(source)
    tokens = int(source.shape[1])
    heads = int(target.config.num_key_value_heads)
    head_dim = implementation._head_dim(target.config)
    expected_shape = (1, heads, tokens, head_dim)
    expected_dtype = getattr(target, "dtype", None)
    if any(
        cotangent.shape != expected_shape
        or cotangent.device.type != "cpu"
        or cotangent.requires_grad
        or cotangent.dtype != expected_dtype
        for cotangent in cotangents_cpu
    ):
        raise ValueError("cache cotangent storage, dtype, or geometry differs")
    starts = tuple(range(0, tokens, token_chunk_size))
    for layer in reversed(range(layers)):
        key_cotangent = cotangents_cpu[2 * layer]
        value_cotangent = cotangents_cpu[2 * layer + 1]
        for start in reversed(starts):
            stop = min(start + token_chunk_size, tokens)
            if _COUNTERS.live_mapper_chunks != 0:
                raise AssertionError("more than one mapper replay graph is live")
            _COUNTERS.live_mapper_chunks += 1
            _COUNTERS.max_live_mapper_chunks = max(
                _COUNTERS.max_live_mapper_chunks, _COUNTERS.live_mapper_chunks
            )
            try:
                prediction = canonical_mapper._predict_layer_chunk_validated(
                    mapper,
                    source,
                    layer=layer,
                    start=start,
                    stop=stop,
                    use_checkpoint=use_checkpoint,
                )
                key, value = implementation._mapped_chunk_to_kv(
                    prediction,
                    target,
                    layer=layer,
                    start=start,
                    stop=stop,
                    normalize_keys=False,
                )
                key_gradient = key_cotangent[..., start:stop, :].to(
                    device=key.device, dtype=key.dtype
                )
                value_gradient = value_cotangent[..., start:stop, :].to(
                    device=value.device, dtype=value.dtype
                )
                torch.autograd.backward(
                    (key, value),
                    (key_gradient, value_gradient),
                )
                _COUNTERS.mapper_vjp_calls += 1
                _COUNTERS.mapper_replay_chunks += 1
                # Drop every reference to this graph before constructing the
                # next canonical block.  This is the actual O(one chunk)
                # boundary; the counters below are only its audit receipt.
                del prediction, key, value, key_gradient, value_gradient
            finally:
                _COUNTERS.live_mapper_chunks -= 1
    if _COUNTERS.live_mapper_chunks != 0:
        raise AssertionError("mapper replay graph accounting did not return to zero")


def streamed_four_context_update(
    mapper: nn.Module,
    target: Any,
    captures: Sequence[Mapping[str, Tensor]],
    question_groups: Sequence[Sequence[QuestionBatch]],
    optimizer: torch.optim.Optimizer,
    *,
    token_chunk_size: int,
    mse_weight: float = 0.05,
    margin_weight: float = 0.1,
    margin: float = 1.0,
    gradient_clip: float = 1.0,
    use_checkpoint: bool = True,
) -> StreamedObjectiveResult:
    """Run the unchanged objective with detached-cache streamed mapper VJPs."""

    if len(captures) != 4 or len(question_groups) != 4:
        raise ValueError("objective requires exactly four captures and question groups")
    if any(len(group) != 8 for group in question_groups):
        raise ValueError("each context requires exactly eight questions")
    if any(parameter.requires_grad or parameter.grad is not None for parameter in target.parameters()):
        raise AssertionError("receiver must be frozen and gradient-free")
    if any(not math.isfinite(value) or value < 0 for value in (mse_weight, margin_weight)):
        raise ValueError("objective weights must be finite and nonnegative")
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("margin must be finite and positive")

    eos = implementation._target_eos_id(target)
    for questions in question_groups:
        for question in questions:
            implementation._validate_question_batch(question, eos)

    optimizer.zero_grad(set_to_none=True)
    ce_total = mse_total = hinge_total = 0.0
    supervised_total = 0
    context_weight = 0.25
    target_input_device = implementation._model_input_device(target)

    for capture, questions in zip(captures, question_groups, strict=True):
        mse_result = canonical_mapper.backward_global_cache_mse(
            mapper,
            [capture],
            token_chunk_size=token_chunk_size,
            loss_coefficient=context_weight * mse_weight,
            use_checkpoint=use_checkpoint,
        )
        mse_total += context_weight * mse_result.mean
        supervised = sum(int((question.labels != -100).sum()) for question in questions)
        if supervised != 16:
            raise ValueError("each context must supervise eight answer/EOS pairs")
        supervised_total += supervised
        context_ce = context_hinge = 0.0

        for question in questions:
            cache, leaves = _fresh_detached_cache(
                mapper,
                capture["source"],
                target,
                token_chunk_size=token_chunk_size,
            )
            labels = question.labels.to(target_input_device)
            input_ids = question.input_ids.to(target_input_device)
            suffix_mask = question.attention_mask.to(target_input_device)
            prefix_length = int(capture["source"].shape[1])
            prefix_mask = suffix_mask.new_ones((suffix_mask.shape[0], prefix_length))
            attention_mask = torch.cat((prefix_mask, suffix_mask), dim=-1)
            first = int(torch.nonzero((labels != -100).any(dim=0))[0])
            keep = input_ids.shape[1] - first
            output = target(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=cache,
                use_cache=False,
                logits_to_keep=keep,
            )
            answer_labels = labels[:, first:]
            if answer_labels.shape[0] != 1 or int(answer_labels[0, 0]) != question.gold_token:
                raise ValueError("hardest-color gold token differs from first supervised label")
            logits = output.logits.float()
            answer_labels = implementation._labels_on_logits_device(answer_labels, logits)
            if logits.shape[:2] != answer_labels.shape:
                raise ValueError("receiver logits do not match supervised answer geometry")
            ce = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                answer_labels.reshape(-1),
                reduction="sum",
            ) / supervised
            hinge = implementation.hardest_color_hinge(
                logits[0, 0],
                question.gold_token,
                question.negative_tokens,
                margin,
            ) / len(questions)
            loss = context_weight * (ce + margin_weight * hinge)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite streamed objective")
            context_ce += float(ce.detach())
            context_hinge += float(hinge.detach())
            cotangents_cpu = _receiver_cache_cotangents_cpu(loss, leaves)
            del output, cache, leaves, logits, loss, ce, hinge
            _replay_mapper_cache_vjp(
                mapper,
                capture["source"],
                target,
                cotangents_cpu,
                token_chunk_size=canonical_mapper.CANONICAL_TOKEN_BLOCK,
                use_checkpoint=use_checkpoint,
            )
            del cotangents_cpu

        ce_total += context_weight * context_ce
        hinge_total += context_weight * context_hinge

    parameters = [parameter for parameter in mapper.parameters() if parameter.requires_grad]
    if not parameters or any(
        parameter.grad is None or not torch.isfinite(parameter.grad).all()
        for parameter in parameters
    ):
        raise AssertionError("trainable mapper parameters require finite gradients")
    if any(
        parameter.grad is not None
        for parameter in mapper.parameters()
        if not parameter.requires_grad
    ):
        raise AssertionError("frozen mapper state accumulated gradients")
    norm = torch.nn.utils.clip_grad_norm_(
        parameters, gradient_clip, error_if_nonfinite=True
    )
    optimizer.step()
    total = ce_total + mse_weight * mse_total + margin_weight * hinge_total
    return StreamedObjectiveResult(
        ce=ce_total,
        mse=mse_total,
        hinge=hinge_total,
        loss=total,
        gradient_norm=float(norm),
        contexts=4,
        questions=32,
        supervised_tokens=supervised_total,
    )


class LongContextRuntime(predecessor.LongContextRuntime):
    """The v6 loader/placement with detached receiver-cache mapper VJPs."""

    def __init__(self, source: Any, target: Any, mapper: Any) -> None:
        super().__init__(source, target, mapper)
        self.detached_cache_vjp_provenance = vjp_policy()


def verify_vjp_runtime(
    runtime: LongContextRuntime, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Verify unchanged v6 placement plus stable v7 VJP provenance."""

    receipt = predecessor.verify_rebalanced_runtime(runtime, config)
    if runtime.detached_cache_vjp_provenance != vjp_policy():
        raise ValueError("detached receiver-cache VJP provenance differs")
    counters = vjp_counters()
    if counters["live_mapper_chunks"] != 0 or counters["max_live_mapper_chunks"] > 1:
        raise ValueError("detached receiver-cache VJP streaming bound differs")
    return {
        **receipt,
        "detached_cache_vjp_policy": vjp_policy(),
        "detached_cache_vjp_counters": counters,
    }


__all__ = [
    "ATTENTION_ALIAS",
    "LongContextRuntime",
    "QuestionBatch",
    "StreamedObjectiveResult",
    "build_mapped_cache_chunked",
    "capture_cache_content_cpu",
    "capture_training_pair_cpu",
    "configure_residual_only",
    "contiguous_rebalanced_qwen_device_map",
    "hardest_color_hinge",
    "prefill_content_cpu",
    "qwen_yarn_config",
    "register_attention_recompute",
    "reset_vjp_counters",
    "streamed_four_context_update",
    "token_overlap_plan",
    "verify_vjp_runtime",
    "vjp_counters",
    "vjp_policy",
]
