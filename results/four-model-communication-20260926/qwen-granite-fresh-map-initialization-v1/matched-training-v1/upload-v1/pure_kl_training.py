"""Exact logits-only pure-KL forward/backward for fresh-map training."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping

ARMS = {
    "fresh_normalized_depth",
    "fresh_evaluated_direct_primary_monotone_2ff7d727",
}


class PureKLTrainingError(RuntimeError):
    pass


def _canonical(value: Any) -> str:
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    return hashlib.sha256(raw).hexdigest()


def _finite_float(value: Any, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise PureKLTrainingError(f"{label} is nonfinite")
    return result


def _set_forward(runtime: Any, purpose: str, prefix_tokens: int) -> None:
    runtime.trace.clear()
    runtime._native_prefix_length = prefix_tokens
    runtime._forward_purpose = purpose


def _clear_forward(runtime: Any) -> None:
    runtime._native_prefix_length = 0
    runtime._forward_purpose = None


def _training_gradient_proof(adapter: Any, torch: Any, arm: str) -> dict[str, Any]:
    if arm not in ARMS:
        raise PureKLTrainingError("training gradient arm changed")
    rows = []
    for name, parameter in adapter.named_parameters():
        gradient = parameter.grad
        if gradient is None or not bool(torch.isfinite(gradient).all()):
            raise PureKLTrainingError("adapter gradient missing or nonfinite")
        norm = float(torch.linalg.vector_norm(gradient.detach().float()).item())
        if not math.isfinite(norm):
            raise PureKLTrainingError("adapter gradient norm is nonfinite")
        rows.append(
            {"name": name, "shape": list(parameter.shape), "norm": norm, "finite": True}
        )
    if not rows or not any(row["norm"] > 0.0 for row in rows):
        raise PureKLTrainingError("adapter gradient norm must be positive")
    return {
        "arm": arm,
        "parameters": len(rows),
        "rows": rows,
        "all_finite": True,
    }


def forward_backward_pure_kl(
    runtime: Any,
    adapter: Any,
    source: Any,
    plan: Any,
    rendered: Mapping[str, Any],
    modules: Mapping[str, Any],
    torch: Any,
    *,
    arm: str,
    pass_index: int,
) -> dict[str, Any]:
    """Backpropagate KL from mapped suffix logits without native cache targets."""

    scoring = modules["continuation_scoring"]
    architectures = modules["mesh_architectures"]
    mesh_adapter = modules["mesh_adapter"]
    prefix = list(rendered["prefix_ids"])
    continuation = list(rendered["continuation_ids"])
    targets = list(rendered["target_ids"])
    if (
        not isinstance(arm, str)
        or not arm
        or pass_index not in (1, 2)
        or not prefix
        or len(continuation) != 65
        or continuation[1:] != targets
        or len(targets) != 64
    ):
        raise PureKLTrainingError("pure-KL score domain changed")
    if (
        getattr(source, "ndim", None) != 3
        or not source.is_floating_point()
        or source.requires_grad
        or not bool(torch.isfinite(source).all())
    ):
        raise PureKLTrainingError("source must remain frozen and finite")
    parameters = list(adapter.parameters())
    model_parameters = list(runtime.model.parameters())
    if (
        not parameters
        or not adapter.training
        or any(not value.requires_grad for value in parameters)
    ):
        raise PureKLTrainingError("adapter must remain trainable")
    if (
        not model_parameters
        or runtime.model.training
        or any(value.requires_grad for value in model_parameters)
    ):
        raise PureKLTrainingError("recipient must remain frozen")

    runtime.model.zero_grad(set_to_none=True)
    source_version = int(source._version)
    _set_forward(runtime, f"fresh_map_{arm}_teacher_logits", len(prefix))
    try:
        with torch.no_grad():
            teacher = runtime.model(
                input_ids=runtime.ids(prefix + continuation[:-1]),
                use_cache=False,
                logits_to_keep=64,
            )
    finally:
        _clear_forward(runtime)
    if getattr(teacher, "past_key_values", None) is not None:
        raise PureKLTrainingError("teacher unexpectedly materialized a cache")
    teacher_trace = list(runtime.trace)
    teacher_proof = scoring.validate_execution(
        teacher_trace,
        len(prefix),
        continuation,
        execution_kind="native_full",
        prefix_ids=prefix,
        model_id=runtime.alias,
        purpose=f"fresh_map_{arm}_teacher_logits",
    )
    teacher_logits = teacher.logits[:, -64:].detach().float()
    del teacher
    if (
        tuple(teacher_logits.shape[:2]) != (1, 64)
        or not bool(torch.isfinite(teacher_logits).all())
        or teacher_logits.requires_grad
    ):
        raise PureKLTrainingError("native teacher logits changed")

    predicted = mesh_adapter.map_content(adapter, source, plan)
    if not predicted.requires_grad or not bool(torch.isfinite(predicted).all()):
        raise PureKLTrainingError("adapter mapping is not finite and connected")
    mapped_cache = architectures.content_to_cache(predicted, runtime.model)
    cache_tensors: list[Any] = []
    seen: set[int] = set()
    for pair in architectures.cache_pairs(mapped_cache):
        for tensor in pair:
            if id(tensor) not in seen:
                seen.add(id(tensor))
                cache_tensors.append(tensor)
    if not cache_tensors or any(
        not tensor.requires_grad or tensor.grad_fn is None for tensor in cache_tensors
    ):
        raise PureKLTrainingError("mapped cache is not connected to gradients")
    for tensor in cache_tensors:
        tensor.retain_grad()
    versions = [int(tensor._version) for tensor in cache_tensors]
    _set_forward(runtime, f"fresh_map_{arm}_mapped", 0)
    try:
        mapped = runtime.model(
            input_ids=runtime.ids(continuation[:-1]),
            past_key_values=mapped_cache,
            use_cache=False,
            logits_to_keep=64,
        )
    finally:
        _clear_forward(runtime)
    mapped_trace = list(runtime.trace)
    mapped_proof = scoring.validate_execution(
        mapped_trace,
        len(prefix),
        continuation,
        execution_kind="cached_suffix",
        model_id=runtime.alias,
        purpose=f"fresh_map_{arm}_mapped",
    )
    if [int(tensor._version) for tensor in cache_tensors] != versions:
        raise PureKLTrainingError("recipient mutated the mapped input cache")
    logits = mapped.logits[:, -64:].float()
    labels = runtime.ids(targets)
    if (
        tuple(logits.shape) != tuple(teacher_logits.shape)
        or not logits.requires_grad
        or not bool(torch.isfinite(logits).all())
    ):
        raise PureKLTrainingError("mapped logits changed")
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels.reshape(-1)
    )
    kl = (
        torch.nn.functional.kl_div(
            logits.log_softmax(-1), teacher_logits.softmax(-1), reduction="batchmean"
        )
        / 64
    )
    loss = kl
    if not loss.requires_grad or not bool(torch.isfinite(loss)):
        raise PureKLTrainingError("pure-KL loss changed")
    loss.backward()
    gradient_square = 0.0
    for tensor in cache_tensors:
        gradient = tensor.grad
        if gradient is None or not bool(torch.isfinite(gradient).all()):
            raise PureKLTrainingError("mapped cache gradient changed")
        gradient_square += float(gradient.detach().float().square().sum().item())
    cache_gradient_norm = math.sqrt(gradient_square)
    if not math.isfinite(cache_gradient_norm) or cache_gradient_norm <= 0.0:
        raise PureKLTrainingError("mapped cache gradient must be positive")
    if (
        source.grad is not None
        or int(source._version) != source_version
        or any(value.grad is not None for value in model_parameters)
    ):
        raise PureKLTrainingError("frozen source or recipient changed")
    gradients = _training_gradient_proof(adapter, torch, arm)
    return {
        "objective": {
            "label": "pure_kl",
            "ce_weight": 0.0,
            "kl_weight": 1.0,
            "cache_mse_weight": 0.0,
        },
        "ce": _finite_float(ce.detach().cpu().item(), "CE"),
        "kl_native_to_mapped": _finite_float(kl.detach().cpu().item(), "KL"),
        "loss": _finite_float(loss.detach().cpu().item(), "loss"),
        "loss_raw_equal_kl": bool(
            torch.equal(
                loss.detach().reshape(1).view(torch.uint8),
                kl.detach().reshape(1).view(torch.uint8),
            )
        ),
        "teacher_use_cache": False,
        "teacher_cache_materialized": False,
        "native_prefix_content_used": False,
        "cache_mse_computed": False,
        "cache_supervision_contribution": 0.0,
        "gradients": gradients,
        "input_cache_gradient_norm": cache_gradient_norm,
        "input_cache_gradient_tensors": len(cache_tensors),
        "teacher_forward_calls": 1,
        "teacher_forward_trace": teacher_trace,
        "teacher_full_prefix_proof": teacher_proof,
        "mapped_forward_calls": 1,
        "mapped_forward_trace": mapped_trace,
        "mapped_suffix_only_proof": mapped_proof,
        "source_mappings": 1,
        "scored_tokens": 64,
        "target_ids_sha256": _canonical(targets),
        "source_frozen": True,
        "recipient_frozen": True,
        "_keepalive": {
            "teacher_logits": teacher_logits,
            "predicted": predicted,
            "mapped_cache": mapped_cache,
            "cache_tensors": cache_tensors,
            "mapped_output": mapped,
            "mapped_logits": logits,
            "labels": labels,
            "ce": ce,
            "kl": kl,
        },
    }
