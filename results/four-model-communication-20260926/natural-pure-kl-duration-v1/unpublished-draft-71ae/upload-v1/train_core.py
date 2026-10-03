"""Pure adapter-only training core for natural continuation distillation."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import objective_switch


SCORED_TOKENS = 64
UPDATES = 8192
CASES = 2048
EPOCHS = 4
STARTING_CUMULATIVE_STEP = 0
STARTING_EPOCH = 0
CLIP_NORM = 1.0


class TrainingCoreError(RuntimeError):
    """Raised when the frozen training-step contract is violated."""


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _ids(value: Any, *, name: str, count: int | None = None) -> list[int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TrainingCoreError(f"{name} must be a token-ID sequence")
    result = list(value)
    if count is not None and len(result) != count:
        raise TrainingCoreError(f"{name} must contain exactly {count} tokens")
    if any(
        isinstance(item, bool) or not isinstance(item, int) or item < 0
        for item in result
    ):
        raise TrainingCoreError(f"{name} must contain nonnegative integer IDs")
    return result


def _float(value: Any, *, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise TrainingCoreError(f"{label} must be finite")
    return result


def build_optimizer(adapter: Any, torch: Any) -> Any:
    """Enable the adapter and construct the one frozen AdamW configuration."""

    adapter.train().requires_grad_(True)
    parameters = list(adapter.parameters())
    if not parameters or any(
        not parameter.is_floating_point() for parameter in parameters
    ):
        raise TrainingCoreError("adapter must expose floating parameters")
    if any(not bool(torch.isfinite(parameter).all()) for parameter in parameters):
        raise TrainingCoreError("adapter parameters must be finite")
    return torch.optim.AdamW(
        parameters,
        lr=1e-5,
        eps=1e-6,
        weight_decay=0.01,
        foreach=False,
    )


def _validate_optimizer(adapter: Any, optimizer: Any) -> list[Any]:
    parameters = list(adapter.parameters())
    groups = getattr(optimizer, "param_groups", None)
    if not isinstance(groups, list) or len(groups) != 1:
        raise TrainingCoreError("optimizer must contain one parameter group")
    group = groups[0]
    observed = list(group.get("params", []))
    if (
        optimizer.__class__.__name__ != "AdamW"
        or len(observed) != len(parameters)
        or {id(parameter) for parameter in observed}
        != {id(parameter) for parameter in parameters}
        or group.get("lr") != 1e-5
        or group.get("eps") != 1e-6
        or group.get("weight_decay") != 0.01
        or group.get("foreach") is not False
    ):
        raise TrainingCoreError("optimizer differs from the frozen AdamW contract")
    return parameters


def _normalized_cache_mse(predicted: Any, target: Any, scale: Any, torch: Any) -> Any:
    """Existing geometry-normalized MSE with one-layer temporary storage."""

    class _NormalizedCacheMSE(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, prediction: Any, wanted: Any, normalization: Any) -> Any:
            if (
                prediction.ndim != 3
                or tuple(wanted.shape) != tuple(prediction.shape)
                or tuple(normalization.shape)
                != (prediction.shape[0], 1, prediction.shape[2])
            ):
                raise TrainingCoreError("cache MSE geometry changed")
            if (
                not prediction.is_floating_point()
                or not wanted.is_floating_point()
                or not normalization.is_floating_point()
                or wanted.requires_grad
                or normalization.requires_grad
                or prediction.device != wanted.device
                or prediction.device != normalization.device
            ):
                raise TrainingCoreError(
                    "cache MSE dtype, device, or frozen-target contract changed"
                )
            if (
                not bool(torch.isfinite(prediction).all())
                or not bool(torch.isfinite(wanted).all())
                or not bool(torch.isfinite(normalization).all())
                or bool((normalization <= 0).any())
            ):
                raise TrainingCoreError(
                    "cache MSE inputs must be finite with positive scale"
                )
            ctx.save_for_backward(prediction, wanted, normalization)
            ctx.element_count = prediction.numel()
            total = prediction.new_zeros(())
            work = torch.empty_like(prediction[0])
            for layer in range(prediction.shape[0]):
                torch.sub(prediction[layer], wanted[layer], out=work)
                work.div_(normalization[layer])
                work.square_()
                total.add_(work.sum())
            return total / prediction.numel()

        @staticmethod
        def backward(ctx: Any, gradient_output: Any) -> tuple[Any, None, None]:
            prediction, wanted, normalization = ctx.saved_tensors
            gradient = torch.empty_like(prediction)
            coefficient = 2.0 / ctx.element_count
            for layer in range(prediction.shape[0]):
                torch.sub(prediction[layer], wanted[layer], out=gradient[layer])
                gradient[layer].div_(normalization[layer])
                gradient[layer].div_(normalization[layer])
                gradient[layer].mul_(coefficient)
                gradient[layer].mul_(gradient_output)
            return gradient, None, None

    return _NormalizedCacheMSE.apply(predicted, target, scale)


def _set_forward(runtime: Any, purpose: str, prefix_tokens: int) -> None:
    runtime.trace.clear()
    runtime._native_prefix_length = prefix_tokens
    runtime._forward_purpose = purpose


def _clear_forward(runtime: Any) -> None:
    runtime._native_prefix_length = 0
    runtime._forward_purpose = None


def train_step(
    runtime: Any,
    adapter: Any,
    source: Any,
    plan: Any,
    rendered: Mapping[str, Any],
    optimizer: Any,
    torch: Any,
    objective_label: str,
) -> dict[str, Any]:
    """Perform one native-teacher and one graph-connected mapped update."""

    import continuation_scoring as scoring  # pyright: ignore[reportMissingImports]
    import mesh_adapter  # pyright: ignore[reportMissingImports]
    import mesh_architectures as architectures  # pyright: ignore[reportMissingImports]

    prefix = _ids(rendered.get("prefix_ids"), name="prefix_ids")
    continuation = _ids(
        rendered.get("continuation_ids"),
        name="continuation_ids",
        count=SCORED_TOKENS + 1,
    )
    targets = _ids(rendered.get("target_ids"), name="target_ids", count=SCORED_TOKENS)
    if not prefix or continuation[1:] != targets:
        raise TrainingCoreError("natural target binding changed")
    if (
        getattr(source, "ndim", None) != 3
        or not source.is_floating_point()
        or source.requires_grad
        or not bool(torch.isfinite(source).all())
    ):
        raise TrainingCoreError(
            "source must be a frozen finite [layers,tokens,width] tensor"
        )
    parameters = _validate_optimizer(adapter, optimizer)
    if not adapter.training or any(
        not parameter.requires_grad for parameter in parameters
    ):
        raise TrainingCoreError("adapter must be trainable and in training mode")
    model_parameters = list(runtime.model.parameters())
    if (
        not model_parameters
        or runtime.model.training
        or any(parameter.requires_grad for parameter in model_parameters)
    ):
        raise TrainingCoreError("recipient model must be frozen in evaluation mode")
    if any(not bool(torch.isfinite(parameter).all()) for parameter in model_parameters):
        raise TrainingCoreError("recipient parameters must be finite")

    suffix_inputs = continuation[:-1]
    optimizer.zero_grad(set_to_none=True)
    source_before_version = int(source._version)

    _set_forward(runtime, f"objective_ablation_{objective_label}_teacher", len(prefix))
    try:
        with torch.no_grad():
            teacher_output = runtime.model(
                input_ids=runtime.ids(prefix + suffix_inputs),
                use_cache=True,
                logits_to_keep=SCORED_TOKENS,
            )
    finally:
        _clear_forward(runtime)
    teacher_trace = runtime.trace.copy()
    teacher_proof = scoring.validate_execution(
        teacher_trace,
        len(prefix),
        continuation,
        execution_kind="native_full",
        prefix_ids=prefix,
        model_id=runtime.alias,
        purpose=f"objective_ablation_{objective_label}_teacher",
    )
    teacher_logits = teacher_output.logits[:, -SCORED_TOKENS:].detach().float()
    teacher_content_full = architectures.cache_to_content(
        teacher_output.past_key_values, runtime.model
    )
    teacher_content = teacher_content_full[:, : len(prefix), :].detach().float().clone()
    del teacher_output, teacher_content_full
    if (
        tuple(teacher_logits.shape[:2]) != (1, SCORED_TOKENS)
        or not bool(torch.isfinite(teacher_logits).all())
        or not bool(torch.isfinite(teacher_content).all())
        or teacher_content.requires_grad
    ):
        raise TrainingCoreError("native teacher logits or prefix content changed")

    predicted = mesh_adapter.map_content(adapter, source, plan)
    if not predicted.requires_grad or not bool(torch.isfinite(predicted).all()):
        raise TrainingCoreError("adapter mapping is not graph-connected and finite")
    if tuple(predicted.shape) != tuple(teacher_content.shape):
        raise TrainingCoreError("mapped and native prefix cache geometry differs")
    mse = _normalized_cache_mse(predicted, teacher_content, adapter.y_scale, torch)
    mapped_cache = architectures.content_to_cache(predicted, runtime.model)
    cache_tensors: list[Any] = []
    for pair in architectures.cache_pairs(mapped_cache):
        for tensor in pair:
            if id(tensor) not in {id(item) for item in cache_tensors}:
                cache_tensors.append(tensor)
    if not cache_tensors or any(
        not tensor.requires_grad or tensor.grad_fn is None for tensor in cache_tensors
    ):
        raise TrainingCoreError(
            "mapped recipient cache is not connected to adapter gradients"
        )
    for tensor in cache_tensors:
        tensor.retain_grad()
    cache_versions = [int(tensor._version) for tensor in cache_tensors]

    _set_forward(runtime, f"objective_ablation_{objective_label}_mapped", 0)
    try:
        mapped_output = runtime.model(
            input_ids=runtime.ids(suffix_inputs),
            past_key_values=mapped_cache,
            use_cache=False,
            logits_to_keep=SCORED_TOKENS,
        )
    finally:
        _clear_forward(runtime)
    mapped_trace = runtime.trace.copy()
    suffix_proof = scoring.validate_execution(
        mapped_trace,
        len(prefix),
        continuation,
        execution_kind="cached_suffix",
        model_id=runtime.alias,
        purpose=f"objective_ablation_{objective_label}_mapped",
    )
    if [int(tensor._version) for tensor in cache_tensors] != cache_versions:
        raise TrainingCoreError("recipient mutated the graph-connected input cache")
    mapped_logits = mapped_output.logits[:, -SCORED_TOKENS:].float()
    labels = runtime.ids(targets)
    if (
        tuple(mapped_logits.shape) != tuple(teacher_logits.shape)
        or not mapped_logits.requires_grad
        or not bool(torch.isfinite(mapped_logits).all())
    ):
        raise TrainingCoreError("mapped logits are not finite and graph-connected")
    ce = torch.nn.functional.cross_entropy(
        mapped_logits.reshape(-1, mapped_logits.shape[-1]), labels.reshape(-1)
    )
    kl = (
        torch.nn.functional.kl_div(
            mapped_logits.log_softmax(-1),
            teacher_logits.softmax(-1),
            reduction="batchmean",
        )
        / SCORED_TOKENS
    )
    loss = objective_switch.combine(objective_label, ce, kl, mse)
    if not loss.requires_grad or not bool(torch.isfinite(loss)):
        raise TrainingCoreError("training loss is not finite and graph-connected")
    loss.backward()

    cache_gradient_square = 0.0
    cache_gradient_tensors = 0
    for tensor in cache_tensors:
        gradient = tensor.grad
        if gradient is None or not bool(torch.isfinite(gradient).all()):
            raise TrainingCoreError(
                "mapped input cache did not receive finite gradients"
            )
        value = float(gradient.detach().float().square().sum().item())
        cache_gradient_square += value
        cache_gradient_tensors += 1
    cache_gradient_norm = math.sqrt(cache_gradient_square)
    if not math.isfinite(cache_gradient_norm) or cache_gradient_norm <= 0:
        raise TrainingCoreError("mapped input-cache gradient norm must be positive")
    if source.grad is not None or int(source._version) != source_before_version:
        raise TrainingCoreError("frozen source received gradients or was mutated")

    pre_clip = torch.nn.utils.clip_grad_norm_(
        parameters, CLIP_NORM, error_if_nonfinite=True
    )
    pre_clip_norm = _float(pre_clip.detach().cpu().item(), label="pre_clip_grad_norm")
    if pre_clip_norm <= 0:
        raise TrainingCoreError("adapter pre-clip gradient norm must be positive")
    gradients = [
        parameter.grad for parameter in parameters if parameter.grad is not None
    ]
    if not gradients or any(
        not bool(torch.isfinite(gradient).all()) for gradient in gradients
    ):
        raise TrainingCoreError("adapter gradients are absent or nonfinite")
    optimizer.step()
    if any(not bool(torch.isfinite(parameter).all()) for parameter in parameters):
        raise TrainingCoreError("adapter became nonfinite after optimizer step")

    result = {
        "objective": objective_switch.specification(objective_label),
        "ce": _float(ce.detach().cpu().item(), label="ce"),
        "kl_native_to_mapped": _float(kl.detach().cpu().item(), label="kl"),
        "normalized_prefix_cache_mse": _float(mse.detach().cpu().item(), label="mse"),
        "loss": _float(loss.detach().cpu().item(), label="loss"),
        "pre_clip_grad_norm": pre_clip_norm,
        "clip_norm": CLIP_NORM,
        "clip_applied": pre_clip_norm > CLIP_NORM,
        "clip_scale": min(1.0, CLIP_NORM / pre_clip_norm),
        "input_cache_gradient_norm": cache_gradient_norm,
        "input_cache_gradient_tensors": cache_gradient_tensors,
        "scored_tokens": SCORED_TOKENS,
        "target_ids_sha256": _canonical(targets),
        "teacher_forward_trace": teacher_trace,
        "teacher_full_prefix_proof": teacher_proof,
        "mapped_forward_trace": mapped_trace,
        "mapped_suffix_only_proof": suffix_proof,
        "teacher_forward_calls": 1,
        "mapped_forward_calls": 1,
        "source_mappings": 1,
        "optimizer_updates": 1,
        "source_frozen": True,
        "recipient_frozen": True,
    }
    optimizer.zero_grad(set_to_none=True)
    del (
        mapped_output,
        mapped_logits,
        mapped_cache,
        cache_tensors,
        predicted,
        teacher_content,
        teacher_logits,
        labels,
        ce,
        kl,
        mse,
        loss,
    )
    return result


def train_8192(
    runtime: Any,
    adapter: Any,
    schedule: Sequence[Mapping[str, Any]],
    load_step: Callable[[Mapping[str, Any]], tuple[Any, Any, Mapping[str, Any]]],
    optimizer: Any,
    torch: Any,
    row_sink: Callable[[Mapping[str, Any]], None],
    objective_label: str,
    checkpoint_sink: Callable[[int], None],
) -> dict[str, Any]:
    """Execute four exact epochs of the frozen 2,048-case order."""

    if (
        len(schedule) != UPDATES
        or not callable(load_step)
        or not callable(row_sink)
        or not callable(checkpoint_sink)
    ):
        raise TrainingCoreError(
            "training loop requires 8192 scheduled rows and callable I/O"
        )
    epoch_ids: dict[int, list[str]] = {
        epoch: [] for epoch in range(STARTING_EPOCH + 1, STARTING_EPOCH + EPOCHS + 1)
    }
    for step, record in enumerate(schedule, 1):
        expected_epoch = STARTING_EPOCH + (step - 1) // CASES + 1
        expected_cumulative = STARTING_CUMULATIVE_STEP + step
        if (
            not isinstance(record, Mapping)
            or set(record)
            != {"continuation_step", "cumulative_step", "epoch", "case_id"}
            or record.get("continuation_step") != step
            or record.get("cumulative_step") != expected_cumulative
            or record.get("epoch") != expected_epoch
            or not isinstance(record.get("case_id"), str)
            or not record["case_id"]
        ):
            raise TrainingCoreError("training schedule identity or order changed")
        epoch_ids[expected_epoch].append(str(record["case_id"]))
    first_order = epoch_ids[STARTING_EPOCH + 1]
    if (
        len(first_order) != CASES
        or len(set(first_order)) != CASES
        or any(values != first_order for values in epoch_ids.values())
    ):
        raise TrainingCoreError("all four epochs must repeat one exact 2,048-case order")

    first_loss: float | None = None
    last_loss = math.nan
    minimum_gradient = math.inf
    maximum_gradient = 0.0
    epoch_kl: dict[int, list[float]] = {epoch: [] for epoch in range(1, EPOCHS + 1)}
    for record in schedule:
        loaded = load_step(record)
        if not isinstance(loaded, tuple) or len(loaded) != 3:
            raise TrainingCoreError("load_step must return (source, plan, rendered)")
        source, plan, rendered = loaded
        measured = train_step(
            runtime, adapter, source, plan, rendered, optimizer, torch, objective_label
        )
        row = {
            "continuation_step": record["continuation_step"],
            "cumulative_step": record["cumulative_step"],
            "epoch": record["epoch"],
            "case_id": record["case_id"],
            **measured,
        }
        last_loss = measured["loss"]
        if first_loss is None:
            first_loss = last_loss
        minimum_gradient = min(minimum_gradient, measured["pre_clip_grad_norm"])
        maximum_gradient = max(maximum_gradient, measured["pre_clip_grad_norm"])
        epoch_kl[int(record["epoch"])].append(
            _float(measured["kl_native_to_mapped"], label="kl_native_to_mapped")
        )
        del source, plan, rendered, loaded, measured
        row_sink(row)
        if record["continuation_step"] == UPDATES:
            checkpoint_sink(int(record["cumulative_step"]))
        del row
    first_epoch = epoch_kl[1]
    epoch_summaries = []
    for epoch in range(1, EPOCHS + 1):
        values = epoch_kl[epoch]
        if len(values) != CASES:
            raise TrainingCoreError("epoch KL summary inventory changed")
        epoch_summaries.append(
            {
                "epoch": epoch,
                "cases": CASES,
                "case_ids_sha256": _canonical(epoch_ids[epoch]),
                "mean_kl_native_to_mapped": sum(values) / CASES,
                "mean_same_case_kl_improvement_vs_epoch_1": sum(
                    baseline - current
                    for baseline, current in zip(first_epoch, values, strict=True)
                )
                / CASES,
                "descriptive_only": True,
                "early_stopping_allowed": False,
            }
        )
    return {
        "objective": objective_switch.specification(objective_label),
        "updates": UPDATES,
        "continuation_epochs": EPOCHS,
        "starting_epoch": STARTING_EPOCH,
        "cumulative_epochs": STARTING_EPOCH + EPOCHS,
        "starting_cumulative_step": STARTING_CUMULATIVE_STEP,
        "cumulative_endpoint_step": STARTING_CUMULATIVE_STEP + UPDATES,
        "cases_per_epoch": CASES,
        "unique_cases": CASES,
        "teacher_forward_calls": UPDATES,
        "mapped_forward_calls": UPDATES,
        "source_mappings": UPDATES,
        "optimizer_updates": UPDATES,
        "first_loss": first_loss,
        "last_loss": last_loss,
        "minimum_pre_clip_grad_norm": minimum_gradient,
        "maximum_pre_clip_grad_norm": maximum_gradient,
        "epoch_kl_summaries": epoch_summaries,
        "early_stopping_used": False,
        "winner_selected": False,
    }
