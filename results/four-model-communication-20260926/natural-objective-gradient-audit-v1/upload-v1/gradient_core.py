"""No-update component-gradient audit for the frozen natural objective."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any


SCORED_TOKENS = 64
MSE_COEFFICIENT = 0.02
CLIP_NORM = 1.0
COMPONENTS = ("ce", "kl", "mse")
GROUP_PREFIXES = {
    "encoder": ("encoder",),
    "decoder_bias": ("decoder", "bias"),
    "residual": ("residual_down", "residual_up"),
    "film": (
        "film_scale_weight",
        "film_scale_bias",
        "film_shift_weight",
        "film_shift_bias",
    ),
}


class GradientAuditError(RuntimeError):
    """Raised when the frozen no-update audit contract is violated."""


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _ids(value: Any, *, name: str, count: int | None = None) -> list[int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise GradientAuditError(f"{name} must be a token-ID sequence")
    result = list(value)
    if count is not None and len(result) != count:
        raise GradientAuditError(f"{name} must contain exactly {count} tokens")
    if any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in result):
        raise GradientAuditError(f"{name} must contain nonnegative integer IDs")
    return result


def _finite(value: Any, *, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise GradientAuditError(f"{label} must be finite")
    return result


def _normalized_cache_mse(predicted: Any, target: Any, scale: Any, torch: Any) -> Any:
    """Exact copy of the frozen scale study's layer-bounded cache loss."""

    class _NormalizedCacheMSE(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, prediction: Any, wanted: Any, normalization: Any) -> Any:
            if (
                prediction.ndim != 3
                or tuple(wanted.shape) != tuple(prediction.shape)
                or tuple(normalization.shape)
                != (prediction.shape[0], 1, prediction.shape[2])
            ):
                raise GradientAuditError("cache MSE geometry changed")
            if (
                not prediction.is_floating_point()
                or not wanted.is_floating_point()
                or not normalization.is_floating_point()
                or wanted.requires_grad
                or normalization.requires_grad
                or prediction.device != wanted.device
                or prediction.device != normalization.device
            ):
                raise GradientAuditError("cache MSE dtype, device, or frozen-target contract changed")
            if (
                not bool(torch.isfinite(prediction).all())
                or not bool(torch.isfinite(wanted).all())
                or not bool(torch.isfinite(normalization).all())
                or bool((normalization <= 0).any())
            ):
                raise GradientAuditError("cache MSE inputs must be finite with positive scale")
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


def _group_parameters(adapter: Any) -> tuple[list[tuple[str, Any]], dict[str, list[int]]]:
    named = list(adapter.named_parameters())
    if not named or len({name for name, _ in named}) != len(named):
        raise GradientAuditError("adapter parameter inventory is empty or duplicated")
    expected = {name for names in GROUP_PREFIXES.values() for name in names}
    observed = {name for name, _ in named}
    if observed != expected:
        raise GradientAuditError("adapter parameter names differ from the frozen group closure")
    groups: dict[str, list[int]] = {}
    for group, names in GROUP_PREFIXES.items():
        groups[group] = [index for index, (name, _) in enumerate(named) if name in names]
        if {named[index][0] for index in groups[group]} != set(names):
            raise GradientAuditError(f"{group} parameter group is incomplete")
    flattened = [index for indices in groups.values() for index in indices]
    if sorted(flattened) != list(range(len(named))) or len(set(flattened)) != len(named):
        raise GradientAuditError("parameter groups do not partition the adapter")
    return named, groups


def _dot(left: Sequence[Any], right: Sequence[Any], torch: Any) -> float:
    if len(left) != len(right):
        raise GradientAuditError("gradient inventories differ")
    total = 0.0
    chunk = 1 << 20
    for lhs, rhs in zip(left, right, strict=True):
        if tuple(lhs.shape) != tuple(rhs.shape) or lhs.device.type != "cpu" or rhs.device.type != "cpu":
            raise GradientAuditError("CPU gradient geometry differs")
        lhs_flat = lhs.reshape(-1)
        rhs_flat = rhs.reshape(-1)
        for offset in range(0, lhs_flat.numel(), chunk):
            a = lhs_flat[offset : offset + chunk].double()
            b = rhs_flat[offset : offset + chunk].double()
            total += float(torch.dot(a, b).item())
    return _finite(total, label="gradient dot product")


def _linear_dot(
    gradients: Mapping[str, Sequence[Any]],
    left_weights: Mapping[str, float],
    right_weights: Mapping[str, float],
    indices: Sequence[int],
    torch: Any,
) -> float:
    total = 0.0
    chunk = 1 << 20
    for index in indices:
        tensors = {component: gradients[component][index].reshape(-1) for component in COMPONENTS}
        size = next(iter(tensors.values())).numel()
        if any(tensor.numel() != size or tensor.device.type != "cpu" for tensor in tensors.values()):
            raise GradientAuditError("combined gradient inventory differs")
        for offset in range(0, size, chunk):
            left = None
            right = None
            for component in COMPONENTS:
                values = tensors[component][offset : offset + chunk].double()
                weighted_left = values * left_weights.get(component, 0.0)
                weighted_right = values * right_weights.get(component, 0.0)
                left = weighted_left if left is None else left + weighted_left
                right = weighted_right if right is None else right + weighted_right
            assert left is not None and right is not None
            total += float(torch.dot(left, right).item())
    return _finite(total, label="combined gradient dot product")


def _cosine(dot: float, left_square: float, right_square: float) -> float:
    if left_square <= 0 or right_square <= 0:
        raise GradientAuditError("cosine requires positive gradient norms")
    value = dot / math.sqrt(left_square * right_square)
    if value < -1.000001 or value > 1.000001:
        raise GradientAuditError("gradient cosine is outside its numerical bounds")
    return max(-1.0, min(1.0, _finite(value, label="gradient cosine")))


def _norm_record(square: float) -> dict[str, float]:
    square = _finite(square, label="gradient norm squared")
    if square < 0:
        raise GradientAuditError("gradient norm squared is negative")
    return {"norm": math.sqrt(square), "norm_squared": square}


def _unique_cache_tensors(cache: Any, architectures: Any) -> list[Any]:
    tensors: list[Any] = []
    seen: set[int] = set()
    for pair in architectures.cache_pairs(cache):
        for tensor in pair:
            if id(tensor) not in seen:
                tensors.append(tensor)
                seen.add(id(tensor))
    return tensors


def _pair_record(left: Sequence[Any], right: Sequence[Any], torch: Any) -> dict[str, Any]:
    dot = _dot(left, right, torch)
    left_square = _dot(left, left, torch)
    right_square = _dot(right, right, torch)
    defined = left_square > 0 and right_square > 0
    return {
        "dot_product": dot,
        "left_norm_squared": left_square,
        "right_norm_squared": right_square,
        "cosine_defined": defined,
        "cosine": _cosine(dot, left_square, right_square) if defined else None,
    }


def _logit_and_target_analysis(
    teacher_logits: Any, mapped_logits: Any, labels: Any, torch: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return exact analytic output-gradient and equal-weight target statistics."""

    teacher_log = teacher_logits.detach().float().cpu().double().log_softmax(-1)
    mapped_log = mapped_logits.detach().float().cpu().double().log_softmax(-1)
    teacher = teacher_log.exp()
    mapped = mapped_log.exp()
    gold = labels.detach().cpu().reshape(-1)
    if (
        tuple(teacher.shape) != tuple(mapped.shape)
        or teacher.ndim != 3
        or teacher.shape[0] != 1
        or teacher.shape[1] != SCORED_TOKENS
        or gold.numel() != SCORED_TOKENS
    ):
        raise GradientAuditError("analytic output-gradient geometry changed")
    teacher = teacher[0]
    mapped = mapped[0]
    per_token_gradients: list[dict[str, Any]] = []
    per_token_targets: list[dict[str, Any]] = []
    total_ce_square = 0.0
    total_kl_square = 0.0
    total_dot = 0.0
    total_floor = 0.0
    total_mixture_ce = 0.0
    total_mixture_objective = 0.0
    log_two = math.log(2.0)
    for index in range(SCORED_TOKENS):
        token = int(gold[index].item())
        if token < 0 or token >= teacher.shape[-1]:
            raise GradientAuditError("gold ID is outside the teacher vocabulary")
        p = teacher[index].double()
        q = mapped[index].double()
        ce_gradient = q.clone()
        ce_gradient[token] -= 1.0
        ce_gradient /= SCORED_TOKENS
        kl_gradient = (q - p) / SCORED_TOKENS
        ce_square = float(torch.dot(ce_gradient, ce_gradient).item())
        kl_square = float(torch.dot(kl_gradient, kl_gradient).item())
        dot = float(torch.dot(ce_gradient, kl_gradient).item())
        defined = ce_square > 0 and kl_square > 0
        py = float(p[token].item())
        log_py = float(teacher_log[0, index, token].item())
        if py < 0 or py > 1 or not math.isfinite(py):
            raise GradientAuditError("native gold probability is invalid")
        if not math.isfinite(log_py) or log_py > 0:
            raise GradientAuditError("native gold log probability is invalid")
        positive_term = 0.0 if py == 0.0 else py * math.log((2.0 * py) / (py + 1.0))
        floor = (1.0 - py) * log_two + positive_term
        mixture_ce = -math.log((1.0 + py) / 2.0)
        mixture_objective = mixture_ce + floor
        per_token_gradients.append(
            {
                "token_index": index,
                "gold_id": token,
                "ce_norm_squared": _finite(ce_square, label="CE logit-gradient norm squared"),
                "kl_norm_squared": _finite(kl_square, label="KL logit-gradient norm squared"),
                "dot_product": _finite(dot, label="logit-gradient dot product"),
                "cosine_defined": defined,
                "cosine": _cosine(dot, ce_square, kl_square) if defined else None,
            }
        )
        per_token_targets.append(
            {
                "token_index": index,
                "gold_id": token,
                "native_gold_probability": py,
                "native_gold_log_probability": log_py,
                "analytic_kl_native_to_equal_weight_mixture": floor,
                "ce_at_equal_weight_mixture": mixture_ce,
                "ce_plus_kl_at_equal_weight_mixture": mixture_objective,
                "analytic_kl_above_0_02": floor > 0.02,
            }
        )
        total_ce_square += ce_square
        total_kl_square += kl_square
        total_dot += dot
        total_floor += floor
        total_mixture_ce += mixture_ce
        total_mixture_objective += mixture_objective
    total_defined = total_ce_square > 0 and total_kl_square > 0
    logit = {
        "normalization_tokens": SCORED_TOKENS,
        "ce_definition": "(Q-onehot(gold))/64",
        "kl_definition": "(Q-P_native)/64",
        "ce_norm_squared": total_ce_square,
        "kl_norm_squared": total_kl_square,
        "dot_product": total_dot,
        "cosine_defined": total_defined,
        "cosine": (
            _cosine(total_dot, total_ce_square, total_kl_square)
            if total_defined
            else None
        ),
        "per_token": per_token_gradients,
    }
    target = {
        "equal_weight_optimum": "(P_native+onehot(gold))/2",
        "per_token": per_token_targets,
        "case_mean_native_gold_probability": sum(
            row["native_gold_probability"] for row in per_token_targets
        )
        / SCORED_TOKENS,
        "case_mean_analytic_kl_native_to_equal_weight_mixture": total_floor
        / SCORED_TOKENS,
        "case_mean_ce_at_equal_weight_mixture": total_mixture_ce / SCORED_TOKENS,
        "case_mean_ce_plus_kl_at_equal_weight_mixture": total_mixture_objective
        / SCORED_TOKENS,
        "case_mean_analytic_kl_above_0_02": total_floor / SCORED_TOKENS > 0.02,
    }
    return logit, target


def audit_case(
    runtime: Any,
    adapter: Any,
    source: Any,
    plan: Any,
    rendered: Mapping[str, Any],
    torch: Any,
    *,
    case_id: str,
    prefix_bucket: str,
) -> dict[str, Any]:
    """Measure the frozen objective's three component gradients without an update."""

    import continuation_scoring as scoring  # pyright: ignore[reportMissingImports]
    import mesh_adapter  # pyright: ignore[reportMissingImports]
    import mesh_architectures as architectures  # pyright: ignore[reportMissingImports]
    import roster_runtime as roster  # pyright: ignore[reportMissingImports]

    if not isinstance(case_id, str) or not case_id or not isinstance(prefix_bucket, str) or not prefix_bucket:
        raise GradientAuditError("case_id and prefix_bucket must be nonempty strings")
    prefix = _ids(rendered.get("prefix_ids"), name="prefix_ids")
    continuation = _ids(
        rendered.get("continuation_ids"),
        name="continuation_ids",
        count=SCORED_TOKENS + 1,
    )
    targets = _ids(rendered.get("target_ids"), name="target_ids", count=SCORED_TOKENS)
    if not prefix or continuation[1:] != targets:
        raise GradientAuditError("natural target binding changed")
    if (
        getattr(source, "ndim", None) != 3
        or not source.is_floating_point()
        or source.requires_grad
        or not bool(torch.isfinite(source).all())
    ):
        raise GradientAuditError("source must be a frozen finite [layers,tokens,width] tensor")

    named, group_indices = _group_parameters(adapter)
    parameters = [parameter for _, parameter in named]
    if any(not parameter.is_floating_point() or not bool(torch.isfinite(parameter).all()) for parameter in parameters):
        raise GradientAuditError("adapter parameters must be finite floating tensors")
    if any(parameter.grad is not None for parameter in parameters):
        raise GradientAuditError("adapter gradients must be clear before an audit")
    model_parameters = list(runtime.model.parameters())
    if (
        not model_parameters
        or runtime.model.training
        or any(parameter.requires_grad for parameter in model_parameters)
        or any(not bool(torch.isfinite(parameter).all()) for parameter in model_parameters)
    ):
        raise GradientAuditError("recipient model must be finite, frozen, and in evaluation mode")

    parameter_versions = [int(parameter._version) for parameter in parameters]
    model_versions = [int(parameter._version) for parameter in model_parameters]
    source_version = int(source._version)
    original_requires_grad = [bool(parameter.requires_grad) for parameter in parameters]
    original_training = bool(adapter.training)
    parameter_gradients: dict[str, tuple[Any, ...]] = {}
    mapped_gradients: dict[str, tuple[Any, ...]] = {}
    executions: list[dict[str, Any]] = []
    values: dict[str, float] = {}
    output_logit_gradients: dict[str, Any] | None = None
    objective_target_analysis: dict[str, Any] | None = None
    teacher_reference: dict[str, Any] | None = None
    suffix_inputs = continuation[:-1]

    try:
        adapter.eval()
        for parameter in parameters:
            parameter.requires_grad_(True)

        for component in COMPONENTS:
            teacher_purpose = f"objective_gradient_audit_{component}_teacher"
            mapped_purpose = f"objective_gradient_audit_{component}_mapped"
            _set_forward(runtime, teacher_purpose, len(prefix))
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
                purpose=teacher_purpose,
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
                raise GradientAuditError("native teacher logits or prefix content changed")
            logits_sha, logits_finite = roster._tensor_digest(torch, teacher_logits)
            content_sha, content_finite = roster._tensor_digest(torch, teacher_content)
            observed_teacher = {
                "logits_sha256": logits_sha,
                "logits_shape": list(teacher_logits.shape),
                "logits_dtype": str(teacher_logits.dtype),
                "prefix_content_sha256": content_sha,
                "prefix_content_shape": list(teacher_content.shape),
                "prefix_content_dtype": str(teacher_content.dtype),
            }
            if not logits_finite or not content_finite:
                raise GradientAuditError("teacher reference digest is nonfinite")
            if teacher_reference is None:
                teacher_reference = observed_teacher
            elif observed_teacher != teacher_reference:
                raise GradientAuditError("repeated teacher reference changed between components")

            predicted = mesh_adapter.map_content(adapter, source, plan)
            if (
                not predicted.requires_grad
                or not bool(torch.isfinite(predicted).all())
                or tuple(predicted.shape) != tuple(teacher_content.shape)
            ):
                raise GradientAuditError("mapped prefix is not finite, connected, and geometry matched")
            mse = _normalized_cache_mse(predicted, teacher_content, adapter.y_scale, torch)
            mapped_cache = architectures.content_to_cache(predicted, runtime.model)
            cache_tensors = _unique_cache_tensors(mapped_cache, architectures)
            if not cache_tensors or any(
                not tensor.requires_grad or tensor.grad_fn is None for tensor in cache_tensors
            ):
                raise GradientAuditError("mapped recipient cache is disconnected")
            cache_versions = [int(tensor._version) for tensor in cache_tensors]

            _set_forward(runtime, mapped_purpose, 0)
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
                purpose=mapped_purpose,
            )
            if [int(tensor._version) for tensor in cache_tensors] != cache_versions:
                raise GradientAuditError("recipient mutated the graph-connected input cache")
            mapped_logits = mapped_output.logits[:, -SCORED_TOKENS:].float()
            labels = runtime.ids(targets)
            if (
                tuple(mapped_logits.shape) != tuple(teacher_logits.shape)
                or not mapped_logits.requires_grad
                or not bool(torch.isfinite(mapped_logits).all())
            ):
                raise GradientAuditError("mapped logits are not finite and graph-connected")
            ce = torch.nn.functional.cross_entropy(
                mapped_logits.reshape(-1, mapped_logits.shape[-1]), labels.reshape(-1)
            )
            kl = torch.nn.functional.kl_div(
                mapped_logits.log_softmax(-1),
                teacher_logits.softmax(-1),
                reduction="batchmean",
            ) / SCORED_TOKENS
            losses = {"ce": ce, "kl": kl, "mse": mse}
            if any(not loss.requires_grad or not bool(torch.isfinite(loss)) for loss in losses.values()):
                raise GradientAuditError("objective components must be finite and graph-connected")
            if component == "ce":
                output_logit_gradients, objective_target_analysis = _logit_and_target_analysis(
                    teacher_logits, mapped_logits, labels, torch
                )
            selected = losses[component]
            gradients = torch.autograd.grad(
                selected,
                (predicted, *parameters),
                retain_graph=False,
                create_graph=False,
                allow_unused=False,
            )
            mapped_gradient = gradients[0]
            parameter_gradient = gradients[1:]
            if (
                mapped_gradient is None
                or any(gradient is None for gradient in parameter_gradient)
                or not bool(torch.isfinite(mapped_gradient).all())
                or any(not bool(torch.isfinite(gradient).all()) for gradient in parameter_gradient)
            ):
                raise GradientAuditError(f"{component} gradients are absent or nonfinite")
            mapped_cpu = mapped_gradient.detach().float().cpu()
            parameter_cpu = tuple(gradient.detach().float().cpu() for gradient in parameter_gradient)
            mapped_gradients[component] = tuple(layer.clone() for layer in mapped_cpu.unbind(0))
            parameter_gradients[component] = parameter_cpu
            value = _finite(selected.detach().cpu().item(), label=component)
            if value < 0:
                raise GradientAuditError(f"{component} value must be nonnegative")
            values[component] = value
            executions.append(
                {
                    "component": component,
                    "teacher_forward_trace": teacher_trace,
                    "teacher_full_prefix_proof": teacher_proof,
                    "mapped_forward_trace": mapped_trace,
                    "mapped_suffix_only_proof": suffix_proof,
                    "teacher_reference": observed_teacher,
                }
            )
            del (
                gradients,
                mapped_gradient,
                parameter_gradient,
                mapped_cpu,
                parameter_cpu,
                losses,
                selected,
                ce,
                kl,
                mse,
                labels,
                mapped_output,
                mapped_logits,
                mapped_cache,
                cache_tensors,
                predicted,
                teacher_content,
                teacher_logits,
            )

        all_indices = list(range(len(parameters)))
        if output_logit_gradients is None or objective_target_analysis is None:
            raise GradientAuditError("analytic output-gradient evidence is absent")
        gradient_rows: dict[str, Any] = {}
        for component in COMPONENTS:
            total_square = _dot(parameter_gradients[component], parameter_gradients[component], torch)
            mapped_square = _dot(mapped_gradients[component], mapped_gradients[component], torch)
            if component == "mse" and values[component] > 0 and mapped_square <= 0:
                raise GradientAuditError(
                    f"positive {component} loss requires a positive mapped-content gradient"
                )
            groups = {}
            for group, indices in group_indices.items():
                tensors = tuple(parameter_gradients[component][index] for index in indices)
                groups[group] = _norm_record(_dot(tensors, tensors, torch))
            layer_norms = []
            for layer in mapped_gradients[component]:
                layer_norms.append(_norm_record(_dot((layer,), (layer,), torch)))
            gradient_rows[component] = {
                "parameter": _norm_record(total_square),
                "groups": groups,
                "mapped_content": _norm_record(mapped_square),
                "mapped_content_layers": layer_norms,
            }

        pairwise: dict[str, Any] = {}
        for left, right in (("ce", "kl"), ("ce", "mse"), ("kl", "mse")):
            group_rows = {}
            for group, indices in group_indices.items():
                lhs = tuple(parameter_gradients[left][index] for index in indices)
                rhs = tuple(parameter_gradients[right][index] for index in indices)
                group_rows[group] = _pair_record(lhs, rhs, torch)
            pairwise[f"{left}_{right}"] = {
                "total": _pair_record(parameter_gradients[left], parameter_gradients[right], torch),
                "groups": group_rows,
                "mapped_content": _pair_record(
                    mapped_gradients[left], mapped_gradients[right], torch
                ),
            }

        zero = {component: 0.0 for component in COMPONENTS}
        ce_kl = {**zero, "ce": 1.0, "kl": 1.0}
        weighted_mse = {**zero, "mse": MSE_COEFFICIENT}
        combined = {"ce": 1.0, "kl": 1.0, "mse": MSE_COEFFICIENT}
        ce_kl_square = _linear_dot(parameter_gradients, ce_kl, ce_kl, all_indices, torch)
        weighted_mse_square = _linear_dot(
            parameter_gradients, weighted_mse, weighted_mse, all_indices, torch
        )
        combined_square = _linear_dot(parameter_gradients, combined, combined, all_indices, torch)
        combined_norm = math.sqrt(combined_square)
        group_combined_squares = {
            group: _linear_dot(parameter_gradients, combined, combined, indices, torch)
            for group, indices in group_indices.items()
        }
        if not math.isclose(sum(group_combined_squares.values()), combined_square, rel_tol=1e-10, abs_tol=1e-12):
            raise GradientAuditError("combined group norms do not close to the full parameter norm")
        ratio_defined = ce_kl_square > 0
        fractions_defined = combined_square > 0

        result = {
            "case_identity": {"case_id": case_id, "prefix_bucket": prefix_bucket},
            "values": {
                "ce": values["ce"],
                "kl_native_to_mapped": values["kl"],
                "normalized_prefix_cache_mse": values["mse"],
            },
            "gradients": gradient_rows,
            "pairwise": pairwise,
            "output_logit_gradients": output_logit_gradients,
            "objective_target_analysis": objective_target_analysis,
            "weighted": {
                "interpretation": "pre_optimizer_objective_gradient_only",
                "mse_coefficient": MSE_COEFFICIENT,
                "combined_objective_value": (
                    values["ce"] + values["kl"] + MSE_COEFFICIENT * values["mse"]
                ),
                "weighted_mse_parameter_norm": math.sqrt(weighted_mse_square),
                "weighted_mse_parameter_norm_squared": weighted_mse_square,
                "ce_plus_kl_parameter_norm": math.sqrt(ce_kl_square),
                "ce_plus_kl_parameter_norm_squared": ce_kl_square,
                "weighted_mse_to_ce_plus_kl_ratio_defined": ratio_defined,
                "weighted_mse_to_ce_plus_kl_ratio": (
                    math.sqrt(weighted_mse_square / ce_kl_square) if ratio_defined else None
                ),
                "combined_parameter_norm": combined_norm,
                "combined_parameter_norm_squared": combined_square,
                "combined_pre_clip_norm": combined_norm,
                "clip_norm": CLIP_NORM,
                "clip_scale": min(1.0, CLIP_NORM / combined_norm) if combined_norm > 0 else 1.0,
                "group_norm_squared": group_combined_squares,
                "group_squared_norm_fractions_defined": fractions_defined,
                "group_squared_norm_fractions": {
                    group: square / combined_square if fractions_defined else None
                    for group, square in group_combined_squares.items()
                },
            },
            "executions": executions,
            "parameter_groups": {
                group: [named[index][0] for index in indices]
                for group, indices in group_indices.items()
            },
            "scored_tokens": SCORED_TOKENS,
            "target_ids_sha256": _canonical(targets),
            "teacher_forward_calls": len(COMPONENTS),
            "mapped_forward_calls": len(COMPONENTS),
            "source_mappings": len(COMPONENTS),
            "optimizer_updates": 0,
            "source_frozen": True,
            "recipient_frozen": True,
            "adapter_unchanged": True,
        }
    finally:
        _clear_forward(runtime)
        for parameter, requires_grad in zip(parameters, original_requires_grad, strict=True):
            parameter.requires_grad_(requires_grad)
            parameter.grad = None
        adapter.train(original_training)

    if (
        int(source._version) != source_version
        or source.grad is not None
        or [int(parameter._version) for parameter in parameters] != parameter_versions
        or [int(parameter._version) for parameter in model_parameters] != model_versions
        or any(parameter.grad is not None for parameter in parameters)
    ):
        raise GradientAuditError("audit mutated frozen source, adapter, or recipient state")
    parameter_gradients.clear()
    mapped_gradients.clear()
    return result


__all__ = ["GradientAuditError", "audit_case"]
