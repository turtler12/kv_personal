"""Exact-route adapter construction and the accepted mapped ridge initializer.

The arithmetic in :func:`initialize_exact_mapped_cuda_fp64` is copied from the
accepted ``selected_layer_training.initialize_mapped_cuda_fp64`` solver.  The
only treatment change is replacing that helper's historical label lookup with
an exact two-route binding that is revalidated before construction, at solver
entry, and before every initialized target layer.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
import math
from typing import Any


BACKWARD_ERROR_MAX = 1e-10
RIDGE = 0.01
MAXIMUM_TOKENS = 16_384

NORMALIZED_ARM = "fresh_normalized_depth"
DIRECT_ARM = "fresh_evaluated_direct_primary_monotone_2ff7d727"
HISTORICAL_FORBIDDEN_LABEL = "primary_monotone"

NORMALIZED_DEPTH = (
    0,
    1,
    2,
    3,
    4,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    31,
    32,
    33,
    34,
    35,
)
EVALUATED_DIRECT = (
    0,
    4,
    7,
    7,
    8,
    9,
    9,
    9,
    9,
    9,
    12,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    27,
    30,
    35,
)
HISTORICAL_PRIMARY_MONOTONE = (
    2,
    4,
    6,
    6,
    7,
    7,
    8,
    10,
    10,
    10,
    12,
    13,
    13,
    16,
    17,
    17,
    17,
    17,
    17,
    17,
    18,
    18,
    18,
    21,
    21,
    21,
    21,
    21,
    21,
    21,
    21,
    21,
    21,
    21,
    21,
    21,
    22,
    22,
    22,
    29,
)

NORMALIZED_DEPTH_SHA256 = (
    "b86162795edf2ca903da3fbcd42915b2d9349868b98d3a82e1a8e72a0e8a9da4"
)
EVALUATED_DIRECT_SHA256 = (
    "2ff7d727acc096f666afd5fcad4b956732b4eced9d6d04860ab9cc95894369b9"
)


class ExactMapInitializerError(RuntimeError):
    """The exact route or accepted initializer contract changed."""


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _tensor_digest(value: Any, torch: Any) -> str:
    tensor = value.detach().contiguous().cpu()
    header = json.dumps(
        {"shape": list(tensor.shape), "dtype": str(tensor.dtype)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(
        header + b"\0" + tensor.view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def _validate_route(arm: str, route: Sequence[int]) -> tuple[int, ...]:
    if arm == HISTORICAL_FORBIDDEN_LABEL:
        raise ExactMapInitializerError("historical primary_monotone label is forbidden")
    if arm == NORMALIZED_ARM:
        expected, expected_sha256 = NORMALIZED_DEPTH, NORMALIZED_DEPTH_SHA256
    elif arm == DIRECT_ARM:
        expected, expected_sha256 = EVALUATED_DIRECT, EVALUATED_DIRECT_SHA256
    else:
        raise ExactMapInitializerError("unknown exact-map arm")
    if isinstance(route, (str, bytes)):
        raise ExactMapInitializerError("route must be an integer sequence")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in route):
        raise ExactMapInitializerError("route entries must be integers")
    frozen = tuple(route)
    if frozen == HISTORICAL_PRIMARY_MONOTONE:
        raise ExactMapInitializerError("historical primary_monotone route is forbidden")
    if frozen != expected:
        raise ExactMapInitializerError("route differs from its exact arm binding")
    if canonical(list(frozen)) != expected_sha256:
        raise ExactMapInitializerError("exact route digest changed")
    return frozen


def _validate_selected(adapter: Any, route: tuple[int, ...], torch: Any) -> None:
    buffers = dict(adapter.named_buffers())
    parameters = dict(adapter.named_parameters())
    selected = buffers.get("selected")
    if selected is None or "selected" in parameters:
        raise ExactMapInitializerError("selected must be a registered buffer")
    if (
        selected.dtype != torch.int64
        or selected.device.type != "cpu"
        or list(selected.shape) != [40]
        or tuple(int(value) for value in selected.tolist()) != route
    ):
        raise ExactMapInitializerError(
            "adapter selected buffer differs from exact route"
        )


def exact_mapped_adapter_class(
    base_class: Any,
    *,
    arm: str,
    route: Sequence[int],
    torch: Any,
) -> Any:
    """Return a class that installs one exact route after base construction."""

    frozen = _validate_route(arm, route)
    route_sha256 = canonical(list(frozen))

    class ExactMappedAdapter(base_class):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            buffers = dict(self.named_buffers())
            parameters = dict(self.named_parameters())
            selected = buffers.get("selected")
            if selected is None or "selected" in parameters:
                raise ExactMapInitializerError("selected must be a registered buffer")
            if (
                selected.dtype != torch.int64
                or selected.device.type != "cpu"
                or list(selected.shape) != [40]
            ):
                raise ExactMapInitializerError("selected buffer geometry changed")
            selected.copy_(torch.tensor(frozen, dtype=torch.int64, device="cpu"))
            self._selected_layer_arm = arm
            self._selected_layer_sha256 = route_sha256
            _validate_selected(self, frozen, torch)

    ExactMappedAdapter.__name__ = (
        "FreshNormalizedDepthPositionAwareAdapter"
        if arm == NORMALIZED_ARM
        else "FreshEvaluatedDirect2ff7PositionAwareAdapter"
    )
    return ExactMappedAdapter


def exact_mapped_ridge_adapter_class(
    base_class: Any,
    *,
    arm: str,
    route: Sequence[int],
    torch: Any,
    diagnostics_sink: dict[str, Any],
    evidence_sink: Callable[[Mapping[str, Any]], None] | None = None,
) -> Any:
    """Return the accepted drop-in ridge adapter bound to one exact route."""

    frozen = _validate_route(arm, route)
    mapped = exact_mapped_adapter_class(base_class, arm=arm, route=frozen, torch=torch)

    class ExactMappedRidgeAdapter(mapped):
        def initialize(
            self,
            captures: Sequence[Mapping[str, Any]],
            *,
            ridge: float = RIDGE,
            maximum_tokens: int = MAXIMUM_TOKENS,
        ) -> list[dict[str, Any]]:
            diagnostics_sink["pre_initialize_parameters"] = [
                {
                    "name": name,
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "requires_grad": bool(value.requires_grad),
                    "sha256": _tensor_digest(value, torch),
                }
                for name, value in self.named_parameters()
            ]
            reports, rows = initialize_exact_mapped_cuda_fp64(
                self,
                captures,
                arm=arm,
                route=frozen,
                torch=torch,
                ridge=ridge,
                maximum_tokens=maximum_tokens,
                evidence_sink=evidence_sink,
            )
            diagnostics_sink["reports"] = reports
            diagnostics_sink["layers"] = rows
            diagnostics_sink["arm"] = arm
            diagnostics_sink["mapping_sha256"] = canonical(list(frozen))
            diagnostics_sink["post_initialize_parameters"] = [
                {
                    "name": name,
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "requires_grad": bool(value.requires_grad),
                    "sha256": _tensor_digest(value, torch),
                }
                for name, value in self.named_parameters()
            ]
            return reports

    ExactMappedRidgeAdapter.__name__ = (
        "FreshNormalizedDepthCudaFp64PositionAwareAdapter"
        if arm == NORMALIZED_ARM
        else "FreshEvaluatedDirect2ff7CudaFp64PositionAwareAdapter"
    )
    return ExactMappedRidgeAdapter


def _backward_error(matrix: Any, solution: Any, rhs: Any, torch: Any) -> float:
    residual = matrix @ solution - rhs
    numerator = float(torch.linalg.vector_norm(residual).item())
    denominator = float(
        (
            torch.linalg.matrix_norm(matrix) * torch.linalg.vector_norm(solution)
            + torch.linalg.vector_norm(rhs)
        ).item()
    )
    return numerator / denominator if denominator else numerator


def initialize_exact_mapped_cuda_fp64(
    adapter: Any,
    captures: Sequence[Mapping[str, Any]],
    *,
    arm: str,
    route: Sequence[int],
    torch: Any,
    ridge: float = RIDGE,
    maximum_tokens: int = MAXIMUM_TOKENS,
    evidence_sink: Callable[[Mapping[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the accepted float32-system/CUDA-FP64 solver for one exact map."""

    selected = _validate_route(arm, route)
    _validate_selected(adapter, selected, torch)
    if not captures or ridge != RIDGE or maximum_tokens != MAXIMUM_TOKENS:
        raise ExactMapInitializerError("ridge initializer configuration changed")
    reports: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    emit = evidence_sink or (lambda _row: None)
    with torch.no_grad():
        for target_layer, source_layer in enumerate(selected):
            current = _validate_route(arm, route)
            if current[target_layer] != source_layer:
                raise ExactMapInitializerError("route changed during initialization")
            _validate_selected(adapter, current, torch)
            xs, ys = [], []
            per_document = max(1, maximum_tokens // len(captures))
            for capture in captures:
                source, target = capture["source"], capture["target"]
                if source.shape[1] != target.shape[1]:
                    raise ExactMapInitializerError(
                        "initializer captures are not aligned"
                    )
                indices = torch.linspace(
                    0,
                    source.shape[1] - 1,
                    min(per_document, source.shape[1]),
                ).long()
                xs.append(
                    torch.cat((source[source_layer, indices], source[0, indices]), -1)
                )
                ys.append(target[target_layer, indices])
            x, y = torch.cat(xs).float(), torch.cat(ys).float()
            if x.device.type != "cpu" or y.device.type != "cpu" or x.shape[0] < 2:
                raise ExactMapInitializerError(
                    "initializer rows must be CPU with >=2 rows"
                )
            if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()):
                raise ExactMapInitializerError("initializer rows are nonfinite")
            xm, ym = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
            xscale = x.std(0, keepdim=True).clamp_min(0.01)
            yscale = y.std(0, keepdim=True).clamp_min(0.01)
            x, y = (x - xm) / xscale, (y - ym) / yscale
            latent = x @ adapter.encoder[target_layer]
            ridge_diagonal = ridge * int(x.shape[0])
            gram32 = latent.T @ latent
            gram32.diagonal().add_(ridge_diagonal)
            rhs32 = latent.T @ y
            matrix = gram32.to(device="cuda:0", dtype=torch.float64)
            rhs = rhs32.to(device="cuda:0", dtype=torch.float64)
            coefficient64 = torch.linalg.solve(matrix, rhs)
            error = _backward_error(matrix, coefficient64, rhs, torch)
            coefficient = coefficient64.to(device="cpu", dtype=torch.float32)
            residual = latent @ coefficient - y
            mse = float(residual.square().mean().item())
            latent64 = latent.to(device="cuda:0", dtype=torch.float64)
            target64 = y.to(device="cuda:0", dtype=torch.float64)
            residual64 = latent64 @ coefficient64 - target64
            regularized = float(
                (
                    residual64.square().sum()
                    + ridge_diagonal * coefficient64.square().sum()
                ).item()
            )
            zero = float(target64.square().sum().item())
            valid = (
                bool(torch.isfinite(coefficient).all())
                and math.isfinite(error)
                and error <= BACKWARD_ERROR_MAX
                and math.isfinite(mse)
                and regularized <= zero + 1e-10 * max(1.0, zero)
            )
            row = {
                "arm": arm,
                "mapping_sha256": canonical(list(selected)),
                "layer": target_layer,
                "source_layer": source_layer,
                "rows": int(x.shape[0]),
                "ridge": ridge,
                "ridge_diagonal": ridge_diagonal,
                "gram_float32_sha256": _tensor_digest(gram32, torch),
                "rhs_float32_sha256": _tensor_digest(rhs32, torch),
                "coefficient_float32_sha256": _tensor_digest(coefficient, torch),
                "backward_error": error,
                "backward_error_maximum": BACKWARD_ERROR_MAX,
                "postcast_normalized_mse": mse,
                "regularized_training_objective": regularized,
                "zero_coefficient_training_objective": zero,
                "objective_no_worse_than_zero_with_1e_10_tolerance": valid,
                "finite": valid,
            }
            emit(row)
            if not valid:
                raise ExactMapInitializerError(
                    f"mapped FP64 initializer failed at target layer {target_layer}"
                )
            adapter.decoder[target_layer].copy_(coefficient)
            adapter.x_mean[target_layer].copy_(xm)
            adapter.x_scale[target_layer].copy_(xscale)
            adapter.y_mean[target_layer].copy_(ym)
            adapter.y_scale[target_layer].copy_(yscale)
            reports.append(
                {
                    "layer": target_layer,
                    "rows": int(x.shape[0]),
                    "normalized_mse": mse,
                }
            )
            evidence.append(row)
            del x, y, xs, ys, xm, ym, xscale, yscale, latent, gram32, rhs32
            del matrix, rhs, coefficient64, coefficient, residual
            del latent64, target64, residual64
            torch.cuda.empty_cache()
    validate_exact_initialization_evidence(evidence, arm=arm, route=selected)
    return reports, evidence


def validate_exact_initialization_evidence(
    rows: Any, *, arm: str, route: Sequence[int]
) -> None:
    """Validate all accepted evidence fields against one exact route."""

    selected = _validate_route(arm, route)
    if not isinstance(rows, list) or len(rows) != 40:
        raise ExactMapInitializerError(
            "initializer evidence must contain all 40 layers"
        )
    expected_sha = canonical(list(selected))
    for layer, (row, source_layer) in enumerate(zip(rows, selected, strict=True)):
        if (
            not isinstance(row, Mapping)
            or row.get("arm") != arm
            or row.get("mapping_sha256") != expected_sha
            or row.get("layer") != layer
            or row.get("source_layer") != source_layer
            or row.get("ridge") != RIDGE
            or row.get("backward_error_maximum") != BACKWARD_ERROR_MAX
            or row.get("finite") is not True
            or row.get("objective_no_worse_than_zero_with_1e_10_tolerance") is not True
            or not isinstance(row.get("backward_error"), (int, float))
            or isinstance(row.get("backward_error"), bool)
            or not math.isfinite(float(row["backward_error"]))
            or float(row["backward_error"]) > BACKWARD_ERROR_MAX
        ):
            raise ExactMapInitializerError("initializer evidence changed")
