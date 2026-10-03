"""Treatment-isolated runtime and initialization helpers for the layer-map study."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
import math
from typing import Any


BACKWARD_ERROR_MAX = 1e-10
RIDGE = 0.01
MAXIMUM_TOKENS = 16_384
DIMENSIONS = {
    "source_layers": 36,
    "source_width": 2048,
    "target_layers": 32,
    "target_width": 6144,
    "rank": 256,
    "residual_rank": 64,
}
NORMALIZED_DEPTH = (
    0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17,
    18, 19, 20, 21, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 34, 35,
)
PRIMARY_MONOTONE = (
    1, 1, 2, 2, 7, 7, 8, 8, 9, 9, 9, 22, 22, 22, 22, 23,
    23, 23, 23, 26, 26, 27, 27, 27, 30, 30, 30, 30, 30, 35, 35, 35,
)
MAPPINGS = {
    "normalized_depth": NORMALIZED_DEPTH,
    "primary_monotone": PRIMARY_MONOTONE,
}


class SelectedLayerTrainingError(RuntimeError):
    """The frozen treatment, load domain, or initializer contract changed."""


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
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


def build_fp16_runtime(
    manifest: Mapping[str, Any],
    *,
    torch: Any,
    transformers: Any,
    rendering: Any,
    roster: Any,
    device: str = "cuda:0",
) -> Any:
    """Construct the accepted Phi FP16-load to FP32-execution runtime."""

    runtime = roster.NativeRuntime.__new__(roster.NativeRuntime)
    # Frozen roster cleanup touches these members even after a partial constructor.
    runtime.trace = []
    runtime.last_answer_evidence = None
    runtime.model = None
    try:
        roster.NativeRuntime.__init__(
            runtime, torch, transformers, rendering, manifest, "phi3", device
        )
        if runtime.alias != "phi3":
            raise SelectedLayerTrainingError("loaded target architecture changed")
        model: Any = runtime.model
        parameters = [value for value in model.parameters() if value.is_floating_point()]
        if not parameters or any(value.dtype != torch.float32 for value in parameters):
            raise SelectedLayerTrainingError("Phi execution domain changed")
    except BaseException as error:
        primary = error.with_traceback(None)
        if error.__traceback__ is not None:
            import traceback

            traceback.clear_frames(error.__traceback__)
        cleanup_error = None
        try:
            roster._final_cleanup(torch, runtime)
        except BaseException as cleanup:
            cleanup_error = cleanup
        if cleanup_error is not None:
            raise primary from cleanup_error
        raise primary
    return runtime


def mapping_for(label: str) -> tuple[int, ...]:
    try:
        return MAPPINGS[label]
    except KeyError as exc:
        raise SelectedLayerTrainingError("unknown frozen layer-map arm") from exc


def mapped_adapter_class(base_class: Any, label: str, torch: Any) -> Any:
    """Install the arm map during construction, before any initializer can run."""

    selected = mapping_for(label)

    class FrozenMappedAdapter(base_class):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            wanted = torch.tensor(selected, dtype=self.selected.dtype, device=self.selected.device)
            self.selected.copy_(wanted)
            self._selected_layer_arm = label
            self._selected_layer_sha256 = canonical(list(selected))

    FrozenMappedAdapter.__name__ = f"{label.title().replace('_', '')}PositionAwareAdapter"
    return FrozenMappedAdapter


def mapped_ridge_adapter_class(
    base_class: Any,
    label: str,
    torch: Any,
    diagnostics_sink: dict[str, Any],
    evidence_sink: Callable[[Mapping[str, Any]], None] | None = None,
) -> Any:
    """Drop-in fresh-initializer class with map installation before the fit."""

    mapped = mapped_adapter_class(base_class, label, torch)

    class FrozenMappedRidgeAdapter(mapped):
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
            reports, rows = initialize_mapped_cuda_fp64(
                self,
                captures,
                label=label,
                torch=torch,
                ridge=ridge,
                maximum_tokens=maximum_tokens,
                evidence_sink=evidence_sink,
            )
            diagnostics_sink["reports"] = reports
            diagnostics_sink["layers"] = rows
            diagnostics_sink["arm"] = label
            diagnostics_sink["mapping_sha256"] = canonical(list(mapping_for(label)))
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

    FrozenMappedRidgeAdapter.__name__ = (
        f"{label.title().replace('_', '')}CudaFp64PositionAwareAdapter"
    )
    return FrozenMappedRidgeAdapter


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


def initialize_mapped_cuda_fp64(
    adapter: Any,
    captures: Sequence[Mapping[str, Any]],
    *,
    label: str,
    torch: Any,
    ridge: float = RIDGE,
    maximum_tokens: int = MAXIMUM_TOKENS,
    evidence_sink: Callable[[Mapping[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the reviewed float32-system/CUDA-FP64 solver for one frozen map."""

    selected = mapping_for(label)
    if tuple(adapter.selected.detach().cpu().tolist()) != selected:
        raise SelectedLayerTrainingError("layer map was not installed before initialization")
    if not captures or ridge != RIDGE or maximum_tokens != MAXIMUM_TOKENS:
        raise SelectedLayerTrainingError("ridge initializer configuration changed")
    reports: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    emit = evidence_sink or (lambda _row: None)
    with torch.no_grad():
        for target_layer, source_layer in enumerate(selected):
            xs, ys = [], []
            per_document = max(1, maximum_tokens // len(captures))
            for capture in captures:
                source, target = capture["source"], capture["target"]
                if source.shape[1] != target.shape[1]:
                    raise SelectedLayerTrainingError("initializer captures are not aligned")
                indices = torch.linspace(
                    0, source.shape[1] - 1, min(per_document, source.shape[1])
                ).long()
                xs.append(torch.cat((source[source_layer, indices], source[0, indices]), -1))
                ys.append(target[target_layer, indices])
            x, y = torch.cat(xs).float(), torch.cat(ys).float()
            if x.device.type != "cpu" or y.device.type != "cpu" or x.shape[0] < 2:
                raise SelectedLayerTrainingError("initializer rows must be CPU with >=2 rows")
            if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()):
                raise SelectedLayerTrainingError("initializer rows are nonfinite")
            xm, ym = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
            xscale, yscale = x.std(0, keepdim=True).clamp_min(0.01), y.std(0, keepdim=True).clamp_min(0.01)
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
                (residual64.square().sum() + ridge_diagonal * coefficient64.square().sum()).item()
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
                "arm": label,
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
                raise SelectedLayerTrainingError(
                    f"mapped FP64 initializer failed at target layer {target_layer}"
                )
            adapter.decoder[target_layer].copy_(coefficient)
            adapter.x_mean[target_layer].copy_(xm)
            adapter.x_scale[target_layer].copy_(xscale)
            adapter.y_mean[target_layer].copy_(ym)
            adapter.y_scale[target_layer].copy_(yscale)
            reports.append({"layer": target_layer, "rows": int(x.shape[0]), "normalized_mse": mse})
            evidence.append(row)
            del x, y, xs, ys, xm, ym, xscale, yscale, latent, gram32, rhs32
            del matrix, rhs, coefficient64, coefficient, residual
            del latent64, target64, residual64
            torch.cuda.empty_cache()
    validate_initialization_evidence(evidence, label)
    return reports, evidence


def validate_initialization_evidence(rows: Any, label: str) -> None:
    selected = mapping_for(label)
    if not isinstance(rows, list) or len(rows) != 32:
        raise SelectedLayerTrainingError("initializer evidence must contain all 32 layers")
    expected_sha = canonical(list(selected))
    for layer, (row, source_layer) in enumerate(zip(rows, selected, strict=True)):
        if (
            not isinstance(row, Mapping)
            or row.get("arm") != label
            or row.get("mapping_sha256") != expected_sha
            or row.get("layer") != layer
            or row.get("source_layer") != source_layer
            or row.get("ridge") != RIDGE
            or row.get("backward_error_maximum") != BACKWARD_ERROR_MAX
            or row.get("finite") is not True
            or row.get("objective_no_worse_than_zero_with_1e_10_tolerance") is not True
            or not isinstance(row.get("backward_error"), (int, float))
            or not math.isfinite(float(row["backward_error"]))
            or float(row["backward_error"]) > BACKWARD_ERROR_MAX
        ):
            raise SelectedLayerTrainingError("initializer evidence changed")
