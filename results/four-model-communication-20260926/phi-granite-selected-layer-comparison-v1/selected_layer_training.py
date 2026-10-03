"""Treatment-isolated runtime and initialization helpers for the layer-map study."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
import math
import os
import traceback
from typing import Any


BACKWARD_ERROR_MAX = 1e-10
RIDGE = 0.01
MAXIMUM_TOKENS = 16_384
DIMENSIONS = {
    "source_layers": 32,
    "source_width": 6144,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
NORMALIZED_DEPTH = (
    0, 1, 2, 2, 3, 4, 5, 6, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 14,
    15, 16, 17, 17, 18, 19, 20, 21, 21, 22, 23, 24, 25, 25, 26, 27, 28,
    29, 29, 30, 31,
)
PRIMARY_MONOTONE = (
    2, 4, 6, 6, 7, 7, 8, 10, 10, 10, 12, 13, 13, 16, 17, 17, 17, 17,
    17, 17, 18, 18, 18, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
    21, 22, 22, 22, 29,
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


def _loaded_precision_evidence(model: Any, torch: Any) -> dict[str, Any]:
    parameters = [value for value in model.parameters() if value.is_floating_point()]
    if not parameters or any(
        value.dtype != torch.bfloat16 or value.device.type != "cpu"
        for value in parameters
    ):
        raise SelectedLayerTrainingError(
            "Granite did not load wholly as CPU BF16 before FP32 execution conversion"
        )
    rows = []
    for layer in (20, 23, 24, 26, 27, 29):
        for channel in ("q", "k"):
            value = getattr(model.model.layers[layer].self_attn, channel + "_proj").weight
            rows.append(
                {
                    "layer": layer,
                    "channel": channel,
                    "load_dtype": str(value.dtype),
                    "load_sha256": _tensor_digest(value, torch),
                    "load_nonzero": int(torch.count_nonzero(value).item()),
                }
            )
    if any(row["load_nonzero"] <= 0 for row in rows):
        raise SelectedLayerTrainingError("BF16 load did not retain implicated Q/K coefficients")
    return {
        "requested_load_dtype": "torch.bfloat16",
        "parameter_tensors": len(parameters),
        "implicated_coefficients": rows,
    }


def _complete_precision_evidence(
    model: Any, evidence: Mapping[str, Any], torch: Any
) -> dict[str, Any]:
    rows = []
    for original in evidence["implicated_coefficients"]:
        value = getattr(
            model.model.layers[original["layer"]].self_attn,
            original["channel"] + "_proj",
        ).weight
        roundtrip = value.detach().to(dtype=torch.bfloat16)
        digest = _tensor_digest(roundtrip, torch)
        rows.append(
            {
                **original,
                "execution_dtype": str(value.dtype),
                "execution_nonzero": int(torch.count_nonzero(value).item()),
                "roundtrip_sha256": digest,
                "exact_load_value_preservation": digest == original["load_sha256"],
            }
        )
    if any(
        row["execution_dtype"] != "torch.float32"
        or row["execution_nonzero"] <= 0
        or row["exact_load_value_preservation"] is not True
        for row in rows
    ):
        raise SelectedLayerTrainingError("BF16 coefficients changed in FP32 execution domain")
    return {
        **evidence,
        "execution_dtype": "torch.float32",
        "implicated_coefficients": rows,
        "all_implicated_values_preserved_exactly": True,
    }


def build_bf16_runtime(
    model_spec: Mapping[str, Any],
    *,
    torch: Any,
    transformers: Any,
    rendering: Any,
    roster: Any,
    device: str = "cuda:0",
) -> Any:
    """Build NativeRuntime semantics with an evidenced BF16-load→FP32 conversion."""

    roster._verify_model_spec(model_spec)
    runtime = roster.NativeRuntime.__new__(roster.NativeRuntime)
    runtime.torch, runtime.rendering, runtime.spec = torch, rendering, model_spec
    runtime.alias, runtime.identity = "granite", model_spec["identity"]
    runtime.model_artifacts_sha256 = model_spec["artifact_manifest"]["manifest_sha256"]
    runtime.device = torch.device("cpu")
    runtime.model = None
    runtime.tokenizer = None
    runtime.trace, runtime._native_prefix_length, runtime._forward_purpose = [], 0, None
    runtime.last_answer_evidence = None
    runtime._hook = None

    def construct() -> None:
        runtime.tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_spec["path"],
            use_fast=True,
            trust_remote_code=False,
            local_files_only=True,
        )
        runtime.model = transformers.AutoModelForCausalLM.from_pretrained(
            model_spec["path"],
            dtype=torch.bfloat16,
            attn_implementation="eager",
            trust_remote_code=False,
            use_safetensors=True,
            local_files_only=True,
        )
        if runtime.model.config.model_type != "granite":
            raise SelectedLayerTrainingError("loaded target architecture changed")
        evidence = _loaded_precision_evidence(runtime.model, torch)
        runtime.model.to(device=torch.device(device), dtype=torch.float32)
        runtime.model.eval().requires_grad_(False)
        roster._validate_execution_domain(torch, runtime.model)
        runtime.load_precision_evidence = _complete_precision_evidence(
            runtime.model, evidence, torch
        )
        runtime.device = torch.device(device)
        runtime.maximum_prefix, runtime.maximum_total = 1536, 2048
        eos = runtime.model.generation_config.eos_token_id
        runtime.eos_ids = (
            {int(eos)} if isinstance(eos, int) else {int(value) for value in eos or []}
        )
        if not runtime.eos_ids:
            raise SelectedLayerTrainingError("target model has no EOS token")
        runtime.primary_eos_id = int(eos) if isinstance(eos, int) else int(eos[0])

        def hook(_module: Any, _args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            ids = kwargs.get("input_ids")
            if ids is None:
                raise SelectedLayerTrainingError(
                    "native measurement requires explicit input IDs"
                )
            cache = kwargs.get("past_key_values")
            runtime.trace.append(
                {
                    "model_id": "granite",
                    "process_id": os.getpid(),
                    "model_artifacts_sha256": runtime.model_artifacts_sha256,
                    "input_tokens": int(ids.shape[-1]),
                    "input_ids_sha256": canonical(ids.detach().cpu().tolist()),
                    "cache_present": cache is not None,
                    "cache_seq_length": (
                        int(cache.get_seq_length()) if cache is not None else 0
                    ),
                    "prefix_tokens_forwarded": runtime._native_prefix_length,
                    "used_native_prefix": bool(runtime._native_prefix_length),
                    "generated_native_prefix": bool(runtime._native_prefix_length),
                    **(
                        {"purpose": runtime._forward_purpose}
                        if runtime._forward_purpose is not None
                        else {}
                    ),
                }
            )

        runtime._hook = runtime.model.register_forward_pre_hook(hook, with_kwargs=True)

    try:
        construct()
    except BaseException as exc:
        primary = exc.with_traceback(None)
        if exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)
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
    if not isinstance(rows, list) or len(rows) != 40:
        raise SelectedLayerTrainingError("initializer evidence must contain all 40 layers")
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
