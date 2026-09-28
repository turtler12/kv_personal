#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""Float64 projection controls for the frozen scaled Qwen3 -> Phi3 V2 decoder.

All arms use target-native prefix cache content as an oracle or comparator. The
run is unqualified, cannot promote a checkpoint, and is never source-only proof.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import torch


REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / "results/four-model-communication-20260926"
BASE_SCRIPT = ROOT / "output-span-oracle-diagnostic/run.py"
DEFAULT_CHECKPOINT = ROOT / "mps-qwen-phi-train-scale-v1-memory1/best.pt"
DEFAULT_HYPOTHESIS = ROOT / "projection-controls-hypothesis.json"
EXPECTED_CHECKPOINT_SHA256 = "787a01042c7127ef6052cc62dc65051eee9827d727c134fb62c47dd74367befe"
ARMS = (
    "mapped",
    "oracle_native_projected_raw_metric",
    "oracle_native_projected_normalized_metric",
    "oracle_native_cache",
)
MATERIAL_SPAN_ERROR = 1e-7


def load_base() -> ModuleType:
    spec = importlib.util.spec_from_file_location("mesh_output_span_oracle_base", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load base oracle helpers from {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = load_base()


def thin_basis64(directions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compute a float64 numerical row-space basis, returned in float64 and float32."""

    if directions.ndim != 2 or not directions.is_floating_point():
        raise ValueError("directions must be a floating rank-two tensor")
    matrix = directions.detach().cpu().double().contiguous()
    if not torch.isfinite(matrix).all():
        raise ValueError("directions contain nonfinite values")
    _u, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    maximum = float(singular[0]) if singular.numel() else 0.0
    tolerance = max(matrix.shape) * torch.finfo(torch.float64).eps * maximum
    rank = int((singular > tolerance).sum())
    if rank <= 0:
        raise ValueError("decoder numerical span has zero rank")
    basis64 = vh[:rank].contiguous()
    basis32 = basis64.float().contiguous()
    identity64 = torch.eye(rank, dtype=torch.float64)
    identity32 = torch.eye(rank, dtype=torch.float32)
    reconstructed32 = (matrix.float() @ basis32.T) @ basis32
    residual32 = matrix.float() - reconstructed32
    denominator = max(float(torch.linalg.vector_norm(matrix.float())), torch.finfo(torch.float32).tiny)
    orthogonality32 = float((basis32 @ basis32.T - identity32).abs().max())
    reconstruction32_relative = float(torch.linalg.vector_norm(residual32) / denominator)
    metadata = {
        "candidate_directions": matrix.shape[0],
        "output_width": matrix.shape[1],
        "retained_rank": rank,
        "rank_tolerance_float64": tolerance,
        "maximum_singular_value": maximum,
        "minimum_retained_singular_value": float(singular[rank - 1]),
        "complete_singular_spectrum": [float(value) for value in singular],
        "basis64_orthogonality_max_abs": float(
            (basis64 @ basis64.T - identity64).abs().max()
        ),
        "basis32_orthogonality_max_abs": orthogonality32,
        "direction_reconstruction32_max_abs": float(residual32.abs().max()),
        "direction_reconstruction32_relative_fro": reconstruction32_relative,
        "runtime_basis_validation_passed": (
            orthogonality32 <= 1e-5 and reconstruction32_relative <= 1e-5
        ),
    }
    return basis64, basis32, metadata


def project_rows(value: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    basis = basis.to(device=value.device, dtype=value.dtype)
    return (value @ basis.T) @ basis


def project_raw(
    native: torch.Tensor, centers: list[torch.Tensor], bases: list[torch.Tensor]
) -> torch.Tensor:
    projected = torch.empty_like(native)
    for layer, (center, basis) in enumerate(zip(centers, bases, strict=True)):
        center = center.to(device=native.device, dtype=native.dtype)
        projected[layer] = project_rows(native[layer] - center, basis) + center
    return projected


def project_normalized(
    native: torch.Tensor,
    centers: list[torch.Tensor],
    scales: list[torch.Tensor],
    bases: list[torch.Tensor],
) -> torch.Tensor:
    projected = torch.empty_like(native)
    for layer, (center, scale, basis) in enumerate(zip(centers, scales, bases, strict=True)):
        center = center.to(device=native.device, dtype=native.dtype)
        scale = scale.to(device=native.device, dtype=native.dtype)
        normalized = (native[layer] - center) / scale
        projected[layer] = project_rows(normalized, basis) * scale + center
    return projected


def projection_fixture() -> dict[str, Any]:
    """Exercise both metrics with a nonuniform invertible feature scale."""

    generator = torch.Generator().manual_seed(20260927)
    directions = torch.randn(3, 9, generator=generator, dtype=torch.float64)
    scale = torch.tensor([0.1, 4.0, 0.3, 8.0, 1.5, 0.2, 5.0, 0.7, 2.5], dtype=torch.float64)
    center = torch.randn(9, generator=generator, dtype=torch.float64)
    native = torch.randn(13, 9, generator=generator, dtype=torch.float64)
    raw64, _raw32, raw_meta = thin_basis64(directions * scale)
    normalized64, _normalized32, normalized_meta = thin_basis64(directions)
    raw = project_rows(native - center, raw64) + center
    normalized = project_rows((native - center) / scale, normalized64) * scale + center
    raw_twice = project_rows(raw - center, raw64) + center
    normalized_twice = project_rows((normalized - center) / scale, normalized64) * scale + center
    coefficients = torch.randn(13, 3, generator=generator, dtype=torch.float64)
    span_points = center + (coefficients @ directions) * scale
    raw_span = project_rows(span_points - center, raw64) + center
    normalized_span = project_rows((span_points - center) / scale, normalized64) * scale + center
    raw_error_raw = float((native - raw).square().sum())
    raw_error_normalized = float((native - normalized).square().sum())
    normalized_error_raw = float((((native - raw) / scale).square().sum()))
    normalized_error_normalized = float((((native - normalized) / scale).square().sum()))
    metrics = {
        "raw_rank": raw_meta["retained_rank"],
        "normalized_rank": normalized_meta["retained_rank"],
        "raw_idempotence_max_abs": float((raw_twice - raw).abs().max()),
        "normalized_idempotence_max_abs": float((normalized_twice - normalized).abs().max()),
        "raw_span_reconstruction_max_abs": float((raw_span - span_points).abs().max()),
        "normalized_span_reconstruction_max_abs": float(
            (normalized_span - span_points).abs().max()
        ),
        "raw_residual_orthogonality_max_abs": float(((native - raw) @ raw64.T).abs().max()),
        "normalized_residual_orthogonality_max_abs": float(
            (((native - normalized) / scale) @ normalized64.T).abs().max()
        ),
        "raw_metric_error_raw_projection": raw_error_raw,
        "raw_metric_error_normalized_projection": raw_error_normalized,
        "normalized_metric_error_raw_projection": normalized_error_raw,
        "normalized_metric_error_normalized_projection": normalized_error_normalized,
        "projection_difference_max_abs": float((raw - normalized).abs().max()),
    }
    if metrics["raw_rank"] != metrics["normalized_rank"]:
        raise AssertionError("fixture projection ranks disagree")
    if max(
        metrics["raw_idempotence_max_abs"],
        metrics["normalized_idempotence_max_abs"],
        metrics["raw_span_reconstruction_max_abs"],
        metrics["normalized_span_reconstruction_max_abs"],
        metrics["raw_residual_orthogonality_max_abs"],
        metrics["normalized_residual_orthogonality_max_abs"],
    ) > 1e-10:
        raise AssertionError("fixture projection algebra exceeds tolerance")
    if raw_error_raw > raw_error_normalized + 1e-10:
        raise AssertionError("raw projection does not minimize raw squared error")
    if normalized_error_normalized > normalized_error_raw + 1e-10:
        raise AssertionError("normalized projection does not minimize normalized squared error")
    if metrics["projection_difference_max_abs"] <= 1e-3:
        raise AssertionError("nonuniform fixture does not distinguish projection metrics")
    return metrics


def weak_direction_fixture() -> dict[str, Any]:
    directions = torch.zeros(2, 8, dtype=torch.float64)
    directions[0, 0] = 1.0
    directions[1, 1] = 1e-8
    _basis64, _basis32, metadata = thin_basis64(directions)
    float32_tolerance = max(directions.shape) * torch.finfo(torch.float32).eps
    if metadata["retained_rank"] != 2:
        raise AssertionError("float64 numerical tolerance discarded an independent weak direction")
    if not 1e-8 < float32_tolerance:
        raise AssertionError("fixture no longer distinguishes float64 and float32 tolerances")
    return {
        "retained_rank_float64": metadata["retained_rank"],
        "float64_tolerance": metadata["rank_tolerance_float64"],
        "comparison_float32_tolerance": float32_tolerance,
        "weak_singular_value": 1e-8,
    }


def validate_scale(scale: torch.Tensor) -> None:
    if not torch.isfinite(scale).all():
        raise ValueError("y_scale contains nonfinite values")
    if bool((scale <= 0).any()):
        raise ValueError("y_scale must be strictly positive")


def validate_suffix_only_traces(row: dict[str, Any], prefix_tokens: int) -> None:
    traces = [
        (key, value)
        for key, value in row.items()
        if key in {"forward_trace", "generation_forward_trace", "teacher_forward_trace"}
    ]
    if not traces:
        raise AssertionError("projection-control row has no receiver trace")
    for trace_name, trace in traces:
        if not isinstance(trace, list) or not trace:
            raise AssertionError(f"{trace_name} must contain receiver calls")
        expected_cache = prefix_tokens
        for call_index, call in enumerate(trace):
            if (
                call.get("used_native_prefix") is not False
                or call.get("generated_native_prefix") is not False
                or call.get("prefix_tokens_forwarded") != 0
                or call.get("cache_present") is not True
                or call.get("cache_seq_length") != expected_cache
            ):
                raise AssertionError(
                    f"{trace_name} call {call_index} violated suffix-only cache proof"
                )
            input_tokens = call.get("input_tokens")
            if not isinstance(input_tokens, int) or input_tokens <= 0:
                raise AssertionError(f"{trace_name} call {call_index} has invalid input_tokens")
            expected_cache += input_tokens


def build_bases(
    checkpoint_path: Path,
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[dict[str, Any]],
    bool,
]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint["state_dict"]
    decoder = state["decoder"]
    residual_up = state["residual_up"]
    y_scale = state["y_scale"]
    validate_scale(y_scale)
    center = state["bias"] * y_scale + state["y_mean"]
    raw_bases: list[torch.Tensor] = []
    normalized_bases: list[torch.Tensor] = []
    centers: list[torch.Tensor] = []
    scales: list[torch.Tensor] = []
    metadata: list[dict[str, Any]] = []
    material_discrepancy = False
    for layer in range(decoder.shape[0]):
        normalized_directions = torch.cat((decoder[layer], residual_up[layer]), 0).double()
        scale64 = y_scale[layer, 0].double()
        raw_directions = normalized_directions * scale64
        raw64, raw32, raw_meta = thin_basis64(raw_directions)
        normalized64, normalized32, normalized_meta = thin_basis64(normalized_directions)
        forward = normalized64 * scale64
        reverse = raw64 / scale64
        forward_residual = forward - project_rows(forward, raw64)
        reverse_residual = reverse - project_rows(reverse, normalized64)
        forward_relative = float(
            torch.linalg.vector_norm(forward_residual)
            / max(float(torch.linalg.vector_norm(forward)), torch.finfo(torch.float64).tiny)
        )
        reverse_relative = float(
            torch.linalg.vector_norm(reverse_residual)
            / max(float(torch.linalg.vector_norm(reverse)), torch.finfo(torch.float64).tiny)
        )
        rank_agreement = raw_meta["retained_rank"] == normalized_meta["retained_rank"]
        layer_discrepancy = (
            not rank_agreement
            or forward_relative > MATERIAL_SPAN_ERROR
            or reverse_relative > MATERIAL_SPAN_ERROR
            or not raw_meta["runtime_basis_validation_passed"]
            or not normalized_meta["runtime_basis_validation_passed"]
        )
        material_discrepancy |= layer_discrepancy
        metadata.append(
            {
                "layer": layer,
                "raw_metric": raw_meta,
                "normalized_metric": normalized_meta,
                "rank_agreement": rank_agreement,
                "normalized_to_raw_span_relative_fro": forward_relative,
                "raw_to_normalized_span_relative_fro": reverse_relative,
                "material_numerical_span_discrepancy": layer_discrepancy,
            }
        )
        raw_bases.append(raw32)
        normalized_bases.append(normalized32)
        centers.append(center[layer, 0].float().clone())
        scales.append(y_scale[layer, 0].float().clone())
        print(
            json.dumps(
                {
                    "basis_layer": layer,
                    "raw_rank": raw_meta["retained_rank"],
                    "normalized_rank": normalized_meta["retained_rank"],
                    "material_discrepancy": layer_discrepancy,
                }
            ),
            flush=True,
        )
    del checkpoint, state, decoder, residual_up, y_scale, center
    gc.collect()
    return raw_bases, normalized_bases, centers, scales, metadata, material_discrepancy


def static_validate(args: argparse.Namespace) -> dict[str, Any]:
    base_validation = BASE.static_validate(args)
    selection, cases = BASE.load_cases(args.selection, args.exact, args.natural)
    checkpoint_hash = BASE.file_digest(args.checkpoint)
    if checkpoint_hash != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("projection controls require the frozen scaled V2 checkpoint")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if (
        checkpoint.get("schema") != "mesh-directed-adapter/v2"
        or checkpoint.get("step") != 4608
        or checkpoint.get("quality_certified") is not False
    ):
        raise ValueError("scaled checkpoint metadata differs from the frozen contract")
    validate_scale(checkpoint["state_dict"]["y_scale"])
    hypothesis = json.loads(args.hypothesis.read_text())
    if (
        hypothesis.get("schema") != "mesh-projection-control-hypothesis/v1"
        or hypothesis.get("checkpoint_sha256") != checkpoint_hash
        or hypothesis.get("selection_sha256") != selection["selection_sha256"]
        or hypothesis.get("quality_certified") is not False
        or hypothesis.get("oracle_target_prefill_used") is not True
        or hypothesis.get("checkpoint_promotion_allowed") is not False
    ):
        raise ValueError("projection-control hypothesis differs from the frozen contract")
    training_done = args.checkpoint.parent / "DONE.json"
    training_selection = args.checkpoint.parent / "selection.json"
    if not training_done.exists() or not training_selection.exists():
        raise ValueError("scaled training completion and selection artifacts are required")
    selected = json.loads(training_selection.read_text())
    if selected.get("step") != 4608:
        raise ValueError("scaled training selection no longer points to step 4608")
    fixture = projection_fixture()
    weak = weak_direction_fixture()
    return {
        "schema": "mesh-projection-controls-static/v1",
        "quality_certified": False,
        "oracle_target_prefill_used": True,
        "checkpoint_promotion_allowed": False,
        "cases": len(cases),
        "case_hashes": [record["case_sha256"] for record in selection["cases"]],
        "selection_sha256": selection["selection_sha256"],
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_step": checkpoint["step"],
        "training_done_sha256": BASE.file_digest(training_done),
        "training_selection_sha256": BASE.file_digest(training_selection),
        "hypothesis_sha256": BASE.file_digest(args.hypothesis),
        "base_script_sha256": BASE.file_digest(BASE_SCRIPT),
        "script_sha256": BASE.file_digest(Path(__file__)),
        "manifest_sha256": BASE.file_digest(args.manifest),
        "exact_cases_sha256": BASE.file_digest(args.exact),
        "natural_cases_sha256": BASE.file_digest(args.natural),
        "source_capture_config_sha256": BASE.file_digest(args.source_capture / "config.json"),
        "target_capture_config_sha256": BASE.file_digest(args.target_capture / "config.json"),
        "capture_memory_profile": base_validation["memory_estimate"],
        "projection_fixture": fixture,
        "weak_direction_fixture": weak,
        "interpretation_limits": [
            "Oracle target-native prefix content is used in every comparison panel.",
            "A metric-specific projection failure does not prove the algebraic span incapable.",
            "The combined row span is an optimistic containing space; actual decoder coefficients are coupled.",
            "Results apply only to this frozen selected checkpoint and cannot establish a globally optimal rank.",
        ],
        "language_model_loaded": False,
        "gpu_used": False,
    }


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    native = {row["case_id"]: row for row in rows if row["arm"] == "oracle_native_cache"}
    arms: dict[str, Any] = {}
    for arm in ARMS:
        part = [row for row in rows if row["arm"] == arm]
        exact = [row for row in part if row["kind"] == "exact"]
        natural = [row for row in part if row["kind"] == "natural"]
        exact_correct = sum(row["correct"] for row in exact)
        mean_delta = (
            sum(row["nll"] - native[row["case_id"]]["nll"] for row in natural) / len(natural)
            if natural
            else None
        )
        scored_tokens_complete = len(natural) == 4 and all(row["scored_tokens"] == 64 for row in natural)
        arms[arm] = {
            "quality_certified": False,
            "oracle_target_prefill_used": True,
            "checkpoint_promotion_allowed": False,
            "rows": len(part),
            "exact_cases": len(exact),
            "exact_correct": exact_correct,
            "native_control_exact_correct": sum(native[row["case_id"]]["correct"] for row in exact),
            "natural_documents": len(natural),
            "all_natural_documents_scored_64_tokens": scored_tokens_complete,
            "mean_nll": sum(row["nll"] for row in natural) / len(natural) if natural else None,
            "mean_paired_native_nll_delta": mean_delta,
            "descriptive_rescue_screen_passed": bool(
                exact_correct == 8
                and scored_tokens_complete
                and mean_delta is not None
                and mean_delta <= 0.02
            ),
        }
    native_valid = (
        arms["oracle_native_cache"]["exact_correct"] == 8
        and arms["oracle_native_cache"]["all_natural_documents_scored_64_tokens"]
    )
    return {
        "schema": "mesh-projection-controls-summary/v1",
        "quality_certified": False,
        "oracle_target_prefill_used": True,
        "checkpoint_promotion_allowed": False,
        "native_control_valid": native_valid,
        "predeclared_descriptive_rescue_screen": {
            "exact_correct_required": 8,
            "natural_documents_required": 4,
            "scored_tokens_per_natural_document": 64,
            "maximum_mean_paired_native_nll_delta": 0.02,
            "qualification_effect": "none; descriptive oracle result only",
        },
        "arms": arms,
        "interpretation": (
            "Partial improvements are descriptive only. Projection failure under either metric does "
            "not prove that the shared algebraic span is incapable, and no result promotes a checkpoint."
        ),
    }


def run(args: argparse.Namespace) -> None:
    validation = static_validate(args)
    if args.output.exists():
        raise FileExistsError(f"refusing to reuse output: {args.output}")
    args.output.mkdir(parents=True)
    config_core = {
        "schema": "mesh-projection-controls-config/v1",
        "quality_certified": False,
        "oracle_target_prefill_used": True,
        "checkpoint_promotion_allowed": False,
        "checkpoint_sha256": validation["checkpoint_sha256"],
        "checkpoint_step": validation["checkpoint_step"],
        "selection_sha256": validation["selection_sha256"],
        "case_hashes": validation["case_hashes"],
        "script_sha256": validation["script_sha256"],
        "base_script_sha256": validation["base_script_sha256"],
        "hypothesis_sha256": validation["hypothesis_sha256"],
        "manifest_sha256": validation["manifest_sha256"],
        "exact_cases_sha256": validation["exact_cases_sha256"],
        "natural_cases_sha256": validation["natural_cases_sha256"],
        "source_capture_config_sha256": validation["source_capture_config_sha256"],
        "target_capture_config_sha256": validation["target_capture_config_sha256"],
        "training_done_sha256": validation["training_done_sha256"],
        "training_selection_sha256": validation["training_selection_sha256"],
        "arms": list(ARMS),
        "device": args.device,
        "dtype": args.dtype,
        "attention": args.attention,
        "memory_fraction": args.memory_fraction,
        "max_new_tokens": args.max_new_tokens,
        "svd_dtype": "float64",
        "basis_runtime_dtype": "float32",
        "numerical_tolerance": "max(matrix.shape) * eps(float64) * largest_singular_value",
        "material_span_error_threshold": MATERIAL_SPAN_ERROR,
    }
    config_sha = BASE.digest(config_core)
    config = {**config_core, "config_sha256": config_sha}
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.output / "static-validation.json").write_text(json.dumps(validation, indent=2) + "\n")

    raw_bases, normalized_bases, centers, scales, basis_metadata, discrepancy = build_bases(
        args.checkpoint
    )
    basis_report = {
        "schema": "mesh-projection-controls-basis/v1",
        "quality_certified": False,
        "oracle_target_prefill_used": True,
        "checkpoint_promotion_allowed": False,
        "complete_singular_spectra_recorded": True,
        "material_numerical_span_discrepancy": discrepancy,
        "layers": basis_metadata,
    }
    (args.output / "basis.json").write_text(json.dumps(basis_report, indent=2) + "\n")
    if discrepancy:
        failed = {
            "schema": "mesh-projection-controls-failed/v1",
            "quality_certified": False,
            "oracle_target_prefill_used": True,
            "checkpoint_promotion_allowed": False,
            "reason": "raw and normalized numerical spans differ materially; comparison aborted",
            "basis_sha256": BASE.file_digest(args.output / "basis.json"),
        }
        (args.output / "FAILED.json").write_text(json.dumps(failed, indent=2) + "\n")
        raise RuntimeError(failed["reason"])

    manifest = json.loads(args.manifest.read_text())
    selection, cases = BASE.load_cases(args.selection, args.exact, args.natural)
    source_spec, target_spec = manifest["models"]["qwen3"], manifest["models"]["phi3"]
    BASE.initialize_runtime(args.device, args.memory_fraction)
    runtime = BASE.ModelRuntime(manifest, "phi3", args.device, args.dtype, args.attention)
    adapter, saved = BASE.load_adapter(
        args.checkpoint,
        args.device,
        source_identity=source_spec["identity"],
        target_identity=target_spec["identity"],
    )
    if not isinstance(adapter, BASE.PositionAwareAdapter) or saved["schema"] != "mesh-directed-adapter/v2":
        raise ValueError("loaded adapter is not the frozen V2 checkpoint")
    adapter.eval().requires_grad_(False)
    captures = BASE.CapturePair(args.source_capture, args.target_capture, args.device)
    captures.require_identities(
        source_spec["identity"],
        target_spec["identity"],
        source_artifacts_sha256=source_spec["artifact_manifest"]["manifest_sha256"],
        target_artifacts_sha256=target_spec["artifact_manifest"]["manifest_sha256"],
    )
    rows: list[dict[str, Any]] = []
    started = time.time()
    with (args.output / "rows.jsonl").open("x") as stream:
        for case_index, case in enumerate(cases):
            rendered = runtime.render(case)
            capture = captures.load(case)
            source = capture["source"].to(args.device)
            native = capture["target"].to(args.device).float()
            plan = capture["alignment"].to(args.device)
            mapped = BASE.map_content(adapter, source, plan)
            raw_projected = project_raw(native, centers, raw_bases)
            normalized_projected = project_normalized(native, centers, scales, normalized_bases)
            contents = {
                "mapped": mapped,
                "oracle_native_projected_raw_metric": raw_projected,
                "oracle_native_projected_normalized_metric": normalized_projected,
                "oracle_native_cache": native,
            }
            case_rows = []
            for arm in ARMS:
                row, _logits = BASE.evaluate_arm(
                    runtime,
                    adapter,
                    case,
                    rendered,
                    arm,
                    contents[arm],
                    native,
                    args.max_new_tokens,
                )
                row.update(
                    schema="mesh-projection-controls-row/v1",
                    quality_certified=False,
                    oracle_target_prefill_used=True,
                    checkpoint_promotion_allowed=False,
                    case_index=case_index,
                    config_sha256=config_sha,
                    checkpoint_sha256=validation["checkpoint_sha256"],
                    selection_sha256=selection["selection_sha256"],
                )
                validate_suffix_only_traces(row, len(rendered["prefix_ids"]))
                row["suffix_only_trace_validated"] = True
                case_rows.append(row)
            for row in case_rows:
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                rows.append(row)
            print(json.dumps({"case": case["id"], "done": case_index + 1, "total": len(cases)}), flush=True)
            del source, native, plan, mapped, raw_projected, normalized_projected, contents
            if runtime.device.type == "mps":
                torch.mps.empty_cache()

    result = summary(rows)
    result.update(
        rows=len(rows),
        config_sha256=config_sha,
        checkpoint_sha256=validation["checkpoint_sha256"],
        selection_sha256=selection["selection_sha256"],
        basis_sha256=BASE.file_digest(args.output / "basis.json"),
        runtime_seconds=time.time() - started,
        source_model_loaded=False,
    )
    if len(rows) != 48:
        raise AssertionError("projection controls require exactly 48 rows")
    if not result["native_control_valid"]:
        (args.output / "FAILED.json").write_text(
            json.dumps(
                {
                    "schema": "mesh-projection-controls-failed/v1",
                    "quality_certified": False,
                    "oracle_target_prefill_used": True,
                    "reason": "native control failed 8/8 exact or complete 64-token natural scoring",
                },
                indent=2,
            )
            + "\n"
        )
        raise RuntimeError("native control invalidates projection comparison")
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "DONE.json").write_text(
        json.dumps(
            {
                "schema": "mesh-projection-controls-done/v1",
                "quality_certified": False,
                "oracle_target_prefill_used": True,
                "checkpoint_promotion_allowed": False,
                "rows": len(rows),
                "summary_sha256": BASE.file_digest(args.output / "summary.json"),
            },
            indent=2,
        )
        + "\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=BASE.DEFAULT_MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--hypothesis", type=Path, default=DEFAULT_HYPOTHESIS)
    parser.add_argument("--selection", type=Path, default=BASE.DEFAULT_SELECTION)
    parser.add_argument("--exact", type=Path, default=BASE.DEFAULT_EXACT)
    parser.add_argument("--natural", type=Path, default=BASE.DEFAULT_NATURAL)
    parser.add_argument("--source-capture", type=Path, default=BASE.DEFAULT_SOURCE_CAPTURE)
    parser.add_argument("--target-capture", type=Path, default=BASE.DEFAULT_TARGET_CAPTURE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--attention", default="eager")
    parser.add_argument("--memory-fraction", type=float, default=0.3)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if not args.validate_only and args.output is None:
        parser.error("--output is required unless --validate-only is used")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.validate_only:
        print(json.dumps(static_validate(arguments), indent=2))
    else:
        run(arguments)
