# pyright: reportMissingImports=false
"""Audit the v5 step-zero ridge solve without loading either language model."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import time
import traceback
from pathlib import Path
from typing import Any

import torch


SCHEMA_VERSION = "cross-family-scale72-ridge-diagnostic/v1"
CAMPAIGN = "campaign-v5"
EXPECTED_CONTEXTS = 1024
EXPECTED_ROWS = 494_272
EXPECTED_RIDGE = 0.01
STEP_ZERO_FILE = "step-00000.pt"
STEP_ZERO_SHA256 = "419428cfd3e8c77a5be41163d0ae4bef57423bce5d26c5a492f86b947f2e40ab"
CONFIG_SHA256 = "5bf843cecfec6c13f3755f652e95b8b742d06d39d849ca7291a0a343f8bd9dd6"
CAPTURE_MANIFEST_SHA256 = "3b2d420c0cac14470112728557321c47f98dee392915f3b3df4ef7ca01bbe3f8"
CAPTURE_CONTEXTS_SHA256 = "992842169fdd84b8c83b211b752561a5a12f3f04a40af3763efa91eae44b9585"
TRAIN_DONE_SHA256 = "c20f4af3c72d1f2c0d432408ee6339940a32c7927c74d5c71f177686991cfead"
FP64_CHUNK_ROWS = 8192


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write_exclusive(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, default=str)
        stream.write("\n")


def relative_residual(matrix: torch.Tensor, weight: torch.Tensor, rhs: torch.Tensor) -> float:
    numerator = torch.linalg.vector_norm(matrix @ weight - rhs)
    denominator = torch.linalg.vector_norm(rhs)
    return float((numerator / denominator.clamp_min(torch.finfo(rhs.dtype).tiny)).item())


def relative_difference(left: torch.Tensor, right: torch.Tensor) -> float:
    numerator = torch.linalg.vector_norm(left - right)
    denominator = torch.linalg.vector_norm(right)
    return float((numerator / denominator.clamp_min(torch.finfo(right.dtype).tiny)).item())


def finite(tensor: torch.Tensor) -> bool:
    return bool(torch.isfinite(tensor).all().item())


def matrix_diagnostics(matrix: torch.Tensor) -> dict[str, Any]:
    symmetry = matrix - matrix.T
    symmetry_max = float(symmetry.abs().max().item())
    symmetry_relative = float(
        (
            torch.linalg.vector_norm(symmetry)
            / torch.linalg.vector_norm(matrix).clamp_min(torch.finfo(matrix.dtype).tiny)
        ).item()
    )
    factor, info = torch.linalg.cholesky_ex(matrix)
    del factor
    eigenvalues = torch.linalg.eigvalsh(matrix)
    minimum = float(eigenvalues[0].item())
    maximum = float(eigenvalues[-1].item())
    result = {
        "finite": finite(matrix),
        "symmetry_max_abs": symmetry_max,
        "symmetry_relative_frobenius": symmetry_relative,
        "cholesky_info": int(info.max().item()),
        "minimum_eigenvalue": minimum,
        "maximum_eigenvalue": maximum,
        "condition_from_eigenvalues": maximum / minimum if minimum > 0.0 else None,
        "non_positive_definite": minimum <= 0.0 or bool((info != 0).any().item()),
    }
    del symmetry, info, eigenvalues
    return result


def solution_diagnostics(weight: torch.Tensor) -> dict[str, Any]:
    column_norms = torch.linalg.vector_norm(weight, dim=0)
    result = {
        "finite": finite(weight),
        "max_abs_coefficient": float(weight.abs().max().item()),
        "max_output_column_l2_norm": float(column_norms.max().item()),
        "mean_output_column_l2_norm": float(column_norms.mean().item()),
    }
    del column_norms
    return result


def worst_weight_layer(weight: torch.Tensor) -> dict[str, int | float]:
    if weight.ndim != 3:
        raise ValueError("step-zero mapper weight must be [layers, inputs, outputs]")
    best_layer = -1
    best_flat_index = -1
    best_value = -1.0
    for layer in range(weight.shape[0]):
        layer_abs = weight[layer].abs()
        flat_index = int(layer_abs.argmax().item())
        value = float(layer_abs.reshape(-1)[flat_index].item())
        if value > best_value:
            best_layer = layer
            best_flat_index = flat_index
            best_value = value
    output_width = int(weight.shape[-1])
    return {
        "layer": best_layer,
        "input_index": best_flat_index // output_width,
        "output_index": best_flat_index % output_width,
        "absolute_value": best_value,
    }


def verify_capture_provenance(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    campaign = root / CAMPAIGN
    config_path = campaign / "config.json"
    if sha(config_path) != CONFIG_SHA256:
        raise ValueError("v5 config hash differs from the frozen diagnostic input")
    config = read(config_path)
    if float(config.get("ridge", -1.0)) != EXPECTED_RIDGE:
        raise ValueError("v5 ridge regularization differs from 0.01")
    policy = config.get("training_context_policy")
    if not isinstance(policy, dict) or policy.get("ridge_contexts") != "both":
        raise ValueError("v5 is not the paired-context ridge campaign")
    contexts_path = campaign / "train/paired-capture-contexts.json"
    if sha(contexts_path) != CAPTURE_CONTEXTS_SHA256:
        raise ValueError("paired capture context hash differs")
    contexts = read(contexts_path)
    if not isinstance(contexts, list) or len(contexts) != EXPECTED_CONTEXTS:
        raise ValueError("paired capture context cardinality differs")
    manifest_path = campaign / "train/capture-manifest.json"
    if sha(manifest_path) != CAPTURE_MANIFEST_SHA256:
        raise ValueError("capture manifest hash differs")
    manifest = read(manifest_path)
    if not isinstance(manifest, list) or len(manifest) != EXPECTED_CONTEXTS:
        raise ValueError("capture manifest cardinality differs")
    by_file = {row.get("file"): row for row in manifest if isinstance(row, dict)}
    if len(by_file) != EXPECTED_CONTEXTS or set(by_file) != {
        row.get("file") for row in contexts
    }:
        raise ValueError("capture manifest/context file sets differ")
    train_cases = read(campaign / "data/train.json")
    derived_path = campaign / "prepare/derived-counterfactual-cases.json"
    derived_cases = read(derived_path)
    if len(train_cases) != 512 or len(derived_cases) != 512:
        raise ValueError("paired training case cardinality differs")
    expected_contexts: list[dict[str, Any]] = []
    for index, (original, derived) in enumerate(zip(train_cases, derived_cases, strict=True)):
        expected_contexts.extend(
            (
                {
                    "training_case_id": original["id"],
                    "case_id": original["id"],
                    "context": "original",
                    "file": f"{index:04d}.pt",
                    "identity": original["original_identity"],
                    "source_token_hash": original["source_token_hash"],
                    "target_token_hash": original["target_token_hash"],
                },
                {
                    "training_case_id": original["id"],
                    "case_id": derived["id"],
                    "context": "counterfactual",
                    "file": f"{index:04d}-counterfactual.pt",
                    "identity": derived["original_identity"],
                    "source_token_hash": derived["source_token_hash"],
                    "target_token_hash": derived["target_token_hash"],
                },
            )
        )
    for observed, expected in zip(contexts, expected_contexts, strict=True):
        if not isinstance(observed, dict) or any(
            observed.get(key) != value for key, value in expected.items()
        ):
            raise ValueError("paired capture context order/binding differs")
    audit_path = campaign / "prepare/independent-tokenizer-audit.json"
    audit = read(audit_path)
    if (
        not audit.get("validation_passed")
        or audit.get("derived_counterfactual_sha256") != sha(derived_path)
        or audit.get("total_training_contexts") != EXPECTED_CONTEXTS
    ):
        raise ValueError("paired capture source cases lack the frozen CPU audit")
    return contexts, {
        "config_sha256": sha(config_path),
        "capture_manifest_sha256": sha(manifest_path),
        "capture_contexts_sha256": sha(contexts_path),
        "train_cases_sha256": sha(campaign / "data/train.json"),
        "derived_cases_sha256": sha(derived_path),
        "independent_tokenizer_audit_sha256": sha(audit_path),
        "manifest_by_file": by_file,
    }


def load_layer_captures(
    root: Path,
    contexts: list[dict[str, Any]],
    manifest_by_file: dict[str, dict[str, Any]],
    *,
    source_layer: int,
    target_layer: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    capture_dir = root / CAMPAIGN / "train/captures"
    x_parts: list[torch.Tensor] = []
    y_parts: list[torch.Tensor] = []
    total_bytes = 0
    total_rows = 0
    started = time.perf_counter()
    for completed, context in enumerate(contexts, start=1):
        path = capture_dir / context["file"]
        raw = path.read_bytes()
        expected = manifest_by_file[path.name]
        if len(raw) != int(expected.get("bytes", -1)) or sha_bytes(raw) != expected.get("sha256"):
            raise ValueError(f"capture bytes/hash differ: {path.name}")
        item = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if item.get("case_id") != context["case_id"]:
            raise ValueError(f"capture case binding differs: {path.name}")
        source = item.get("source")
        target = item.get("target")
        if not isinstance(source, torch.Tensor) or not isinstance(target, torch.Tensor):
            raise ValueError(f"capture tensors missing: {path.name}")
        if source_layer >= source.shape[0] or target_layer >= target.shape[0]:
            raise ValueError("selected diagnostic layer is absent from capture")
        x_part = torch.cat((source[source_layer], source[0]), dim=-1).clone()
        y_part = target[target_layer].clone()
        if x_part.shape[0] != y_part.shape[0]:
            raise ValueError(f"source/target capture rows differ: {path.name}")
        x_parts.append(x_part)
        y_parts.append(y_part)
        total_rows += int(x_part.shape[0])
        total_bytes += len(raw)
        del raw, item, source, target, x_part, y_part
        if completed % 32 == 0:
            print(
                json.dumps(
                    {
                        "stage": "capture_rehash_and_extract",
                        "completed": completed,
                        "total": len(contexts),
                    }
                ),
                flush=True,
            )
    x = torch.cat(x_parts, dim=0)
    y = torch.cat(y_parts, dim=0)
    del x_parts, y_parts
    return x, y, {
        "contexts": len(contexts),
        "rows": total_rows,
        "bytes_rehashed": total_bytes,
        "elapsed_seconds_diagnostic_not_benchmark": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    try:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or not torch.cuda.is_available():
            raise RuntimeError("ridge diagnostic requires exactly CUDA_VISIBLE_DEVICES=0")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("ridge diagnostic must see exactly one CUDA device")
        if (root / "campaign-v4/final").exists() or (root / "campaign-v5/final").exists():
            raise RuntimeError("final outcomes must remain unused")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda:0")
        contexts, provenance = verify_capture_provenance(root)
        manifest_by_file = provenance.pop("manifest_by_file")
        checkpoint_path = root / CAMPAIGN / "train/checkpoints" / STEP_ZERO_FILE
        done = read(root / CAMPAIGN / "train/DONE.json")
        if sha(root / CAMPAIGN / "train/DONE.json") != TRAIN_DONE_SHA256:
            raise ValueError("v5 training completion hash differs")
        expected_checkpoint_sha = done.get("checkpoint_sha256", {}).get(STEP_ZERO_FILE)
        if (
            expected_checkpoint_sha != STEP_ZERO_SHA256
            or sha(checkpoint_path) != STEP_ZERO_SHA256
        ):
            raise ValueError("step-zero checkpoint hash differs from train completion record")
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        config = read(root / CAMPAIGN / "config.json")
        if (
            int(state.get("step", -1)) != 0
            or state.get("config") != config
            or state.get("source") != config.get("source")
            or state.get("target") != config.get("target")
            or int(state.get("rank", -1)) != int(config.get("rank", -2))
        ):
            raise ValueError("step-zero checkpoint payload differs from frozen config")
        mapper_state = state.get("state_dict")
        if not isinstance(mapper_state, dict):
            raise ValueError("step-zero checkpoint lacks mapper state")
        saved_weight_cpu = mapper_state["weight"]
        worst = worst_weight_layer(saved_weight_cpu)
        target_layer = int(worst["layer"])
        source_layer = int(mapper_state["selected"][target_layer].item())
        x_cpu, y_cpu, capture_report = load_layer_captures(
            root,
            contexts,
            manifest_by_file,
            source_layer=source_layer,
            target_layer=target_layer,
        )
        if x_cpu.dtype != torch.bfloat16 or y_cpu.dtype != torch.bfloat16:
            raise ValueError("frozen captures are not BF16")
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        x = x_cpu.to(device).float()
        y = y_cpu.to(device).float()
        del x_cpu, y_cpu
        x_mean = mapper_state["x_mean"][target_layer].to(device).float()
        x_scale = mapper_state["x_scale"][target_layer].to(device).float()
        y_mean = mapper_state["y_mean"][target_layer].to(device).float()
        y_scale = mapper_state["y_scale"][target_layer].to(device).float()
        if bool((x_scale <= 0).any().item()) or bool((y_scale <= 0).any().item()):
            raise ValueError("saved normalization scale is non-positive")
        x.sub_(x_mean).div_(x_scale)
        y.sub_(y_mean).div_(y_scale)
        n = int(x.shape[0])
        if n != int(y.shape[0]) or n != EXPECTED_ROWS:
            raise ValueError("normalized diagnostic design has invalid rows")
        regularization = float(config["ridge"])
        diagonal_unnormalized = regularization * n

        torch.cuda.synchronize(device)
        fp32_started = time.perf_counter()
        gram32_raw = x.T @ x
        rhs32_raw = x.T @ y
        system32_raw = gram32_raw.clone()
        system32_raw.diagonal().add_(diagonal_unnormalized)
        solved32 = torch.linalg.solve(system32_raw.double(), rhs32_raw.double()).float()
        torch.cuda.synchronize(device)
        fp32_seconds = time.perf_counter() - fp32_started

        torch.cuda.synchronize(device)
        fp64_started = time.perf_counter()
        gram64 = torch.zeros(
            (x.shape[1], x.shape[1]), dtype=torch.float64, device=device
        )
        rhs64 = torch.zeros(
            (x.shape[1], y.shape[1]), dtype=torch.float64, device=device
        )
        y_squared = torch.zeros(y.shape[1], dtype=torch.float64, device=device)
        for start in range(0, n, FP64_CHUNK_ROWS):
            stop = min(start + FP64_CHUNK_ROWS, n)
            x_chunk = x[start:stop].double()
            y_chunk = y[start:stop].double()
            gram64.addmm_(x_chunk.T, x_chunk, alpha=1.0 / n)
            rhs64.addmm_(x_chunk.T, y_chunk, alpha=1.0 / n)
            y_squared.add_(y_chunk.square().sum(dim=0))
            del x_chunk, y_chunk
        system64 = gram64.clone()
        system64.diagonal().add_(regularization)
        factor64, cholesky64_info = torch.linalg.cholesky_ex(system64)
        if bool((cholesky64_info != 0).any().item()):
            raise RuntimeError("FP64 regularized Gram is not positive definite")
        solved64 = torch.cholesky_solve(rhs64, factor64)
        torch.cuda.synchronize(device)
        fp64_seconds = time.perf_counter() - fp64_started

        gram32 = gram32_raw.double() / n
        rhs32 = rhs32_raw.double() / n
        # Preserve the exact FP32-rounded diagonal addition that the original
        # fit solved, then normalize the complete system only for comparison.
        system32 = system32_raw.double() / n
        saved_weight = saved_weight_cpu[target_layer].to(device).float()
        saved_weight64 = saved_weight.double()
        solved32_64 = solved32.double()
        target_column_norms = y_squared.sqrt()
        ridge_bounds = target_column_norms / (2.0 * math.sqrt(regularization * n))
        bound_max = float(ridge_bounds.max().item())

        result = {
            "schema_version": SCHEMA_VERSION,
            "time": time.time(),
            "purpose": "compare the frozen v5 FP32 normal equations with the same ridge objective accumulated in FP64",
            "final_or_development_data_read": False,
            "timing_warning": "All elapsed values are synchronized diagnostic timings, not benchmark latency.",
            "provenance": {
                **provenance,
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": expected_checkpoint_sha,
                "train_done_sha256": sha(root / CAMPAIGN / "train/DONE.json"),
                "diagnostic_script_sha256": sha(Path(__file__)),
            },
            "gpu": {
                "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "name": torch.cuda.get_device_properties(0).name,
                "uuid": str(getattr(torch.cuda.get_device_properties(0), "uuid", "unavailable")),
                "total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            },
            "selected_layer": {
                "rule": "step-zero mapper layer containing the deterministic first global maximum absolute saved coefficient",
                "target_layer": target_layer,
                "source_layer": source_layer,
                "saved_worst_coordinate": worst,
            },
            "captures": capture_report,
            "design": {
                "rows": n,
                "input_features": int(x.shape[1]),
                "output_features": int(y.shape[1]),
                "normalized_x_finite": finite(x),
                "normalized_y_finite": finite(y),
                "ridge_lambda": regularization,
                "unnormalized_diagonal_addition_lambda_times_n": diagonal_unnormalized,
                "normalized_diagonal_addition": regularization,
                "maximum_target_column_l2_norm": float(target_column_norms.max().item()),
                "maximum_spd_ridge_solution_bound": bound_max,
                "bound_formula": "||w_j||_2 <= ||y_j||_2 / (2*sqrt(lambda*n))",
            },
            "matrix_comparison": {
                "fp32_regularized_system": matrix_diagnostics(system32),
                "fp64_regularized_system": matrix_diagnostics(system64),
                "gram_relative_frobenius_difference_fp32_vs_fp64": relative_difference(gram32, gram64),
                "rhs_relative_frobenius_difference_fp32_vs_fp64": relative_difference(rhs32, rhs64),
            },
            "solutions": {
                "saved_step_zero": {
                    **solution_diagnostics(saved_weight64),
                    "relative_residual_against_fp32_system": relative_residual(system32, saved_weight64, rhs32),
                    "true_relative_residual_against_fp64_system": relative_residual(system64, saved_weight64, rhs64),
                    "bound_satisfied": solution_diagnostics(saved_weight64)["max_output_column_l2_norm"] <= bound_max * (1.0 + 1e-10),
                },
                "recomputed_original_fp32_gram_double_solve": {
                    **solution_diagnostics(solved32_64),
                    "relative_residual_against_fp32_system": relative_residual(system32, solved32_64, rhs32),
                    "true_relative_residual_against_fp64_system": relative_residual(system64, solved32_64, rhs64),
                    "max_abs_difference_from_saved": float((solved32 - saved_weight).abs().max().item()),
                    "relative_difference_from_saved": relative_difference(solved32_64, saved_weight64),
                    "bound_satisfied": solution_diagnostics(solved32_64)["max_output_column_l2_norm"] <= bound_max * (1.0 + 1e-10),
                },
                "fp64_gram_fp64_cholesky_solve": {
                    **solution_diagnostics(solved64),
                    "true_relative_residual_against_fp64_system": relative_residual(system64, solved64, rhs64),
                    "bound_satisfied": solution_diagnostics(solved64)["max_output_column_l2_norm"] <= bound_max * (1.0 + 1e-10),
                    "cholesky_info": int(cholesky64_info.max().item()),
                },
            },
            "elapsed_seconds_diagnostic_not_benchmark": {
                "device_transfer_and_normalization": fp32_started - started,
                "original_fp32_gram_and_double_solve": fp32_seconds,
                "chunked_fp64_gram_and_cholesky_solve": fp64_seconds,
            },
            "tensor_exported": False,
        }
        write_exclusive(output / "result.json", result)
        write_exclusive(
            output / "DONE.json",
            {
                "schema_version": SCHEMA_VERSION,
                "result_sha256": sha(output / "result.json"),
                "checkpoint_sha256": expected_checkpoint_sha,
                "capture_manifest_sha256": provenance["capture_manifest_sha256"],
                "final_or_development_data_read": False,
                "tensor_exported": False,
            },
        )
        print(json.dumps(result, indent=2, sort_keys=True))
    except BaseException as error:
        write_exclusive(
            output / "ERROR.json",
            {
                "schema_version": SCHEMA_VERSION,
                "time": time.time(),
                "error": repr(error),
                "traceback": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()
