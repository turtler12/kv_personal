#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""Oracle projection of native Phi cache content into the frozen V2 output span.

This intentionally uses archived target-native prefix content. It is not a
source-only route, cannot promote a checkpoint, and cannot certify quality.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F


REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "research"))

from router.research.real_kv_transfer.mesh_adapter import (  # noqa: E402
    PositionAwareAdapter,
    map_content,
)
from router.research.real_kv_transfer.mesh_architectures import content_to_cache  # noqa: E402
from router.research.real_kv_transfer.mesh_campaign import (  # noqa: E402
    CapturePair,
    ModelRuntime,
    digest,
    exact_answer_ids,
    file_digest,
    initialize_runtime,
    load_adapter,
)
from router.research.real_kv_transfer.mesh_data import score_answer  # noqa: E402


ROOT = REPO / "results/four-model-communication-20260926"
DEFAULT_MANIFEST = ROOT / "candidate-v3-frozen-local.json"
DEFAULT_CHECKPOINT = ROOT / "mps-qwen-phi-train-v2/best.pt"
DEFAULT_SELECTION = ROOT / "layer-oracle-diagnostic/selection.json"
DEFAULT_EXACT = ROOT / "data-v1/dev-exact.json"
DEFAULT_NATURAL = ROOT / "data-v1/dev-natural.json"
DEFAULT_SOURCE_CAPTURE = ROOT / "mps-capture-qwen3-dev-v1"
DEFAULT_TARGET_CAPTURE = ROOT / "mps-capture-phi3-dev-v1"
ARMS = ("mapped", "oracle_native_projected_to_decoder_span", "oracle_native_cache")


def tensor_digest(value: torch.Tensor) -> str:
    contiguous = value.detach().cpu().contiguous()
    result = hashlib.sha256()
    result.update(f"{contiguous.dtype}:{tuple(contiguous.shape)}".encode())
    result.update(contiguous.view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def span_basis(directions: torch.Tensor) -> tuple[torch.Tensor, dict[str, float | int]]:
    """Return an orthonormal row basis using a thin CPU SVD."""

    if directions.ndim != 2 or not directions.is_floating_point():
        raise ValueError("directions must be a floating rank-two tensor")
    matrix = directions.detach().cpu().float().contiguous()
    if not torch.isfinite(matrix).all():
        raise ValueError("span directions contain nonfinite values")
    _u, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
    maximum = float(singular[0]) if singular.numel() else 0.0
    tolerance = max(matrix.shape) * torch.finfo(matrix.dtype).eps * maximum
    rank = int((singular > tolerance).sum().item())
    if rank <= 0:
        raise ValueError("decoder output span has zero numerical rank")
    basis = vh[:rank].contiguous()
    identity = torch.eye(rank, dtype=basis.dtype)
    orthogonality = float((basis @ basis.T - identity).abs().max())
    return basis, {
        "candidate_directions": matrix.shape[0],
        "output_width": matrix.shape[1],
        "retained_rank": rank,
        "rank_tolerance": tolerance,
        "maximum_singular_value": maximum,
        "minimum_retained_singular_value": float(singular[rank - 1]),
        "basis_orthogonality_max_abs": orthogonality,
    }


def project_affine(value: torch.Tensor, center: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    if value.ndim != 2 or center.shape != (value.shape[1],) or basis.shape[1] != value.shape[1]:
        raise ValueError("affine projection shapes differ")
    center = center.to(device=value.device, dtype=value.dtype)
    basis = basis.to(device=value.device, dtype=value.dtype)
    difference = value - center
    return (difference @ basis.T) @ basis + center


def validate_projection_fixture() -> dict[str, float | int]:
    generator = torch.Generator().manual_seed(20260926)
    independent = torch.randn(3, 11, generator=generator)
    directions = torch.cat((independent, independent[:1] + 2 * independent[1:2]), 0)
    center = torch.randn(11, generator=generator)
    values = torch.randn(17, 11, generator=generator)
    basis, metadata = span_basis(directions)
    projected = project_affine(values, center, basis)
    projected_twice = project_affine(projected, center, basis)
    residual = values - projected
    idempotence = float((projected_twice - projected).abs().max())
    residual_orthogonality = float((residual @ basis.T).abs().max())
    span_points = center + torch.randn(17, 3, generator=generator) @ independent
    span_reconstruction = float(
        (project_affine(span_points, center, basis) - span_points).abs().max()
    )
    if metadata["retained_rank"] != 3:
        raise AssertionError("fixture numerical rank differs from expected rank three")
    if max(idempotence, residual_orthogonality, span_reconstruction) > 2e-5:
        raise AssertionError("affine projection fixture exceeds numerical tolerance")
    return {
        "retained_rank": metadata["retained_rank"],
        "idempotence_max_abs": idempotence,
        "residual_orthogonality_max_abs": residual_orthogonality,
        "span_reconstruction_max_abs": span_reconstruction,
        "basis_orthogonality_max_abs": metadata["basis_orthogonality_max_abs"],
    }


def load_cases(
    selection_path: Path, exact_path: Path, natural_path: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    selection = json.loads(selection_path.read_text())
    if (
        selection.get("schema") != "mesh-layer-oracle-selection/v1"
        or selection.get("selection_sha256")
        != "66616d29b7cc8720ac762f0bf46bb20d27fcaae291ec0580199bc284c391eb71"
        or selection.get("quality_certified") is not False
        or selection.get("oracle_target_prefill_used") is not True
    ):
        raise ValueError("diagnostic requires the frozen layer-oracle selection")
    paths = {
        "dev_exact": (exact_path, selection["source_files"]["dev_exact"]),
        "dev_natural": (natural_path, selection["source_files"]["dev_natural"]),
    }
    for path, record in paths.values():
        if file_digest(path) != record["sha256"]:
            raise ValueError(f"selected source file changed: {path}")
    all_cases = json.loads(exact_path.read_text()) + json.loads(natural_path.read_text())
    by_id = {case["id"]: case for case in all_cases}
    cases = []
    for record in selection["cases"]:
        case = by_id.get(record["id"])
        if case is None or digest(case) != record["case_sha256"]:
            raise ValueError(f"selected case changed: {record['id']}")
        cases.append(case)
    if len(cases) != 12 or sum("continuation" in case for case in cases) != 4:
        raise ValueError("frozen oracle selection must contain eight exact and four natural cases")
    frozen = {
        "source_files": selection["source_files"],
        "cases": selection["cases"],
        "selection_rule": selection["selection_rule"],
    }
    if digest(frozen) != selection["selection_sha256"]:
        raise ValueError("selection fingerprint mismatch")
    return selection, cases


def memory_estimate(
    checkpoint_bytes: int,
    adapter_state_bytes: int,
    max_source_tokens: int,
    max_target_tokens: int,
) -> dict[str, Any]:
    basis_bytes = 32 * 320 * 6144 * 4
    source_bytes = 36 * max_source_tokens * 2048 * 4
    target_content_bytes = 32 * max_target_tokens * 6144 * 4
    target_cache_bytes = 32 * max_target_tokens * 6144 * 2
    non_phi_peak = (
        basis_bytes
        + adapter_state_bytes
        + source_bytes
        + 2 * target_content_bytes
        + target_cache_bytes
    )
    return {
        "assumptions": {
            "maximum_retained_rank": 320,
            "basis_dtype": "float32",
            "source_capture_working_dtype": "float32",
            "target_content_working_dtype": "float32",
            "target_cache_dtype": "float16",
            "content_buffers_at_peak": 2,
        },
        "maximum_selected_source_tokens": max_source_tokens,
        "maximum_selected_target_tokens": max_target_tokens,
        "checkpoint_file_bytes": checkpoint_bytes,
        "resident_adapter_state_bytes": adapter_state_bytes,
        "all_layer_basis_bytes_upper_bound": basis_bytes,
        "source_content_bytes_upper_bound": source_bytes,
        "each_target_content_bytes_upper_bound": target_content_bytes,
        "target_dynamic_cache_bytes_upper_bound": target_cache_bytes,
        "estimated_non_phi_working_set_bytes": non_phi_peak,
        "estimated_non_phi_working_set_gib": non_phi_peak / 1024**3,
        "excludes": [
            "Phi3 model weights and framework overhead",
            "BLAS/SVD workspace",
            "allocator retention",
            "generation activations and logits",
        ],
    }


def static_validate(args: argparse.Namespace) -> dict[str, Any]:
    selection, cases = load_cases(args.selection, args.exact, args.natural)
    manifest = json.loads(args.manifest.read_text())
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("schema") != "mesh-directed-adapter/v2":
        raise ValueError("output-span oracle requires the frozen V2 checkpoint")
    if checkpoint.get("quality_certified") is not False:
        raise ValueError("oracle checkpoint must remain uncertified")
    dimensions = checkpoint["dimensions"]
    if dimensions["target_layers"] != 32 or dimensions["target_width"] != 6144:
        raise ValueError("checkpoint target geometry is not frozen Phi3")
    if dimensions["rank"] + dimensions["residual_rank"] != 320:
        raise ValueError("checkpoint output span bound differs from 320")
    provenance = checkpoint["provenance"]
    if provenance["source_identity"] != manifest["models"]["qwen3"]["identity"]:
        raise ValueError("checkpoint source identity differs from manifest")
    if provenance["target_identity"] != manifest["models"]["phi3"]["identity"]:
        raise ValueError("checkpoint target identity differs from manifest")
    selected_ids = {case["id"] for case in cases}
    source_index = json.loads((args.source_capture / "index.json").read_text())
    target_index = json.loads((args.target_capture / "index.json").read_text())
    source_selected = [row for row in source_index if row["case_id"] in selected_ids]
    target_selected = [row for row in target_index if row["case_id"] in selected_ids]
    if len(source_selected) != 12 or len(target_selected) != 12:
        raise ValueError("archived captures do not cover the frozen selection")
    if not (args.source_capture / "DONE.json").exists() or not (
        args.target_capture / "DONE.json"
    ).exists():
        raise ValueError("archived captures are incomplete")
    fixture = validate_projection_fixture()
    return {
        "schema": "mesh-output-span-oracle-static-validation/v1",
        "quality_certified": False,
        "oracle_target_prefill_used": True,
        "checkpoint_promotion_allowed": False,
        "interpretation": (
            "Tests only whether the frozen selected V2 decoder affine subspace limits this "
            "checkpoint; it cannot establish a globally optimal rank bound."
        ),
        "cases": len(cases),
        "selection_sha256": selection["selection_sha256"],
        "checkpoint_sha256": file_digest(args.checkpoint),
        "checkpoint_step": checkpoint["step"],
        "affine_span": {
            "center": "bias * y_scale + y_mean",
            "directions": "rows of concat(decoder, residual_up) * y_scale",
            "maximum_rank_per_layer": 320,
            "basis_method": "CPU float32 thin SVD with shape-scaled numerical tolerance",
        },
        "projection_fixture": fixture,
        "memory_estimate": memory_estimate(
            args.checkpoint.stat().st_size,
            sum(
                tensor.numel() * tensor.element_size()
                for tensor in checkpoint["state_dict"].values()
                if isinstance(tensor, torch.Tensor)
            ),
            max(row["prefix_tokens"] for row in source_selected),
            max(row["prefix_tokens"] for row in target_selected),
        ),
        "language_model_loaded": False,
        "gpu_used": False,
    }


def build_checkpoint_bases(
    checkpoint_path: Path,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[dict[str, Any]]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint["state_dict"]
    decoder = state["decoder"]
    residual_up = state["residual_up"]
    scale = state["y_scale"]
    center = state["bias"] * scale + state["y_mean"]
    bases: list[torch.Tensor] = []
    centers: list[torch.Tensor] = []
    metadata: list[dict[str, Any]] = []
    for layer in range(decoder.shape[0]):
        directions = torch.cat((decoder[layer], residual_up[layer]), 0).float()
        directions = directions * scale[layer, 0].float()
        basis, record = span_basis(directions)
        record = {"layer": layer, **record}
        bases.append(basis)
        centers.append(center[layer, 0].float().clone())
        metadata.append(record)
        print(json.dumps({"basis_layer": layer, "retained_rank": record["retained_rank"]}), flush=True)
    del checkpoint, state, decoder, residual_up, scale, center
    gc.collect()
    return bases, centers, metadata


def project_content(
    native: torch.Tensor, bases: list[torch.Tensor], centers: list[torch.Tensor]
) -> torch.Tensor:
    if native.ndim != 3 or native.shape[0] != len(bases) or len(bases) != len(centers):
        raise ValueError("native content and affine bases differ")
    projected = torch.empty_like(native)
    for layer, (basis, center) in enumerate(zip(bases, centers, strict=True)):
        projected[layer] = project_affine(native[layer], center, basis)
    return projected


def per_layer_error(content: torch.Tensor, native: torch.Tensor, scale: torch.Tensor) -> list[dict[str, Any]]:
    difference = content.float() - native.float()
    normalized = difference / scale
    return [
        {
            "layer": layer,
            "raw_mse": difference[layer].square().mean().item(),
            "normalized_mse": normalized[layer].square().mean().item(),
        }
        for layer in range(content.shape[0])
    ]


@torch.no_grad()
def exact_teacher_loss(
    runtime: ModelRuntime, rendered: dict[str, Any], answer_ids: list[int], content: torch.Tensor
) -> tuple[float, torch.Tensor, list[dict[str, Any]]]:
    inputs = rendered["suffix_ids"] + answer_ids[:-1]
    runtime.trace.clear()
    output = runtime.model(
        input_ids=runtime.ids(inputs),
        past_key_values=content_to_cache(content, runtime.model),
        use_cache=False,
        logits_to_keep=len(answer_ids),
    )
    logits = output.logits.float()
    labels = runtime.ids(answer_ids)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.flatten())
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite exact teacher loss")
    return float(loss), logits.detach().cpu(), runtime.trace.copy()


def ensure_suffix_only(trace: list[dict[str, Any]]) -> None:
    if not trace or any(call["used_native_prefix"] for call in trace):
        raise AssertionError("output-span oracle forwarded a target native prefix")


def evaluate_arm(
    runtime: ModelRuntime,
    adapter: PositionAwareAdapter,
    case: dict[str, Any],
    rendered: dict[str, Any],
    arm: str,
    content: torch.Tensor,
    native: torch.Tensor,
    max_new_tokens: int,
) -> tuple[dict[str, Any], torch.Tensor | None]:
    base = {
        "schema": "mesh-output-span-oracle-row/v1",
        "quality_certified": False,
        "oracle_target_prefill_used": True,
        "checkpoint_promotion_allowed": False,
        "case_id": case["id"],
        "case_sha256": digest(case),
        "arm": arm,
        "content_sha256": tensor_digest(content),
        "native_content_sha256": tensor_digest(native),
        "rendering": {
            "prefix_ids_sha256": digest(rendered["prefix_ids"]),
            "prefix_tokens": len(rendered["prefix_ids"]),
            "geometry_sha256": digest(rendered["geometry"]),
        },
        "per_layer_error": per_layer_error(content, native, adapter.y_scale),
    }
    if "continuation" in case:
        measurement = runtime.continuation_nll(rendered, content_to_cache(content, runtime.model))
        ensure_suffix_only(measurement["forward_trace"])
        base.update(
            kind="natural",
            category="natural",
            nll=measurement["nll"],
            scored_tokens=measurement["scored_tokens"],
            suffix_or_continuation_ids_sha256=digest(rendered["continuation_ids"]),
            teacher_label_ids_sha256=digest(rendered["target_ids"]),
            forward_trace=measurement["forward_trace"],
        )
        return base, None
    answer_ids = exact_answer_ids(runtime, rendered, case["answer"])
    answer = runtime.answer(
        rendered, mode="mapped", content=content, max_new_tokens=max_new_tokens
    )
    ensure_suffix_only(answer["forward_trace"])
    teacher_ce, logits, teacher_trace = exact_teacher_loss(runtime, rendered, answer_ids, content)
    ensure_suffix_only(teacher_trace)
    base.update(
        kind="exact",
        category=case["category"],
        gold=case["answer"],
        response=answer["response"],
        tokens=answer["tokens"],
        terminated=answer["terminated"],
        correct=score_answer(answer["response"], case["answer"], answer["terminated"]),
        gold_teacher_ce=teacher_ce,
        suffix_or_continuation_ids_sha256=digest(rendered["suffix_ids"]),
        teacher_label_ids_sha256=digest(answer_ids),
        generation_forward_trace=answer["forward_trace"],
        teacher_forward_trace=teacher_trace,
    )
    return base, logits


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "schema": "mesh-output-span-oracle-summary/v1",
        "quality_certified": False,
        "oracle_target_prefill_used": True,
        "checkpoint_promotion_allowed": False,
        "interpretation": (
            "This oracle isolates the frozen selected V2 decoder affine subspace. "
            "It cannot establish a globally optimal rank bound or a source-only route."
        ),
        "arms": {},
    }
    native_by_case = {
        row["case_id"]: row for row in rows if row["arm"] == "oracle_native_cache"
    }
    for arm in ARMS:
        part = [row for row in rows if row["arm"] == arm]
        exact = [row for row in part if row["kind"] == "exact"]
        natural = [row for row in part if row["kind"] == "natural"]
        summary["arms"][arm] = {
            "quality_certified": False,
            "oracle_target_prefill_used": True,
            "exact_cases": len(exact),
            "correct": sum(row["correct"] for row in exact),
            "native_cache_correct": sum(
                native_by_case[row["case_id"]]["correct"] for row in exact
            ),
            "native_cache_regressions": sum(
                native_by_case[row["case_id"]]["correct"] and not row["correct"]
                for row in exact
            ),
            "mean_gold_teacher_ce": (
                sum(row["gold_teacher_ce"] for row in exact) / len(exact) if exact else None
            ),
            "natural_documents": len(natural),
            "mean_nll": sum(row["nll"] for row in natural) / len(natural) if natural else None,
            "mean_paired_native_cache_nll_delta": (
                sum(row["nll"] - native_by_case[row["case_id"]]["nll"] for row in natural)
                / len(natural)
                if natural
                else None
            ),
        }
    return summary


def run(args: argparse.Namespace) -> None:
    validation = static_validate(args)
    if args.output.exists():
        raise FileExistsError(f"refusing to reuse output: {args.output}")
    args.output.mkdir(parents=True)
    (args.output / "static-validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    bases, centers, basis_metadata = build_checkpoint_bases(args.checkpoint)
    (args.output / "basis.json").write_text(
        json.dumps(
            {
                "schema": "mesh-output-span-basis/v1",
                "quality_certified": False,
                "oracle_target_prefill_used": True,
                "layers": basis_metadata,
            },
            indent=2,
        )
        + "\n"
    )
    manifest = json.loads(args.manifest.read_text())
    _selection, cases = load_cases(args.selection, args.exact, args.natural)
    source_spec, target_spec = manifest["models"]["qwen3"], manifest["models"]["phi3"]
    initialize_runtime(args.device, args.memory_fraction)
    runtime = ModelRuntime(manifest, "phi3", args.device, args.dtype, args.attention)
    adapter, saved = load_adapter(
        args.checkpoint,
        args.device,
        source_identity=source_spec["identity"],
        target_identity=target_spec["identity"],
    )
    if not isinstance(adapter, PositionAwareAdapter) or saved["schema"] != "mesh-directed-adapter/v2":
        raise ValueError("loaded adapter is not frozen V2")
    adapter.eval().requires_grad_(False)
    captures = CapturePair(args.source_capture, args.target_capture, args.device)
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

            native_row, native_logits = evaluate_arm(
                runtime, adapter, case, rendered, "oracle_native_cache", native, native,
                args.max_new_tokens,
            )
            mapped = map_content(adapter, source, plan)
            mapped_row, mapped_logits = evaluate_arm(
                runtime, adapter, case, rendered, "mapped", mapped, native, args.max_new_tokens
            )
            del mapped, source, plan
            if runtime.device.type == "mps":
                torch.mps.empty_cache()

            projected = project_content(native, bases, centers)
            projected_row, projected_logits = evaluate_arm(
                runtime,
                adapter,
                case,
                rendered,
                "oracle_native_projected_to_decoder_span",
                projected,
                native,
                args.max_new_tokens,
            )
            del projected
            if runtime.device.type == "mps":
                torch.mps.empty_cache()

            if native_logits is not None:
                assert mapped_logits is not None and projected_logits is not None
                mapped_row["teacher_logits_max_abs_delta_vs_native_cache"] = float(
                    (mapped_logits - native_logits).abs().max()
                )
                projected_row["teacher_logits_max_abs_delta_vs_native_cache"] = float(
                    (projected_logits - native_logits).abs().max()
                )
                native_row["teacher_logits_max_abs_delta_vs_native_cache"] = 0.0
            for row in (mapped_row, projected_row, native_row):
                row["case_index"] = case_index
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                rows.append(row)
            print(json.dumps({"case": case["id"], "done": case_index + 1, "total": len(cases)}), flush=True)
            del native, native_logits, mapped_logits, projected_logits
            if runtime.device.type == "mps":
                torch.mps.empty_cache()
    summary = summarize(rows)
    summary.update(
        selection_sha256=validation["selection_sha256"],
        checkpoint_sha256=validation["checkpoint_sha256"],
        basis_sha256=file_digest(args.output / "basis.json"),
        runtime_seconds=time.time() - started,
        source_model_loaded=False,
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "DONE.json").write_text(
        json.dumps(
            {
                "schema": "mesh-output-span-oracle-done/v1",
                "quality_certified": False,
                "oracle_target_prefill_used": True,
                "checkpoint_promotion_allowed": False,
                "rows": len(rows),
                "summary_sha256": file_digest(args.output / "summary.json"),
            },
            indent=2,
        )
        + "\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--exact", type=Path, default=DEFAULT_EXACT)
    parser.add_argument("--natural", type=Path, default=DEFAULT_NATURAL)
    parser.add_argument("--source-capture", type=Path, default=DEFAULT_SOURCE_CAPTURE)
    parser.add_argument("--target-capture", type=Path, default=DEFAULT_TARGET_CAPTURE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--attention", default="eager")
    parser.add_argument("--memory-fraction", type=float, default=0.3)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--validate-only", action="store_true")
    arguments = parser.parse_args()
    if not arguments.validate_only and arguments.output is None:
        parser.error("--output is required unless --validate-only is used")
    return arguments


if __name__ == "__main__":
    args = parse_args()
    if args.validate_only:
        print(json.dumps(static_validate(args), indent=2))
    else:
        run(args)
