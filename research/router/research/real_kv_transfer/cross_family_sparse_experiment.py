# pyright: reportMissingImports=false, reportUnknownMemberType=false
"""Paired dense-versus-sparse alignment experiment for a frozen mapper."""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
import traceback
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .cross_family_optimized import OptimizedSerialRuntime, SERIAL_VARIANTS
from .cross_family_prefill import pairs
from .cross_family_scale_data import expand_questions, identity
from .cross_family_scale_eval import evaluate_one
from .cross_family_speed_experiments import (
    QWEN14_REVISION,
    SOURCE_REVISION,
    _EvaluationAdapter,
    _check_revision_path,
    _fingerprints,
    _load_runtime,
    _sha256,
    _write_json_exclusive,
    build_length_diagnostics,
    host_metadata,
    load_original_protocol,
    select_cases_per_bucket,
    validate_checkpoint,
    validate_disjoint_final_cases,
    validate_requested_runtime,
)


SCHEMA_VERSION = "cross-family-sparse-alignment-experiment/v1"
LENGTHS = (1024, 2048, 4096, 8192)
TIMING_ARMS = ("native", "dense", "sparse")
SPARSE_CONTROLS = (
    "split_native",
    "wrong_source",
    "wrong_native",
    "source_zero",
    "target_zero",
    "no_context",
)
DENSE_VARIANT = "optimized_bf16"
SPARSE_VARIANT = "optimized_sparse_bf16"
CHUNKED_DENSE_VARIANT = "optimized_bf16_chunk8"
CHUNKED_SPARSE_VARIANT = "optimized_sparse_bf16_chunk8"


def _variant_names(layer_chunk_size: int = 0) -> tuple[str, str]:
    if layer_chunk_size == 0:
        return DENSE_VARIANT, SPARSE_VARIANT
    if layer_chunk_size == 8:
        return CHUNKED_DENSE_VARIANT, CHUNKED_SPARSE_VARIANT
    raise ValueError("the frozen protocol supports layer-chunk-size 0 or 8")


def _variant_configs(layer_chunk_size: int = 0) -> dict[str, dict[str, Any]]:
    dense_variant, sparse_variant = _variant_names(layer_chunk_size)
    configs = {
        "dense": asdict(SERIAL_VARIANTS[dense_variant]),
        "sparse": asdict(SERIAL_VARIANTS[sparse_variant]),
    }
    differing = {
        name
        for name in configs["dense"]
        if configs["dense"][name] != configs["sparse"][name]
    }
    if differing != {"alignment_mode"}:
        raise AssertionError(
            "dense and sparse experiment configs must differ only by alignment_mode"
        )
    return configs


def _load_list(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text())
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"{path} must contain a JSON list of objects")
    return value


def _write_progress(path: Path, *, stage: str, completed: int, total: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "stage": stage,
                "completed_cases": completed,
                "total_cases": total,
                "time": time.time(),
            },
            sort_keys=True,
        )
        + "\n"
    )
    os.replace(temporary, path)


def _prior_identities(cases: Sequence[dict[str, Any]]) -> set[str]:
    return {
        identity(case[field])
        for case in cases
        for field in ("prefix", "wrong_prefix")
    }


def validate_additional_final_exclusion(
    final_cases: Sequence[dict[str, Any]],
    prior_final_cases: Sequence[dict[str, Any]],
) -> None:
    if _prior_identities(final_cases) & _prior_identities(prior_final_cases):
        raise ValueError("fresh final identities overlap the prior optimization final")


def _rotated_order(repeat: int, case_index: int) -> tuple[str, ...]:
    offset = (repeat + case_index) % len(TIMING_ARMS)
    return TIMING_ARMS[offset:] + TIMING_ARMS[:offset]


def _runtime_and_evaluator_arm(
    dense: Any, sparse: Any, experiment_arm: str
) -> tuple[Any, str]:
    if experiment_arm == "native":
        return dense, "native"
    if experiment_arm == "dense":
        return dense, "mapped"
    if experiment_arm == "sparse":
        return sparse, "mapped"
    if experiment_arm in SPARSE_CONTROLS:
        return sparse, experiment_arm
    raise ValueError(f"unknown sparse experiment arm {experiment_arm!r}")


def _annotate_row(
    row: dict[str, Any],
    *,
    experiment_arm: str,
    stage: str,
    checkpoint_sha256: str,
    repeat: int,
    order_index: int,
    measurement: str,
) -> dict[str, Any]:
    row["evaluator_arm"] = row["arm"]
    row["arm"] = experiment_arm
    row.update(
        experiment_schema_version=SCHEMA_VERSION,
        experiment_stage=stage,
        checkpoint_sha256=checkpoint_sha256,
        repeat=repeat,
        order_index=order_index,
        measurement=measurement,
        selection=None,
    )
    return row


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    return ordered[round((len(ordered) - 1) * fraction)]


def _summarize_rows(
    rows: Sequence[dict[str, Any]],
    cases: Sequence[dict[str, Any]],
    *,
    repeats: int,
    include_controls: bool,
) -> dict[str, Any]:
    cases_by_id = {case["id"]: case for case in cases}
    if len(cases_by_id) != len(cases):
        raise ValueError("experiment cases require unique ids")
    expected_keys = {
        (case["id"], repeat, arm)
        for case in cases
        for repeat in range(repeats)
        for arm in TIMING_ARMS
    }
    if include_controls:
        expected_keys.update(
            (case["id"], 0, arm)
            for case in cases
            for arm in SPARSE_CONTROLS
        )
    observed: set[tuple[str, int, str]] = set()
    for row in rows:
        case_id = row.get("case")
        arm = row.get("arm")
        repeat = row.get("repeat")
        if not isinstance(case_id, str) or case_id not in cases_by_id:
            raise ValueError("row contains an unknown frozen case or experiment arm")
        if not isinstance(arm, str) or arm not in (*TIMING_ARMS, *SPARSE_CONTROLS):
            raise ValueError("row contains an unknown frozen case or experiment arm")
        if isinstance(repeat, bool) or not isinstance(repeat, int):
            raise ValueError("row repeat must be an integer")
        key = (case_id, repeat, arm)
        if key in observed:
            raise ValueError("duplicate case/repeat/arm row")
        observed.add(key)
        case = cases_by_id[case_id]
        if (
            row.get("bucket") != case.get("bucket")
            or row.get("gold") != case["answer"]
            or row.get("counterfactual_gold") != case["wrong_answer"]
        ):
            raise ValueError("row differs from frozen case bucket or gold fields")
        expected_evaluator = (
            "mapped" if arm in {"dense", "sparse"} else arm
        )
        expected_measurement = (
            "outer_boundary_cold_source_first_logit"
            if arm in TIMING_ARMS
            else "quality_control_instrumented"
        )
        expected_timing_mode = (
            "end_to_end_noninstrumented"
            if arm in TIMING_ARMS
            else "instrumented_breakdown"
        )
        if (
            row.get("evaluator_arm") != expected_evaluator
            or row.get("measurement") != expected_measurement
            or row.get("timing_mode") != expected_timing_mode
        ):
            raise ValueError("row evaluator arm or timing contract is invalid")
        if arm in TIMING_ARMS and row.get("stage_ms") is not None:
            raise ValueError("benchmark timing rows must not contain stage timings")
        if arm in SPARSE_CONTROLS and not isinstance(row.get("stage_ms"), dict):
            raise ValueError("instrumented control rows require stage timings")
    if observed != expected_keys:
        raise ValueError("rows do not form the exact frozen case/repeat/arm product")

    timing = [row for row in rows if row["arm"] in TIMING_ARMS]
    indexed = {
        (row["case"], int(row["repeat"]), row["arm"]): row for row in timing
    }
    expected = len(cases) * repeats * len(TIMING_ARMS)
    if len(timing) != expected or len(indexed) != expected:
        raise ValueError("timing rows do not form the required case/repeat/arm product")

    def arm_summary(arm: str, bucket: Any | None = None) -> dict[str, Any]:
        selected = [
            row
            for row in rows
            if row["arm"] == arm and (bucket is None or row.get("bucket") == bucket)
        ]
        quality = [row for row in selected if int(row["repeat"]) == 0]
        return {
            "unique_case_count": len(quality),
            "timing_observation_count": len(selected),
            "accuracy": sum(bool(row["correct"]) for row in quality) / len(quality),
            "counterfactual_accuracy": sum(
                bool(row["counterfactual_correct"]) for row in quality
            )
            / len(quality),
            "all_finite_logits": all(bool(row["finite_logits"]) for row in selected),
            "median_total_first_logit_ms": statistics.median(
                float(row["total_first_logit_ms"]) for row in selected
            ),
        }

    def paired(candidate: str, baseline: str, bucket: Any | None = None) -> dict[str, Any]:
        deltas = []
        for case in cases:
            if bucket is not None and case.get("bucket") != bucket:
                continue
            for repeat in range(repeats):
                current = indexed[(case["id"], repeat, candidate)]
                reference = indexed[(case["id"], repeat, baseline)]
                candidate_ms = float(current["total_first_logit_ms"])
                baseline_ms = float(reference["total_first_logit_ms"])
                deltas.append(
                    {
                        "delta_ms": candidate_ms - baseline_ms,
                        "percent_saved": 100.0 * (1.0 - candidate_ms / baseline_ms),
                    }
                )
        return {
            "pair_count": len(deltas),
            "median_delta_ms": statistics.median(row["delta_ms"] for row in deltas),
            "p95_delta_ms": _percentile([row["delta_ms"] for row in deltas], 0.95),
            "median_percent_saved": statistics.median(
                row["percent_saved"] for row in deltas
            ),
        }

    parity = []
    for case in cases:
        for repeat in range(repeats):
            dense = indexed[(case["id"], repeat, "dense")]
            sparse = indexed[(case["id"], repeat, "sparse")]
            parity.append(
                dense["generated_tokens"] == sparse["generated_tokens"]
                and dense["terminated"] == sparse["terminated"]
            )
    buckets = sorted({int(case["bucket"]) for case in cases})
    arms = (*TIMING_ARMS,)
    if any(row["arm"] in SPARSE_CONTROLS for row in rows):
        arms += SPARSE_CONTROLS
    return {
        "selection": None,
        "case_count": len(cases),
        "repeats": repeats,
        "arms": {arm: arm_summary(arm) for arm in arms},
        "paired": {
            "dense_vs_native": paired("dense", "native"),
            "sparse_vs_native": paired("sparse", "native"),
            "sparse_vs_dense": paired("sparse", "dense"),
        },
        "per_bucket": {
            str(bucket): {
                "arms": {arm: arm_summary(arm, bucket) for arm in arms},
                "paired": {
                    "dense_vs_native": paired("dense", "native", bucket),
                    "sparse_vs_native": paired("sparse", "native", bucket),
                    "sparse_vs_dense": paired("sparse", "dense", bucket),
                },
            }
            for bucket in buckets
        },
        "gates": {
            "dense_sparse_generated_token_eos_exact": all(parity),
            "all_timing_logits_finite": all(
                bool(row["finite_logits"]) for row in timing
            ),
        },
    }


def run_paired_rows(
    dense: Any,
    sparse: Any,
    cases: Sequence[dict[str, Any]],
    output_path: Path,
    *,
    stage: str,
    checkpoint_sha256: str,
    repeats: int,
    include_controls: bool,
    progress: Callable[[int, int], None] | None = None,
    allow_unchanged_counterfactual: bool = False,
) -> dict[str, Any]:
    if not cases or repeats <= 0:
        raise ValueError("paired sparse experiment requires cases and positive repeats")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    with output_path.open("x") as stream:
        for case_index, case in enumerate(cases):
            for repeat in range(repeats):
                for order_index, arm in enumerate(_rotated_order(repeat, case_index)):
                    runtime, evaluator_arm = _runtime_and_evaluator_arm(
                        dense, sparse, arm
                    )
                    row = evaluate_one(
                        runtime,
                        case,
                        evaluator_arm,
                        max_new_tokens=8,
                        instrument=False,
                    )
                    _annotate_row(
                        row,
                        experiment_arm=arm,
                        stage=stage,
                        checkpoint_sha256=checkpoint_sha256,
                        repeat=repeat,
                        order_index=order_index,
                        measurement="outer_boundary_cold_source_first_logit",
                    )
                    rows.append(row)
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
            if include_controls:
                control_options: dict[str, Any] = {}
                if allow_unchanged_counterfactual:
                    control_options["allow_unchanged_counterfactual"] = True
                for control_index, arm in enumerate(SPARSE_CONTROLS):
                    runtime, evaluator_arm = _runtime_and_evaluator_arm(
                        dense, sparse, arm
                    )
                    row = evaluate_one(
                        runtime,
                        case,
                        evaluator_arm,
                        max_new_tokens=8,
                        instrument=True,
                        **control_options,
                    )
                    _annotate_row(
                        row,
                        experiment_arm=arm,
                        stage=stage,
                        checkpoint_sha256=checkpoint_sha256,
                        repeat=0,
                        order_index=len(TIMING_ARMS) + control_index,
                        measurement="quality_control_instrumented",
                    )
                    rows.append(row)
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
            if progress is not None:
                progress(case_index + 1, len(cases))
    return _summarize_rows(
        rows, cases, repeats=repeats, include_controls=include_controls
    )


def run_stage_diagnostics(
    dense: Any,
    sparse: Any,
    cases: Sequence[dict[str, Any]],
    output_path: Path,
    *,
    checkpoint_sha256: str,
) -> dict[str, Any]:
    by_bucket: dict[str, dict[str, Any]] = {}
    for case in cases:
        by_bucket.setdefault(str(case.get("bucket")), case)
    selected = [by_bucket[key] for key in sorted(by_bucket, key=int)]
    rows = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x") as stream:
        for case in selected:
            for variant, runtime in (("dense", dense), ("sparse", sparse)):
                row = evaluate_one(
                    runtime, case, "mapped", max_new_tokens=8, instrument=True
                )
                _annotate_row(
                    row,
                    experiment_arm=variant,
                    stage="development_diagnostics",
                    checkpoint_sha256=checkpoint_sha256,
                    repeat=0,
                    order_index=0,
                    measurement="synchronized_stage_diagnostic_not_benchmark",
                )
                rows.append(row)
                stream.write(json.dumps(row, sort_keys=True) + "\n")
                stream.flush()
    stage_names = sorted(
        {
            name
            for row in rows
            for name in (row.get("stage_ms") or {}).keys()
        }
    )
    return {
        "case_count": len(selected),
        "row_count": len(rows),
        "timing_warning": "Synchronized stage diagnostics are excluded from paired benchmark rows.",
        "median_stage_ms": {
            variant: {
                name: statistics.median(
                    row["stage_ms"][name]
                    for row in rows
                    if row["arm"] == variant and name in (row.get("stage_ms") or {})
                )
                for name in stage_names
                if any(
                    row["arm"] == variant and name in (row.get("stage_ms") or {})
                    for row in rows
                )
            }
            for variant in ("dense", "sparse")
        },
    }


def _peak_memory(base: Any) -> dict[str, dict[str, int]]:
    result = {}
    for device in base.participating_cuda_devices():
        key = str(device)
        result[key] = {
            "max_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "max_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            "allocated_after_bytes": int(torch.cuda.memory_allocated(device)),
            "reserved_after_bytes": int(torch.cuda.memory_reserved(device)),
        }
    return result


def _memory_preflight_arm(
    base: Any, runtime: Any, case: dict[str, Any], arm: str
) -> dict[str, Any]:
    base.sync()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        for device in base.participating_cuda_devices():
            torch.cuda.reset_peak_memory_stats(device)
    row = evaluate_one(runtime, case, arm, max_new_tokens=8, instrument=False)
    base.sync()
    memory = _peak_memory(base)
    signature = {
        "generated_tokens": row["generated_tokens"],
        "terminated": row["terminated"],
        "correct": row["correct"],
        "finite_logits": row["finite_logits"],
        "total_first_logit_ms_descriptive": row["total_first_logit_ms"],
    }
    del row
    gc.collect()
    return {"quality": signature, "peak_memory": memory}


def _difference(
    current: Sequence[torch.Tensor], reference: Sequence[torch.Tensor]
) -> dict[str, Any]:
    if len(current) != len(reference):
        raise ValueError("numerical comparison tensor counts differ")
    maximum = 0.0
    total = 0.0
    count = 0
    finite = True
    for actual, expected in zip(current, reference, strict=True):
        actual_cpu = actual.detach().cpu().float()
        expected_cpu = expected.detach().cpu().float()
        if actual_cpu.shape != expected_cpu.shape:
            raise ValueError("numerical comparison tensor shapes differ")
        delta = (actual_cpu - expected_cpu).abs()
        finite = finite and bool(torch.isfinite(actual_cpu).all()) and bool(
            torch.isfinite(expected_cpu).all()
        )
        maximum = max(maximum, float(delta.max()))
        total += float(delta.sum())
        count += delta.numel()
    return {
        "tensor_count": len(current),
        "element_count": count,
        "max_abs_diff": maximum,
        "mean_abs_diff": total / count,
        "all_finite": finite,
    }


@torch.no_grad()
def run_preflight(
    base: Any,
    dense_runtime: OptimizedSerialRuntime,
    sparse_runtime: OptimizedSerialRuntime,
    dense: Any,
    sparse: Any,
    case: dict[str, Any],
) -> dict[str, Any]:
    memory = {
        "native": _memory_preflight_arm(base, dense, case, "native"),
        "dense": _memory_preflight_arm(base, dense, case, "mapped"),
        "sparse": _memory_preflight_arm(base, sparse, case, "mapped"),
    }

    # Snapshot the dense reference to CPU one stage at a time.  Keeping both
    # 8K request graphs resident would turn a numerical check into an
    # artificial double-request GPU peak.
    dense_capture = dense_runtime.capture_source(case["prefix"], instrument=True)
    dense_stage_ms = dict(dense_capture.stage_ms or {})
    dense_features = tuple(tensor.detach().cpu() for tensor in dense_capture.features)
    dense_prediction = dense_runtime.predict_content(dense_capture.features)
    dense_predictions = tuple(tensor.detach().cpu() for tensor in dense_prediction)
    del dense_capture
    dense_cache = dense_runtime.build_cache_from_prediction(dense_prediction)
    dense_cache_tensors = tuple(
        tensor.detach().cpu() for layer in pairs(dense_cache) for tensor in layer
    )
    del dense_prediction
    ids = base.target_ids(case["suffix"])
    dense_output = base.target(
        input_ids=ids,
        past_key_values=dense_cache,
        use_cache=True,
        logits_to_keep=1,
    )
    base.sync()
    dense_logits = (dense_output.logits.detach().cpu(),)
    del dense_output, dense_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sparse_capture = sparse_runtime.capture_source(case["prefix"], instrument=True)
    sparse_stage_ms = dict(sparse_capture.stage_ms or {})
    aligned_difference = _difference(
        tuple(sparse_capture.features), dense_features
    )
    sparse_prediction = sparse_runtime.predict_content(sparse_capture.features)
    del sparse_capture
    prediction_difference = _difference(
        tuple(sparse_prediction), dense_predictions
    )
    sparse_cache = sparse_runtime.build_cache_from_prediction(sparse_prediction)
    del sparse_prediction
    sparse_cache_tensors = tuple(
        tensor for layer in pairs(sparse_cache) for tensor in layer
    )
    cache_difference = _difference(sparse_cache_tensors, dense_cache_tensors)
    sparse_output = base.target(
        input_ids=ids,
        past_key_values=sparse_cache,
        use_cache=True,
        logits_to_keep=1,
    )
    base.sync()
    logit_difference = _difference((sparse_output.logits,), dense_logits)
    del sparse_output, sparse_cache, sparse_cache_tensors
    del dense_features, dense_predictions, dense_cache_tensors, dense_logits
    gc.collect()
    dense_row = evaluate_one(dense, case, "mapped", max_new_tokens=8, instrument=False)
    sparse_row = evaluate_one(
        sparse, case, "mapped", max_new_tokens=8, instrument=False
    )
    behavior_exact = (
        dense_row["generated_tokens"] == sparse_row["generated_tokens"]
        and dense_row["terminated"] == sparse_row["terminated"]
    )
    finite = all(
        section["all_finite"]
        for section in (
            aligned_difference,
            prediction_difference,
            cache_difference,
            logit_difference,
        )
    ) and bool(dense_row["finite_logits"] and sparse_row["finite_logits"])
    return {
        "case": case["id"],
        "bucket": case.get("bucket"),
        "memory": memory,
        "numerical": {
            "aligned_features": aligned_difference,
            "prediction": prediction_difference,
            "cache": cache_difference,
            "first_logits": logit_difference,
        },
        "diagnostic_stage_ms": {
            "dense": dense_stage_ms,
            "sparse": sparse_stage_ms,
        },
        "behavior": {
            "dense_generated_tokens": dense_row["generated_tokens"],
            "dense_terminated": dense_row["terminated"],
            "sparse_generated_tokens": sparse_row["generated_tokens"],
            "sparse_terminated": sparse_row["terminated"],
            "exact": behavior_exact,
        },
        "gates": {
            "all_finite": finite,
            "dense_sparse_generated_token_eos_exact": behavior_exact,
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--original-manifest", required=True, type=Path)
    parser.add_argument("--prior-final-cases", required=True, type=Path)
    parser.add_argument("--final-cases", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-step", type=int, default=256)
    parser.add_argument("--dev-count", type=int, default=2)
    parser.add_argument("--final-count", type=int, default=64)
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--source-revision", default=SOURCE_REVISION)
    parser.add_argument("--target-revision", default=QWEN14_REVISION)
    parser.add_argument("--skip-revision-path-check", action="store_true")
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--mapper-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--target-first-gpu-layers", type=int, default=0)
    parser.add_argument("--layer-chunk-size", type=int, default=0)
    parser.set_defaults(attention="sdpa", target_dtype="bfloat16")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if (args.dev_count, args.final_count, args.timing_repeats) != (2, 64, 3):
        raise ValueError("the frozen protocol requires dev-count=2, final-count=64, repeats=3")
    dense_variant, sparse_variant = _variant_names(args.layer_chunk_size)
    args.output.mkdir(parents=True, exist_ok=False)
    dense_runtime: OptimizedSerialRuntime | None = None
    sparse_runtime: OptimizedSerialRuntime | None = None
    try:
        if not args.skip_revision_path_check:
            _check_revision_path(args.source, args.source_revision, "source")
            _check_revision_path(args.target, args.target_revision, "target")
        protocol = load_original_protocol(args.original_manifest)
        checkpoint, checkpoint_sha = validate_checkpoint(
            args.checkpoint, protocol, expected_step=args.expected_step
        )
        validate_requested_runtime(args, protocol, checkpoint)
        final_all = _load_list(args.final_cases)
        prior_final = _load_list(args.prior_final_cases)
        if len(final_all) != args.final_count * len(LENGTHS):
            raise ValueError("fresh final input must contain exactly 256 cases")
        validate_disjoint_final_cases(final_all, protocol)
        validate_additional_final_exclusion(final_all, prior_final)
        final_cases = select_cases_per_bucket(final_all, args.final_count)
        counts = defaultdict(int)
        for case in final_cases:
            counts[int(case["bucket"])] += 1
        if tuple(sorted(counts)) != LENGTHS or any(
            counts[length] != args.final_count for length in LENGTHS
        ):
            raise ValueError("fresh final must contain 64 cases at each fixed length")
        source_fp, target_fp, renderer_fp = _fingerprints(args.source, args.target)
        variant_configs = _variant_configs(args.layer_chunk_size)
        source_files = tuple(
            Path(__file__).with_name(name)
            for name in (
                "cross_family_sparse_experiment.py",
                "cross_family_optimized.py",
                "cross_family_multigpu.py",
                "cross_family_alignment_fast.py",
                "cross_family_preprocessing.py",
                "cross_family_scale_eval.py",
                "cross_family_speed_experiments.py",
            )
        )
        config = {
            "schema_version": SCHEMA_VERSION,
            "arguments": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_step": checkpoint["step"],
            "original_protocol_sha256": protocol["artifact_sha256"],
            "prior_final_sha256": _sha256(args.prior_final_cases),
            "final_cases_sha256": _sha256(args.final_cases),
            "source_code_sha256": {
                path.name: _sha256(path) for path in source_files
            },
            "host": host_metadata(),
            "fingerprints": {
                "source_config": source_fp,
                "target_config": target_fp,
                "renderer": renderer_fp,
            },
            "lengths": list(LENGTHS),
            "timing_arms": list(TIMING_ARMS),
            "sparse_controls": list(SPARSE_CONTROLS),
            "variants": {
                "dense": {
                    "name": dense_variant,
                    "config": variant_configs["dense"],
                },
                "sparse": {
                    "name": sparse_variant,
                    "config": variant_configs["sparse"],
                },
            },
            "selection": None,
            "precision": "bfloat16 folded mapper and BF16 SDPA receiver",
            "cold_request_contract": "source KV and preprocessing metadata are rebuilt for every invocation",
        }
        _write_json_exclusive(args.output / "config.json", config)
        _write_json_exclusive(
            args.output / "final" / "manifest.json",
            {
                "input": str(args.final_cases),
                "input_sha256": _sha256(args.final_cases),
                "prior_final_input": str(args.prior_final_cases),
                "prior_final_sha256": _sha256(args.prior_final_cases),
                "selected_ids": [case["id"] for case in final_cases],
                "checkpoint_sha256": checkpoint_sha,
                "selection": None,
            },
        )
        base = _load_runtime(args, checkpoint)
        del checkpoint
        dense_runtime = OptimizedSerialRuntime(
            base,
            SERIAL_VARIANTS[dense_variant],
            source_fingerprint=source_fp,
            target_fingerprint=target_fp,
            renderer_version=renderer_fp,
        )
        sparse_runtime = OptimizedSerialRuntime(
            base,
            SERIAL_VARIANTS[sparse_variant],
            source_fingerprint=source_fp,
            target_fingerprint=target_fp,
            renderer_version=renderer_fp,
        )
        dense = _EvaluationAdapter(dense_runtime)
        sparse = _EvaluationAdapter(sparse_runtime)

        dev_base = build_length_diagnostics(
            protocol["splits"]["dev"],
            base.target_tokenizer,
            lengths=LENGTHS,
            count_per_length=args.dev_count,
        )
        dev_cases = expand_questions(dev_base)
        if len(dev_base) != 8 or len(dev_cases) != 64:
            raise AssertionError("development manifest must contain 2 bases x 4 lengths x 8 questions")
        _write_json_exclusive(args.output / "development" / "cases.json", dev_cases)
        preflight_case = next(
            case for case in dev_cases if int(case["bucket"]) == 8192
        )
        _write_progress(
            args.output / "progress.json", stage="preflight", completed=0, total=1
        )
        preflight = run_preflight(
            base, dense_runtime, sparse_runtime, dense, sparse, preflight_case
        )
        _write_json_exclusive(args.output / "preflight" / "summary.json", preflight)
        _write_progress(
            args.output / "progress.json", stage="preflight", completed=1, total=1
        )
        if not all(bool(value) for value in preflight["gates"].values()):
            raise RuntimeError("8K dense/sparse preflight gate failed")

        diagnostics = run_stage_diagnostics(
            dense,
            sparse,
            dev_cases,
            args.output / "development" / "diagnostics.jsonl",
            checkpoint_sha256=checkpoint_sha,
        )
        _write_json_exclusive(
            args.output / "development" / "diagnostics-summary.json", diagnostics
        )
        development = run_paired_rows(
            dense,
            sparse,
            dev_cases,
            args.output / "development" / "rows.jsonl",
            stage="development",
            checkpoint_sha256=checkpoint_sha,
            repeats=args.timing_repeats,
            include_controls=False,
            progress=lambda completed, total: _write_progress(
                args.output / "progress.json",
                stage="development",
                completed=completed,
                total=total,
            ),
        )
        _write_json_exclusive(
            args.output / "development" / "summary.json", development
        )
        if not all(bool(value) for value in development["gates"].values()):
            raise RuntimeError("development dense/sparse exact-behavior or finite gate failed")

        final = run_paired_rows(
            dense,
            sparse,
            final_cases,
            args.output / "final" / "rows.jsonl",
            stage="fresh_final",
            checkpoint_sha256=checkpoint_sha,
            repeats=args.timing_repeats,
            include_controls=True,
            progress=lambda completed, total: _write_progress(
                args.output / "progress.json",
                stage="fresh_final",
                completed=completed,
                total=total,
            ),
        )
        _write_json_exclusive(args.output / "final" / "summary.json", final)
        _write_json_exclusive(
            args.output / "DONE.json",
            {
                "time": time.time(),
                "checkpoint_sha256": checkpoint_sha,
                "selection": None,
                "development_gates": development["gates"],
                "final_gates": final["gates"],
                "artifact_sha256": {
                    "config": _sha256(args.output / "config.json"),
                    "development_summary": _sha256(
                        args.output / "development" / "summary.json"
                    ),
                    "final_rows": _sha256(args.output / "final" / "rows.jsonl"),
                    "final_summary": _sha256(
                        args.output / "final" / "summary.json"
                    ),
                },
            },
        )
        return 0
    except BaseException as exc:
        _write_json_exclusive(
            args.output / "FAILED.json",
            {
                "time": time.time(),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise
    finally:
        if dense_runtime is not None:
            dense_runtime.close()
        if sparse_runtime is not None:
            sparse_runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
