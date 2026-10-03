"""Standalone grouped-layer pipeline experiment for the frozen 14B mapper."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from .cross_family_layer_pipeline import CrossFamilyLayerPipeline
from .cross_family_scale_data import expand_questions
from .cross_family_speed_experiments import (
    QWEN14_REVISION,
    SOURCE_REVISION,
    _check_revision_path,
    _load_runtime,
    _sha256,
    _write_json_exclusive,
    host_metadata,
    load_original_protocol,
    select_cases_per_bucket,
    validate_checkpoint,
    validate_disjoint_final_cases,
)


SCHEMA_VERSION = "cross-family-layer-pipeline-experiment/v1"
DEV_METHODS = (
    "native",
    "original_serial",
    "serial_tf32",
    "manual_sync",
    "group2_fp32",
    "group8_fp32",
    "group2_tf32",
    "group8_tf32",
)
PIPELINE_CANDIDATES = (
    "group2_fp32",
    "group8_fp32",
    "group2_tf32",
    "group8_tf32",
)
FINAL_ARMS = (
    "native",
    "original_serial",
    "serial_tf32",
    "mapped",
    "wrong_source",
    "source_zero",
)


def _append_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, default=str) + "\n")
            stream.flush()


def _normalized(value: str) -> str:
    return value.casefold().strip().strip(". !\n")


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("percentile requires values")
    return ordered[round((len(ordered) - 1) * fraction)]


def _longest_prefix_case(
    cases: Sequence[dict[str, Any]], tokenizer: Any
) -> dict[str, Any]:
    if not cases:
        raise ValueError("longest-prefix selection requires cases")
    return max(
        cases,
        key=lambda case: len(
            tokenizer.encode(case["prefix"], add_special_tokens=False)
        ),
    )


def _native_first_forward(runtime: Any, prefix: str, suffix: str) -> Any:
    return runtime.target(
        input_ids=runtime.target_ids(prefix + suffix),
        use_cache=True,
        logits_to_keep=1,
    )


def _decode_output(
    runtime: Any, output: Any, *, max_new_tokens: int
) -> dict[str, Any]:
    eos = getattr(runtime.target.generation_config, "eos_token_id", None)
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) - {None}
    generated: list[int] = []
    terminated = False
    current = output
    for token_index in range(max_new_tokens):
        token = current.logits[:, -1].argmax(-1)
        token_id = int(token)
        if token_id in eos_ids:
            terminated = True
            break
        generated.append(token_id)
        if token_index + 1 < max_new_tokens:
            current = runtime.target(
                input_ids=token[:, None],
                past_key_values=current.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
    runtime.sync()
    return {
        "generated_tokens": generated,
        "terminated": terminated,
        "answer": runtime.target_tokenizer.decode(
            generated, skip_special_tokens=True
        ).strip(),
    }


def method_calls(
    runtime: Any,
    pipelines: dict[str, Any],
) -> dict[str, Callable[[str, str, bool], Any]]:
    return {
        "native": lambda prefix, suffix, source_zero: _native_first_forward(
            runtime, prefix, suffix
        ),
        "original_serial": lambda prefix, suffix, source_zero: pipelines[
            "group2_fp32"
        ].first_forward_hf(
            prefix, suffix, source_zero=source_zero, mapper_precision="fp32"
        ),
        "serial_tf32": lambda prefix, suffix, source_zero: pipelines[
            "group2_fp32"
        ].first_forward_hf(
            prefix, suffix, source_zero=source_zero, mapper_precision="tf32"
        ),
        "manual_sync": lambda prefix, suffix, source_zero: pipelines[
            "group2_fp32"
        ].first_forward_sync(prefix, suffix, source_zero=source_zero),
        **{
            name: (
                lambda prefix, suffix, source_zero, pipeline=pipeline: pipeline.first_forward(
                    prefix, suffix, source_zero=source_zero
                )
            )
            for name, pipeline in pipelines.items()
        },
    }


def _measure(
    runtime: Any,
    call: Callable[[str, str, bool], Any],
    prefix: str,
    suffix: str,
    *,
    source_zero: bool,
    max_new_tokens: int,
    release_completed: Callable[[], None] | None = None,
) -> tuple[dict[str, Any], torch.Tensor]:
    runtime.sync()
    if release_completed is not None:
        release_completed()
    started = time.perf_counter()
    output = call(prefix, suffix, source_zero)
    runtime.sync()
    first_forward_ms = (time.perf_counter() - started) * 1000.0
    logits = output.logits[:, -1].detach().float()
    decoded = _decode_output(
        runtime, output, max_new_tokens=max_new_tokens
    )
    completion_ms = (time.perf_counter() - started) * 1000.0
    if release_completed is not None:
        release_completed()
    logits = logits.cpu()
    return {
        "first_forward_ms": first_forward_ms,
        "completion_ms": completion_ms,
        "finite_logits": bool(torch.isfinite(logits).all()),
        **decoded,
    }, logits


def _release_completed_pipelines(pipelines: Sequence[Any]) -> None:
    """Retire completed buffers once per distinct pipeline instance."""

    seen: set[int] = set()
    for pipeline in pipelines:
        identity = id(pipeline)
        if identity in seen:
            continue
        seen.add(identity)
        pipeline.release_completed()


def run_development(
    runtime: Any,
    cases: Sequence[dict[str, Any]],
    output_path: Path,
    *,
    checkpoint_sha256: str,
    repeats: int,
    warmups: int,
    max_new_tokens: int,
) -> tuple[dict[str, Any], str]:
    if not cases or repeats <= 0 or warmups < 0:
        raise ValueError("development requires cases and valid repeat counts")
    pipelines = {
        f"group{group_size}_{precision}": CrossFamilyLayerPipeline(
            runtime, group_size=group_size, mapper_precision=precision
        )
        for precision in ("fp32", "tf32")
        for group_size in (2, 8)
    }
    calls = method_calls(runtime, pipelines)

    def release_completed() -> None:
        _release_completed_pipelines(tuple(pipelines.values()))

    for warmup in range(warmups):
        case = cases[warmup % len(cases)]
        for name in DEV_METHODS:
            calls[name](case["prefix"], case["suffix"], False)
            runtime.sync()
            release_completed()

    rows: list[dict[str, Any]] = []
    for repeat in range(repeats):
        for case_index, case in enumerate(cases):
            offset = (repeat + case_index) % len(DEV_METHODS)
            order = DEV_METHODS[offset:] + DEV_METHODS[:offset]
            observations: dict[str, tuple[dict[str, Any], torch.Tensor]] = {}
            for order_index, name in enumerate(order):
                measured, logits = _measure(
                    runtime,
                    calls[name],
                    case["prefix"],
                    case["suffix"],
                    source_zero=False,
                    max_new_tokens=max_new_tokens,
                    release_completed=release_completed,
                )
                measured.update(
                    schema_version=SCHEMA_VERSION,
                    stage="development",
                    method=name,
                    case=case["id"],
                    bucket=case.get("bucket"),
                    repeat=repeat,
                    order_index=order_index,
                    gold=case["answer"],
                    checkpoint_sha256=checkpoint_sha256,
                    execution_mode=(
                        pipelines[name].execution_mode
                        if name in pipelines
                        else "synchronous"
                    ),
                    mapper_precision=(
                        pipelines[name].mapper_precision
                        if name in pipelines
                        else ("tf32" if name == "serial_tf32" else "fp32")
                    ),
                )
                measured["correct"] = measured["terminated"] and _normalized(
                    measured["answer"]
                ) == _normalized(case["answer"])
                observations[name] = measured, logits
            reference_row, reference_logits = observations["original_serial"]
            for name in DEV_METHODS:
                row, logits = observations[name]
                matched_name = (
                    "serial_tf32"
                    if row["mapper_precision"] == "tf32"
                    else "original_serial"
                )
                matched_row, matched_logits = observations[matched_name]
                row["serial_token_exact"] = (
                    row["generated_tokens"] == reference_row["generated_tokens"]
                    and row["terminated"] == reference_row["terminated"]
                )
                row["serial_max_abs_logit_diff"] = float(
                    (logits - reference_logits).abs().max().item()
                )
                row["matched_serial_reference"] = matched_name
                row["matched_serial_token_exact"] = (
                    row["generated_tokens"] == matched_row["generated_tokens"]
                    and row["terminated"] == matched_row["terminated"]
                )
                row["matched_serial_max_abs_logit_diff"] = float(
                    (logits - matched_logits).abs().max().item()
                )
                rows.append(row)
    _append_rows(output_path, rows)
    by_method: dict[str, Any] = {}
    for name in DEV_METHODS:
        selected = [row for row in rows if row["method"] == name]
        by_method[name] = {
            "row_count": len(selected),
            "accuracy": sum(bool(row["correct"]) for row in selected) / len(selected),
            "median_first_forward_ms": statistics.median(
                row["first_forward_ms"] for row in selected
            ),
            "median_completion_ms": statistics.median(
                row["completion_ms"] for row in selected
            ),
            "serial_behavior_exact": all(
                bool(row["serial_token_exact"]) for row in selected
            ),
            "all_finite_logits": all(bool(row["finite_logits"]) for row in selected),
            "matched_serial_behavior_exact": all(
                bool(row["matched_serial_token_exact"]) for row in selected
            ),
            "max_abs_logit_diff": max(
                row["serial_max_abs_logit_diff"] for row in selected
            ),
            "matched_max_abs_logit_diff": max(
                row["matched_serial_max_abs_logit_diff"] for row in selected
            ),
        }
    indexed = {
        (row["case"], row["repeat"], row["method"]): row for row in rows
    }
    paired: dict[str, Any] = {}
    for name in ("serial_tf32", "manual_sync", *PIPELINE_CANDIDATES):
        references = ["native", "original_serial"]
        if name.endswith("_tf32"):
            references.append("serial_tf32")
        for reference in references:
            pairs = []
            for repeat in range(repeats):
                for case in cases:
                    candidate = indexed[(case["id"], repeat, name)]
                    baseline = indexed[(case["id"], repeat, reference)]
                    pairs.append(
                        {
                            "first_forward_delta_ms": candidate["first_forward_ms"]
                            - baseline["first_forward_ms"],
                            "completion_delta_ms": candidate["completion_ms"]
                            - baseline["completion_ms"],
                            "first_forward_percent_saved": 100.0
                            * (
                                1.0
                                - candidate["first_forward_ms"]
                                / baseline["first_forward_ms"]
                            ),
                        }
                    )
            key = f"{name}_vs_{reference}"
            paired[key] = {
                "pair_count": len(pairs),
                "median_first_forward_delta_ms": statistics.median(
                    pair["first_forward_delta_ms"] for pair in pairs
                ),
                "p95_first_forward_delta_ms": _percentile(
                    [pair["first_forward_delta_ms"] for pair in pairs], 0.95
                ),
                "median_completion_delta_ms": statistics.median(
                    pair["completion_delta_ms"] for pair in pairs
                ),
                "median_first_forward_percent_saved": statistics.median(
                    pair["first_forward_percent_saved"] for pair in pairs
                ),
            }
    candidates = [
        (by_method[name]["median_first_forward_ms"], name)
        for name in PIPELINE_CANDIDATES
        if by_method[name]["serial_behavior_exact"]
        and by_method[name]["all_finite_logits"]
        and math.isfinite(by_method[name]["max_abs_logit_diff"])
    ]
    if not candidates:
        raise RuntimeError("neither pipeline group preserved serial development behavior")
    selected = min(candidates)[1]
    summary = {
        "methods": by_method,
        "paired_whole_request": paired,
        "selection": {
            "selected": selected,
            "rule": (
                "lowest median whole-boundary first-forward time among predeclared "
                "group2/group8 x FP32/TF32 candidates "
                "with exact generated-token and EOS parity to original_serial"
            ),
        },
        "rows_path": str(output_path),
    }
    return summary, selected


def run_final(
    runtime: Any,
    cases: Sequence[dict[str, Any]],
    output_path: Path,
    *,
    selected: str,
    checkpoint_sha256: str,
    max_new_tokens: int,
    repeats: int = 3,
) -> dict[str, Any]:
    if selected not in PIPELINE_CANDIDATES:
        raise ValueError("final selected pipeline is not a predeclared candidate")
    group_name, precision = selected.split("_", 1)
    pipeline = CrossFamilyLayerPipeline(
        runtime,
        group_size=int(group_name.removeprefix("group")),
        mapper_precision=precision,
    )
    calls = method_calls(runtime, {selected: pipeline, "group2_fp32": pipeline})

    def release_completed() -> None:
        _release_completed_pipelines((pipeline,))

    if not cases or repeats <= 0:
        raise ValueError("final evaluation requires cases and positive repeats")

    def annotate(
        measured: dict[str, Any],
        case: dict[str, Any],
        arm: str,
        repeat: int,
        order_index: int,
        gold: str,
    ) -> None:
        measured.update(
            schema_version=SCHEMA_VERSION,
            stage="fresh_final",
            arm=arm,
            repeat=repeat,
            order_index=order_index,
            selected_pipeline=selected,
            mapper_precision=(
                "tf32"
                if arm == "serial_tf32"
                else precision
                if arm in {"mapped", "wrong_source", "source_zero"}
                else "fp32"
            ),
            execution_mode=(
                pipeline.execution_mode if arm in {"mapped", "wrong_source", "source_zero"}
                else "synchronous"
            ),
            case=case["id"],
            bucket=case.get("bucket"),
            gold=gold,
            checkpoint_sha256=checkpoint_sha256,
        )
        measured["correct"] = measured["terminated"] and _normalized(
            measured["answer"]
        ) == _normalized(gold)

    rows: list[dict[str, Any]] = []
    core = ("native", "original_serial", "serial_tf32", "mapped")
    matched_serial_arm = "serial_tf32" if precision == "tf32" else "original_serial"
    for case_index, case in enumerate(cases):
        for repeat in range(repeats):
            offset = (repeat + case_index) % len(core)
            order = core[offset:] + core[:offset]
            observations: dict[str, tuple[dict[str, Any], torch.Tensor]] = {}
            for order_index, arm in enumerate(order):
                call_name = arm if arm != "mapped" else selected
                measured, logits = _measure(
                    runtime,
                    calls[call_name],
                    case["prefix"],
                    case["suffix"],
                    source_zero=False,
                    max_new_tokens=max_new_tokens,
                    release_completed=release_completed,
                )
                annotate(
                    measured,
                    case,
                    arm,
                    repeat,
                    order_index,
                    case["answer"],
                )
                observations[arm] = measured, logits
            serial_row, serial_logits = observations["original_serial"]
            matched_row, matched_logits = observations[matched_serial_arm]
            for arm in core:
                row, logits = observations[arm]
                row["serial_token_exact"] = (
                    row["generated_tokens"] == serial_row["generated_tokens"]
                    and row["terminated"] == serial_row["terminated"]
                )
                row["serial_max_abs_logit_diff"] = float(
                    (logits - serial_logits).abs().max().item()
                )
                row["matched_serial_reference"] = matched_serial_arm
                row["matched_serial_token_exact"] = (
                    row["generated_tokens"] == matched_row["generated_tokens"]
                    and row["terminated"] == matched_row["terminated"]
                )
                row["matched_serial_max_abs_logit_diff"] = float(
                    (logits - matched_logits).abs().max().item()
                )
                rows.append(row)
        for control_index, (arm, prefix, source_zero, gold) in enumerate(
            (
                ("wrong_source", case["wrong_prefix"], False, case["wrong_answer"]),
                ("source_zero", case["prefix"], True, case["answer"]),
            )
        ):
            measured, _ = _measure(
                runtime,
                calls[selected],
                prefix,
                case["suffix"],
                source_zero=source_zero,
                max_new_tokens=max_new_tokens,
                release_completed=release_completed,
            )
            annotate(measured, case, arm, 0, len(core) + control_index, gold)
            measured["serial_token_exact"] = None
            measured["serial_max_abs_logit_diff"] = None
            measured["matched_serial_reference"] = matched_serial_arm
            measured["matched_serial_token_exact"] = None
            measured["matched_serial_max_abs_logit_diff"] = None
            rows.append(measured)
    _append_rows(output_path, rows)

    indexed = {
        (row["case"], row["repeat"], row["arm"]): row
        for row in rows
        if row["arm"] in core
    }

    def paired(reference: str) -> dict[str, Any]:
        pairs = []
        for case in cases:
            for repeat in range(repeats):
                mapped = indexed[(case["id"], repeat, "mapped")]
                baseline = indexed[(case["id"], repeat, reference)]
                pairs.append(
                    {
                        "first_forward_delta_ms": mapped["first_forward_ms"]
                        - baseline["first_forward_ms"],
                        "completion_delta_ms": mapped["completion_ms"]
                        - baseline["completion_ms"],
                    }
                )
        return {
            "pair_count": len(pairs),
            "median_first_forward_delta_ms": statistics.median(
                pair["first_forward_delta_ms"] for pair in pairs
            ),
            "p95_first_forward_delta_ms": _percentile(
                [pair["first_forward_delta_ms"] for pair in pairs], 0.95
            ),
            "median_completion_delta_ms": statistics.median(
                pair["completion_delta_ms"] for pair in pairs
            ),
        }

    quality_rows = [row for row in rows if row["repeat"] == 0]

    def arm_summary(arm: str, bucket: Any | None = None) -> dict[str, Any]:
        quality = [
            row
            for row in quality_rows
            if row["arm"] == arm and (bucket is None or row["bucket"] == bucket)
        ]
        timing = [
            row
            for row in rows
            if row["arm"] == arm and (bucket is None or row["bucket"] == bucket)
        ]
        return {
            "unique_case_count": len(quality),
            "timing_observation_count": len(timing),
            "accuracy": sum(bool(row["correct"]) for row in quality) / len(quality),
            "all_finite_logits": all(bool(row["finite_logits"]) for row in timing),
            "median_first_forward_ms": statistics.median(
                row["first_forward_ms"] for row in timing
            ),
            "median_completion_ms": statistics.median(
                row["completion_ms"] for row in timing
            ),
        }

    buckets = sorted({case.get("bucket") for case in cases}, key=str)
    per_bucket = {}
    for bucket in buckets:
        mapped_rows = [
            row for row in rows if row["bucket"] == bucket and row["arm"] == "mapped"
        ]
        per_bucket[str(bucket)] = {
            "arms": {arm: arm_summary(arm, bucket) for arm in FINAL_ARMS},
            "quality_gates": {
                "mapped_serial_behavior_exact": all(
                    bool(row["serial_token_exact"]) for row in mapped_rows
                ),
                "mapped_matched_serial_behavior_exact": all(
                    bool(row["matched_serial_token_exact"]) for row in mapped_rows
                ),
                "mapped_all_finite_logits": all(
                    bool(row["finite_logits"]) for row in mapped_rows
                ),
                "mapped_logit_differences_finite": all(
                    math.isfinite(float(row["serial_max_abs_logit_diff"]))
                    for row in mapped_rows
                ),
                "mapped_matched_logit_differences_finite": all(
                    math.isfinite(float(row["matched_serial_max_abs_logit_diff"]))
                    for row in mapped_rows
                ),
            },
        }

    return {
        "selected_pipeline": selected,
        "mapper_precision": precision,
        "execution_mode": pipeline.execution_mode,
        "rows_path": str(output_path),
        "repeats": repeats,
        "arms": {arm: arm_summary(arm) for arm in FINAL_ARMS},
        "paired_mapped_vs_native": paired("native"),
        "paired_mapped_vs_original_serial": paired("original_serial"),
        "paired_mapped_vs_serial_tf32": paired("serial_tf32"),
        "paired_mapped_vs_matched_serial": paired(matched_serial_arm),
        "per_bucket": per_bucket,
    }


def _merged(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def _intersection_us(
    left: Sequence[tuple[float, float]], right: Sequence[tuple[float, float]]
) -> float:
    a, b = _merged(left), _merged(right)
    total = 0.0
    i = j = 0
    while i < len(a) and j < len(b):
        total += max(0.0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _profile_case_metadata(
    runtime: Any,
    pipeline: Any,
    case: dict[str, Any],
) -> dict[str, Any]:
    return {
        "case_id": case["id"],
        "bucket": case.get("bucket"),
        "source_prefix_tokens": len(
            runtime.source_tokenizer.encode(case["prefix"], add_special_tokens=False)
        ),
        "target_prefix_tokens": len(
            runtime.target_tokenizer.encode(case["prefix"], add_special_tokens=False)
        ),
        "question_tokens": len(
            runtime.target_tokenizer.encode(case["suffix"], add_special_tokens=False)
        ),
        "group_size": pipeline.group_size,
        "mapper_precision": pipeline.mapper_precision,
    }


def profile_overlap(
    runtime: Any,
    pipeline: Any,
    case: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=False)
    pipeline.first_forward(case["prefix"], case["suffix"])
    runtime.sync()
    pipeline.release_completed()
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities, record_shapes=False) as profiler:
        pipeline.first_forward(case["prefix"], case["suffix"])
        runtime.sync()
    pipeline.release_completed()
    trace = output_dir / "trace.json"
    profiler.export_chrome_trace(str(trace))
    device_intervals: dict[int, list[tuple[float, float]]] = {}
    for event in profiler.events() or ():
        if getattr(event.device_type, "name", "") != "CUDA":
            continue
        time_range = getattr(event, "time_range", None)
        device_index = int(getattr(event, "device_index", -1))
        if time_range is None or device_index < 0:
            continue
        device_intervals.setdefault(device_index, []).append(
            (float(time_range.start), float(time_range.end))
        )
    source_index = int(runtime.source_device.index or 0)
    target_index = int(runtime.target_input_device.index or 0)
    overlap_us = _intersection_us(
        device_intervals.get(source_index, ()),
        device_intervals.get(target_index, ()),
    )
    result = {
        **_profile_case_metadata(runtime, pipeline, case),
        "execution_mode": pipeline.execution_mode,
        "trace": str(trace),
        "source_device": str(runtime.source_device),
        "target_device": str(runtime.target_input_device),
        "cuda_event_counts": {
            str(device): len(intervals) for device, intervals in device_intervals.items()
        },
        "cross_device_kernel_overlap_us": overlap_us,
        "overlap_observed": overlap_us > 0.0,
        "interpretation": (
            "overlap_observed is derived from intersecting CUDA activity intervals "
            "on source and receiver devices, not from stream names"
        ),
    }
    _write_json_exclusive(output_dir / "summary.json", result)
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--original-manifest", required=True, type=Path)
    parser.add_argument("--final-cases", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stage", choices=("dev", "final", "all"), default="all")
    parser.add_argument("--selected-pipeline", choices=PIPELINE_CANDIDATES)
    parser.add_argument("--expected-step", type=int, default=256)
    parser.add_argument("--source-revision", default=SOURCE_REVISION)
    parser.add_argument("--target-revision", default=QWEN14_REVISION)
    parser.add_argument("--skip-revision-path-check", action="store_true")
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--mapper-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--attention", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument(
        "--target-dtype", choices=("bfloat16", "float32"), default="bfloat16"
    )
    parser.add_argument("--dev-count", type=int, default=2)
    parser.add_argument("--final-count", type=int, default=64)
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        if not args.skip_revision_path_check:
            _check_revision_path(args.source, args.source_revision, "source")
            _check_revision_path(args.target, args.target_revision, "target")
        protocol = load_original_protocol(args.original_manifest)
        checkpoint, checkpoint_sha = validate_checkpoint(
            args.checkpoint, protocol, expected_step=args.expected_step
        )
        final_all = json.loads(args.final_cases.read_text())
        if not isinstance(final_all, list):
            raise ValueError("final cases must be a JSON list")
        validate_disjoint_final_cases(final_all, protocol)
        _write_json_exclusive(
            args.output / "config.json",
            {
                "schema_version": SCHEMA_VERSION,
                "arguments": {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                },
                "checkpoint_sha256": checkpoint_sha,
                "host": host_metadata(),
                "protocol_artifact_sha256": protocol["artifact_sha256"],
                "final_cases_sha256": _sha256(args.final_cases),
            },
        )
        runtime = _load_runtime(args, checkpoint)
        del checkpoint
        actual_mode = CrossFamilyLayerPipeline(runtime, group_size=2).execution_mode
        if actual_mode != "cuda_async":
            raise RuntimeError(
                "pipeline experiment requires distinct source and receiver CUDA devices; "
                f"resolved execution mode is {actual_mode!r}"
            )
        selected = args.selected_pipeline
        if args.stage in {"dev", "all"}:
            dev_base = select_cases_per_bucket(
                protocol["splits"]["dev"], args.dev_count
            )
            dev_cases = expand_questions(dev_base)
            dev_summary, selected = run_development(
                runtime,
                dev_cases,
                args.output / "development" / "rows.jsonl",
                checkpoint_sha256=checkpoint_sha,
                repeats=args.timing_repeats,
                warmups=args.warmups,
                max_new_tokens=args.max_new_tokens,
            )
            _write_json_exclusive(
                args.output / "development" / "summary.json", dev_summary
            )
            assert selected is not None
            profile_overlap(
                runtime,
                CrossFamilyLayerPipeline(
                    runtime,
                    group_size=int(selected.split("_", 1)[0].removeprefix("group")),
                    mapper_precision=selected.split("_", 1)[1],
                ),
                _longest_prefix_case(dev_cases, runtime.target_tokenizer),
                args.output / "development" / "profile" / selected,
            )
            _write_json_exclusive(
                args.output / "selection.json",
                {
                    **dev_summary["selection"],
                    "checkpoint_sha256": checkpoint_sha,
                    "final_cases_sha256": _sha256(args.final_cases),
                },
            )
        if args.stage in {"final", "all"}:
            if selected is None:
                raise ValueError("final-only stage requires --selected-pipeline")
            final_cases = select_cases_per_bucket(final_all, args.final_count)
            _write_json_exclusive(
                args.output / "final" / "manifest.json",
                {
                    "input": str(args.final_cases),
                    "input_sha256": _sha256(args.final_cases),
                    "selected_ids": [case["id"] for case in final_cases],
                    "selected_pipeline": selected,
                    "checkpoint_sha256": checkpoint_sha,
                },
            )
            final_summary = run_final(
                runtime,
                final_cases,
                args.output / "final" / "rows.jsonl",
                selected=selected,
                checkpoint_sha256=checkpoint_sha,
                max_new_tokens=args.max_new_tokens,
                repeats=args.timing_repeats,
            )
            _write_json_exclusive(
                args.output / "final" / "summary.json", final_summary
            )
        _write_json_exclusive(
            args.output / "DONE.json",
            {
                "time": time.time(),
                "selected_pipeline": selected,
                "checkpoint_sha256": checkpoint_sha,
                "stage": args.stage,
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


if __name__ == "__main__":
    raise SystemExit(main())
