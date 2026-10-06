"""Runtime core for the fixed Qwen3 -> Granite cache-error decomposition."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import signal
import stat
import sys
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, cast

CONFIG_SCHEMA = "qwen-granite-cache-error-decomposition-config/v1"
RESULT_SCHEMA = "qwen-granite-cache-error-decomposition-result/v1"
CPU_SCHEMA = "qwen-granite-cache-error-decomposition-cpu-validation/v1"
WORKER = "gh200"
SEED = 2026100222
TIMEOUT = 600
INNER_TIMEOUT = 480
OUTPUT_ROOT = "/home/ubuntu/model-mesh-20260926/qwen-granite-cache-error-decomposition-v1/attempt-v1"
ENDPOINTS = (
    "pure_kl_control_endpoint_03456",
    "direct_map_endpoint_03456",
)
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "reference_evaluation_driver",
    "accepted_evaluation",
    "proposal",
    "proposal_review",
    "resource_projection",
    "resource_projection_review",
    "code",
    "cuda",
    "lock",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "flags",
}
ACCEPTED_EVALUATION_KEYS = {
    "config",
    "acceptance",
    "physical_closure",
    "comparison",
    "comparison_review",
}
CODE_KEYS = {"driver", "launcher", "collector", "metrics"}
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
PROJECTION_REVIEW_SHA256 = (
    "21ed33494388e637b48daf8f6de1edcb7c4ed52a9eec3b3b5fd5919d16c5ed46"
)
PROJECTION_REVIEW_FILES = {
    "cache_error_metrics.py": "927114cdba9d407e70b21de80f9a76252570519f69a229be4533f68a862d48b1",
    "test_cache_error_metrics.py": "549d3630d75aa6fb23a06e7565dd5f8a7e4e730200cfa74e40145d8050f813a8",
    "project_resources.py": "e67a70c8d740da8a8b1eed8116dc3e6b4c252f9ffa3c489c24ad85bb11dd2313",
    "test_project_resources.py": "cfb5d9981b0e7220c3ec775b59ca31385cac1f39ebf0714bc4e4cb9103eb1f0f",
}


class CacheDecompositionError(RuntimeError):
    """Raised when the fixed diagnostic contract changes."""


def _read_regular(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise CacheDecompositionError(f"not a regular file: {path}")
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
    ) or len(raw) != after.st_size:
        raise CacheDecompositionError(f"file identity changed while reading: {path}")
    return raw


def _binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _bound_bytes(record: Mapping[str, Any], label: str) -> tuple[Path, bytes]:
    if set(record) != {"path", "bytes", "sha256"}:
        raise CacheDecompositionError(f"{label} binding shape changed")
    path = Path(record["path"])
    raw = _read_regular(path)
    if _binding(raw, path) != record:
        raise CacheDecompositionError(f"{label} binding changed")
    return path, raw


def _load_module(name: str, path: Path, raw: bytes) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise CacheDecompositionError(f"cannot import reviewed module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def _false(record: Mapping[str, Any], label: str) -> None:
    if any(record.get(key) is not False for key in FLAGS):
        raise CacheDecompositionError(f"{label} qualification flags changed")


def _same_content(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and set(left) == {"path", "bytes", "sha256"}
        and set(right) == {"path", "bytes", "sha256"}
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def _validate_projection_review_files(
    files: Any, metrics_binding: Mapping[str, Any]
) -> None:
    if not isinstance(files, Mapping) or set(files) != set(PROJECTION_REVIEW_FILES):
        raise CacheDecompositionError("resource projection review files changed")
    for label, binding in files.items():
        if (
            not isinstance(binding, Mapping)
            or set(binding) != {"path", "bytes", "sha256"}
            or binding["sha256"] != PROJECTION_REVIEW_FILES[label]
        ):
            raise CacheDecompositionError(
                f"resource projection review file {label} changed"
            )
    if not _same_content(files["cache_error_metrics.py"], metrics_binding):
        raise CacheDecompositionError("reviewed metrics module changed")


def _stat_identity(path: Path) -> dict[str, Any]:
    item = path.lstat()
    if path.is_symlink() or not stat.S_ISREG(item.st_mode):
        raise CacheDecompositionError(f"tensor stat path is not regular: {path}")
    return {
        "path": str(path),
        "bytes": item.st_size,
        "device": item.st_dev,
        "inode": item.st_ino,
        "mtime_ns": item.st_mtime_ns,
    }


def _validate_stat_rows(rows: Any, label: str, expected: int) -> None:
    if not isinstance(rows, list) or len(rows) != expected:
        raise CacheDecompositionError(f"{label} stat inventory changed")
    for row in rows:
        if not isinstance(row, Mapping) or _stat_identity(
            Path(str(row.get("path", "")))
        ) != dict(row):
            raise CacheDecompositionError(f"{label} stat identity changed")


def validate_config(
    config: Mapping[str, Any], raw: bytes, path: Path, claimed: str
) -> None:
    """Validate the diagnostic envelope without importing Torch or reading tensors."""

    if set(config) != TOP_KEYS or config.get("schema") != CONFIG_SCHEMA:
        raise CacheDecompositionError("config schema or top-level keys changed")
    if hashlib.sha256(raw).hexdigest() != claimed:
        raise CacheDecompositionError("config SHA changed")
    if (
        config.get("worker_id") != WORKER
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("output_root") != OUTPUT_ROOT
        or config.get("flags") != FLAGS
        or set(config.get("accepted_evaluation", {})) != ACCEPTED_EVALUATION_KEYS
        or set(config.get("code", {})) != CODE_KEYS
    ):
        raise CacheDecompositionError("fixed diagnostic envelope changed")
    for label in (
        "reference_evaluation_driver",
        "proposal",
        "proposal_review",
        "resource_projection",
        "resource_projection_review",
        *sorted(CODE_KEYS),
        *sorted(ACCEPTED_EVALUATION_KEYS),
    ):
        record = (
            config["code"][label]
            if label in CODE_KEYS
            else config["accepted_evaluation"][label]
            if label in ACCEPTED_EVALUATION_KEYS
            else config[label]
        )
        if set(record) != {"path", "bytes", "sha256"}:
            raise CacheDecompositionError(f"{label} binding shape changed")


def validate_prerequisites(config: Mapping[str, Any]) -> dict[str, Any]:
    """Replay accepted-E metadata and stat gates without loading tensor values."""

    snapshots: dict[str, tuple[Path, bytes]] = {}
    for label in (
        "reference_evaluation_driver",
        "proposal",
        "proposal_review",
        "resource_projection",
        "resource_projection_review",
    ):
        snapshots[label] = _bound_bytes(config[label], label)
    for label, record in config["code"].items():
        snapshots[f"code.{label}"] = _bound_bytes(record, f"code.{label}")
    for label, record in config["accepted_evaluation"].items():
        snapshots[f"accepted_evaluation.{label}"] = _bound_bytes(
            record, f"accepted_evaluation.{label}"
        )

    driver_path, driver_raw = snapshots["reference_evaluation_driver"]
    reference = _load_module("accepted_evaluation_driver", driver_path, driver_raw)
    config_path, accepted_config_raw = snapshots["accepted_evaluation.config"]
    accepted_config = json.loads(accepted_config_raw)
    accepted_sha = config["accepted_evaluation"]["config"]["sha256"]
    accepted_inputs = reference.validate_config(
        accepted_config,
        config_path,
        accepted_sha,
        observed_sha=accepted_sha,
    )
    if (
        config["cuda"] != accepted_config["cuda"]
        or config["lock"] != accepted_config["lock"]
    ):
        raise CacheDecompositionError("accepted CUDA or lock contract changed")

    acceptance = json.loads(snapshots["accepted_evaluation.acceptance"][1])
    physical = json.loads(snapshots["accepted_evaluation.physical_closure"][1])
    comparison = json.loads(snapshots["accepted_evaluation.comparison"][1])
    comparison_review = json.loads(
        snapshots["accepted_evaluation.comparison_review"][1]
    )
    proposal_review = json.loads(snapshots["proposal_review"][1])
    projection = json.loads(snapshots["resource_projection"][1])
    projection_review = json.loads(snapshots["resource_projection_review"][1])
    if (
        proposal_review.get("schema")
        != "qwen-granite-cache-error-decomposition-proposal-review/v1"
        or proposal_review.get("verdict")
        != "APPROVE_FIXED_EXPOSED_CASE_ENDPOINT_ERROR_DECOMPOSITION"
        or proposal_review.get("approved") is not True
        or not _same_content(proposal_review.get("proposal"), config["proposal"])
    ):
        raise CacheDecompositionError("proposal review changed")
    _false(proposal_review, "proposal review")
    if (
        config["resource_projection_review"]["sha256"] != PROJECTION_REVIEW_SHA256
        or projection_review.get("schema")
        != "qwen-granite-cache-error-decomposition-resource-projection-review/v1"
        or projection_review.get("verdict") != "APPROVE_FIXED_E64_RESOURCE_PROJECTION"
        or projection_review.get("approved") is not True
        or projection_review.get("reviewed_by") != "/root/local_probe_review"
        or not _same_content(
            projection_review.get("projection"), config["resource_projection"]
        )
        or projection_review.get("actual_metadata_only_replay") is not True
        or projection_review.get("tensor_files_read") != 0
        or projection_review.get("gpu_used") is not False
    ):
        raise CacheDecompositionError("resource projection review changed")
    _false(projection_review, "resource projection review")
    _validate_projection_review_files(
        projection_review.get("files"), config["code"]["metrics"]
    )
    if (
        acceptance.get("schema")
        != "qwen-granite-direct-map-quality-evaluation-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "ACCEPT_VALID_DIRECT_MAP_QUALITY_EVALUATION_PHASE"
        or acceptance.get("approved") is not True
        or acceptance.get("config_sha256") != accepted_sha
        or not _same_content(
            acceptance.get("physical_closure"),
            config["accepted_evaluation"]["physical_closure"],
        )
    ):
        raise CacheDecompositionError("accepted evaluation receipt changed")
    if (
        physical.get("schema")
        != "qwen-granite-direct-map-quality-evaluation-physical-closure/v1"
        or physical.get("verdict")
        != "PASS_DIRECT_MAP_QUALITY_EVALUATION_PHYSICAL_CLOSURE"
        or not _same_content(
            physical.get("config"), config["accepted_evaluation"]["config"]
        )
        or physical.get("strict_zero_cleanup") is not True
    ):
        raise CacheDecompositionError("accepted evaluation physical closure changed")
    if (
        comparison.get("schema") != "qwen-granite-direct-map-quality-comparison/v1"
        or comparison_review.get("schema")
        != "qwen-granite-direct-map-quality-comparison-independent-review/v1"
        or comparison_review.get("approved") is not True
        or not _same_content(
            comparison_review.get("comparison"),
            config["accepted_evaluation"]["comparison"],
        )
    ):
        raise CacheDecompositionError("accepted comparison evidence changed")
    for record, label in (
        (acceptance, "accepted evaluation"),
        (physical, "physical closure"),
        (comparison, "comparison"),
        (comparison_review, "comparison review"),
    ):
        _false(record, label)
    if (
        projection.get("schema")
        != "qwen-granite-cache-error-decomposition-resource-projection/v1"
        or projection.get("metric_row_projected_bytes_maximum") != 1024
        or projection.get("metadata_bytes_maximum") != 10 << 20
        or projection.get("fp64_accumulator_bytes_maximum") != 17_485_696
    ):
        raise CacheDecompositionError("resource projection changed")
    _validate_stat_rows(physical.get("source_stat_identities"), "source", 64)
    _validate_stat_rows(physical.get("checkpoint_stat_identities"), "checkpoint", 3)
    _validate_stat_rows(
        physical.get("native_reference_stat_identities"), "native reference", 64
    )
    native_bindings = physical.get("native_reference_bindings")
    native_stats = physical["native_reference_stat_identities"]
    if not isinstance(native_bindings, list) or len(native_bindings) != 64:
        raise CacheDecompositionError("native reference binding inventory changed")
    for binding, identity in zip(native_bindings, native_stats, strict=True):
        if (
            not isinstance(binding, Mapping)
            or set(binding) != {"path", "bytes", "sha256"}
            or binding.get("path") != identity.get("path")
            or binding.get("bytes") != identity.get("bytes")
        ):
            raise CacheDecompositionError("native reference binding/stat join changed")
    return {
        "reference_driver": reference,
        "accepted_config": accepted_config,
        "accepted_inputs": accepted_inputs,
        "physical_closure": physical,
        "resource_projection": projection,
        "snapshots": snapshots,
    }


def _finite_fp32_content(value: Any, prefix_tokens: int, torch: Any, label: str) -> Any:
    if (
        getattr(value, "ndim", None) != 3
        or tuple(value.shape) != (40, prefix_tokens, 2048)
        or value.dtype != torch.float32
        or bool(value.requires_grad)
        or not bool(torch.isfinite(value).all())
    ):
        raise CacheDecompositionError(f"{label} content geometry or finiteness changed")
    return value


def _trace_has_only_cached_suffix(
    trace: Sequence[Mapping[str, Any]], purpose: str, prefix_tokens: int
) -> bool:
    return bool(trace) and all(
        row.get("purpose") == purpose
        and row.get("cache_present") is True
        and row.get("cache_seq_length") == prefix_tokens
        and row.get("prefix_tokens_forwarded") == 0
        and row.get("used_native_prefix") is False
        and row.get("generated_native_prefix") is False
        for row in trace
    )


def _require_frozen(module: Any, label: str) -> None:
    if getattr(module, "training", False):
        raise CacheDecompositionError(f"{label} is in training mode")
    parameters = getattr(module, "parameters", None)
    if not callable(parameters):
        raise CacheDecompositionError(f"{label} parameters are unavailable")
    parameter_rows = cast(Callable[[], Sequence[Any]], parameters)()
    if any(bool(parameter.requires_grad) for parameter in parameter_rows):
        raise CacheDecompositionError(f"{label} parameters require gradients")


def adapter_freeze_proof(
    endpoint: str, before: Mapping[str, Any], after: Mapping[str, Any]
) -> dict[str, Any]:
    if endpoint not in ENDPOINTS or before != after:
        raise CacheDecompositionError("adapter state changed during decomposition")
    return {
        "schema": "qwen-granite-cache-error-decomposition-adapter-frozen/v1",
        "endpoint": endpoint,
        "before": before,
        "after": after,
        "unchanged": True,
        **FLAGS,
    }


def decompose_case(
    *,
    runtime: Any,
    case: Mapping[str, Any],
    endpoint: str,
    adapter: Any,
    source_record: Mapping[str, Any],
    native_reference: Mapping[str, Any],
    modules: Mapping[str, Any],
    torch: Any,
    parity: Mapping[str, Any],
) -> dict[str, Any]:
    """Measure one endpoint/case while keeping only scalar evidence alive.

    The function executes a native target prefix exactly once. The mapped and
    physical-zero paths receive only source content and execute cached suffixes.
    """

    if endpoint not in ENDPOINTS:
        raise CacheDecompositionError("unexpected endpoint")
    required = {
        "reference_driver",
        "fit_probe",
        "mesh_rendering",
        "mesh_architectures",
        "mesh_adapter",
        "continuation_scoring",
        "transfer_runtime",
        "transfer_controls",
        "cache_error_metrics",
    }
    if not required <= set(modules):
        raise CacheDecompositionError("runtime module inventory changed")
    fit_probe = modules["fit_probe"]
    rendering = modules["mesh_rendering"]
    architectures = modules["mesh_architectures"]
    mesh = modules["mesh_adapter"]
    scoring = modules["continuation_scoring"]
    runtime_api = modules["transfer_runtime"]
    controls = modules["transfer_controls"]
    metrics = modules["cache_error_metrics"]
    _require_frozen(runtime.model, "target model")
    _require_frozen(adapter, "adapter")
    rendered = fit_probe._render(runtime, case, rendering)
    prefix_tokens = len(rendered["prefix_ids"])
    native_cache = native = native_logits = cached_logits = source = mapped = None
    mapped_cache = zero_source = zero_mapped = zero_cache = None
    primary: BaseException | None = None
    result: dict[str, Any] | None = None
    try:
        with torch.no_grad():
            native_cache = runtime_api.prefix_cache(runtime, rendered, "native_prefix")
            prefix_trace = list(runtime.trace)
            prefix_proof = scoring.validate_prefill(
                runtime.trace,
                rendered["prefix_ids"],
                model_id="granite",
                purpose="native_prefix",
            )
            native = (
                architectures.cache_to_content(native_cache, runtime.model)
                .detach()
                .float()
            )
            native = _finite_fp32_content(native, prefix_tokens, torch, "native")

            native_logits = native_reference["logits"].to("cuda:0")
            if native_reference.get("target_ids") != rendered["target_ids"]:
                raise CacheDecompositionError("native reference target IDs changed")
            cached_logits = runtime_api.continuation_logits(
                runtime, rendered, native_cache, "native_cached"
            )
            native_trace = list(runtime.trace)
            native_proof = scoring.validate_execution(
                runtime.trace,
                prefix_tokens,
                rendered["continuation_ids"],
                execution_kind="cached_suffix",
                model_id="granite",
                purpose="native_cached",
            )
            native_scores = scoring.score_logits(
                native_logits, cached_logits, rendered["target_ids"], torch
            )
            argmax_matches = int(
                (native_logits.argmax(-1) == cached_logits.argmax(-1)).sum().item()
            )
            native_parity = {
                "kl": native_scores["kl_native_to_arm"],
                "nll_delta": native_scores["nll_delta"],
                "argmax_matches": argmax_matches,
            }
            native_parity["passed"] = (
                abs(native_parity["kl"]) <= parity["kl_maximum"]
                and abs(native_parity["nll_delta"]) <= parity["nll_delta_maximum"]
                and argmax_matches == parity["argmax_matches"]
            )
            if not native_parity["passed"]:
                raise CacheDecompositionError("native cached-suffix parity failed")

            source = source_record["source"].to("cuda:0")
            if bool(source.requires_grad) or not bool(torch.isfinite(source).all()):
                raise CacheDecompositionError("source content is not frozen and finite")
            plan = rendering.alignment_plan(
                source_record["source_geometry"], rendered["geometry"], device="cuda:0"
            )
            mapped = mesh.map_content(adapter, source, plan).detach().float()
            mapped = _finite_fp32_content(mapped, prefix_tokens, torch, "mapped")
            metric_rows = metrics.compute_case_metrics(mapped, native)

            mapped_cache = architectures.content_to_cache(mapped, runtime.model)
            runtime_api.continuation_logits(
                runtime, rendered, mapped_cache, "mapped_correct_source"
            )
            mapped_trace = list(runtime.trace)
            mapped_proof = scoring.validate_execution(
                runtime.trace,
                prefix_tokens,
                rendered["continuation_ids"],
                execution_kind="cached_suffix",
                model_id="granite",
                purpose="mapped_correct_source",
            )
            if not _trace_has_only_cached_suffix(
                mapped_trace, "mapped_correct_source", prefix_tokens
            ):
                raise CacheDecompositionError("mapped path executed a target prefix")

            zero_source, zero_proof = controls.physical_zero(source, torch)
            zero_mapped = mesh.map_content(adapter, zero_source, plan).detach().float()
            zero_mapped = _finite_fp32_content(
                zero_mapped, prefix_tokens, torch, "zero"
            )
            zero_cache = architectures.content_to_cache(zero_mapped, runtime.model)
            runtime_api.continuation_logits(
                runtime, rendered, zero_cache, "physical_source_zero"
            )
            zero_trace = list(runtime.trace)
            zero_suffix_proof = scoring.validate_execution(
                runtime.trace,
                prefix_tokens,
                rendered["continuation_ids"],
                execution_kind="cached_suffix",
                model_id="granite",
                purpose="physical_source_zero",
            )
            if not _trace_has_only_cached_suffix(
                zero_trace, "physical_source_zero", prefix_tokens
            ):
                raise CacheDecompositionError("zero path executed a target prefix")
        result = {
            "case_id": case["id"],
            "article_sha256": case["article_sha256"],
            "endpoint": endpoint,
            "prefix_tokens": prefix_tokens,
            "metric_rows": metric_rows,
            "native": {
                "prefix_trace": prefix_trace,
                "prefix_proof": prefix_proof,
                "suffix_trace": native_trace,
                "suffix_proof": native_proof,
                "parity": native_parity,
                "frozen_reference": native_reference["file"],
            },
            "mapped_correct_source": {
                "source_case_id": case["id"],
                "suffix_trace": mapped_trace,
                "suffix_proof": mapped_proof,
            },
            "physical_source_zero": {
                "source_case_id": case["id"],
                "control_proof": zero_proof,
                "suffix_trace": zero_trace,
                "suffix_proof": zero_suffix_proof,
            },
            "wrong_source_rerun": False,
            "seeded_control_rerun": False,
            "efficacy_metrics_computed": False,
            **FLAGS,
        }
    except BaseException as error:
        primary = error
    finally:
        native_cache = native = native_logits = cached_logits = source = mapped = None
        mapped_cache = zero_source = zero_mapped = zero_cache = None
        gc.collect()
    if primary is not None:
        raise primary
    if result is None:
        raise CacheDecompositionError("case decomposition produced no result")
    return result


def decompose_e64(
    *,
    case_order: Sequence[str],
    cases: Mapping[str, Mapping[str, Any]],
    bucket_by_case: Mapping[str, str],
    load_endpoint: Callable[[str], Any],
    release_endpoint: Callable[[str, Any], Mapping[str, Any]],
    load_source: Callable[[str], Mapping[str, Any]],
    load_native_reference: Callable[[str], Mapping[str, Any]],
    runtime: Any,
    modules: Mapping[str, Any],
    torch: Any,
    parity: Mapping[str, Any],
    release_case: Callable[[], Mapping[str, Any]],
    final_cleanup: Callable[[], Mapping[str, Any]],
) -> dict[str, Any]:
    """Run the fixed endpoint-major E64 loop and return scalar-only evidence."""

    if (
        len(case_order) != 64
        or len(set(case_order)) != 64
        or set(cases) != set(case_order)
        or set(bucket_by_case) != set(case_order)
    ):
        raise CacheDecompositionError("fixed E64 inventory changed")
    metrics_by_endpoint: dict[str, dict[str, Any]] = {name: {} for name in ENDPOINTS}
    rows: list[dict[str, Any]] = []
    primary: BaseException | None = None
    try:
        for endpoint in ENDPOINTS:
            adapter = load_endpoint(endpoint)
            endpoint_error: BaseException | None = None
            try:
                for case_id in case_order:
                    source_record = native_reference = None
                    case_error: BaseException | None = None
                    try:
                        source_record = load_source(case_id)
                        native_reference = load_native_reference(case_id)
                        result = decompose_case(
                            runtime=runtime,
                            case=cases[case_id],
                            endpoint=endpoint,
                            adapter=adapter,
                            source_record=source_record,
                            native_reference=native_reference,
                            modules=modules,
                            torch=torch,
                            parity=parity,
                        )
                        metrics_by_endpoint[endpoint][case_id] = result["metric_rows"]
                        rows.append(result)
                    except BaseException as error:
                        case_error = error
                    finally:
                        source_record = native_reference = None
                        gc.collect()
                        try:
                            released = release_case()
                        except BaseException:
                            if case_error is not None:
                                raise case_error
                            raise
                        if (
                            released.get("case_tensors_released") is not True
                            and case_error is None
                        ):
                            raise CacheDecompositionError("case tensor release failed")
                    if case_error is not None:
                        raise case_error
            except BaseException as error:
                endpoint_error = error
            finally:
                try:
                    endpoint_release = release_endpoint(endpoint, adapter)
                except BaseException:
                    if endpoint_error is not None:
                        raise endpoint_error
                    raise
                adapter = None
                if (
                    endpoint_release.get("endpoint_released") is not True
                    and endpoint_error is None
                ):
                    raise CacheDecompositionError("endpoint release failed")
            if endpoint_error is not None:
                raise endpoint_error
    except BaseException as error:
        primary = error
    try:
        cleanup = final_cleanup()
    except BaseException:
        if primary is not None:
            raise primary
        raise
    if cleanup.get("strict_zero") is not True and primary is None:
        raise CacheDecompositionError("final strict-zero cleanup failed")
    if primary is not None:
        raise primary
    summary = modules["cache_error_metrics"].summarize_e64(
        case_order, bucket_by_case, metrics_by_endpoint
    )
    return {
        "schema": RESULT_SCHEMA,
        "candidate_order": list(ENDPOINTS),
        "cases": 64,
        "case_executions": 128,
        "case_rows": rows,
        "summary": summary,
        "wrong_source_controls_inherited": True,
        "seeded_controls_inherited": True,
        "new_efficacy_comparison_performed": False,
        "tensor_outputs_persisted": 0,
        "strict_zero": True,
        **FLAGS,
    }


def _write_json(path: Path, value: Any) -> dict[str, Any]:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return _binding(raw, path)


def _append_json(path: Path, value: Any) -> int:
    raw = (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    with path.open("ab") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return len(raw)


def metric_serialization_proof(
    case_rows: Sequence[Mapping[str, Any]], projection: Mapping[str, Any]
) -> dict[str, Any]:
    sizes = [
        len(
            json.dumps(
                metric, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        )
        for row in case_rows
        for metric in row["metric_rows"]
    ]
    if (
        len(sizes) != 10_240
        or max(sizes, default=0) > projection["metric_row_projected_bytes_maximum"]
        or sum(sizes) > projection["metadata_bytes_maximum"]
    ):
        raise CacheDecompositionError("metric serialization projection exceeded")
    return {
        "metric_rows": len(sizes),
        "metric_row_bytes_maximum": max(sizes),
        "metric_bytes_total": sum(sizes),
        "metric_row_projected_bytes_maximum": projection[
            "metric_row_projected_bytes_maximum"
        ],
        "metadata_bytes_maximum": projection["metadata_bytes_maximum"],
        "within_projection": True,
    }


def _empty_cuda_cleanup(torch: Any, path: Path) -> dict[str, Any]:
    gc.collect()
    initialized = bool(torch.cuda.is_initialized())
    if initialized:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    allocated = int(torch.cuda.memory_allocated()) if initialized else 0
    reserved = int(torch.cuda.memory_reserved()) if initialized else 0
    record = {
        "schema": "qwen-granite-cache-error-decomposition-empty-cleanup/v1",
        "cuda_initialized": initialized,
        "allocated_bytes": allocated,
        "reserved_bytes": reserved,
        "strict_zero": allocated == 0 and reserved == 0,
        **FLAGS,
    }
    if not path.exists():
        _write_json(path, record)
    if record["strict_zero"] is not True:
        raise CacheDecompositionError("empty CUDA cleanup was not strict-zero")
    return record


def _initialize_cuda_runtime(
    config: Mapping[str, Any],
    accepted_config: Mapping[str, Any],
    output: Path,
    reference: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    torch: Any | None = None
    try:
        import torch as imported_torch
        import transformers  # type: ignore[import-not-found]

        torch = imported_torch
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.cuda.set_device(0)
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(
            config["cuda"]["allocator_limit_bytes"] / total, 0
        )
        _write_json(
            output / "runtime-controls.json",
            {
                "schema": "qwen-granite-cache-error-decomposition-runtime-controls/v1",
                "seed": SEED,
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                "matmul_allow_tf32": False,
                "cudnn_allow_tf32": False,
                **FLAGS,
            },
        )
        metrics_path, metrics_raw = _bound_bytes(
            config["code"]["metrics"], "code.metrics"
        )
        metric_module = _load_module("cache_error_metrics", metrics_path, metrics_raw)
        modules = reference.load_helpers(accepted_config)
        modules["reference_driver"] = reference
        modules["cache_error_metrics"] = metric_module
        return torch, transformers, modules
    except BaseException as primary:
        if torch is not None:
            try:
                _empty_cuda_cleanup(torch, output / "cleanup.json")
            except BaseException as cleanup_error:
                try:
                    _write_json(
                        output / "cleanup-error.json",
                        {
                            "primary_error_type": type(primary).__name__,
                            "primary_error_message": str(primary),
                            "cleanup_error_type": type(cleanup_error).__name__,
                            "cleanup_error_message": str(cleanup_error),
                            **FLAGS,
                        },
                    )
                except BaseException:
                    pass
        raise primary


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    """Execute the reviewed decomposition without persisting tensor values."""

    raw = _read_regular(config_path)
    config = json.loads(raw)
    validate_config(config, raw, config_path, claimed)
    validated = validate_prerequisites(config)
    reference = validated["reference_driver"]
    accepted_config = validated["accepted_config"]
    inputs = validated["accepted_inputs"]
    physical = validated["physical_closure"]
    output.mkdir(parents=False, exist_ok=False)
    decomposition = output / "decomposition"
    decomposition.mkdir()
    started = time.time()
    _write_json(
        output / "RUN.json",
        {
            "schema": "qwen-granite-cache-error-decomposition-run/v1",
            "pid": os.getpid(),
            "started_unix": started,
            "config_sha256": claimed,
            "worker_id": WORKER,
        },
    )
    resource_config = dict(accepted_config)
    resource_config["output_root"] = config["output_root"]
    resource_config["cuda"] = config["cuda"]
    admission = reference.resource_snapshot(resource_config, admission=True)
    _write_json(
        output / "admission.json",
        {
            "schema": "qwen-granite-cache-error-decomposition-admission/v1",
            **admission,
        },
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise CacheDecompositionError("CUDA environment changed")
    try:
        torch, transformers, modules = _initialize_cuda_runtime(
            config, accepted_config, output, reference
        )
    except BaseException as error:
        _write_json(
            output / "primary-error.json",
            {
                "error_type": type(error).__name__,
                "error_message": str(error),
                "traceback": traceback.format_exc(),
                **FLAGS,
            },
        )
        raise
    resources = output / "resources.jsonl"
    runtime = None
    roster = None
    model_before = None
    adapter_manifests_before: dict[str, Mapping[str, Any]] = {}
    adapter_freeze_bindings: dict[str, Mapping[str, Any]] = {}
    try:
        roster = modules["roster_runtime"]
        manifest = reference.read_bound(accepted_config, "manifest")
        runtime = modules["selected_layer_training"].build_bf16_runtime(
            manifest["models"]["granite"],
            torch=torch,
            transformers=transformers,
            rendering=modules["mesh_rendering"],
            roster=roster,
        )
        roster._validate_execution_domain(torch, runtime.model)
        model_before = modules["fit_probe"]._manifest(torch, roster, runtime.model)
        if model_before != inputs["accepted_model_manifest"]:
            raise CacheDecompositionError("accepted Granite model manifest changed")
        model_before_binding = _write_json(output / "model-before.json", model_before)
        _append_json(
            resources,
            reference.resource_row(resource_config, torch, "target-model-loaded"),
        )
        case_order = [case["id"] for case in inputs["dev"]]
        cases = {case["id"]: case for case in inputs["dev"]}
        bucket_by_case = {case["id"]: case["prefix_bucket"] for case in inputs["dev"]}
        native_bindings = dict(
            zip(case_order, physical["native_reference_bindings"], strict=True)
        )
        native_stats = dict(
            zip(case_order, physical["native_reference_stat_identities"], strict=True)
        )

        def load_source(case_id: str) -> Mapping[str, Any]:
            return reference.load_source(inputs["source_by_id"][case_id], torch)

        def load_native(case_id: str) -> Mapping[str, Any]:
            payload = reference.torch_load_statted(
                native_bindings[case_id], native_stats[case_id], torch
            )
            if (
                payload.get("schema")
                != "qwen-granite-direct-map-quality-native-reference/v1"
                or payload.get("case_id") != case_id
                or payload.get("article_sha256") != cases[case_id]["article_sha256"]
                or getattr(payload.get("logits"), "ndim", None) != 3
                or tuple(payload["logits"].shape[:2]) != (1, 64)
                or not bool(torch.isfinite(payload["logits"]).all())
            ):
                raise CacheDecompositionError("native reference payload changed")
            return {**payload, "file": native_bindings[case_id]}

        def load_endpoint(endpoint: str) -> Any:
            adapter = reference.load_adapter(
                accepted_config, endpoint, modules, torch, roster
            )
            adapter_manifests_before[endpoint] = modules["fit_probe"]._manifest(
                torch, roster, adapter
            )
            _append_json(
                resources,
                reference.resource_row(
                    resource_config, torch, f"endpoint-{endpoint}-loaded"
                ),
            )
            return adapter

        def release_endpoint(endpoint: str, adapter: Any) -> Mapping[str, Any]:
            after = modules["fit_probe"]._manifest(torch, roster, adapter)
            proof = adapter_freeze_proof(
                endpoint, adapter_manifests_before[endpoint], after
            )
            adapter_freeze_bindings[endpoint] = _write_json(
                decomposition / f"{endpoint}-adapter-frozen.json", proof
            )
            adapter.to("cpu")
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            _append_json(
                resources,
                reference.resource_row(
                    resource_config, torch, f"endpoint-{endpoint}-complete"
                ),
            )
            return {"endpoint_released": True}

        case_index = 0

        def release_case() -> Mapping[str, Any]:
            nonlocal case_index
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            case_index += 1
            _append_json(
                resources,
                reference.resource_row(
                    resource_config, torch, f"case-{case_index:03d}-complete"
                ),
            )
            return {"case_tensors_released": True}

        cleanup_record: dict[str, Any] = {}
        model_after: Mapping[str, Any] | None = None

        def final_cleanup() -> Mapping[str, Any]:
            nonlocal runtime, cleanup_record, model_after
            if runtime is None:
                raise CacheDecompositionError(
                    "target runtime disappeared before cleanup"
                )
            active_runtime: Any = runtime
            model_after = modules["fit_probe"]._manifest(
                torch, roster, active_runtime.model
            )
            _append_json(
                resources,
                reference.resource_row(resource_config, torch, "completed"),
            )
            cleanup_record = modules["fit_probe"]._cleanup(
                torch, roster, runtime, output / "cleanup.json"
            )
            runtime = None
            return cleanup_record

        result = decompose_e64(
            case_order=case_order,
            cases=cases,
            bucket_by_case=bucket_by_case,
            load_endpoint=load_endpoint,
            release_endpoint=release_endpoint,
            load_source=load_source,
            load_native_reference=load_native,
            runtime=runtime,
            modules=modules,
            torch=torch,
            parity=accepted_config["parity"],
            release_case=release_case,
            final_cleanup=final_cleanup,
        )
        projection = validated["resource_projection"]
        result["summary"]["serialization_proof"] = metric_serialization_proof(
            result["case_rows"], projection
        )
        for endpoint in ENDPOINTS:
            path = decomposition / f"{endpoint}-cases.jsonl"
            for row in result["case_rows"]:
                if row["endpoint"] == endpoint:
                    _append_json(path, row)
        summary_binding = _write_json(decomposition / "summary.json", result["summary"])
        if model_after is None:
            raise CacheDecompositionError("final model manifest was not captured")
        model_after_binding = _write_json(output / "model-after.json", model_after)
        if model_after != model_before:
            raise CacheDecompositionError("Granite model changed")
        for key, count in (
            ("source_stat_identities", 64),
            ("checkpoint_stat_identities", 3),
            ("native_reference_stat_identities", 64),
        ):
            _validate_stat_rows(physical[key], key, count)
            _write_json(
                output / f"{key.replace('_stat_identities', '')}-identities.json",
                {
                    "schema": f"qwen-granite-cache-error-decomposition-{key.replace('_', '-')}/v1",
                    "before": physical[key],
                    "after": physical[key],
                    "unchanged": True,
                    **FLAGS,
                },
            )
        validate_prerequisites(config)
        result.pop("case_rows")
        result.update(
            {
                "config_sha256": claimed,
                "summary": summary_binding,
                "case_files": {
                    endpoint: _binding(
                        _read_regular(decomposition / f"{endpoint}-cases.jsonl"),
                        decomposition / f"{endpoint}-cases.jsonl",
                    )
                    for endpoint in ENDPOINTS
                },
                "resources": _binding(_read_regular(resources), resources),
                "model_before": model_before_binding,
                "model_after": model_after_binding,
                "adapter_freeze_proofs": adapter_freeze_bindings,
                "adapters_frozen": True,
                "cleanup": _binding(
                    _read_regular(output / "cleanup.json"), output / "cleanup.json"
                ),
                "historical_tensor_files_hashed": 0,
                "new_tensor_files_written": 0,
                "elapsed_seconds": time.time() - started,
            }
        )
        result_binding = _write_json(output / "result.json", result)
        _write_json(
            output / "WORK-COMPLETE.json",
            {
                "schema": "qwen-granite-cache-error-decomposition-work-complete/v1",
                "pid": os.getpid(),
                "completed_unix": time.time(),
                "config_sha256": claimed,
                "result": result_binding,
                "flags": FLAGS,
            },
        )
        return result
    except BaseException as error:
        if runtime is not None and roster is not None:
            try:
                modules["fit_probe"]._cleanup(
                    torch, roster, runtime, output / "cleanup.json"
                )
                runtime = None
            except BaseException:
                pass
        elif not (output / "cleanup.json").exists():
            try:
                _empty_cuda_cleanup(torch, output / "cleanup.json")
            except BaseException:
                pass
        try:
            _write_json(
                output / "primary-error.json",
                {
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "traceback": traceback.format_exc(),
                    **FLAGS,
                },
            )
        except BaseException:
            pass
        raise


def cpu_validate(config_path: Path, claimed: str) -> dict[str, Any]:
    raw = _read_regular(config_path)
    try:
        config = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CacheDecompositionError("config is not canonical JSON") from error
    validate_config(config, raw, config_path, claimed)
    validated = validate_prerequisites(config)
    imported = sorted(
        validated["reference_driver"].load_helpers(validated["accepted_config"])
    )
    import torch

    if torch.cuda.is_initialized():
        raise CacheDecompositionError("CPU validation initialized CUDA")
    return {
        "schema": CPU_SCHEMA,
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "cases_planned": 64,
        "endpoint_case_executions_planned": 128,
        "accepted_cases_verified": len(validated["accepted_inputs"]["dev"]),
        "source_files_statted": 64,
        "checkpoint_files_statted": 3,
        "native_reference_files_statted": 64,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "imported_helpers": imported,
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.validate_only:
        value = cpu_validate(args.config, args.config_sha256)
        print(json.dumps(value, sort_keys=True, separators=(",", ":")))
        return 0
    previous = {
        item: signal.getsignal(item)
        for item in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    }

    def stop(signum: int, _frame: Any) -> None:
        raise CacheDecompositionError(f"received signal {signum}")

    for item in previous:
        signal.signal(item, stop)
    signal.setitimer(signal.ITIMER_REAL, INNER_TIMEOUT)
    try:
        value = execute(args.config, args.config_sha256, args.output)
    except BaseException as error:
        if args.output.is_dir() and not (args.output / "FAILED.json").exists():
            try:
                _write_json(
                    args.output / "FAILED.json",
                    {
                        "schema": "qwen-granite-cache-error-decomposition-failed/v1",
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "traceback": traceback.format_exc(),
                        "config_sha256": args.config_sha256,
                        **FLAGS,
                    },
                )
            except BaseException:
                pass
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for item, handler in previous.items():
            signal.signal(item, handler)
    print(json.dumps(value, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
