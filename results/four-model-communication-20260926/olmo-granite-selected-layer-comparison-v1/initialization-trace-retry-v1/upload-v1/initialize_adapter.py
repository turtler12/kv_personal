"""Map-specific OLMo→Granite initializer for the frozen primary-monotone arm."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from typing import Any, Iterable, Mapping

SCHEMA = "olmo-granite-selected-layer-initialization-config/v1"
RESULT_SCHEMA = "olmo-granite-selected-layer-initialization-result/v1"
REMOTE_ROOT = "/home/ubuntu/model-mesh-20260926/olmo-granite-selected-layer-comparison-v1/initialization-trace-retry-v1"
OUTPUT_ROOT = REMOTE_ROOT + "/attempt-v1"
SEED = 2026100222
CASES = 16
CASE_DIGEST = "5ee5681611b3b5058a1c50acd8d6b5a6217dc0446776948017bd0866a6dc9b74"
SELECTED_HELPER_SHA256 = (
    "e686dd2f531bbdc7cd2e0507de7fa5181d6d8053fc7dd349c4a7bdcc60b8b311"
)
SOURCE_PREREQUISITES_SHA256 = (
    "444e2743e2002081f47eaf9c3a999b0243de1ec1f21941c9bc517b79d60fd925"
)
PREVIOUS_FAILURE_SHA256 = (
    "e0031a24b639ca9989435c04ef8634750443d05992c7f97817ba9b95214ea821"
)
DIMENSIONS = {
    "source_layers": 32,
    "source_width": 8192,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
INITIALIZER = {
    "arm": "primary_monotone",
    "ridge": 0.01,
    "max_tokens": 16384,
    "cases": 16,
    "case_ids_sha256": CASE_DIGEST,
}
CUDA = {
    "allocator_limit_bytes": 47244640256,
    "device": "cuda:0",
    "disk_reserve_bytes": 32212254720,
    "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
    "minimum_free_bytes": 53687091200,
    "minimum_host_available_bytes": 68719476736,
    "process_ceiling_bytes": 46170898432,
    "process_rss_ceiling_bytes": 68719476736,
    "protected_pid": 68068,
}
LOCK = {
    "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
    "device": 64769,
    "inode": 30718008,
}
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
HELPERS = {
    "roster_runtime",
    "resource_guard",
    "mesh_architectures",
    "mesh_rendering",
    "transfer_runtime",
    "mesh_adapter",
    "selected_layer_training",
    "fit_probe",
}
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "plan",
    "prospective_inputs",
    "plan_approval",
    "calibration_acceptance",
    "calibration_result",
    "calibration_physical_closure",
    "fresh_dev_acceptance",
    "fresh_dev_cases",
    "source_prerequisites",
    "previous_failure",
    "cases",
    "accepted_target_model_manifest",
    "models",
    "manifest",
    "helpers",
    "code",
    "cuda",
    "lock",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "dimensions",
    "initializer",
    "flags",
}


class InitializationError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def false_flags(value: Mapping[str, Any]) -> bool:
    return all(value.get(k) is v for k, v in FLAGS.items())


def read_binding(value: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise InitializationError("file binding changed")
    path = Path(str(value["path"]))
    if path.is_symlink() or not path.is_file():
        raise InitializationError(f"regular metadata file missing: {path}")
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size) != (
        after.st_dev,
        after.st_ino,
        after.st_mtime_ns,
        after.st_size,
    ):
        raise InitializationError(f"metadata changed while reading: {path}")
    observed = {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    if observed["bytes"] != value["bytes"] or observed["sha256"] != value["sha256"]:
        raise InitializationError(f"metadata binding changed: {path}")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise InitializationError(f"invalid JSON: {path}") from error
    if not isinstance(parsed, dict):
        raise InitializationError(f"expected object: {path}")
    return parsed, observed


def check_regular_binding(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise InitializationError("file binding changed")
    path = Path(str(value["path"]))
    if path.is_symlink() or not path.is_file():
        raise InitializationError(f"regular file missing: {path}")
    raw = path.read_bytes()
    if len(raw) != value["bytes"] or hashlib.sha256(raw).hexdigest() != value["sha256"]:
        raise InitializationError(f"file binding changed: {path}")
    return dict(value)


def stat_row(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise InitializationError(f"historical source missing: {path}")
    s = path.stat()
    return {
        "path": str(path),
        "device": s.st_dev,
        "inode": s.st_ino,
        "mtime_ns": s.st_mtime_ns,
        "bytes": s.st_size,
    }


def same_binding(value: Any, expected: Mapping[str, Any]) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("bytes") == expected["bytes"]
        and value.get("sha256") == expected["sha256"]
    )


def validate_config(
    config: Mapping[str, Any], *, stat_sources: bool = True
) -> dict[str, Any]:
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != SCHEMA
        or config.get("worker_id") != "h100"
        or config.get("seed") != SEED
    ):
        raise InitializationError("config identity changed")
    if (
        config.get("output_root") != OUTPUT_ROOT
        or config.get("timeout_seconds") != 1800
        or config.get("inner_timeout_seconds") != 1680
    ):
        raise InitializationError("output or timeout contract changed")
    if (
        config.get("dimensions") != DIMENSIONS
        or config.get("initializer") != INITIALIZER
        or config.get("cuda") != CUDA
        or config.get("lock") != LOCK
        or config.get("flags") != FLAGS
    ):
        raise InitializationError("initializer contract changed")
    if set(config.get("helpers", {})) != HELPERS or set(config.get("code", {})) != {
        "driver",
        "launcher",
        "collector",
    }:
        raise InitializationError("code inventory changed")
    values: dict[str, Any] = {}
    bindings: dict[str, Any] = {}
    bindings["plan"] = check_regular_binding(config["plan"])
    for value in config["code"].values():
        check_regular_binding(value)
    for name in (
        "prospective_inputs",
        "plan_approval",
        "calibration_acceptance",
        "calibration_result",
        "calibration_physical_closure",
        "fresh_dev_acceptance",
        "fresh_dev_cases",
        "source_prerequisites",
        "previous_failure",
        "cases",
        "accepted_target_model_manifest",
        "manifest",
    ):
        values[name], bindings[name] = read_binding(config[name])
    source = values["source_prerequisites"]
    previous_failure = values["previous_failure"]
    if (
        bindings["previous_failure"]["sha256"] != PREVIOUS_FAILURE_SHA256
        or previous_failure.get("schema")
        != "olmo-granite-selected-layer-initialization-failure-closure/v1"
        or previous_failure.get("verdict") != "FAILED_TRACE_VALIDATION_PRESERVED"
        or previous_failure.get("strict_zero_cleanup") is not True
        or previous_failure.get("original_lock_released") is not True
        or previous_failure.get("historical_tensor_files_hashed") != 0
        or previous_failure.get("new_tensor_files_hashed") != 0
        or not false_flags(previous_failure)
    ):
        raise InitializationError("preserved predecessor failure changed")
    ids = source.get("initialization_case_ids")
    sources = source.get("sources")
    if (
        bindings["source_prerequisites"]["sha256"] != SOURCE_PREREQUISITES_SHA256
        or source.get("schema")
        != "olmo-granite-selected-layer-initialization-source-prerequisites/v1"
        or source.get("initialization_cases") != CASES
        or ids is None
        or canonical(ids) != CASE_DIGEST
        or source.get("initialization_case_ids_sha256") != CASE_DIGEST
        or not isinstance(sources, list)
        or len(sources) != CASES
        or source.get("source_only") is not True
        or source.get("metadata_prerequisites_verified") is not True
        or source.get("gpu_execution_approved") is not False
        or not false_flags(source)
    ):
        raise InitializationError("source prerequisites changed")
    if [row.get("case_id") for row in sources] != ids or [
        row.get("initialization_order") for row in sources
    ] != list(range(CASES)):
        raise InitializationError("source initialization order changed")
    for row in sources:
        shape = row.get("shape")
        if (
            row.get("provenance") != "accepted_fit_reuse"
            or row.get("source_only") is not True
            or row.get("dtype") != "torch.float32"
            or not isinstance(shape, list)
            or len(shape) != 3
            or shape[0] != 32
            or shape[2] != 8192
        ):
            raise InitializationError("source payload contract changed")
        if stat_sources and stat_row(Path(str(row["path"]))) != row.get(
            "accepted_stat"
        ):
            raise InitializationError("historical source stat changed")
    calibration = values["calibration_acceptance"]
    result = values["calibration_result"]
    closure = values["calibration_physical_closure"]
    approval = values["plan_approval"]
    prospective = values["prospective_inputs"]
    if (
        prospective.get("schema")
        != "olmo-granite-selected-layer-comparison-prospective-inputs/v1"
        or prospective.get("state") != "PROSPECTIVE_UNFROZEN_EXECUTION_BLOCKED"
        or not false_flags(prospective)
    ):
        raise InitializationError("prospective inputs changed")
    if (
        approval.get("verdict") != "APPROVE_FIXED_SELECTED_LAYER_STUDY_PLAN"
        or approval.get("approved") is not True
        or not same_binding(approval.get("plan"), bindings["plan"])
        or not same_binding(
            approval.get("prospective_inputs"), bindings["prospective_inputs"]
        )
        or not false_flags(approval)
    ):
        raise InitializationError("prospective plan approval changed")
    if (
        calibration.get("schema")
        != "olmo-granite-selected-layer-calibration-independent-acceptance/v1"
        or calibration.get("verdict") != "ACCEPT_VALID_TRAIN_ONLY_LAYER_CALIBRATION"
        or calibration.get("approved") is not True
        or not same_binding(calibration.get("result"), bindings["calibration_result"])
        or not same_binding(
            calibration.get("physical_closure"),
            bindings["calibration_physical_closure"],
        )
        or not false_flags(calibration)
    ):
        raise InitializationError("calibration acceptance changed")
    if (
        closure.get("schema")
        != "olmo-granite-selected-layer-calibration-physical-closure/v1"
        or closure.get("verdict") != "PASS_SELECTED_LAYER_CALIBRATION_PHYSICAL_CLOSURE"
        or not same_binding(closure.get("result"), bindings["calibration_result"])
        or closure.get("strict_zero_cleanup") is not True
        or closure.get("contains_tensors") is not False
        or not false_flags(closure)
    ):
        raise InitializationError("calibration physical closure changed")
    mapping = result.get("mapping", {}).get("source_by_target")
    if (
        not isinstance(mapping, list)
        or len(mapping) != 40
        or any(type(v) is not int or v < 0 or v >= 32 for v in mapping)
        or mapping != sorted(mapping)
        or canonical(mapping)
        != "66601e8fdf7a5d3b13538c491d2ae7dc8caded580397bbc77090ad52a42c00f5"
    ):
        raise InitializationError("frozen primary mapping changed")
    fresh = values["fresh_dev_acceptance"]
    fresh_cases = values["fresh_dev_cases"]
    fresh_ids = (
        fresh_cases.get("case_ids")
        or fresh_cases.get("validation_ids")
        or fresh_cases.get("dev_case_ids")
    )
    if (
        fresh.get("schema")
        != "olmo-granite-selected-layer-fresh-dev-independent-acceptance/v1"
        or fresh.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or fresh.get("approved") is not True
        or fresh.get("final_dev_frozen") is not True
        or fresh.get("cases") != 64
        or not same_binding(fresh.get("candidate"), bindings["fresh_dev_cases"])
        or not false_flags(fresh)
        or not isinstance(fresh_ids, list)
        or len(fresh_ids) != 64
        or len(set(fresh_ids)) != 64
        or fresh.get("ordered_case_ids_sha256") != canonical(fresh_ids)
    ):
        raise InitializationError("fresh DEV freeze prerequisite changed")
    cases = values["cases"].get("training_cases") or values["cases"].get("cases")
    if not isinstance(cases, list):
        raise InitializationError("accepted cases changed")
    indexed = {row.get("id"): row for row in cases if isinstance(row, Mapping)}
    if set(ids) - set(indexed):
        raise InitializationError("initialization cases missing")
    helper = config["helpers"]["selected_layer_training"]
    if helper.get("sha256") != SELECTED_HELPER_SHA256:
        raise InitializationError("selected-layer helper changed")
    return {
        "values": values,
        "bindings": bindings,
        "source": source,
        "cases": indexed,
        "mapping": mapping,
    }


def resource_snapshot(
    config: Mapping[str, Any], guard: Any, torch: Any, stage: str
) -> dict[str, Any]:
    row = {
        "stage": stage,
        **guard.resources(dict(config), admission=False),
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }
    limits = config["cuda"]
    if (
        row["peak_allocated_bytes"] > limits["allocator_limit_bytes"]
        or row["peak_reserved_bytes"] > limits["allocator_limit_bytes"]
        or limits["protected_pid"] not in {item["pid"] for item in row["processes"]}
    ):
        raise InitializationError("resource contract changed")
    return row


def append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(dict(value), sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_helpers(config: Mapping[str, Any]) -> dict[str, Any]:
    paths = [str(Path(str(row["path"])).parent) for row in config["helpers"].values()]
    for path in paths:
        if path not in sys.path:
            sys.path.insert(0, path)
    modules = {}
    for name, expected in config["helpers"].items():
        path = Path(str(expected["path"]))
        raw = path.read_bytes()
        if (
            len(raw) != expected["bytes"]
            or hashlib.sha256(raw).hexdigest() != expected["sha256"]
        ):
            raise InitializationError(f"helper changed: {name}")
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise InitializationError(f"cannot import helper: {name}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        modules[name] = module
    return modules


def render_target(
    runtime: Any, case: Mapping[str, Any], rendering: Any
) -> dict[str, Any]:
    rendered = rendering.render_natural(runtime.tokenizer, case, scored_tokens=64)
    expected = case["render_checks"]["granite"]
    for key in ("prefix_ids", "continuation_ids", "target_ids"):
        if (
            len(rendered[key]) != expected[key]["count"]
            or canonical(rendered[key]) != expected[key]["sha256"]
        ):
            raise InitializationError("target rendering changed")
    return rendered


def source_declaration(
    row: Mapping[str, Any],
    source: Any,
    target: Any,
    plan: Any,
    rendered: Mapping[str, Any],
) -> dict[str, Any]:
    prefix_ids = rendered["prefix_ids"]
    return {
        "case_id": row["case_id"],
        "source_tokens": int(source.shape[1]),
        "target_tokens": int(target.shape[1]),
        "alignment_edges": int(plan.weight.numel()),
        "source_stat": row["accepted_stat"],
        "prefix_ids_sha256": canonical(prefix_ids),
        "target_batch_ids_sha256": canonical([prefix_ids]),
    }


def load_source(row: Mapping[str, Any], torch: Any) -> Mapping[str, Any]:
    path = Path(str(row["path"]))
    accepted_stat = row["accepted_stat"]
    if stat_row(path) != accepted_stat:
        raise InitializationError("historical source replaced before load")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if stat_row(path) != accepted_stat:
        raise InitializationError("historical source changed during load")
    source = payload.get("source")
    if (
        set(payload)
        != {
            "source",
            "case_id",
            "article_sha256",
            "source_geometry",
            "prefix_ids",
            "prefix_sha256",
            "source_only_trace",
            "prefill_proof",
        }
        or payload.get("case_id") != row["case_id"]
        or source.dtype != torch.float32
        or list(source.shape) != row["shape"]
        or canonical(payload.get("prefix_ids")) != row["prefix_ids_sha256"]
        or not isinstance(payload.get("prefill_proof"), Mapping)
    ):
        raise InitializationError("historical source payload changed")
    return payload


def seeded_control_proof(
    parent: Any, control: Any, torch: Any, selected: Any
) -> dict[str, Any]:
    left, right = parent.state_dict(), control.state_dict()
    equal = set(left) == set(right) and all(
        bool(torch.equal(left[k].detach().cpu(), right[k].detach().cpu())) for k in left
    )
    no_alias = set(left) == set(right) and all(
        left[k].data_ptr() != right[k].data_ptr() for k in left
    )
    if not equal or not no_alias or type(parent) is not type(control):
        raise InitializationError("seeded control changed or aliases treatment")
    return {
        "schema": "olmo-granite-selected-layer-seeded-control-proof/v1",
        "mapping": "primary_monotone",
        "mapping_sha256": canonical(list(selected.mapping_for("primary_monotone"))),
        "seed": SEED,
        "dimensions": DIMENSIONS,
        "state_rows": len(left),
        "pre_initialization_state_equal": True,
        "storage_aliased": False,
        "original_normalization_preserved": True,
        **FLAGS,
    }


def runtime_trace_receipt(trace: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [dict(row) for row in trace]
    if (
        len(rows) != CASES
        or any(
            row.get("purpose") != "selected_layer_initialization_prefix" for row in rows
        )
        or any(row.get("cache_present") is not False for row in rows)
    ):
        raise InitializationError("initialization forward trace changed")
    return {
        "schema": "olmo-granite-selected-layer-initialization-runtime-trace/v1",
        "prefix_forwards": CASES,
        "suffix_forwards": 0,
        "rows": rows,
        **FLAGS,
    }


def raw_runtime_trace_receipt(trace: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Preserve hook output exactly before enforcing the aggregate trace contract."""

    rows = [dict(row) for row in trace]
    return {
        "schema": "olmo-granite-selected-layer-initialization-raw-runtime-trace/v1",
        "rows": rows,
        "rows_observed": len(rows),
        **FLAGS,
    }


def accumulate_runtime_trace(
    accumulated: list[dict[str, Any]], current: Iterable[Mapping[str, Any]]
) -> None:
    accumulated.extend(dict(row) for row in current)


def write_runtime_trace_evidence(
    directory: Path, trace: Iterable[Mapping[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = [dict(row) for row in trace]
    raw_binding = write(
        directory / "runtime-trace-raw.json", raw_runtime_trace_receipt(rows)
    )
    validated_binding = write(
        directory / "runtime-trace.json", runtime_trace_receipt(rows)
    )
    return raw_binding, validated_binding


def write(path: Path, value: Mapping[str, Any]) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError(path)
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def file_binding(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def save_checkpoint(
    path: Path, adapter: Any, label: str, torch: Any, roster: Any, selected: Any
) -> dict[str, Any]:
    payload = {
        "schema": "olmo-granite-selected-layer-initialization-checkpoint/v1",
        "label": label,
        "step": 0,
        "seed": SEED,
        "dimensions": DIMENSIONS,
        "mapping": "primary_monotone",
        "mapping_values": list(selected.mapping_for("primary_monotone")),
        "state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
        **FLAGS,
    }
    with path.open("xb") as f:
        torch.save(payload, f)
    raw = path.read_bytes()
    binding = {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    return {k: v for k, v in payload.items() if k != "state_dict"} | {
        "checkpoint": binding,
        "adapter_manifest": roster.parameter_manifest(torch, adapter),
    }


def execute(
    config: Mapping[str, Any], output: Path, *, config_sha256: str | None = None
) -> dict[str, Any]:
    validated = validate_config(config, stat_sources=True)
    if output != Path(config["output_root"]) / "run-v1" or output.exists():
        raise InitializationError("output contract changed")
    if (
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
        or os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
    ):
        raise InitializationError("CUDA environment contract changed")
    output.mkdir(parents=False, exist_ok=False)
    init = output / "initialization"
    init.mkdir()
    mods = load_helpers(config)
    import torch
    import transformers

    if torch.cuda.is_initialized():
        raise InitializationError("CUDA initialized before controls")
    guard = mods["resource_guard"]
    admission = guard.resources(dict(config), admission=True)
    admission_binding = write(
        output / "admission.json",
        {
            "schema": "olmo-granite-selected-layer-initialization-admission/v1",
            **admission,
            **FLAGS,
        },
    )
    controls = {
        "schema": "olmo-granite-selected-layer-initialization-runtime-controls/v1",
        "seed": SEED,
        "deterministic_algorithms": True,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "tf32_matmul": False,
        "tf32_cudnn": False,
        **FLAGS,
    }
    controls_binding = write(output / "runtime-controls.json", controls)
    write(
        output / "RUN.json",
        {
            "schema": "olmo-granite-selected-layer-initialization-run/v1",
            "config_sha256": config_sha256 or canonical(config),
            "process_id": os.getpid(),
            **FLAGS,
        },
    )
    resources_path = output / "resources.jsonl"
    append_jsonl(resources_path, {"stage": "admission", **admission})
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.set_device(0)
    total_memory = int(torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.set_per_process_memory_fraction(
        config["cuda"]["allocator_limit_bytes"] / total_memory, 0
    )
    selected, mesh, roster, rendering, architectures, runtime_api = (
        mods["selected_layer_training"],
        mods["mesh_adapter"],
        mods["roster_runtime"],
        mods["mesh_rendering"],
        mods["mesh_architectures"],
        mods["transfer_runtime"],
    )
    runtime = adapter = control = None
    pairs: list[dict[str, Any]] = []
    declarations: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    primary: BaseException | None = None
    result: dict[str, Any] | None = None
    cleanup_binding: dict[str, Any] | None = None
    try:
        runtime = selected.build_bf16_runtime(
            validated["values"]["manifest"]["models"]["granite"],
            torch=torch,
            transformers=transformers,
            rendering=rendering,
            roster=roster,
        )
        before = roster.parameter_manifest(torch, runtime.model)
        if before != validated["values"]["accepted_target_model_manifest"]:
            raise InitializationError("accepted target model manifest changed")
        before_binding = write(init / "model-before.json", before)
        append_jsonl(
            resources_path,
            resource_snapshot(config, guard, torch, "target-model-loaded"),
        )
        for index, row in enumerate(validated["source"]["sources"], 1):
            payload = cache = target = aligned = None
            try:
                payload = load_source(row, torch)
                case = validated["cases"][row["case_id"]]
                rendered = render_target(runtime, case, rendering)
                cache = runtime_api.prefix_cache(
                    runtime, rendered, "selected_layer_initialization_prefix"
                )
                accumulate_runtime_trace(trace_rows, runtime.trace)
                target = (
                    architectures.cache_to_content(cache, runtime.model)[
                        :, : len(rendered["prefix_ids"]), :
                    ]
                    .detach()
                    .float()
                    .cpu()
                )
                if list(target.shape) != [40, len(rendered["prefix_ids"]), 2048]:
                    raise InitializationError("target response geometry changed")
                plan = rendering.alignment_plan(
                    payload["source_geometry"], rendered["geometry"], device="cpu"
                )
                aligned = plan.to_dense() @ payload["source"].float()
                pairs.append({"source": aligned, "target": target})
                declarations.append(
                    source_declaration(row, payload["source"], target, plan, rendered)
                )
            finally:
                payload = cache = target = aligned = None
                gc.collect()
                torch.cuda.empty_cache()
            append_jsonl(
                resources_path,
                resource_snapshot(
                    config, guard, torch, f"initialization-source-{index}"
                ),
            )
        append_jsonl(
            resources_path,
            resource_snapshot(config, guard, torch, "captures-complete"),
        )
        raw_trace_binding, trace_binding = write_runtime_trace_evidence(
            init, trace_rows
        )
        adapter_class = selected.mapped_adapter_class(
            mesh.PositionAwareAdapter, "primary_monotone", torch
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            adapter = adapter_class(**DIMENSIONS).to("cpu", dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            control = adapter_class(**DIMENSIONS).to("cpu", dtype=torch.float32)
        control_proof = seeded_control_proof(adapter, control, torch, selected)
        control_proof_binding = write(init / "seeded-control-proof.json", control_proof)
        pre_binding = write(
            init / "pre-initialization-adapter.json",
            roster.parameter_manifest(torch, adapter),
        )
        control_meta = save_checkpoint(
            init / "adapter-seeded-untrained.pt",
            control,
            "seeded-untrained",
            torch,
            roster,
            selected,
        )
        control_meta_binding = write(
            init / "adapter-seeded-untrained.json", control_meta
        )
        rows_path = init / "layer-evidence.jsonl"
        with rows_path.open("x") as stream:

            def sink(row: Mapping[str, Any]) -> None:
                stream.write(
                    json.dumps(dict(row), sort_keys=True, allow_nan=False) + "\n"
                )
                stream.flush()
                os.fsync(stream.fileno())

            started = time.perf_counter()
            reports, rows = selected.initialize_mapped_cuda_fp64(
                adapter,
                pairs,
                label="primary_monotone",
                torch=torch,
                ridge=config["initializer"]["ridge"],
                maximum_tokens=config["initializer"]["max_tokens"],
                evidence_sink=sink,
            )
            seconds = time.perf_counter() - started
        if (
            len(rows) != DIMENSIONS["target_layers"]
            or len(reports) != DIMENSIONS["target_layers"]
        ):
            raise InitializationError("initializer layer evidence changed")
        append_jsonl(
            resources_path,
            resource_snapshot(config, guard, torch, "solve-complete"),
        )
        adapter.to("cuda:0", dtype=torch.float32)
        initialized = save_checkpoint(
            init / "adapter-initialized-primary-monotone.pt",
            adapter,
            "initialized-primary-monotone",
            torch,
            roster,
            selected,
        )
        initialized_meta_binding = write(
            init / "adapter-initialized-primary-monotone.json", initialized
        )
        append_jsonl(
            resources_path,
            resource_snapshot(config, guard, torch, "checkpoints-saved"),
        )
        after = roster.parameter_manifest(torch, runtime.model)
        after_binding = write(init / "model-after.json", after)
        if before != after:
            raise InitializationError("target model changed")
        report = {
            "schema": "olmo-granite-selected-layer-initialization-report/v1",
            "case_ids": validated["source"]["initialization_case_ids"],
            "case_ids_sha256": CASE_DIGEST,
            "declarations": declarations,
            "mapping": list(selected.mapping_for("primary_monotone")),
            "mapping_sha256": canonical(list(selected.mapping_for("primary_monotone"))),
            "ridge": config["initializer"]["ridge"],
            "maximum_tokens": config["initializer"]["max_tokens"],
            "reports": reports,
            "layers": len(rows),
            "adapter_manifest": initialized["adapter_manifest"],
            "pre_initialization_adapter": pre_binding,
            "seeded_control_proof": control_proof_binding,
            "load_precision_evidence": runtime.load_precision_evidence,
            "runtime_trace": trace_binding,
            "raw_runtime_trace": raw_trace_binding,
            "initialization_seconds": seconds,
            **FLAGS,
        }
        report_binding = write(init / "report.json", report)
        append_jsonl(
            resources_path,
            resource_snapshot(config, guard, torch, "initialization-complete"),
        )
        result = {
            "schema": RESULT_SCHEMA,
            "config_sha256": config_sha256 or canonical(config),
            "initialization_cases": CASES,
            "mapping": "primary_monotone",
            "mapping_sha256": report["mapping_sha256"],
            "seeded_control": control_meta_binding,
            "initialized_checkpoint": initialized_meta_binding,
            "report": report_binding,
            "runtime_trace": trace_binding,
            "raw_runtime_trace": raw_trace_binding,
            "layer_evidence": file_binding(rows_path),
            "model_before": before_binding,
            "model_after": after_binding,
            "admission": admission_binding,
            "runtime_controls": controls_binding,
            "fresh_dev_prerequisite": config["fresh_dev_acceptance"],
            "training_performed": False,
            "dev_evaluation_performed": False,
            **FLAGS,
        }
    except BaseException as error:
        primary = error.with_traceback(None)
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
        try:
            write(
                output / "stage-error.json",
                {
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    **FLAGS,
                },
            )
        except BaseException:
            pass
    finally:
        pairs.clear()
        declarations.clear()
        trace_rows.clear()
        if adapter is not None:
            adapter.to("cpu")
        if control is not None:
            control.to("cpu")
        adapter = control = None
        gc.collect()
        cleanup_error: BaseException | None = None
        if runtime is not None:
            try:
                receipt = roster._final_cleanup(torch, runtime)
                cleanup_binding = write(output / "cleanup.json", receipt)
                if receipt.get("strict_zero") is not True:
                    raise InitializationError("strict-zero cleanup failed")
            except BaseException as error:
                cleanup_error = error
                try:
                    write(
                        output / "cleanup-error.json",
                        {
                            "error_type": type(error).__name__,
                            "error_message": str(error),
                            **FLAGS,
                        },
                    )
                except BaseException:
                    pass
        if primary is not None:
            if cleanup_error is not None:
                raise primary from cleanup_error
            raise primary
        if cleanup_error is not None:
            raise cleanup_error
    if result is None:
        raise InitializationError("initialization produced no result")
    if cleanup_binding is None:
        raise InitializationError("cleanup receipt missing")
    result["cleanup"] = cleanup_binding
    append_jsonl(
        resources_path, resource_snapshot(config, guard, torch, "cleanup-complete")
    )
    append_jsonl(resources_path, resource_snapshot(config, guard, torch, "completed"))
    result["resources"] = file_binding(resources_path)
    result_binding = write(output / "result.json", result)
    write(
        output / "WORK-COMPLETE.json",
        {
            "schema": "olmo-granite-selected-layer-initialization-work-complete/v1",
            "result": result_binding,
            **FLAGS,
        },
    )
    return result


def validate_only(
    config: Mapping[str, Any], *, config_sha256: str | None = None
) -> dict[str, Any]:
    validated = validate_config(config, stat_sources=True)
    mods = load_helpers(config)
    import torch

    if torch.cuda.is_initialized():
        raise InitializationError("CUDA initialized during CPU preflight")
    return {
        "schema": "olmo-granite-selected-layer-initialization-validation/v1",
        "config_sha256": config_sha256 or canonical(config),
        "cpu_validation_passed": True,
        "imported_helpers": sorted(mods),
        "source_files_statted": len(validated["source"]["sources"]),
        "tensor_values_loaded": 0,
        "fresh_dev_frozen": True,
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def main(argv: Iterable[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--config-sha256", required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--validate-only", action="store_true")
    a = p.parse_args(list(argv) if argv is not None else None)
    raw = a.config.read_bytes()
    if hashlib.sha256(raw).hexdigest() != a.config_sha256:
        raise InitializationError("config SHA changed")
    config = json.loads(raw)
    if a.validate_only:
        print(
            json.dumps(
                validate_only(config, config_sha256=a.config_sha256), sort_keys=True
            )
        )
        return 0
    if a.output is None:
        raise InitializationError("output required")

    def timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError("initialization inner timeout expired")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(config["inner_timeout_seconds"])
    try:
        execute(config, a.output, config_sha256=a.config_sha256)
    except BaseException as error:
        if a.output.is_dir() and not (a.output / "FAILED.json").exists():
            write(
                a.output / "FAILED.json",
                {
                    "schema": "olmo-granite-selected-layer-initialization-failed/v1",
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "traceback": traceback.format_exc(),
                    **FLAGS,
                },
            )
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
