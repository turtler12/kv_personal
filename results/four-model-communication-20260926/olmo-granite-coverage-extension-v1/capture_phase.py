"""Source-only OLMo2 capture for the prospective coverage-extension cohort."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import sys
import time
import traceback
from typing import Any, Mapping


CONFIG_SCHEMA = "olmo-granite-coverage-extension-source-capture-config/v1"
RESULT_SCHEMA = "olmo-granite-coverage-extension-source-capture-result/v1"
DATA_SCHEMA = "olmo-granite-coverage-extension-cases/v1"
READINESS_SCHEMA = "olmo-granite-coverage-extension-data-readiness/v1"
CONSTRUCTION_SCHEMA = "olmo-granite-coverage-extension-data-construction/v1"
EXCLUSIONS_SCHEMA = "olmo-granite-coverage-extension-exclusions/v1"
AUDIT_SCHEMA = "olmo-granite-coverage-extension-data-availability-audit/v1"
EXPOSURE_SCHEMA = "olmo-granite-coverage-extension-exposure-closure/v1"
APPROVAL_SCHEMA = "olmo-granite-coverage-extension-capture-plan-approval/v1"
HELPERS = {
    "roster_runtime",
    "resource_guard",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
}
HELPER_IMPORT_ORDER = (
    "resource_guard",
    "roster_runtime",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
)
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "helpers",
    "data",
    "data_readiness",
    "data_construction",
    "exclusions",
    "data_audit",
    "exposure_closure",
    "manifest",
    "plan",
    "plan_approval",
    "code",
    "cuda",
    "lock",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "model",
    "capture",
    "tensor_budget",
    "flags",
}
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
SOURCE_IDENTITY = (
    "allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84"
)
SOURCE_ARTIFACT = "450cd11eddc2eaf4285a0b89c58f5588bd348bef68ea0c53aef4c8f69e023400"
TOTAL_CASES = 2112
TRAIN_CASES = 2048
DEV_CASES = 64
REUSED_CASES = 0
NEW_CASES = TOTAL_CASES
NEW_BYTES_MAX = 1 << 40
DISK_RESERVE = 30 << 30
TIMEOUT = 7200
INNER_TIMEOUT = 7080
OUTPUT_ROOT = "/home/ubuntu/model-mesh-20260926/olmo-granite-coverage-extension-v1/capture-v1/attempt-v1"
SOURCE_LAYERS = 32
SOURCE_WIDTH = 8192
FP32_BYTES = 4


class CaptureError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def stat_identity(path: Path) -> dict[str, Any]:
    observed = path.lstat()
    if path.is_symlink() or not stat.S_ISREG(observed.st_mode):
        raise CaptureError(f"capture is not a regular nonsymlink: {path}")
    return {
        "path": str(path),
        "bytes": observed.st_size,
        "device": observed.st_dev,
        "inode": observed.st_ino,
        "mtime_ns": observed.st_mtime_ns,
    }


def check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise CaptureError("file binding fields changed")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != value["bytes"]
        or sha256(path) != value["sha256"]
    ):
        raise CaptureError(f"bound input changed: {path}")
    return path


def write(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return binding(path)


def append(path: Path, value: Any) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def try_write_error(path: Path, value: Mapping[str, Any]) -> str | None:
    try:
        if not path.exists():
            write(path, value)
        return None
    except BaseException as error:
        return f"{type(error).__name__}: {error}"


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise CaptureError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_helpers(config: Mapping[str, Any]) -> dict[str, Any]:
    paths = {name: check(config["helpers"][name]) for name in HELPER_IMPORT_ORDER}
    for parent in reversed(
        list(dict.fromkeys(str(path.parent) for path in paths.values()))
    ):
        if parent not in sys.path:
            sys.path.insert(0, parent)
    modules = {name: load_module(paths[name], name) for name in HELPER_IMPORT_ORDER}
    for name, module in modules.items():
        if Path(str(module.__file__)).resolve() != paths[name].resolve():
            raise CaptureError(f"helper import resolved outside binding: {name}")
    return modules


def _capture_contract(config: Mapping[str, Any]) -> Mapping[str, Any]:
    value = config.get("capture")
    if not isinstance(value, Mapping) or set(value) != {
        "total_cases",
        "training_cases",
        "dev_cases",
        "reused_cases",
        "new_cases",
        "content_dtype",
        "source_only",
        "scored_tokens",
        "total_source_tokens",
        "total_raw_bytes",
        "new_source_tokens",
        "new_raw_bytes",
        "dev_prefix_preprocessing_allowed",
        "dev_continuation_or_target_forward_allowed",
        "recipient_forward_allowed",
    }:
        raise CaptureError("capture contract fields changed")
    fixed = {
        "total_cases": TOTAL_CASES,
        "training_cases": TRAIN_CASES,
        "dev_cases": DEV_CASES,
        "reused_cases": 0,
        "new_cases": TOTAL_CASES,
        "content_dtype": "float32",
        "source_only": True,
        "scored_tokens": 64,
        "dev_prefix_preprocessing_allowed": True,
        "dev_continuation_or_target_forward_allowed": False,
        "recipient_forward_allowed": False,
    }
    for key, expected in fixed.items():
        if value.get(key) != expected:
            raise CaptureError(f"capture contract changed: {key}")
    for key in (
        "total_source_tokens",
        "total_raw_bytes",
        "new_source_tokens",
        "new_raw_bytes",
    ):
        if type(value.get(key)) is not int or int(value[key]) <= 0:
            raise CaptureError(f"capture capacity field changed: {key}")
    if (
        value["total_source_tokens"] != value["new_source_tokens"]
        or value["total_raw_bytes"] != value["new_raw_bytes"]
    ):
        raise CaptureError("all-new capture capacity changed")
    return value


def validate_config(config: Mapping[str, Any]) -> None:
    if set(config) != TOP_KEYS or config.get("schema") != CONFIG_SCHEMA:
        raise CaptureError("config contract changed")
    if config.get("worker_id") != "h100" or config.get("seed") != 2026100222:
        raise CaptureError("worker or seed changed")
    if set(config.get("helpers", {})) != HELPERS:
        raise CaptureError("helper inventory changed")
    if set(config.get("code", {})) != {"driver", "launcher"}:
        raise CaptureError("code inventory changed")
    if (
        config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
    ):
        raise CaptureError("timeout contract changed")
    if config.get("output_root") != OUTPUT_ROOT:
        raise CaptureError("output root changed")
    if config.get("model") != {
        "alias": "olmo2",
        "identity": SOURCE_IDENTITY,
        "artifact_manifest_sha256": SOURCE_ARTIFACT,
        "load_dtype": "float16",
        "execution_dtype": "float32",
    }:
        raise CaptureError("source model contract changed")
    _capture_contract(config)
    if config.get("tensor_budget") != {
        "new_files": NEW_CASES,
        "new_bytes_maximum": NEW_BYTES_MAX,
        "disk_reserve_bytes": DISK_RESERVE,
    }:
        raise CaptureError("tensor budget changed")
    if config.get("flags") != FLAGS:
        raise CaptureError("quality flags changed")
    if config.get("cuda") != {
        "allocator_limit_bytes": 44 << 30,
        "device": "cuda:0",
        "disk_reserve_bytes": DISK_RESERVE,
        "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
        "minimum_free_bytes": 50 << 30,
        "minimum_host_available_bytes": 64 << 30,
        "process_ceiling_bytes": 43 << 30,
        "process_rss_ceiling_bytes": 64 << 30,
        "protected_pid": 68068,
    }:
        raise CaptureError("CUDA resource contract changed")
    if config.get("lock") != {
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        "device": 64769,
        "inode": 30718008,
    }:
        raise CaptureError("lock identity changed")


def _rows(
    data: Mapping[str, Any], config: Mapping[str, Any]
) -> tuple[dict[str, Mapping[str, Any]], list[str]]:
    if data.get("schema") != DATA_SCHEMA:
        raise CaptureError("coverage-extension cases schema changed")
    training, validation, order = (
        data.get("training_cases"),
        data.get("validation_cases"),
        data.get("training_order"),
    )
    if (
        not isinstance(training, list)
        or not isinstance(validation, list)
        or not isinstance(order, list)
    ):
        raise CaptureError("case inventory changed")
    if (len(training), len(validation), len(order)) != (
        TRAIN_CASES,
        DEV_CASES,
        TRAIN_CASES,
    ):
        raise CaptureError("case counts changed")
    if any(row.get("study_split") != "training" for row in training) or any(
        row.get("study_split") != "candidate_validation" for row in validation
    ):
        raise CaptureError("case split changed")
    rows = [*training, *validation]
    by_id = {str(row.get("id")): row for row in rows}
    ordered = [str(row.get("case_id")) for row in order] + [
        str(row.get("id")) for row in validation
    ]
    articles = [str(row.get("article_sha256")) for row in rows]
    if (
        len(by_id) != TOTAL_CASES
        or len(set(ordered)) != TOTAL_CASES
        or set(by_id) != set(ordered)
    ):
        raise CaptureError("ordered cases are not an exact 2112-case permutation")
    if len(set(articles)) != TOTAL_CASES or any(len(value) != 64 for value in articles):
        raise CaptureError("case articles are not disjoint")
    if canonical(order) != data.get("training_order_sha256"):
        raise CaptureError("TRAIN order digest changed")
    tokens = 0
    for case_id in ordered:
        check_row = by_id[case_id].get("render_checks", {}).get("olmo2")
        if not isinstance(check_row, Mapping):
            raise CaptureError("OLMo2 render proof missing")
        prefix = check_row.get("prefix_ids")
        if not isinstance(prefix, Mapping) or set(prefix) != {"count", "sha256"}:
            raise CaptureError("prefix render proof changed")
        count = check_row.get("prefix_tokens")
        if type(count) is not int or count != prefix.get("count") or count <= 0:
            raise CaptureError("prefix token count changed")
        tokens += count
    expected_bytes = tokens * SOURCE_LAYERS * SOURCE_WIDTH * FP32_BYTES
    capture = _capture_contract(config)
    if (
        tokens != capture["total_source_tokens"]
        or tokens != capture["new_source_tokens"]
        or expected_bytes != capture["total_raw_bytes"]
        or expected_bytes != capture["new_raw_bytes"]
        or expected_bytes > NEW_BYTES_MAX
    ):
        raise CaptureError("source token/byte capacity arithmetic changed")
    return by_id, ordered


def load_inputs(config: Mapping[str, Any]) -> dict[str, Any]:
    for value in config["code"].values():
        check(value)
    names = (
        "data",
        "data_readiness",
        "data_construction",
        "exclusions",
        "data_audit",
        "exposure_closure",
        "manifest",
        "plan",
        "plan_approval",
    )
    paths = {name: check(config[name]) for name in names}
    values = {
        name: json.loads(path.read_text())
        for name, path in paths.items()
        if name != "plan"
    }
    data = values["data"]
    by_id, ordered = _rows(data, config)
    readiness, construction, exclusions = (
        values["data_readiness"],
        values["data_construction"],
        values["exclusions"],
    )
    if (
        readiness.get("schema") != READINESS_SCHEMA
        or readiness.get("verdict") != "PASS_FROZEN_COVERAGE_EXTENSION_DATA"
        or readiness.get("cases_sha256") != canonical(data)
        or readiness.get("construction_sha256") != canonical(construction)
        or readiness.get("exclusions_sha256") != canonical(exclusions)
        or readiness.get("launch_approved") is not False
    ):
        raise CaptureError("data readiness changed")
    if (
        construction.get("schema") != CONSTRUCTION_SCHEMA
        or exclusions.get("schema") != EXCLUSIONS_SCHEMA
    ):
        raise CaptureError("data construction or exclusions changed")
    audit, exposure = values["data_audit"], values["exposure_closure"]
    if (
        audit.get("schema") != AUDIT_SCHEMA
        or audit.get("selection_seed") != 2026100301
        or audit.get("runtime_seed") != 2026100222
        or len(audit.get("candidate_training_cases", [])) != TRAIN_CASES
        or len(audit.get("candidate_validation_cases", [])) != DEV_CASES
        or audit.get("source_prefix_tokens_total")
        != config["capture"]["total_source_tokens"]
        or audit.get("projected_source_capture_raw_bytes")
        != config["capture"]["total_raw_bytes"]
    ):
        raise CaptureError("availability audit changed")
    if (
        audit["candidate_training_cases"] != data["training_cases"]
        or audit["candidate_validation_cases"] != data["validation_cases"]
    ):
        raise CaptureError("frozen cases differ from availability audit")
    if (
        exposure.get("schema") != EXPOSURE_SCHEMA
        or exposure.get("verdict") != "PASS_COMPLETE_HISTORICAL_EXPOSURE_CLOSURE"
    ):
        raise CaptureError("exposure closure changed")
    for label, expected in (
        ("data_audit", config["data_audit"]),
        ("exposure_closure", config["exposure_closure"]),
    ):
        if (
            readiness.get(label, {}).get("bytes") != expected["bytes"]
            or readiness.get(label, {}).get("sha256") != expected["sha256"]
        ):
            raise CaptureError(f"readiness {label} binding changed")
    approval = values["plan_approval"]
    if (
        approval.get("schema") != APPROVAL_SCHEMA
        or approval.get("verdict") != "APPROVE_FROZEN_SOURCE_CAPTURE"
        or approval.get("approved") is not True
        or approval.get("plan_sha256") != config["plan"]["sha256"]
        or approval.get("data_sha256") != config["data"]["sha256"]
        or approval.get("readiness_sha256") != config["data_readiness"]["sha256"]
    ):
        raise CaptureError("capture plan approval changed")
    for label, record in (
        ("readiness", readiness),
        ("availability audit", audit),
        ("exposure closure", exposure),
        ("plan approval", approval),
    ):
        for key, expected in FLAGS.items():
            if record.get(key) is not expected:
                raise CaptureError(f"{label} {key} changed")
    return {**values, "paths": paths, "by_id": by_id, "ordered_ids": ordered}


def runtime_controls(config: Mapping[str, Any], torch: Any) -> dict[str, Any]:
    if (
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
        or os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
    ):
        raise CaptureError("CUDA environment changed")
    torch.manual_seed(int(config["seed"]))
    torch.cuda.manual_seed_all(int(config["seed"]))
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)
    total = int(torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.set_per_process_memory_fraction(
        config["cuda"]["allocator_limit_bytes"] / total, 0
    )
    return {
        "schema": "olmo-granite-coverage-extension-source-runtime-controls/v1",
        "seed": int(config["seed"]),
        "cuda_seeded": True,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "allocator_limit_bytes": config["cuda"]["allocator_limit_bytes"],
        "device_total_memory": total,
        **FLAGS,
    }


def render_case(
    runtime: Any, case: Mapping[str, Any], rendering: Any
) -> dict[str, Any]:
    rendered = rendering.render_natural(runtime.tokenizer, case, scored_tokens=64)
    expected = case["render_checks"]["olmo2"]
    # Continuation rendering is checked for frozen-data identity only. It is not
    # passed to the source model; capture_source consumes prefix_ids exclusively.
    for key in ("prefix_ids", "continuation_ids", "target_ids"):
        if (
            len(rendered[key]) != expected[key]["count"]
            or canonical(rendered[key]) != expected[key]["sha256"]
        ):
            raise CaptureError(f"OLMo2 render changed for {case['id']}")
    if int(rendered["prefix_tokens"]) != expected["prefix_tokens"]:
        raise CaptureError("OLMo2 prefix tokens changed")
    return rendered


def validate_captured_source(source: Any, prefix_tokens: int) -> None:
    if (
        list(source.shape) != [SOURCE_LAYERS, prefix_tokens, SOURCE_WIDTH]
        or str(source.dtype) != "torch.float32"
    ):
        raise CaptureError("OLMo2 source capture geometry changed")
    if bool(source.requires_grad):
        raise CaptureError("OLMo2 source capture is not detached content")


def disk_guard(output: Path, written: int, next_bytes: int) -> None:
    if written + next_bytes > NEW_BYTES_MAX:
        raise CaptureError("new source captures exceed the fixed 1 TiB cap")
    if shutil.disk_usage(output).free < next_bytes + DISK_RESERVE:
        raise CaptureError("disk reserve would be crossed by next capture")


def resource_row(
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
    if (
        int(row["own_bytes"]) > config["cuda"]["process_ceiling_bytes"]
        or int(row["peak_allocated_bytes"]) > config["cuda"]["allocator_limit_bytes"]
        or int(row["peak_reserved_bytes"]) > config["cuda"]["allocator_limit_bytes"]
        or int(row["host_memory"]["process_rss_bytes"])
        > config["cuda"]["process_rss_ceiling_bytes"]
        or config["cuda"]["protected_pid"]
        not in {item["pid"] for item in row["processes"]}
    ):
        raise CaptureError("resource ceiling crossed")
    return row


def _cleanup(torch: Any, roster: Any, runtime: Any, path: Path) -> dict[str, Any]:
    receipt = roster._final_cleanup(torch, runtime)
    write(path, receipt)
    if receipt.get("strict_zero") is not True:
        raise CaptureError("source CUDA allocations survived cleanup")
    return receipt


def capture(config: Mapping[str, Any], claimed: str, output: Path) -> dict[str, Any]:
    import torch
    import transformers

    validate_config(config)
    inputs = load_inputs(config)
    if output != Path(str(config["output_root"])) / "run-v1":
        raise CaptureError("output path changed")
    if output.exists():
        raise CaptureError(f"refusing existing output {output}")
    output.mkdir(parents=True)
    source_dir = output / "source"
    new_dir = source_dir / "new"
    new_dir.mkdir(parents=True)
    resources_path = output / "resources.jsonl"
    write(
        output / "RUN.json",
        {
            "schema": "olmo-granite-coverage-extension-source-capture-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            **FLAGS,
        },
    )
    modules = load_helpers(config)
    guard = modules["resource_guard"]
    write(
        output / "admission.json",
        {
            "schema": "olmo-granite-coverage-extension-source-capture-admission/v1",
            **guard.resources(dict(config), admission=True),
        },
    )
    disk_free = shutil.disk_usage(output).free
    if disk_free < NEW_BYTES_MAX + DISK_RESERVE:
        raise CaptureError("fixed source capture storage admission failed")
    write(
        output / "storage-admission.json",
        {
            "schema": "olmo-granite-coverage-extension-source-capture-storage-admission/v1",
            "new_bytes_maximum": NEW_BYTES_MAX,
            "reserve_bytes": DISK_RESERVE,
            "free_bytes": disk_free,
            "passed": True,
            **FLAGS,
        },
    )
    write(output / "runtime-controls.json", runtime_controls(config, torch))
    roster = modules["roster_runtime"]
    runtime = roster.NativeRuntime.__new__(roster.NativeRuntime)
    runtime.trace = []
    runtime.last_answer_evidence = None
    runtime.model = None
    primary: BaseException | None = None
    primary_text: str | None = None
    cleanup_secondary: str | None = None
    cleanup_receipt: dict[str, Any] | None = None
    records: list[dict[str, Any]] = []
    written = 0
    source = None
    started = time.perf_counter()
    capture_seconds = 0.0
    runtime_seconds = 0.0
    try:
        model_started = time.perf_counter()
        roster.NativeRuntime.__init__(
            runtime,
            torch,
            transformers,
            modules["mesh_rendering"],
            inputs["manifest"],
            "olmo2",
            "cuda:0",
        )
        runtime.geometry = modules["mesh_architectures"].geometry(runtime.model)
        roster._validate_execution_domain(torch, runtime.model)
        if (
            runtime.identity != SOURCE_IDENTITY
            or runtime.model_artifacts_sha256 != SOURCE_ARTIFACT
        ):
            raise CaptureError("source model identity changed")
        model_seconds = time.perf_counter() - model_started
        before_started = time.perf_counter()
        before = roster.parameter_manifest(torch, runtime.model)
        before_seconds = time.perf_counter() - before_started
        write(output / "parameter-before.json", before)
        append(
            resources_path, resource_row(config, guard, torch, "source-model-loaded")
        )
        for index, case_id in enumerate(inputs["ordered_ids"]):
            source = None
            case = inputs["by_id"][case_id]
            rendered = render_case(runtime, case, modules["mesh_rendering"])
            try:
                capture_started = time.perf_counter()
                source = (
                    modules["transfer_runtime"]
                    .capture_source(runtime, rendered)
                    .detach()
                    .cpu()
                )
                capture_seconds += time.perf_counter() - capture_started
                proof = modules["continuation_scoring"].validate_prefill(
                    runtime.trace,
                    rendered["prefix_ids"],
                    model_id="olmo2",
                    purpose="source-prefix-capture",
                )
                validate_captured_source(source, len(rendered["prefix_ids"]))
                estimate = int(source.numel() * source.element_size()) + (2 << 20)
                append(
                    resources_path,
                    resource_row(
                        config, guard, torch, f"source-{index + 1}-before-write"
                    ),
                )
                disk_guard(output, written, estimate)
                path = new_dir / f"{index:04d}.pt"
                with path.open("xb") as stream:
                    torch.save(
                        {
                            "schema": "olmo-granite-coverage-extension-source-capture/v1",
                            "case_id": case_id,
                            "article_sha256": case["article_sha256"],
                            "source": source,
                            "source_geometry": rendered["geometry"],
                            "prefix_ids": rendered["prefix_ids"],
                            "prefix_sha256": rendered["prefix_sha256"],
                            "source_only_trace": list(runtime.trace),
                            "prefill_proof": proof,
                        },
                        stream,
                    )
                file_record = binding(path)
                written += int(file_record["bytes"])
                if (
                    written > NEW_BYTES_MAX
                    or shutil.disk_usage(output).free < DISK_RESERVE
                ):
                    raise CaptureError("serialized captures crossed storage bound")
                record = {
                    "case_id": case_id,
                    "order_index": index,
                    "study_split": case["study_split"],
                    "provenance": "coverage_extension_new_source_capture",
                    "file": file_record,
                    "stat_identity": stat_identity(path),
                    "shape": list(source.shape),
                    "dtype": str(source.dtype),
                    "article_sha256": case["article_sha256"],
                    "source_model_identity": runtime.identity,
                    "source_artifact_manifest_sha256": runtime.model_artifacts_sha256,
                    "source_geometry": rendered["geometry"],
                    "render_check": case["render_checks"]["olmo2"],
                    "prefix_ids_sha256": canonical(rendered["prefix_ids"]),
                    "source_only_trace": list(runtime.trace),
                    "prefill_proof": proof,
                    "content_hash_computed_once_at_finalization": True,
                    **FLAGS,
                }
                append(source_dir / "new-captures.jsonl", record)
                records.append(record)
            finally:
                source = None
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        after_started = time.perf_counter()
        after = roster.parameter_manifest(torch, runtime.model)
        after_seconds = time.perf_counter() - after_started
        write(output / "parameter-after.json", after)
        if before != after:
            raise CaptureError("source model changed")
        write(
            source_dir / "combined-manifest.json",
            {
                "schema": "olmo-granite-coverage-extension-source-combined-manifest/v1",
                "records": records,
                "case_ids_sha256": canonical(inputs["ordered_ids"]),
                "total_cases": TOTAL_CASES,
                "training_cases": TRAIN_CASES,
                "dev_cases": DEV_CASES,
                "reused_cases": 0,
                "new_cases": TOTAL_CASES,
                "new_bytes": written,
                "historical_files_rehashed": 0,
                "new_file_hashes_computed_once": TOTAL_CASES,
                "source_model": config["model"],
                "content_dtype": "float32",
                "source_only": True,
                "dev_continuation_or_target_forward_performed": False,
                "recipient_forward_performed": False,
                **FLAGS,
            },
        )
        write(
            source_dir / "SOURCE-CAPTURES-FROZEN.json",
            {
                "schema": "olmo-granite-coverage-extension-source-captures-frozen/v1",
                "manifest": binding(source_dir / "combined-manifest.json"),
                "new_manifest": binding(source_dir / "new-captures.jsonl"),
                "new_files": TOTAL_CASES,
                "new_bytes": written,
                "source_only": True,
                "target_model_loaded": False,
                "training_performed": False,
                "dev_continuation_or_target_forward_performed": False,
                "recipient_forward_performed": False,
                "frozen_unix": time.time(),
                **FLAGS,
            },
        )
        runtime_seconds = time.perf_counter() - started
        write(
            source_dir / "timings.json",
            {
                "schema": "olmo-granite-coverage-extension-source-capture-timings/v1",
                "model_load_seconds": model_seconds,
                "parameter_manifest_before_seconds": before_seconds,
                "capture_seconds": capture_seconds,
                "parameter_manifest_after_seconds": after_seconds,
                "total_seconds": runtime_seconds,
                **FLAGS,
            },
        )
        append(
            resources_path, resource_row(config, guard, torch, "source-captures-frozen")
        )
    except BaseException as error:
        primary = error
        primary_text = "".join(traceback.format_exception(error))
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
    finally:
        source = None
        gc.collect()
        try:
            cleanup_receipt = _cleanup(
                torch, roster, runtime, output / "source-cleanup.json"
            )
        except BaseException as cleanup_error:
            cleanup_secondary = f"{type(cleanup_error).__name__}: {cleanup_error}"
            publication = try_write_error(
                output / "cleanup-error.json",
                {
                    "schema": "olmo-granite-coverage-extension-source-cleanup-error/v1",
                    "error": cleanup_secondary,
                    **FLAGS,
                },
            )
            if publication is not None:
                cleanup_secondary += f"; publication_error={publication}"
            if primary is None:
                raise
    if primary is not None:
        if primary_text is not None:
            try_write_error(
                output / "primary-error.json",
                {
                    "schema": "olmo-granite-coverage-extension-source-primary-error/v1",
                    "error_type": type(primary).__name__,
                    "error": str(primary),
                    "traceback": primary_text,
                    **FLAGS,
                },
            )
        raise primary.with_traceback(None)
    if (
        cleanup_secondary is not None
        or cleanup_receipt is None
        or cleanup_receipt.get("strict_zero") is not True
    ):
        raise CaptureError("source cleanup failed")
    tensor_records = [
        {"case_id": row["case_id"], "file": row["file"]} for row in records
    ]
    write(
        output / "tensor-inventory.json",
        {
            "schema": "olmo-granite-coverage-extension-source-tensor-inventory/v1",
            "records": tensor_records,
            "files": len(tensor_records),
            "bytes": sum(int(row["file"]["bytes"]) for row in tensor_records),
            "new_content_hashes_computed_once_at_finalization": True,
            "historical_content_rehashed": False,
            **FLAGS,
        },
    )
    result = {
        "schema": RESULT_SCHEMA,
        "config_sha256": claimed,
        "total_cases": TOTAL_CASES,
        "training_cases": TRAIN_CASES,
        "dev_cases": DEV_CASES,
        "reused_cases": 0,
        "new_cases": TOTAL_CASES,
        "new_bytes": written,
        "runtime_seconds": runtime_seconds,
        "source_only": True,
        "source_model_loaded_then_cleaned": True,
        "target_model_loaded": False,
        "training_performed": False,
        "dev_continuation_or_target_forward_performed": False,
        "recipient_forward_performed": False,
        "model_frozen": True,
        **{
            name: dict(config[name])
            for name in (
                "data",
                "data_readiness",
                "data_construction",
                "exclusions",
                "data_audit",
                "exposure_closure",
                "plan",
                "plan_approval",
            )
        },
        "admission": binding(output / "admission.json"),
        "storage_admission": binding(output / "storage-admission.json"),
        "runtime_controls": binding(output / "runtime-controls.json"),
        "parameter_before": binding(output / "parameter-before.json"),
        "parameter_after": binding(output / "parameter-after.json"),
        "resources": binding(resources_path),
        "timings": binding(source_dir / "timings.json"),
        "new_captures": binding(source_dir / "new-captures.jsonl"),
        "combined_manifest": binding(source_dir / "combined-manifest.json"),
        "captures_frozen": binding(source_dir / "SOURCE-CAPTURES-FROZEN.json"),
        "tensor_inventory": binding(output / "tensor-inventory.json"),
        "cleanup": binding(output / "source-cleanup.json"),
        "strict_zero": cleanup_receipt["strict_zero"],
        **FLAGS,
    }
    result_binding = write(output / "result.json", result)
    write(
        output / "WORK-COMPLETE.json",
        {
            "schema": "olmo-granite-coverage-extension-source-capture-work-complete/v1",
            "pid": os.getpid(),
            "completed_unix": time.time(),
            "config_sha256": claimed,
            "result": result_binding,
            **FLAGS,
        },
    )
    return result


def validate_only(config: Mapping[str, Any], claimed: str) -> dict[str, Any]:
    validate_config(config)
    inputs = load_inputs(config)
    modules = load_helpers(config)
    import torch

    if torch.cuda.is_initialized():
        raise CaptureError("CPU validation initialized CUDA")
    return {
        "schema": "olmo-granite-coverage-extension-source-capture-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "cases_verified": len(inputs["ordered_ids"]),
        "reused_source_files_verified": 0,
        "imported_helpers": sorted(modules),
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    if sha256(config_path) != claimed:
        raise CaptureError("config SHA changed")
    return capture(json.loads(config_path.read_text()), claimed, output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if sha256(args.config) != args.config_sha256:
        raise CaptureError("config SHA changed")
    config = json.loads(args.config.read_text())
    if args.validate_only:
        print(json.dumps(validate_only(config, args.config_sha256), sort_keys=True))
        return 0
    previous = {
        name: signal.getsignal(name)
        for name in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    }
    alarm_previous = signal.getsignal(signal.SIGALRM)

    def stop(signum: int, _frame: Any) -> None:
        raise CaptureError(f"received signal {signum}")

    for name in previous:
        signal.signal(name, stop)
    signal.signal(
        signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("inner timeout"))
    )
    signal.setitimer(signal.ITIMER_REAL, INNER_TIMEOUT)
    try:
        execute(args.config, args.config_sha256, args.output)
    except BaseException as error:
        if args.output.exists() and not (args.output / "FAILED.json").exists():
            try_write_error(
                args.output / "FAILED.json",
                {
                    "schema": "olmo-granite-coverage-extension-source-capture-failed/v1",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": "".join(traceback.format_exception(error)),
                    "config_sha256": args.config_sha256,
                    **FLAGS,
                },
            )
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, alarm_previous)
        for name, handler in previous.items():
            signal.signal(name, handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
