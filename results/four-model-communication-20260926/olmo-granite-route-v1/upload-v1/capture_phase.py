"""Source-only OLMo2 prefix-capture phase for the frozen route cohort."""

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


CONFIG_SCHEMA = "olmo-granite-route-source-capture-config/v1"
RESULT_SCHEMA = "olmo-granite-route-source-capture-result/v1"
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
    "fit_acceptance",
    "fit_config",
    "fit_result",
    "fit_source_manifest",
    "fit_physical_closure",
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
REUSED_CASES = 20
NEW_CASES = 2092
NEW_FILES_MAX = NEW_CASES
NEW_BYTES_MAX = 1 << 40
DISK_RESERVE = 30 << 30
TIMEOUT = 7200
INNER_TIMEOUT = 7080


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
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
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
    """Publish secondary evidence without replacing an active primary error."""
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
    for parent in reversed(list(dict.fromkeys(str(path.parent) for path in paths.values()))):
        if parent not in sys.path:
            sys.path.insert(0, parent)
    modules: dict[str, Any] = {}
    for name in HELPER_IMPORT_ORDER:
        modules[name] = load_module(paths[name], name)
        if Path(str(modules[name].__file__)).resolve() != paths[name].resolve():
            raise CaptureError(f"helper import resolved outside binding: {name}")
    return modules


def validate_config(config: Mapping[str, Any]) -> None:
    if set(config) != TOP_KEYS or config.get("schema") != CONFIG_SCHEMA:
        raise CaptureError("config contract changed")
    if config.get("worker_id") != "h100" or config.get("seed") != 2026100222:
        raise CaptureError("worker or seed changed")
    if set(config.get("helpers", {})) != HELPERS:
        raise CaptureError("helper inventory changed")
    if config.get("timeout_seconds") != TIMEOUT or config.get("inner_timeout_seconds") != INNER_TIMEOUT:
        raise CaptureError("timeout contract changed")
    model = config.get("model")
    if model != {
        "alias": "olmo2",
        "identity": SOURCE_IDENTITY,
        "artifact_manifest_sha256": SOURCE_ARTIFACT,
        "load_dtype": "float16",
        "execution_dtype": "float32",
    }:
        raise CaptureError("source model contract changed")
    capture = config.get("capture")
    if capture != {
        "total_cases": TOTAL_CASES,
        "reused_cases": REUSED_CASES,
        "new_cases": NEW_CASES,
        "content_dtype": "float32",
        "source_only": True,
        "scored_tokens": 64,
        "total_source_tokens": 830832,
        "total_raw_bytes": 871190495232,
        "new_source_tokens": 822999,
        "new_raw_bytes": 862976999424,
    }:
        raise CaptureError("capture contract changed")
    if config.get("tensor_budget") != {
        "new_files": NEW_FILES_MAX,
        "new_bytes_maximum": NEW_BYTES_MAX,
        "disk_reserve_bytes": DISK_RESERVE,
    }:
        raise CaptureError("tensor budget changed")
    if config.get("flags") != FLAGS:
        raise CaptureError("quality flags changed")
    cuda = config.get("cuda")
    if cuda != {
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


def _same_content_binding(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def validate_positive_fit_lineage(
    config: Mapping[str, Any],
    acceptance: Mapping[str, Any],
    fit_result: Mapping[str, Any],
    physical: Mapping[str, Any],
    readiness: Mapping[str, Any],
    construction: Mapping[str, Any],
) -> None:
    classifications = (
        acceptance.get("classification"),
        fit_result.get("fit_gate", {}).get("classification"),
        physical.get("classification"),
        readiness.get("positive_fit_classification"),
        construction.get("fit_classification"),
    )
    if classifications != ("FIT_IMPROVED",) * len(classifications):
        raise CaptureError("positive fit classification changed")
    for label, record in (
        ("data readiness", readiness),
        ("data construction", construction),
    ):
        if not _same_content_binding(record.get("fit_acceptance"), config.get("fit_acceptance")):
            raise CaptureError(f"{label} fit acceptance binding changed")
        if not _same_content_binding(record.get("fit_config"), config.get("fit_config")):
            raise CaptureError(f"{label} fit config binding changed")


def load_inputs(config: Mapping[str, Any]) -> dict[str, Any]:
    paths = {
        name: check(config[name])
        for name in (
            "data",
            "data_readiness",
            "data_construction",
            "exclusions",
            "fit_acceptance",
            "fit_config",
            "fit_result",
            "fit_source_manifest",
            "fit_physical_closure",
            "manifest",
            "plan",
            "plan_approval",
        )
    }
    values = {
        name: json.loads(path.read_text())
        for name, path in paths.items()
        if name != "plan"
    }
    data = values["data"]
    if data.get("schema") != "olmo-granite-route-cases/v1":
        raise CaptureError("route cases schema changed")
    training = data.get("training_cases")
    validation = data.get("validation_cases")
    order = data.get("training_order")
    if not isinstance(training, list) or not isinstance(validation, list) or not isinstance(order, list):
        raise CaptureError("route case inventory changed")
    if len(training) != 2048 or len(validation) != 64 or len(order) != 2048:
        raise CaptureError("route case counts changed")
    by_id = {str(row["id"]): row for row in [*training, *validation]}
    ordered_ids = [str(row["case_id"]) for row in order] + [str(row["id"]) for row in validation]
    if len(by_id) != TOTAL_CASES or len(ordered_ids) != TOTAL_CASES or len(set(ordered_ids)) != TOTAL_CASES:
        raise CaptureError("route cases are not a 2112-case permutation")
    if set(by_id) != set(ordered_ids):
        raise CaptureError("route order differs from route cases")
    if canonical(order) != data.get("training_order_sha256"):
        raise CaptureError("route TRAIN order digest changed")
    readiness = values["data_readiness"]
    construction = values["data_construction"]
    exclusions = values["exclusions"]
    if (
        readiness.get("schema") != "olmo-granite-route-data-readiness/v1"
        or readiness.get("verdict") != "PASS_POSITIVE_FIT_GATED_DATA_FREEZE"
        or readiness.get("cases_sha256") != canonical(data)
        or readiness.get("construction_sha256") != canonical(construction)
        or readiness.get("exclusions_sha256") != canonical(exclusions)
        or readiness.get("launch_approved") is not False
    ):
        raise CaptureError("route data readiness changed")
    acceptance = values["fit_acceptance"]
    if (
        acceptance.get("schema") != "olmo-granite-adapter-fit-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_VALID_BOUNDED_TRAIN_FIT"
        or acceptance.get("approved") is not True
        or acceptance.get("config_sha256") != config["fit_config"]["sha256"]
        or acceptance.get("classification") != "FIT_IMPROVED"
    ):
        raise CaptureError("fit acceptance changed")
    if (
        acceptance.get("result", {}).get("sha256") != config["fit_result"]["sha256"]
        or acceptance.get("physical_closure", {}).get("sha256")
        != config["fit_physical_closure"]["sha256"]
    ):
        raise CaptureError("fit acceptance evidence crosslinks changed")
    for key, expected in FLAGS.items():
        if acceptance.get(key) is not expected:
            raise CaptureError(f"fit acceptance {key} changed")
    fit_config = values["fit_config"]
    if fit_config.get("schema") != "olmo-granite-adapter-fit-config/v1":
        raise CaptureError("fit config changed")
    fit_result = values["fit_result"]
    if (
        fit_result.get("schema") != "olmo-granite-adapter-fit-result/v1"
        or fit_result.get("config_sha256") != config["fit_config"]["sha256"]
        or fit_result.get("fit_gate", {}).get("passed") is not True
        or fit_result.get("fit_gate", {}).get("classification")
        != acceptance.get("classification")
    ):
        raise CaptureError("accepted fit result changed")
    if fit_result.get("source_captures", {}).get("sha256") != config["fit_source_manifest"]["sha256"]:
        raise CaptureError("fit source manifest/result crosslink changed")
    source_manifest = values["fit_source_manifest"]
    if not isinstance(source_manifest, Mapping) or len(source_manifest) != REUSED_CASES:
        raise CaptureError("fit source manifest changed")
    physical = values["fit_physical_closure"]
    if (
        physical.get("schema") != "olmo-granite-adapter-fit-physical-closure/v1"
        or physical.get("verdict") != "PASS_ADAPTER_FIT_PHYSICAL_CLOSURE"
        or physical.get("classification") != acceptance.get("classification")
    ):
        raise CaptureError("fit physical closure changed")
    if (
        physical.get("config", {}).get("sha256") != config["fit_config"]["sha256"]
        or physical.get("result", {}).get("sha256") != config["fit_result"]["sha256"]
    ):
        raise CaptureError("fit physical config/result crosslink changed")
    for label, record in (
        ("fit result", fit_result),
        ("fit physical closure", physical),
    ):
        for key, expected in FLAGS.items():
            if record.get(key) is not expected:
                raise CaptureError(f"{label} {key} changed")
    validate_positive_fit_lineage(
        config,
        acceptance,
        fit_result,
        physical,
        readiness,
        construction,
    )
    plan_approval = values["plan_approval"]
    if plan_approval.get("approved") is not True:
        raise CaptureError("route capture plan is not approved")
    if plan_approval.get("plan", {}).get("sha256") != config["plan"]["sha256"]:
        raise CaptureError("route capture plan approval changed")
    reuse_ids = list(data.get("initialization_ids", []))
    fit_selection_path = check(fit_config["selection"])
    fit_selection = json.loads(fit_selection_path.read_text())
    reuse_ids.extend(
        case_id for case_id in fit_selection["fit_ids"] if case_id not in set(reuse_ids)
    )
    if len(reuse_ids) != REUSED_CASES or len(set(reuse_ids)) != REUSED_CASES:
        raise CaptureError("accepted reuse cohort changed")
    if set(source_manifest) != set(reuse_ids):
        raise CaptureError("accepted fit source manifest IDs changed")
    total_tokens = sum(
        int(by_id[case_id]["render_checks"]["olmo2"]["prefix_tokens"])
        for case_id in ordered_ids
    )
    new_tokens = sum(
        int(by_id[case_id]["render_checks"]["olmo2"]["prefix_tokens"])
        for case_id in ordered_ids
        if case_id not in set(reuse_ids)
    )
    if (
        total_tokens != config["capture"]["total_source_tokens"]
        or total_tokens * 32 * 8192 * 4 != config["capture"]["total_raw_bytes"]
        or new_tokens != config["capture"]["new_source_tokens"]
        or new_tokens * 32 * 8192 * 4 != config["capture"]["new_raw_bytes"]
    ):
        raise CaptureError("source token/byte capacity arithmetic changed")
    return {
        **values,
        "paths": paths,
        "by_id": by_id,
        "ordered_ids": ordered_ids,
        "reuse_ids": reuse_ids,
    }


def validate_reused(inputs: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    physical = inputs["fit_physical_closure"]
    tensor_bindings = physical.get("tensor_bindings", {})
    if not isinstance(tensor_bindings, Mapping) or len(tensor_bindings) != 43:
        raise CaptureError("fit physical tensor binding inventory changed")
    observed_bindings: dict[tuple[int, str], Mapping[str, Any]] = {}
    for row in tensor_bindings.values():
        if isinstance(row, Mapping):
            observed_bindings[(int(row.get("bytes", -1)), str(row.get("sha256", "")))] = row
    records: dict[str, dict[str, Any]] = {}
    order_index = {case_id: index for index, case_id in enumerate(inputs["ordered_ids"])}
    for case_id in inputs["reuse_ids"]:
        source = inputs["fit_source_manifest"][case_id]
        case = inputs["by_id"][case_id]
        file_record = source.get("file")
        if not isinstance(file_record, Mapping):
            raise CaptureError("reused source file binding changed")
        path = Path(str(file_record.get("path")))
        identity = stat_identity(path)
        if identity["bytes"] != file_record.get("bytes"):
            raise CaptureError("reused source file size changed")
        physical_record = tensor_bindings.get(str(path))
        if (
            not isinstance(physical_record, Mapping)
            or dict(physical_record) != dict(file_record)
            or (identity["bytes"], str(file_record.get("sha256"))) not in observed_bindings
        ):
            raise CaptureError("reused source lacks accepted physical binding")
        records[case_id] = {
            "case_id": case_id,
            "order_index": order_index[case_id],
            "study_split": case["study_split"],
            "provenance": "accepted_fit_reuse",
            "file": dict(file_record),
            "stat_identity": identity,
            "shape": source["shape"],
            "dtype": source["dtype"],
            "article_sha256": source["article_sha256"],
            "source_model_identity": source["source_model_identity"],
            "source_artifact_manifest_sha256": source["source_artifact_manifest_sha256"],
            "source_geometry": source["source_geometry"],
            "render_check": case["render_checks"]["olmo2"],
            "prefix_ids_sha256": source["prefix_ids_sha256"],
            "source_only_trace": source["source_only_trace"],
            "prefill_proof": source["prefill_proof"],
            "historical_content_rehashed": False,
            **FLAGS,
        }
    return records


def runtime_controls(config: Mapping[str, Any], torch: Any) -> dict[str, Any]:
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise CaptureError("CUBLAS_WORKSPACE_CONFIG changed")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]:
        raise CaptureError("CUDA_VISIBLE_DEVICES changed")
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
        "schema": "olmo-granite-route-source-runtime-controls/v1",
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


def render_case(runtime: Any, case: Mapping[str, Any], rendering: Any) -> dict[str, Any]:
    rendered = rendering.render_natural(runtime.tokenizer, case, scored_tokens=64)
    expected = case["render_checks"]["olmo2"]
    for key in ("prefix_ids", "continuation_ids", "target_ids"):
        if len(rendered[key]) != expected[key]["count"] or canonical(rendered[key]) != expected[key]["sha256"]:
            raise CaptureError(f"OLMo2 render changed for {case['id']}")
    if int(rendered["prefix_tokens"]) != expected["prefix_tokens"]:
        raise CaptureError("OLMo2 prefix tokens changed")
    return rendered


def disk_guard(output: Path, written: int, next_bytes: int) -> None:
    if written + next_bytes > NEW_BYTES_MAX:
        raise CaptureError("new source captures exceed the fixed 1 TiB cap")
    if shutil.disk_usage(output).free < next_bytes + DISK_RESERVE:
        raise CaptureError("disk reserve would be crossed by next capture")


def resource_row(config: Mapping[str, Any], guard: Any, torch: Any, stage: str) -> dict[str, Any]:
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
        or config["cuda"]["protected_pid"] not in {item["pid"] for item in row["processes"]}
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
    reused = validate_reused(inputs)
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
            "schema": "olmo-granite-route-source-capture-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            **FLAGS,
        },
    )
    modules = load_helpers(config)
    guard = modules["resource_guard"]
    admission = guard.resources(dict(config), admission=True)
    write(
        output / "admission.json",
        {"schema": "olmo-granite-route-source-capture-admission/v1", **admission},
    )
    disk_free = shutil.disk_usage(output).free
    if disk_free < NEW_BYTES_MAX + DISK_RESERVE:
        raise CaptureError("fixed source capture storage admission failed")
    write(
        output / "storage-admission.json",
        {
            "schema": "olmo-granite-route-source-capture-storage-admission/v1",
            "new_bytes_maximum": NEW_BYTES_MAX,
            "reserve_bytes": DISK_RESERVE,
            "free_bytes": disk_free,
            "passed": True,
            **FLAGS,
        },
    )
    controls = runtime_controls(config, torch)
    write(output / "runtime-controls.json", controls)
    roster = modules["roster_runtime"]
    runtime = roster.NativeRuntime.__new__(roster.NativeRuntime)
    runtime.trace = []
    runtime.last_answer_evidence = None
    runtime.model = None
    primary: BaseException | None = None
    primary_text: str | None = None
    cleanup_secondary: str | None = None
    cleanup_receipt: dict[str, Any] | None = None
    records = dict(reused)
    new_records: list[dict[str, Any]] = []
    written = 0
    source = None
    started = time.perf_counter()
    capture_seconds = 0.0
    runtime_seconds = 0.0
    try:
        model_load_started = time.perf_counter()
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
        if runtime.identity != SOURCE_IDENTITY or runtime.model_artifacts_sha256 != SOURCE_ARTIFACT:
            raise CaptureError("source model identity changed")
        model_load_seconds = time.perf_counter() - model_load_started
        manifest_before_started = time.perf_counter()
        before = roster.parameter_manifest(torch, runtime.model)
        manifest_before_seconds = time.perf_counter() - manifest_before_started
        write(output / "parameter-before.json", before)
        append(resources_path, resource_row(config, guard, torch, "source-model-loaded"))
        new_ids = [case_id for case_id in inputs["ordered_ids"] if case_id not in reused]
        if len(new_ids) != NEW_CASES:
            raise CaptureError("new capture cohort changed")
        for index, case_id in enumerate(new_ids):
            source = None
            case = inputs["by_id"][case_id]
            rendered = render_case(runtime, case, modules["mesh_rendering"])
            try:
                capture_started = time.perf_counter()
                source = modules["transfer_runtime"].capture_source(runtime, rendered).detach().cpu()
                capture_seconds += time.perf_counter() - capture_started
                proof = modules["continuation_scoring"].validate_prefill(
                    runtime.trace,
                    rendered["prefix_ids"],
                    model_id="olmo2",
                    purpose="source-prefix-capture",
                )
                if list(source.shape) != [32, len(rendered["prefix_ids"]), 8192] or str(source.dtype) != "torch.float32":
                    raise CaptureError("OLMo2 source capture geometry changed")
                estimate = int(source.numel() * source.element_size()) + (2 << 20)
                append(
                    resources_path,
                    resource_row(config, guard, torch, f"source-{index + 1}-before-write"),
                )
                disk_guard(output, written, estimate)
                path = new_dir / f"{index:04d}.pt"
                with path.open("xb") as stream:
                    torch.save(
                        {
                            "schema": "olmo-granite-route-source-capture/v1",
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
                if written > NEW_BYTES_MAX:
                    raise CaptureError("serialized captures exceeded the fixed 1 TiB cap")
                if shutil.disk_usage(output).free < DISK_RESERVE:
                    raise CaptureError("disk reserve crossed after capture write")
                record = {
                    "case_id": case_id,
                    "order_index": inputs["ordered_ids"].index(case_id),
                    "study_split": case["study_split"],
                    "provenance": "new_source_capture",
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
                records[case_id] = record
                new_records.append(record)
            finally:
                source = None
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        manifest_after_started = time.perf_counter()
        after = roster.parameter_manifest(torch, runtime.model)
        manifest_after_seconds = time.perf_counter() - manifest_after_started
        write(output / "parameter-after.json", after)
        if before != after:
            raise CaptureError("source model changed")
        ordered_records = [records[case_id] for case_id in inputs["ordered_ids"]]
        write(
            source_dir / "combined-manifest.json",
            {
                "schema": "olmo-granite-route-source-combined-manifest/v1",
                "records": ordered_records,
                "case_ids_sha256": canonical(inputs["ordered_ids"]),
                "total_cases": TOTAL_CASES,
                "reused_cases": REUSED_CASES,
                "new_cases": NEW_CASES,
                "new_bytes": written,
                "historical_files_rehashed": 0,
                "new_file_hashes_computed_once": NEW_CASES,
                "source_model": config["model"],
                "content_dtype": "float32",
                "source_only": True,
                **FLAGS,
            },
        )
        write(
            source_dir / "SOURCE-CAPTURES-FROZEN.json",
            {
                "schema": "olmo-granite-route-source-captures-frozen/v1",
                "manifest": binding(source_dir / "combined-manifest.json"),
                "new_manifest": binding(source_dir / "new-captures.jsonl"),
                "new_files": NEW_CASES,
                "new_bytes": written,
                "source_only": True,
                "target_model_loaded": False,
                "training_performed": False,
                "frozen_unix": time.time(),
                **FLAGS,
            },
        )
        runtime_seconds = time.perf_counter() - started
        write(
            source_dir / "timings.json",
            {
                "schema": "olmo-granite-route-source-capture-timings/v1",
                "model_load_seconds": model_load_seconds,
                "parameter_manifest_before_seconds": manifest_before_seconds,
                "capture_seconds": capture_seconds,
                "parameter_manifest_after_seconds": manifest_after_seconds,
                "total_seconds": runtime_seconds,
                **FLAGS,
            },
        )
        append(resources_path, resource_row(config, guard, torch, "source-captures-frozen"))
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
            publication_error = try_write_error(
                output / "cleanup-error.json",
                {
                    "schema": "olmo-granite-route-source-cleanup-error/v1",
                    "error": cleanup_secondary,
                    **FLAGS,
                },
            )
            if publication_error is not None:
                cleanup_secondary += f"; publication_error={publication_error}"
            if primary is None:
                raise
    if primary is not None:
        if primary_text is not None:
            try_write_error(
                output / "primary-error.json",
                {
                    "schema": "olmo-granite-route-source-primary-error/v1",
                    "error_type": type(primary).__name__,
                    "error": str(primary),
                    "traceback": primary_text,
                    **FLAGS,
                },
            )
        raise primary.with_traceback(None)
    if cleanup_secondary is not None:
        raise CaptureError("source cleanup failed")
    if cleanup_receipt is None or cleanup_receipt.get("strict_zero") is not True:
        raise CaptureError("source cleanup receipt is absent or invalid")
    tensor_records = [
        {"case_id": row["case_id"], "file": row["file"]} for row in new_records
    ]
    write(
        output / "tensor-inventory.json",
        {
            "schema": "olmo-granite-route-source-tensor-inventory/v1",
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
        "reused_cases": REUSED_CASES,
        "new_cases": NEW_CASES,
        "new_bytes": written,
        "runtime_seconds": runtime_seconds,
        "source_only": True,
        "source_model_loaded_then_cleaned": True,
        "target_model_loaded": False,
        "training_performed": False,
        "model_frozen": True,
        "data": dict(config["data"]),
        "data_readiness": dict(config["data_readiness"]),
        "data_construction": dict(config["data_construction"]),
        "exclusions": dict(config["exclusions"]),
        "fit_acceptance": dict(config["fit_acceptance"]),
        "fit_config": dict(config["fit_config"]),
        "fit_result": dict(config["fit_result"]),
        "fit_physical_closure": dict(config["fit_physical_closure"]),
        "plan": dict(config["plan"]),
        "plan_approval": dict(config["plan_approval"]),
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
            "schema": "olmo-granite-route-source-capture-work-complete/v1",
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
    reused = validate_reused(inputs)
    if len(reused) != REUSED_CASES:
        raise CaptureError("CPU validation reuse inventory changed")
    modules = load_helpers(config)
    imported = sorted(modules)
    import torch

    if torch.cuda.is_initialized():
        raise CaptureError("CPU validation initialized CUDA")
    return {
        "schema": "olmo-granite-route-source-capture-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "imported_helpers": imported,
        "torch_imported": True,
        "cuda_initialized": False,
        "reused_source_files_verified": len(reused),
        **FLAGS,
    }


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    if sha256(config_path) != claimed:
        raise CaptureError("config SHA changed")
    config = json.loads(config_path.read_text())
    return capture(config, claimed, output)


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
    previous = {name: signal.getsignal(name) for name in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    alarm_previous = signal.getsignal(signal.SIGALRM)

    def stop(signum: int, _frame: Any) -> None:
        raise CaptureError(f"received signal {signum}")

    for name in previous:
        signal.signal(name, stop)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("inner timeout")))
    signal.setitimer(signal.ITIMER_REAL, INNER_TIMEOUT)
    try:
        execute(args.config, args.config_sha256, args.output)
    except BaseException as error:
        if args.output.exists() and not (args.output / "FAILED.json").exists():
            try_write_error(
                args.output / "FAILED.json",
                {
                    "schema": "olmo-granite-route-source-capture-failed/v1",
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
