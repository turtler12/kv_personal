#!/usr/bin/env python3
"""Fail-closed, stdlib-only supervisor for the counterfactual diagnostic."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping, Sequence

PLAN_SCHEMA = "counterfactual-logit-runtime-plan/v1"
RUNTIME_REVIEW_SCHEMA = "counterfactual-logit-runtime-review/v1"
ALIGNMENT_REVIEW_SCHEMA = "cache-alignment-experiment-release/v1"
CHECKPOINT_SHA256 = "222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137"
PINNED = {
    "device": "mps",
    "dtype": "float16",
    "attention": "eager",
    "mps_memory_fraction": 0.75,
    "max_new_tokens": 32,
}
BUDGETS = {
    "disk_bytes": 30 << 30,
    "cache_bytes": 2 << 30,
    "spool_bytes": 4 << 30,
    "expected_source_bytes": 7_626_424_320,
}
CORE_ORDER = (
    "mesh_architectures",
    "mesh_data",
    "mesh_manifest",
    "mesh_rendering",
    "mesh_adapter",
    "mesh_mixer",
    "mesh_campaign",
)
HELPER_ORDER = (
    "runtime_cache",
    "scorer",
    "tokenizer_prepare",
    "runtime_validate",
    "runtime_measure",
)
BOUND_SOURCE_NAMES = (
    "scorer.py",
    "tokenizer_prepare.py",
    "runtime_cache.py",
    "runtime_measure.py",
    "runtime_validate.py",
    "runtime_stages.py",
    "runtime_driver.py",
    "test_scorer.py",
    "test_tokenizer_prepare.py",
    "test_runtime_cache.py",
    "test_runtime_measure.py",
    "test_runtime_transformer.py",
    "test_runtime_stages.py",
    "test_runtime_driver.py",
    "PLAN.md",
    "RUNTIME_DESIGN.md",
)
BASE_BINDING_NAMES = frozenset(
    {
        "config",
        "checkpoint",
        "manifest",
        "protocol",
        "selection",
        "tokenization",
        *BOUND_SOURCE_NAMES,
    }
)
TOKENIZATION_BINDING_NAMES = frozenset(
    {
        "memory4_config",
        "render_case",
        "selection",
        "selection_cases",
        "selection_checkpoint",
        "selection_dataset_manifest",
        "source_config_json",
        "source_generation_config_json",
        "source_tokenizer_config_json",
        "source_tokenizer_json",
        "target_added_tokens_json",
        "target_config_json",
        "target_generation_config_json",
        "target_special_tokens_map_json",
        "target_tokenizer_config_json",
        "target_tokenizer_json",
        "target_tokenizer_model",
        "tokenizer_prepare",
    }
)
PLAN_KEYS = frozenset(
    {
        "schema",
        "plan_sha256",
        "quality_certified",
        "promotion_allowed",
        "network_allowed",
        *PINNED,
        "budgets",
        "source_capture",
        "protocol_path",
        "selection_path",
        "tokenization_path",
        "config_path",
        "checkpoint_path",
        "manifest_path",
        "bindings",
        "execution_files",
        "model_configs",
        "environment",
        "lock",
        "alignment_gate",
    }
)
PROCESS_MARKERS = (
    "mesh_campaign",
    "benchmark_gpu.py --run",
    "runtime_driver.py --run",
    "runtime_driver.py --stage",
    "length-sweep",
    "--device mps",
    "mps_high_watermark",
    "automodelforcausallm",
)


class DriverError(RuntimeError):
    pass


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    ).hexdigest()


def _read(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise DriverError(f"cannot read {label}: {e}") from e
    if not isinstance(value, dict):
        raise DriverError(f"{label} must be an object")
    return value


def _write_new(path: Path, value: Any) -> None:
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _binding(path: Path) -> dict[str, str]:
    path = path.resolve(strict=True)
    if not path.is_file():
        raise DriverError(f"not a file: {path}")
    return {"path": str(path), "sha256": file_sha256(path)}


def _validate_binding(name: str, record: Any) -> None:
    if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
        raise DriverError(f"invalid binding: {name}")
    path = Path(record["path"])
    if (
        not path.is_absolute()
        or not path.is_file()
        or file_sha256(path) != record["sha256"]
    ):
        raise DriverError(f"bound file changed or missing: {name}")


def _validate_sized_binding(name: str, record: Any) -> None:
    if not isinstance(record, dict) or set(record) != {"path", "sha256", "bytes"}:
        raise DriverError(f"invalid sized binding: {name}")
    path = Path(record["path"])
    if (
        not path.is_absolute()
        or not path.is_file()
        or isinstance(record["bytes"], bool)
        or not isinstance(record["bytes"], int)
        or path.stat().st_size != record["bytes"]
        or file_sha256(path) != record["sha256"]
    ):
        raise DriverError(f"bound sized file changed or missing: {name}")


def _defaults() -> dict[str, Path]:
    diagnostic = Path(__file__).resolve().parent
    root = diagnostic.parent
    trained = root / "mps-qwen-phi-train-multiquery-v1-memory4"
    return {
        "diagnostic": diagnostic,
        "trained": trained,
        "config": trained / "config.json",
        "checkpoint": trained / "step-04608.pt",
        "protocol": diagnostic / "protocol-v4.json",
        "selection": diagnostic / "selection-v4.json",
        "tokenization": diagnostic / "tokenization-v1.json",
        "lock": root.parent
        / "cache-alignment-optimization-20260928"
        / ".mps-benchmark.lock",
    }


def _environment() -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for name in ("torch", "transformers", "safetensors"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": versions,
    }


def _source_capture_shape(tokenization: Mapping[str, Any]) -> dict[str, int]:
    cases = tokenization.get("cases")
    if not isinstance(cases, list) or len(cases) != 32:
        raise DriverError("tokenization must contain exactly 32 selected cases")
    total = 0
    artifacts = 0
    for case in cases:
        if not isinstance(case, dict):
            raise DriverError("tokenization case must be an object")
        geometry = case.get("geometry")
        if not isinstance(geometry, dict) or set(geometry) != {
            "original",
            "counterfactual",
        }:
            raise DriverError("tokenization variants changed")
        for variant in ("original", "counterfactual"):
            source = geometry[variant].get("source")
            shape = source.get("content_shape") if isinstance(source, dict) else None
            if (
                not isinstance(shape, list)
                or len(shape) != 3
                or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in shape)
                or shape[0] != 36
                or shape[2] != 2048
                or source.get("content_dtype") != "float32"
            ):
                raise DriverError("source capture geometry changed")
            total += math.prod(shape) * 4
            artifacts += 1
    return {"case_count": len(cases), "artifact_count": artifacts, "bytes": total}


def _validate_model_identities(
    config: Mapping[str, Any], tokenization: Mapping[str, Any]
) -> None:
    models = config.get("models")
    runtime = tokenization.get("runtime")
    if not isinstance(models, dict) or not isinstance(runtime, dict):
        raise DriverError("model identity metadata missing")
    expected = {
        "qwen3": runtime.get("source_identity"),
        "phi3": runtime.get("target_identity"),
    }
    if any(
        not isinstance(identity, str)
        or not identity
        or not isinstance(models.get(alias), dict)
        or models[alias].get("identity") != identity
        for alias, identity in expected.items()
    ):
        raise DriverError("config model identities differ from tokenization runtime")


def _validate_runtime_manifest(
    config: Mapping[str, Any], manifest: Mapping[str, Any], record: Mapping[str, Any]
) -> None:
    arguments = config.get("arguments")
    configured_path = arguments.get("manifest") if isinstance(arguments, dict) else None
    if (
        not isinstance(configured_path, str)
        or not configured_path
        or Path(configured_path).resolve() != Path(str(record.get("path", ""))).resolve()
        or config.get("manifest_sha256") != record.get("sha256")
    ):
        raise DriverError("training config manifest binding changed")
    if (
        manifest.get("schema") != "four-model-mesh/v1"
        or manifest.get("require_model_integrity") is not True
        or any(manifest.get(name) != value for name, value in PINNED.items() if name in {"device", "dtype", "attention"})
    ):
        raise DriverError("runtime manifest execution settings changed")
    maximum_prefix = manifest.get("maximum_prefix_tokens")
    maximum_total = manifest.get("maximum_total_tokens")
    if (
        isinstance(maximum_prefix, bool)
        or not isinstance(maximum_prefix, int)
        or maximum_prefix <= 0
        or isinstance(maximum_total, bool)
        or not isinstance(maximum_total, int)
        or maximum_total <= 0
        or maximum_prefix > maximum_total
    ):
        raise DriverError("runtime manifest token budgets are invalid")
    config_models = config.get("models")
    manifest_models = manifest.get("models")
    if not isinstance(config_models, dict) or not isinstance(manifest_models, dict):
        raise DriverError("runtime manifest models missing")
    for alias in ("qwen3", "phi3"):
        if manifest_models.get(alias) != config_models.get(alias):
            raise DriverError(f"runtime manifest model differs from training config: {alias}")


def _alignment_gate(
    alignment_output: Path, alignment_review: Path
) -> dict[str, Any]:
    output = alignment_output.resolve(strict=True)
    review_record = _binding(alignment_review)
    review = _read(Path(review_record["path"]), "alignment review")
    marker_name = review.get("completion_marker")
    if (
        review.get("schema") != ALIGNMENT_REVIEW_SCHEMA
        or review.get("independent_review") is not True
        or review.get("evaluated") is not True
        or review.get("benchmark_process_exited") is not True
        or Path(str(review.get("experiment_output", ""))).resolve() != output
        or marker_name not in {"DONE.json", "FAILED.json"}
    ):
        raise DriverError("alignment review is not a completed frozen gate")
    marker_record = _binding(output / marker_name)
    if marker_record["sha256"] != review.get("completion_marker_sha256"):
        raise DriverError("alignment completion marker differs from review")
    return {
        "experiment_output": str(output),
        "review": review_record,
        "completion_marker": marker_record,
    }


def prepare_plan(
    plan_path: Path,
    *,
    alignment_output: Path,
    alignment_review: Path,
    paths: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    p = _defaults()
    p.update(paths or {})
    if plan_path.exists():
        raise DriverError(f"plan already exists: {plan_path}")
    config = _read(p["config"], "config")
    declared = config.get("execution_sources")
    if not isinstance(declared, dict) or len(declared) != 13:
        raise DriverError("config must declare exactly 13 execution sources")
    execution_files = {}
    for name, expected in sorted(declared.items()):
        record = _binding(p["trained"] / f"execution-{name}")
        if record["sha256"] != expected:
            raise DriverError(f"execution source hash mismatch: {name}")
        execution_files[name] = record
    bindings = {
        "config": _binding(p["config"]),
        "checkpoint": _binding(p["checkpoint"]),
        "protocol": _binding(p["protocol"]),
        "selection": _binding(p["selection"]),
        "tokenization": _binding(p["tokenization"]),
    }
    if bindings["checkpoint"]["sha256"] != CHECKPOINT_SHA256:
        raise DriverError("checkpoint is not frozen step-04608")
    arguments = config.get("arguments")
    configured_manifest = arguments.get("manifest") if isinstance(arguments, dict) else None
    if not isinstance(configured_manifest, str) or not configured_manifest:
        raise DriverError("training config manifest path missing")
    bindings["manifest"] = _binding(Path(configured_manifest))
    manifest = _read(Path(bindings["manifest"]["path"]), "runtime manifest")
    _validate_runtime_manifest(config, manifest, bindings["manifest"])
    bindings.update(
        {name: _binding(p["diagnostic"] / name) for name in BOUND_SOURCE_NAMES}
    )
    models = config.get("models")
    model_configs = {}
    if not isinstance(models, dict):
        raise DriverError("config models missing")
    for name in ("qwen3", "phi3"):
        model = models.get(name)
        if not isinstance(model, dict) or not isinstance(model.get("path"), str):
            raise DriverError(f"model path missing: {name}")
        root = Path(model["path"])
        model_configs[name] = {
            key: _binding(root / f"{key}.json")
            for key in ("config", "generation_config")
        }
    tokenization = _read(p["tokenization"], "tokenization")
    _validate_model_identities(config, tokenization)
    source_capture = _source_capture_shape(tokenization)
    if source_capture["bytes"] != BUDGETS["expected_source_bytes"]:
        raise DriverError("computed source storage differs from frozen budget")
    lock = p["lock"].resolve(strict=True)
    stat = lock.stat()
    plan: dict[str, Any] = {
        "schema": PLAN_SCHEMA,
        "quality_certified": False,
        "promotion_allowed": False,
        "network_allowed": False,
        **PINNED,
        "budgets": dict(BUDGETS),
        "source_capture": source_capture,
        "protocol_path": bindings["protocol"]["path"],
        "selection_path": bindings["selection"]["path"],
        "tokenization_path": bindings["tokenization"]["path"],
        "config_path": bindings["config"]["path"],
        "checkpoint_path": bindings["checkpoint"]["path"],
        "manifest_path": bindings["manifest"]["path"],
        "bindings": bindings,
        "execution_files": execution_files,
        "model_configs": model_configs,
        "environment": _environment(),
        "lock": {"path": str(lock), "device": stat.st_dev, "inode": stat.st_ino},
        "alignment_gate": _alignment_gate(alignment_output, alignment_review),
    }
    plan["plan_sha256"] = canonical_sha256(plan)
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    _write_new(plan_path, plan)
    return plan


def validate_plan(plan_path: Path) -> dict[str, Any]:
    plan = _read(plan_path, "plan")
    if set(plan) != PLAN_KEYS:
        raise DriverError("runtime plan field inventory changed")
    unsigned = dict(plan)
    recorded = unsigned.pop("plan_sha256", None)
    if plan.get("schema") != PLAN_SCHEMA or recorded != canonical_sha256(unsigned):
        raise DriverError("plan schema/content hash mismatch")
    if (
        any(plan.get(k) != v for k, v in PINNED.items())
        or plan.get("budgets") != BUDGETS
    ):
        raise DriverError("pinned execution settings changed")
    if (
        plan.get("quality_certified") is not False
        or plan.get("promotion_allowed") is not False
        or plan.get("network_allowed") is not False
    ):
        raise DriverError("invalid diagnostic safety flags")
    bindings = plan.get("bindings")
    if not isinstance(bindings, dict) or set(bindings) != BASE_BINDING_NAMES:
        raise DriverError("binding inventory changed")
    for name, record in bindings.items():
        _validate_binding(name, record)
    for key in (
        "protocol",
        "selection",
        "tokenization",
        "config",
        "checkpoint",
        "manifest",
    ):
        if plan.get(f"{key}_path") != bindings[key]["path"]:
            raise DriverError(f"unbound top-level path: {key}")
    if bindings["checkpoint"]["sha256"] != CHECKPOINT_SHA256:
        raise DriverError("checkpoint binding changed")
    config = _read(Path(plan["config_path"]), "config")
    manifest = _read(Path(plan["manifest_path"]), "runtime manifest")
    _validate_runtime_manifest(config, manifest, bindings["manifest"])
    declared = config.get("execution_sources")
    records = plan.get("execution_files")
    if (
        not isinstance(declared, dict)
        or len(declared) != 13
        or not isinstance(records, dict)
        or set(records) != set(declared)
    ):
        raise DriverError("execution source inventory changed")
    for name, expected in declared.items():
        _validate_binding(name, records[name])
        if records[name]["sha256"] != expected:
            raise DriverError(f"execution source differs from config: {name}")
    model_configs = plan.get("model_configs")
    if not isinstance(model_configs, dict) or set(model_configs) != {"qwen3", "phi3"}:
        raise DriverError("model config binding inventory changed")
    models = config.get("models")
    if not isinstance(models, dict):
        raise DriverError("config models missing")
    for alias in ("qwen3", "phi3"):
        records_for_model = model_configs[alias]
        if not isinstance(records_for_model, dict) or set(records_for_model) != {
            "config",
            "generation_config",
        }:
            raise DriverError(f"model config binding inventory changed: {alias}")
        model = models.get(alias)
        manifest = model.get("artifact_manifest") if isinstance(model, dict) else None
        entries = manifest.get("files") if isinstance(manifest, dict) else None
        if not isinstance(entries, list):
            raise DriverError(f"model artifact manifest missing: {alias}")
        expected_files = {
            entry.get("path"): entry
            for entry in entries
            if isinstance(entry, dict)
            and entry.get("path") in {"config.json", "generation_config.json"}
        }
        for key, filename in (
            ("config", "config.json"),
            ("generation_config", "generation_config.json"),
        ):
            record = records_for_model[key]
            _validate_binding(f"{alias}/{filename}", record)
            entry = expected_files.get(filename)
            if not isinstance(entry, dict) or record["sha256"] != entry.get("sha256"):
                raise DriverError(
                    f"model config differs from artifact manifest: {alias}/{filename}"
                )
    environment = plan.get("environment")
    if environment != _environment():
        raise DriverError("runtime environment differs from frozen plan")
    packages = environment.get("packages") if isinstance(environment, dict) else None
    if (
        not isinstance(packages, dict)
        or packages.get("torch") != config.get("torch")
        or packages.get("transformers") != config.get("transformers")
    ):
        raise DriverError("runtime package versions differ from training config")
    tokenization = _read(Path(plan["tokenization_path"]), "tokenization")
    _validate_model_identities(config, tokenization)
    source_capture = _source_capture_shape(tokenization)
    if (
        plan.get("source_capture") != source_capture
        or source_capture["bytes"] != BUDGETS["expected_source_bytes"]
    ):
        raise DriverError("source capture storage plan changed")
    validate_alignment_gate(plan)
    return plan


def validate_runtime_review(plan: Mapping[str, Any], path: Path) -> dict[str, Any]:
    review = _read(path, "runtime review")
    expected = {name: value["sha256"] for name, value in plan["bindings"].items()}
    if (
        review.get("schema") != RUNTIME_REVIEW_SCHEMA
        or review.get("plan_sha256") != plan["plan_sha256"]
        or review.get("decision") != "approved"
        or review.get("independent_review") is not True
        or review.get("reviewed_binding_sha256") != expected
    ):
        raise DriverError("runtime review does not approve the complete bound plan")
    return review


def validate_alignment_gate(plan: Mapping[str, Any]) -> dict[str, Any]:
    gate = plan.get("alignment_gate")
    if not isinstance(gate, dict) or set(gate) != {
        "experiment_output",
        "review",
        "completion_marker",
    }:
        raise DriverError("alignment gate missing")
    output = Path(gate["experiment_output"])
    _validate_binding("alignment review", gate["review"])
    _validate_binding("alignment completion marker", gate["completion_marker"])
    review = _read(Path(gate["review"]["path"]), "alignment review")
    marker_name = review.get("completion_marker")
    if (
        review.get("schema") != ALIGNMENT_REVIEW_SCHEMA
        or review.get("independent_review") is not True
        or review.get("evaluated") is not True
        or review.get("benchmark_process_exited") is not True
    ):
        raise DriverError(
            "alignment experiment has not completed independent evaluation"
        )
    if Path(
        str(review.get("experiment_output", ""))
    ).resolve() != output.resolve() or marker_name not in {"DONE.json", "FAILED.json"}:
        raise DriverError("alignment review output/marker mismatch")
    marker = output / marker_name
    if (
        marker.resolve() != Path(gate["completion_marker"]["path"]).resolve()
        or gate["completion_marker"]["sha256"]
        != review.get("completion_marker_sha256")
    ):
        raise DriverError("alignment terminal marker absent or changed")
    return review


def validate_active_driver(plan: Mapping[str, Any]) -> None:
    record = plan["bindings"].get("runtime_driver.py")
    _validate_binding("runtime_driver.py", record)
    if Path(str(record["path"])).resolve() != Path(__file__).resolve():
        raise DriverError("active runtime driver differs from frozen binding")


def _ancestor_pids() -> set[int]:
    found = {os.getpid()}
    pid = os.getppid()
    while pid > 1 and pid not in found:
        found.add(pid)
        try:
            pid = int(
                subprocess.check_output(
                    ["ps", "-p", str(pid), "-o", "ppid="],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
            )
        except (OSError, subprocess.SubprocessError, ValueError):
            break
    return found


def assert_exclusive_gpu_job(processes: str | None = None) -> None:
    if processes is None:
        try:
            processes = subprocess.check_output(
                ["ps", "-axo", "pid=,ppid=,command="],
                text=True,
                stderr=subprocess.STDOUT,
            )
        except (OSError, subprocess.SubprocessError) as e:
            raise DriverError(f"cannot inspect competing processes: {e}") from e
    excluded = _ancestor_pids()
    conflicts = []
    for line in processes.splitlines():
        fields = line.strip().split(None, 2)
        if len(fields) != 3:
            continue
        try:
            pid = int(fields[0])
        except ValueError:
            continue
        if pid not in excluded and any(
            marker in fields[2].lower() for marker in PROCESS_MARKERS
        ):
            conflicts.append(line.strip())
    if conflicts:
        raise DriverError(
            "another project MPS/model job is active: " + "; ".join(conflicts)
        )


def _validate_lock_fd(plan: Mapping[str, Any], fd: int) -> dict[str, int]:
    try:
        descriptor = os.fstat(fd)
        disk = os.stat(plan["lock"]["path"])
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (OSError, KeyError) as e:
        raise DriverError(f"invalid inherited lock descriptor: {e}") from e
    identity = (descriptor.st_dev, descriptor.st_ino)
    if identity != (disk.st_dev, disk.st_ino) or identity != (
        plan["lock"].get("device"),
        plan["lock"].get("inode"),
    ):
        raise DriverError("lock inode/descriptor mismatch")
    return {"fd": fd, "device": identity[0], "inode": identity[1]}


def _acquire_lock(plan: Mapping[str, Any]) -> Any:
    handle = Path(plan["lock"]["path"]).open("r+b")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        _validate_lock_fd(plan, handle.fileno())
    except Exception:
        handle.close()
        raise
    return handle


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise DriverError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def _load_bound_modules(
    names: Sequence[str], records: Mapping[str, Any]
) -> dict[str, ModuleType]:
    occupied = [name for name in names if name in sys.modules]
    if occupied:
        raise DriverError("canonical modules already loaded: " + ", ".join(occupied))
    loaded: dict[str, ModuleType] = {}
    try:
        for name in names:
            record = records.get(f"{name}.py")
            if not isinstance(record, dict):
                raise DriverError(f"invalid binding: {name}")
            _validate_binding(name, record)
            path = Path(record["path"]).resolve()
            before = file_sha256(path)
            module = _load_module(name, path)
            if (
                before != record["sha256"]
                or file_sha256(path) != record["sha256"]
                or Path(str(module.__file__)).resolve() != path
            ):
                sys.modules.pop(name, None)
                raise DriverError(f"import provenance changed: {name}")
            loaded[name] = module
    except Exception:
        for name in loaded:
            sys.modules.pop(name, None)
        raise
    return loaded


def load_bound_helpers(plan: Mapping[str, Any]) -> dict[str, ModuleType]:
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[name] = "1"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    return _load_bound_modules(HELPER_ORDER, plan["bindings"])


def load_frozen_core(plan: Mapping[str, Any]) -> dict[str, ModuleType]:
    return _load_bound_modules(CORE_ORDER, plan["execution_files"])


def read_bundle(
    plan: Mapping[str, Any], scorer_module: ModuleType,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    for name in ("protocol", "selection", "tokenization"):
        _validate_binding(name, plan["bindings"][name])
    loader = getattr(scorer_module, "load_protocol", None)
    if not callable(loader):
        raise DriverError("bound scorer lacks load_protocol")
    try:
        loaded = loader(Path(plan["protocol_path"]))
    except Exception as error:
        raise DriverError(f"frozen protocol validation failed: {error}") from error
    if not isinstance(loaded, tuple) or len(loaded) != 3:
        raise DriverError("frozen protocol loader returned invalid bundle")
    protocol, selection, tokenization = loaded
    if not all(isinstance(value, dict) for value in loaded):
        raise DriverError("frozen protocol loader returned invalid bundle")
    if (
        Path(protocol["selection"]["path"]).resolve()
        != Path(plan["selection_path"]).resolve()
        or protocol["selection"]["sha256"] != plan["bindings"]["selection"]["sha256"]
        or Path(protocol["tokenization"]["path"]).resolve()
        != Path(plan["tokenization_path"]).resolve()
        or protocol["tokenization"]["sha256"]
        != plan["bindings"]["tokenization"]["sha256"]
    ):
        raise DriverError("protocol nested selection/tokenization binding differs from plan")
    nested = tokenization.get("bindings")
    if not isinstance(nested, dict) or set(nested) != TOKENIZATION_BINDING_NAMES:
        raise DriverError("tokenization binding inventory changed")
    for name, record in nested.items():
        _validate_sized_binding(f"tokenization/{name}", record)
    expected_crosslinks = {
        "memory4_config": plan["bindings"]["config"],
        "selection_checkpoint": plan["bindings"]["checkpoint"],
        "source_config_json": plan["model_configs"]["qwen3"]["config"],
        "source_generation_config_json": plan["model_configs"]["qwen3"]["generation_config"],
        "target_config_json": plan["model_configs"]["phi3"]["config"],
        "target_generation_config_json": plan["model_configs"]["phi3"]["generation_config"],
        "tokenizer_prepare": plan["bindings"]["tokenizer_prepare.py"],
        "render_case": plan["execution_files"]["mesh_rendering.py"],
    }
    for name, expected in expected_crosslinks.items():
        if nested[name]["sha256"] != expected["sha256"]:
            raise DriverError(f"tokenization cross-binding changed: {name}")
    if _source_capture_shape(tokenization) != plan["source_capture"]:
        raise DriverError("validated tokenization source storage changed")
    return protocol, selection, tokenization


def run_internal_stage(
    stage: str, *, plan_path: Path, review_path: Path, output: Path, lock_fd: int
) -> dict[str, Any]:
    if stage not in {"source", "recipient"}:
        raise DriverError(f"unknown stage: {stage}")
    plan = validate_plan(plan_path)
    validate_runtime_review(plan, review_path)
    validate_alignment_gate(plan)
    validate_active_driver(plan)
    lock = _validate_lock_fd(plan, lock_fd)
    assert_exclusive_gpu_job()
    helpers = load_bound_helpers(plan)
    core = load_frozen_core(plan)
    bundle = read_bundle(plan, helpers["scorer"])
    if output.exists():
        raise DriverError(f"stage output exists: {output}")
    output.mkdir(parents=True)
    module = _load_bound_modules(("runtime_stages",), plan["bindings"])[
        "runtime_stages"
    ]
    runner = getattr(module, "run_stage", None)
    if not callable(runner):
        raise DriverError("runtime_stages.run_stage missing")
    result = runner(stage, output, plan, core, bundle)
    if not isinstance(result, dict):
        raise DriverError("stage result must be an object")
    return {
        **result,
        "driver": {
            "stage": stage,
            "pid": os.getpid(),
            "plan_sha256": plan["plan_sha256"],
            "lock": lock,
        },
    }


def _launch_stage(
    stage: str, *, plan_path: Path, review_path: Path, run_output: Path, lock_fd: int
) -> dict[str, Any]:
    stage_output = run_output / stage
    log_path = run_output / f"stage-{stage}.log"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--stage",
        stage,
        "--plan",
        str(plan_path),
        "--review",
        str(review_path),
        "--output",
        str(stage_output),
        "--lock-fd",
        str(lock_fd),
    ]
    started = time.time()
    with log_path.open("x") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(lock_fd,),
            text=True,
        )
        power = None
        caffeinate = shutil.which("caffeinate")
        if caffeinate:
            power = subprocess.Popen(
                [caffeinate, "-dimsu", "-w", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        code = process.wait()
        if power:
            power.wait(timeout=10)
    record = {
        "schema": "counterfactual-logit-stage-exit/v1",
        "stage": stage,
        "pid": process.pid,
        "started_unix": started,
        "finished_unix": time.time(),
        "exit_code": code,
        "log_path": str(log_path.resolve()),
        "output_path": str(stage_output.resolve()),
        "plan_sha256": validate_plan(plan_path)["plan_sha256"],
    }
    _write_new(run_output / f"stage-{stage}-result.json", record)
    if code:
        raise DriverError(f"{stage} stage exited {code}; see {log_path}")
    result = _read(stage_output / "result.json", f"{stage} result")
    _write_new(
        run_output / f"{stage}-DONE.json",
        {**record, "result_sha256": canonical_sha256(result)},
    )
    return record


def run_supervisor(plan_path: Path, review_path: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise DriverError(f"output exists: {output}")
    plan = validate_plan(plan_path)
    validate_runtime_review(plan, review_path)
    validate_alignment_gate(plan)
    validate_active_driver(plan)
    if shutil.disk_usage(output.parent).free < plan["budgets"]["disk_bytes"]:
        raise DriverError("less than pinned 30 GiB disk reserve")
    lock = _acquire_lock(plan)
    try:
        assert_exclusive_gpu_job()
        output.mkdir(parents=False)
        _write_new(
            output / "RUN.json",
            {
                "schema": "counterfactual-logit-run/v1",
                "plan_sha256": plan["plan_sha256"],
                "supervisor_pid": os.getpid(),
                "started_unix": time.time(),
                "lock": _validate_lock_fd(plan, lock.fileno()),
            },
        )
        source = _launch_stage(
            "source",
            plan_path=plan_path,
            review_path=review_path,
            run_output=output,
            lock_fd=lock.fileno(),
        )
        if not (output / "source-DONE.json").is_file():
            raise DriverError("source completion record missing")
        recipient = _launch_stage(
            "recipient",
            plan_path=plan_path,
            review_path=review_path,
            run_output=output,
            lock_fd=lock.fileno(),
        )
        done = {
            "schema": "counterfactual-logit-run-complete/v1",
            "plan_sha256": plan["plan_sha256"],
            "quality_certified": False,
            "promotion_allowed": False,
            "stages": {"source": source, "recipient": recipient},
            "finished_unix": time.time(),
        }
        _write_new(output / "DONE.json", done)
        return done
    except BaseException as e:
        if output.is_dir() and not (output / "FAILED.json").exists():
            _write_new(
                output / "FAILED.json",
                {
                    "schema": "counterfactual-logit-run-failed/v1",
                    "plan_sha256": plan["plan_sha256"],
                    "error_type": type(e).__name__,
                    "error": str(e),
                    "failed_unix": time.time(),
                },
            )
        raise
    finally:
        lock.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--stage", choices=("source", "recipient"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--alignment-output", type=Path)
    parser.add_argument("--alignment-review", type=Path)
    parser.add_argument("--lock-fd", type=int)
    args = parser.parse_args(argv)
    try:
        if args.prepare:
            if args.alignment_output is None or args.alignment_review is None:
                raise DriverError("prepare requires alignment paths")
            prepare_plan(
                args.plan,
                alignment_output=args.alignment_output,
                alignment_review=args.alignment_review,
            )
        elif args.run:
            if args.review is None or args.output is None:
                raise DriverError("run requires review and output")
            run_supervisor(args.plan, args.review, args.output)
        else:
            if args.review is None or args.output is None or args.lock_fd is None:
                raise DriverError("stage requires review, output, lock-fd")
            result = run_internal_stage(
                args.stage,
                plan_path=args.plan,
                review_path=args.review,
                output=args.output,
                lock_fd=args.lock_fd,
            )
            _write_new(args.output / "result.json", result)
        return 0
    except BaseException as e:
        print(f"runtime_driver: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
