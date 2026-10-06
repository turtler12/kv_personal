"""Build the reviewed matched-fresh DEV64/TRAIN960 source-capture payload."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tarfile
import types
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
CAMPAIGN = STUDY.parent
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-matched-fresh-coverage-v1/capture-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
FIT_CONFIG = CAMPAIGN / "qwen-granite-generalization-v1/protocol-gh200-v1.json"
HELPER_ROOT = CAMPAIGN / "qwen-granite-generalization-v1/upload-v1"
BASE_DRIVER = CAMPAIGN / "qwen-granite-generalization-v1/eval_phase.py"
HELPERS = (
    "roster_runtime",
    "resource_guard",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
    "fit_probe",
    "mesh_adapter",
    "selected_layer_training",
    "transfer_controls",
)
REVIEWED = (
    "capture_phase.py",
    "launch_capture.py",
    "operate_capture.py",
    "collect_capture.py",
    "build_capture_bundle.py",
    "test_capture_phase.py",
    "test_launch_capture.py",
    "test_operate_capture.py",
    "test_collect_capture.py",
    "test_build_capture_bundle.py",
)
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


def binding(raw: bytes, destination: Path) -> dict[str, Any]:
    return {
        "path": str(destination),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_bound(path: Path) -> tuple[bytes, dict[str, Any]]:
    if path.suffix not in {".py", ".json", ".md"}:
        raise ValueError("regular metadata/code file required")
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise ValueError("regular metadata/code file required") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular metadata/code file required")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise ValueError("evidence changed during read")
    finally:
        os.close(descriptor)
    return raw, binding(raw, path.resolve())


def same(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and all(left.get(key) == right.get(key) for key in ("bytes", "sha256"))
    )


def flags(value: Mapping[str, Any]) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError("nonqualifying flags changed")


def write(path: Path, value: Any) -> bytes:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    return raw


def file_sources() -> dict[str, Path]:
    return {
        "capture_phase.py": ROOT / "capture_phase.py",
        "launch_capture.py": ROOT / "launch_capture.py",
        "collect_capture.py": ROOT / "collect_capture.py",
        "base_driver.py": BASE_DRIVER,
        "base_config.json": FIT_CONFIG,
        "PLAN.md": STUDY / "PLAN.md",
        "prospective-inputs-v1.json": STUDY / "prospective-inputs-v1.json",
        "prospective-plan-review-v1.json": STUDY / "prospective-plan-review-v1.json",
        "cases-v1.json": STUDY / "data-v1/cases-v1.json",
        "data-independent-acceptance-v1.json": STUDY
        / "data-v1/data-independent-acceptance-v1.json",
        "code-review-v1.json": ROOT / "code-review-v1.json",
    }


def inputs() -> dict[str, Any]:
    snapshots: dict[Path, tuple[bytes, dict[str, Any]]] = {}

    def snapshot(path: Path) -> tuple[bytes, dict[str, Any]]:
        if path not in snapshots:
            snapshots[path] = read_bound(path)
        return snapshots[path]

    review = json.loads(snapshot(ROOT / "code-review-v1.json")[0])
    flags(review)
    if (
        review.get("schema")
        != "qwen-granite-matched-fresh-coverage-source-capture-code-review/v1"
        or review.get("verdict") != "APPROVE_SOURCE_CAPTURE_IMPLEMENTATION"
        or review.get("approved") is not True
        or set(review.get("files", {})) != set(REVIEWED)
    ):
        raise ValueError("exact code review is absent")
    for name in REVIEWED:
        if not same(review["files"][name], snapshot(ROOT / name)[1]):
            raise ValueError("code changed after review: " + name)

    payloads = {name: snapshot(path)[0] for name, path in file_sources().items()}
    phase = types.ModuleType("matched_fresh_capture_builder_validator")
    phase.__file__ = str(ROOT / "capture_phase.py")
    sys.modules[phase.__name__] = phase
    exec(compile(payloads["capture_phase.py"], phase.__file__, "exec"), phase.__dict__)
    frozen_names = {
        "base_driver": "base_driver.py",
        "base_config": "base_config.json",
        "plan": "PLAN.md",
        "prospective_inputs": "prospective-inputs-v1.json",
        "plan_approval": "prospective-plan-review-v1.json",
    }
    for key, name in frozen_names.items():
        if hashlib.sha256(payloads[name]).hexdigest() != phase.FROZEN_SHA256S[key]:
            raise ValueError("frozen scientific input changed: " + key)
    fit = json.loads(payloads["base_config.json"])
    if (
        fit.get("schema") != phase.BASE_CONFIG_SCHEMA
        or set(fit.get("helpers", {})) != set(HELPERS)
        or fit.get("worker_id") != "gh200"
        or fit.get("models", {}).get("source") != phase.MODEL
        or fit.get("cuda") != phase.CUDA
        or fit.get("lock") != phase.LOCK
    ):
        raise ValueError("accepted base configuration changed")
    for name in HELPERS:
        expected = fit["helpers"][name]
        raw, _ = snapshot(HELPER_ROOT / f"{name}.py")
        if binding(raw, Path(str(expected["path"]))) != expected:
            raise ValueError("accepted helper changed: " + name)
    manifest_raw, _ = snapshot(HELPER_ROOT / "roster-manifest-v1.json")
    if binding(manifest_raw, Path(str(fit["manifest"]["path"]))) != fit["manifest"]:
        raise ValueError("accepted roster changed")
    resolved = {
        "fit": fit,
        "cases": json.loads(payloads["cases-v1.json"]),
        "payloads": payloads,
    }
    config, _ = protocol(resolved)
    approved = phase.InputSnapshots()
    for name, raw in payloads.items():
        path = REMOTE / name
        approved.raw[path] = raw
        approved.bindings[path] = binding(raw, path)
    phase._capture_contract(config)
    phase._tensor_budget(config)
    # Validate all rows, DEV-first/TRAIN order, acceptance and plan against the
    # exact reviewed bytes being bundled. This performs no model/tensor work.
    phase.load_inputs(config, approved)
    return resolved


def protocol(resolved: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, bytes]]:
    fit = resolved["fit"]
    cases = resolved["cases"]
    files = dict(resolved["payloads"])
    if set(files) != set(file_sources()) or any(
        not isinstance(raw, bytes) for raw in files.values()
    ):
        raise ValueError("exact frozen payload inventory required")

    def staged(name: str) -> dict[str, Any]:
        return binding(files[name], REMOTE / name)

    rows = [*cases["validation_cases"], *cases["training_cases"]]
    if len(rows) != 1024 or len(cases["validation_cases"]) != 64:
        raise ValueError("exact DEV64/TRAIN960 inventory required")
    tokens = sum(row["render_checks"]["qwen3"]["prefix_tokens"] for row in rows)
    raw_bytes = tokens * 36 * 2048 * 4
    serialized = (raw_bytes * 11 + 9) // 10 + 1024 * (2 << 20)
    storage = cases["storage_projection"]
    study_serialized = storage["serialized_tensor_bytes_upper_bound"]
    if (
        not 0 < raw_bytes < serialized <= 768 << 30
        or study_serialized < serialized
        or storage["source_capture_files"] != 1024
        or storage["source_capture_raw_bytes"] != raw_bytes
        or storage["new_tensor_files"] != 1089
        or storage["minimum_free_bytes"] != study_serialized + (30 << 30)
        or storage["disk_reserve_bytes"] != 30 << 30
    ):
        raise ValueError("matched-fresh capture capacity arithmetic changed")
    config = {
        "schema": "qwen-granite-matched-fresh-coverage-source-capture-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "base_driver": staged("base_driver.py"),
        "base_config": staged("base_config.json"),
        "data": staged("cases-v1.json"),
        "data_acceptance": staged("data-independent-acceptance-v1.json"),
        "plan": staged("PLAN.md"),
        "plan_approval": staged("prospective-plan-review-v1.json"),
        "prospective_inputs": staged("prospective-inputs-v1.json"),
        "code": {
            "driver": staged("capture_phase.py"),
            "launcher": staged("launch_capture.py"),
            "collector": staged("collect_capture.py"),
        },
        "cuda": fit["cuda"],
        "lock": fit["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 3600,
        "inner_timeout_seconds": 3480,
        "model": fit["models"]["source"],
        "capture": {
            "total_cases": 1024,
            "training_cases": 960,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 1024,
            "content_dtype": "float32",
            "source_only": True,
            "scored_tokens": 64,
            "total_source_tokens": tokens,
            "total_raw_bytes": raw_bytes,
            "new_source_tokens": tokens,
            "new_raw_bytes": raw_bytes,
            "dev_prefix_preprocessing_allowed": True,
            "dev_continuation_or_target_forward_allowed": False,
            "recipient_forward_allowed": False,
        },
        "tensor_budget": {
            "source_files": 1024,
            "source_raw_bytes": raw_bytes,
            "source_serialized_bytes_maximum": serialized,
            "study_serialized_bytes_maximum": study_serialized,
            "minimum_free_bytes": storage["minimum_free_bytes"],
            "disk_reserve_bytes": 30 << 30,
        },
        "flags": dict(FLAGS),
    }
    return config, files


def build() -> dict[str, Any]:
    for name in (
        "protocol-gh200-v1.json",
        "upload-v1",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
    ):
        if (ROOT / name).exists():
            raise FileExistsError(name)
    config, files = protocol(inputs())
    config_raw = write(ROOT / "protocol-gh200-v1.json", config)
    files["protocol-gh200-v1.json"] = config_raw
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for name, raw in files.items():
        with (stage / name).open("xb") as stream:
            stream.write(raw)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {
            name: binding(raw, REMOTE / name) for name, raw in sorted(files.items())
        },
    }
    manifest_raw = write(ROOT / "upload-manifest-v1.json", manifest)
    archive_path = ROOT / "code-config-data-v1.tar.gz"
    with archive_path.open("xb") as raw_stream:
        with gzip.GzipFile(fileobj=raw_stream, mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for name, raw in sorted(files.items()):
                    info = tarfile.TarInfo(name)
                    info.size = len(raw)
                    info.mode = 0o644
                    archive.addfile(info, io.BytesIO(raw))
    archive_raw = archive_path.read_bytes()
    return {
        "config": binding(config_raw, REMOTE / "protocol-gh200-v1.json"),
        "manifest": binding(manifest_raw, REMOTE_ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive_raw, REMOTE_ROOT / archive_path.name),
        "files": len(files),
        **FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
