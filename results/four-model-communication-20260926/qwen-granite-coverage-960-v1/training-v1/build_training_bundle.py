"""Build the metadata-only payload for the fixed 960-update training phase.

The builder never reads source or checkpoint tensors.  It packages reviewed
code and accepted metadata, while leaving every tensor as a stat-bound remote
reference.  Capture acceptance must exist before any immutable build output is
created.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
BASE = STUDY.parent
CAPTURE = STUDY / "capture-v1"
PRIOR = BASE / "qwen-granite-coverage-extension-v1/training-v1"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-coverage-960-v1/training-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
PLAN_SHA256 = "1c7ddbc28a42d4bab1a2b18b7e9552c88b9cbe9f3a79328986c516a8f203c6a4"
DATA_SHA256 = "cc39767390ea57e4c7c77fd7faa6765220418821b19bc9cbb818e3361ea19db8"
START_SHA256 = "3bf235b5d37c0d5229b823ae642696b791ad1f4e577f5f10e692fc1650bc6f98"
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
CODE = {
    "driver": "training_phase.py",
    "launcher": "launch_training.py",
    "collector": "collect_training.py",
}
REVIEWED_FILES = (
    *CODE.values(),
    "operate_training.py",
    "build_training_bundle.py",
    "prepare_training_sources.py",
)
HELPERS = (
    "resource_guard",
    "roster_runtime",
    "mesh_adapter",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
    "selected_layer_training",
    "objective_switch",
    "train_core",
    "fit_probe",
)
TRAINING = {
    "updates": 960,
    "epochs": 1,
    "cases": 960,
    "objective": "pure_kl",
    "scored_tokens": 64,
    "prior_updates": 576,
    "added_updates": 960,
    "cumulative_updates": 1536,
    "optimizer_steps": 960,
    "fresh_optimizer": True,
    "optimizer_state_resumed": False,
}
TENSOR_BUDGET = {
    "endpoint_bytes_maximum": 1 << 30,
    "endpoint_serialized_bytes_maximum": 308_207_968,
    "minimum_free_bytes": 32_520_462_688,
    "disk_reserve_bytes": 30 << 30,
}


def digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file() or path.suffix == ".pt":
        raise ValueError("only regular code/metadata may be read: " + str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path: Path, destination: Path | None = None) -> dict[str, Any]:
    return {
        "path": str(destination or path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": digest(path),
    }


def read(path: Path) -> dict[str, Any]:
    digest(path)
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("metadata object required")
    return value


def same(left: Any, right: Mapping[str, Any]) -> bool:
    return (
        isinstance(left, Mapping)
        and type(left.get("bytes")) is int
        and all(left.get(key) == right.get(key) for key in ("bytes", "sha256"))
    )


def false_flags(value: Mapping[str, Any]) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError("qualification flags changed")


def encoded(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def write(path: Path, value: Any) -> None:
    with path.open("xb") as stream:
        stream.write(encoded(value))


def value_binding(value: Any, destination: Path) -> dict[str, Any]:
    raw = encoded(value)
    return {"path": str(destination), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def validate_review() -> None:
    review = read(ROOT / "training-code-review-v1.json")
    if (
        review.get("schema") != "qwen-granite-coverage-960-training-code-review/v1"
        or review.get("verdict") != "APPROVE_COVERAGE_960_TRAINING_IMPLEMENTATION"
        or review.get("approved") is not True
        or set(review.get("files", {})) != set(REVIEWED_FILES)
    ):
        raise ValueError("exact independent training code review missing")
    false_flags(review)
    for name in REVIEWED_FILES:
        if not same(review["files"][name], binding(ROOT / name)):
            raise ValueError("input changed after review: " + name)


def sources() -> dict[str, tuple[Path, str]]:
    retrieved = CAPTURE / "retrieved-capture-v1/run-v1"
    prior_retrieved = PRIOR / "retrieved-training-v1/run-v1"
    return {
        "data": (STUDY / "data-v1/cases-v1.json", "cases-v1.json"),
        "data_readiness": (STUDY / "data-v1/data-readiness-v1.json", "data-readiness-v1.json"),
        "capture_acceptance": (CAPTURE / "capture-independent-acceptance-v1.json", "capture-independent-acceptance-v1.json"),
        "capture_result": (retrieved / "result.json", "capture-result.json"),
        "capture_physical_closure": (CAPTURE / "capture-physical-closure-v1.json", "capture-physical-closure-v1.json"),
        "source_manifest": (retrieved / "source/combined-manifest.json", "source-combined-manifest.json"),
        "training_source_manifest": (ROOT / "training-source-manifest-v1.json", "training-source-manifest-v1.json"),
        "quartile_clarification": (STUDY / "quartile-clarification-v1.json", "quartile-clarification-v1.json"),
        "prior_training_acceptance": (PRIOR / "training-independent-acceptance-v1.json", "prior-training-acceptance-v1.json"),
        "prior_training_result": (prior_retrieved / "result.json", "prior-training-result.json"),
        "prior_training_physical_closure": (PRIOR / "training-physical-closure-v1.json", "prior-training-physical-closure-v1.json"),
        "starting_checkpoint_metadata": (prior_retrieved / "training/adapter-endpoint-00576.json", "starting-checkpoint-metadata.json"),
        "seeded_control_metadata": (BASE / "qwen-granite-adapter-fit-map-retry-v1/retrieved-v1/run-v1/training/adapter-seeded-untrained.json", "seeded-control-metadata.json"),
        "accepted_target_model_manifest": (prior_retrieved / "model-before.json", "accepted-target-model-manifest.json"),
        "plan": (STUDY / "PLAN.md", "PLAN.md"),
        "plan_approval": (STUDY / "prospective-plan-review-v1.json", "prospective-plan-review-v1.json"),
    }


def _prepare_training_manifest(paths: Mapping[str, tuple[Path, str]]) -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location(
        "coverage_960_training_sources", ROOT / "prepare_training_sources.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("training source preparer unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.prepare(
        paths["data"][0], paths["source_manifest"][0],
        paths["capture_acceptance"][0], paths["capture_physical_closure"][0],
    )


def inputs() -> dict[str, Any]:
    validate_review()
    if digest(STUDY / "PLAN.md") != PLAN_SHA256 or digest(STUDY / "data-v1/cases-v1.json") != DATA_SHA256:
        raise ValueError("approved plan or frozen coverage data changed")
    paths = sources()
    expected_manifest = _prepare_training_manifest(paths)
    if not paths["training_source_manifest"][0].exists() or read(paths["training_source_manifest"][0]) != expected_manifest:
        raise ValueError("exact operative TRAIN960 source manifest is missing")
    values = {key: read(path) for key, (path, _) in paths.items() if key != "plan"}
    capture_config = read(CAPTURE / "protocol-gh200-v1.json")
    prior_config = read(PRIOR / "protocol-gh200-v1.json")
    capture_acceptance = values["capture_acceptance"]
    capture_result = values["capture_result"]
    capture_physical = values["capture_physical_closure"]
    prior_acceptance = values["prior_training_acceptance"]
    prior_result = values["prior_training_result"]
    prior_physical = values["prior_training_physical_closure"]
    if (
        capture_acceptance.get("schema") != "qwen-granite-coverage-960-source-capture-independent-acceptance/v1"
        or capture_acceptance.get("verdict") != "ACCEPT_VALID_SOURCE_CAPTURE_PHASE"
        or capture_acceptance.get("approved") is not True
        or not same(capture_acceptance.get("result"), binding(paths["capture_result"][0]))
        or not same(capture_acceptance.get("physical_closure"), binding(paths["capture_physical_closure"][0]))
        or capture_result.get("schema") != "qwen-granite-coverage-960-source-capture-result/v1"
        or capture_result.get("training_cases") != 960
        or capture_result.get("dev_cases") != 64
        or not same(capture_result.get("combined_manifest"), binding(paths["source_manifest"][0]))
        or capture_physical.get("schema") != "qwen-granite-coverage-960-source-capture-physical-closure/v1"
        or capture_physical.get("verdict") != "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or capture_physical.get("new_tensor_files_rehashed") != 1024
        or capture_physical.get("historical_files_rehashed") != 0
    ):
        raise ValueError("accepted coverage-960 capture lineage changed")
    if (
        prior_acceptance.get("schema") != "qwen-granite-coverage-extension-training-independent-acceptance/v1"
        or prior_acceptance.get("verdict") != "ACCEPT_VALID_COVERAGE_EXTENSION_TRAINING_PHASE"
        or prior_acceptance.get("approved") is not True
        or not same(prior_acceptance.get("result"), binding(paths["prior_training_result"][0]))
        or not same(prior_acceptance.get("physical_closure"), binding(paths["prior_training_physical_closure"][0]))
        or prior_result.get("schema") != "qwen-granite-coverage-extension-training-result/v1"
        or prior_result.get("cumulative_updates") != 576
        or prior_physical.get("schema") != "qwen-granite-coverage-extension-training-physical-closure/v1"
        or prior_physical.get("verdict") != "PASS_COVERAGE_EXTENSION_TRAINING_PHYSICAL_CLOSURE"
        or prior_physical.get("endpoint", {}).get("sha256") != START_SHA256
        or set(prior_physical.get("endpoint_stat", {})) != {"path", "bytes", "device", "inode", "mtime_ns"}
        or prior_physical.get("historical_checkpoint_files_rehashed") != 0
    ):
        raise ValueError("accepted endpoint576 lineage changed")
    for key, value in values.items():
        if key != "accepted_target_model_manifest":
            false_flags(value)
    start = values["starting_checkpoint_metadata"]
    seed = values["seeded_control_metadata"]
    if (
        start.get("schema") != "qwen-granite-coverage-extension-training-checkpoint/v1"
        or start.get("label") != "endpoint-00576"
        or start.get("step") != 576
        or start.get("checkpoint") != prior_physical.get("endpoint")
        or seed.get("schema") != "qwen-granite-adapter-fit-checkpoint/v1"
        or seed.get("label") != "seeded-untrained"
        or seed.get("step") != 0
        or seed.get("checkpoint", {}).get("path") != prior_physical.get("seeded_control_stat", {}).get("path")
        or seed.get("checkpoint", {}).get("bytes") != prior_physical.get("seeded_control_stat", {}).get("bytes")
        or not same(prior_result.get("model_before"), binding(paths["accepted_target_model_manifest"][0]))
    ):
        raise ValueError("starting/control/model lineage changed")
    return {"paths": paths, "values": values, "capture": capture_config, "prior": prior_config}


def protocol(resolved: Mapping[str, Any]) -> dict[str, Any]:
    prior = resolved["prior"]
    values = resolved["values"]
    return {
        "schema": "qwen-granite-coverage-960-training-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": {key: prior["helpers"][key] for key in HELPERS},
        **{key: binding(path, REMOTE / name) for key, (path, name) in resolved["paths"].items()},
        "starting_checkpoint": values["starting_checkpoint_metadata"]["checkpoint"],
        "seeded_control_checkpoint": values["seeded_control_metadata"]["checkpoint"],
        "starting_adapter_manifest": value_binding(values["starting_checkpoint_metadata"]["adapter_manifest"], REMOTE / "starting-adapter-manifest.json"),
        "seeded_control_manifest": value_binding(values["seeded_control_metadata"]["adapter_manifest"], REMOTE / "seeded-control-manifest.json"),
        "manifest": prior["manifest"],
        "models": prior["models"],
        "dimensions": prior["dimensions"],
        "training": TRAINING,
        "tensor_budget": TENSOR_BUDGET,
        "code": {key: binding(ROOT / name, REMOTE / name) for key, name in CODE.items()},
        "cuda": resolved["capture"]["cuda"],
        "lock": resolved["capture"]["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 3600,
        "inner_timeout_seconds": 3480,
        "flags": FLAGS,
    }


def build() -> dict[str, Any]:
    for name in ("upload-v1", "protocol-gh200-v1.json", "upload-manifest-v1.json", "code-config-data-v1.tar.gz", "bundle-build-receipt-v1.json"):
        if (ROOT / name).exists():
            raise FileExistsError("immutable build output already exists: " + name)
    resolved = inputs()
    config = protocol(resolved)
    config_path = ROOT / "protocol-gh200-v1.json"
    files = {name: path for path, name in resolved["paths"].values()}
    files.update({name: ROOT / name for name in (*CODE.values(), "training-code-review-v1.json")})
    derived = {
        "starting-adapter-manifest.json": resolved["values"]["starting_checkpoint_metadata"]["adapter_manifest"],
        "seeded-control-manifest.json": resolved["values"]["seeded_control_metadata"]["adapter_manifest"],
    }
    names = [*files, *derived, config_path.name]
    if len(names) != len(set(names)):
        raise ValueError("flat payload collision")
    for path in files.values():
        digest(path)
    write(config_path, config)
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for name, path in files.items():
        shutil.copyfile(path, stage / name)
    for name, value in derived.items():
        write(stage / name, value)
    shutil.copyfile(config_path, stage / config_path.name)
    manifest_path = ROOT / "upload-manifest-v1.json"
    write(manifest_path, {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {name: binding(stage / name, REMOTE / name) for name in names},
    })
    archive = ROOT / "code-config-data-v1.tar.gz"
    with archive.open("xb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|") as tar:
            for name in names:
                info = tar.gettarinfo(str(stage / name), arcname=name)
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ""
                with (stage / name).open("rb") as file:
                    tar.addfile(info, file)
    result = {
        "config": binding(config_path, REMOTE / config_path.name),
        "manifest": binding(manifest_path, REMOTE_ROOT / manifest_path.name),
        "archive": binding(archive, REMOTE_ROOT / archive.name),
    }
    write(ROOT / "bundle-build-receipt-v1.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
