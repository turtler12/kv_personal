"""Build the fixed512 TRAIN-only payload from independently accepted metadata.

This file never opens checkpoint or source tensors. Existing remote tensor paths
remain references; only code, configuration, and bounded metadata are uploaded.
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
CAPTURE = STUDY / "capture-v1"
FIT = STUDY.parent / "qwen-granite-adapter-fit-map-retry-v1"
GENERALIZATION = STUDY.parent / "qwen-granite-generalization-v1"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-coverage-extension-v1/training-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
CAPTURE_SHA = "bbcefc08186cfc7606d0e4d1e863917afff594d8bec2a0fccb701851e5494d37"
FIT_SHA = "4c3cf66090d899f67e61c91c8684e431ed0191a7c9eb88aafc499419b92c31ae"
PLAN_SHA = "041c34bf7a683e1d14cecbd7b8eb6c7c5b1424706a6642cff2bb630f24ea36d5"
PINNED_FIT = {
    "independent-acceptance-v1.json": "e7f594f835cc76899f6f5612c03d61a76e6ac9a479f6e80e2c53bbd0997bc28c",
    "physical-closure-v1.json": "00d1da66511d4747a4bd7d1ed0dcd041040759d83aa24f2483b81ea41dbd2a49",
    "retrieved-v1/run-v1/result.json": "2f90b5cfdeeafe36da49139c3a5d4756eda7c5625e2505441df3ce2b206cb827",
    "retrieved-v1/run-v1/training/adapter-fit-endpoint.json": "1c462a9cdd3e15112af55ea5d3934741521325e02192cbc8e1a89cd091b62cb1",
    "retrieved-v1/run-v1/training/adapter-seeded-untrained.json": "5b76c8c6434aaffbbacd60bfcf9200a94bb1acade752f29ea8e4c14b956afd7e",
    "retrieved-v1/run-v1/model-before.json": "0129e6f9d75761bc2b893310238ce43d06aa8e346608b517a15ade6b7a6ebcb3",
}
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
)
TRAINING = {
    "updates": 512,
    "epochs": 1,
    "cases": 512,
    "objective": "pure_kl",
    "scored_tokens": 64,
    "prior_updates": 64,
    "added_updates": 512,
    "cumulative_updates": 576,
    "optimizer_steps": 512,
    "fresh_optimizer": True,
    "optimizer_state_resumed": False,
}
TENSOR_BUDGET = {
    "endpoint_bytes_maximum": 1 << 30,
    "endpoint_serialized_bytes_maximum": 308207968,
    "minimum_free_bytes": 32520462688,
    "disk_reserve_bytes": 30 << 30,
}


def digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file() or path.suffix == ".pt":
        raise ValueError("only regular code/metadata may be read: " + str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path: Path, destination: Path | None = None) -> dict[str, Any]:
    sha = digest(path)
    return {
        "path": str(destination or path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha,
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
        and all(left.get(k) == right.get(k) for k in ("bytes", "sha256"))
    )


def false_flags(value: Mapping[str, Any]) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError("qualification flags changed")


def encoded(value: Any) -> bytes:
    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def write(path: Path, value: Any) -> None:
    with path.open("xb") as stream:
        stream.write(encoded(value))


def value_binding(value: Any, destination: Path) -> dict[str, Any]:
    raw = encoded(value)
    return {
        "path": str(destination),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def validate_review() -> None:
    review = read(ROOT / "training-code-review-v1.json")
    if (
        review.get("schema")
        != "qwen-granite-coverage-extension-training-code-review/v1"
        or review.get("verdict") != "APPROVE_COVERAGE_EXTENSION_TRAINING_IMPLEMENTATION"
        or review.get("approved") is not True
        or set(review.get("files", {})) != set(REVIEWED_FILES)
    ):
        raise ValueError("exact independent training code review missing")
    false_flags(review)
    for name in REVIEWED_FILES:
        if not same(review["files"][name], binding(ROOT / name)):
            raise ValueError("input changed after review: " + name)


def sources() -> dict[str, tuple[Path, str]]:
    return {
        "data": (STUDY / "data-v1/cases-v1.json", "cases-v1.json"),
        "data_readiness": (
            STUDY / "data-v1/data-readiness-v1.json",
            "data-readiness-v1.json",
        ),
        "capture_acceptance": (
            CAPTURE / "capture-independent-acceptance-v1.json",
            "capture-independent-acceptance-v1.json",
        ),
        "capture_result": (
            CAPTURE / "retrieved-capture-v1/run-v1/result.json",
            "capture-result.json",
        ),
        "capture_physical_closure": (
            CAPTURE / "capture-physical-closure-v1.json",
            "capture-physical-closure-v1.json",
        ),
        "source_manifest": (
            CAPTURE / "retrieved-capture-v1/run-v1/source/combined-manifest.json",
            "source-combined-manifest.json",
        ),
        "training_source_manifest": (
            ROOT / "training-source-manifest-v1.json",
            "training-source-manifest-v1.json",
        ),
        "fit_acceptance": (
            FIT / "independent-acceptance-v1.json",
            "fit-acceptance-v1.json",
        ),
        "fit_result": (FIT / "retrieved-v1/run-v1/result.json", "fit-result.json"),
        "fit_physical_closure": (
            FIT / "physical-closure-v1.json",
            "fit-physical-closure-v1.json",
        ),
        "checkpoint_stat_anchors": (
            GENERALIZATION / "checkpoint-stat-identities-v1.json",
            "checkpoint-stat-identities-v1.json",
        ),
        "starting_checkpoint_metadata": (
            FIT / "retrieved-v1/run-v1/training/adapter-fit-endpoint.json",
            "starting-checkpoint-metadata.json",
        ),
        "seeded_control_metadata": (
            FIT / "retrieved-v1/run-v1/training/adapter-seeded-untrained.json",
            "seeded-control-metadata.json",
        ),
        "accepted_target_model_manifest": (
            FIT / "retrieved-v1/run-v1/model-before.json",
            "accepted-target-model-manifest.json",
        ),
        "plan": (STUDY / "PLAN.md", "PLAN.md"),
        "plan_approval": (
            STUDY / "prospective-plan-review-v1.json",
            "prospective-plan-review-v1.json",
        ),
    }


def inputs() -> dict[str, Any]:
    validate_review()
    if (
        digest(CAPTURE / "protocol-gh200-v1.json") != CAPTURE_SHA
        or digest(FIT / "protocol-gh200-v1.json") != FIT_SHA
        or digest(STUDY / "PLAN.md") != PLAN_SHA
    ):
        raise ValueError("accepted capture/fit config or prospective plan changed")
    for relative, sha in PINNED_FIT.items():
        if digest(FIT / relative) != sha:
            raise ValueError("accepted fit lineage changed: " + relative)
    paths = sources()
    values = {key: read(path) for key, (path, _) in paths.items() if key != "plan"}
    capture = read(CAPTURE / "protocol-gh200-v1.json")
    fit = read(FIT / "protocol-gh200-v1.json")
    for key in ("data", "data_readiness", "plan", "plan_approval"):
        if not same(capture[key], binding(paths[key][0])):
            raise ValueError("capture-bound study input changed: " + key)
    acceptance = values["capture_acceptance"]
    physical = values["capture_physical_closure"]
    result = values["capture_result"]
    if (
        acceptance.get("config_sha256") != CAPTURE_SHA
        or physical.get("config", {}).get("sha256") != CAPTURE_SHA
        or result.get("config_sha256") != CAPTURE_SHA
        or not same(physical.get("result"), binding(paths["capture_result"][0]))
        or not same(
            result.get("combined_manifest"), binding(paths["source_manifest"][0])
        )
    ):
        raise ValueError("capture lineage changed")
    spec = importlib.util.spec_from_file_location(
        "qwen_training_sources_builder", ROOT / "prepare_training_sources.py"
    )
    assert spec and spec.loader
    preparation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preparation)
    expected = preparation.prepare(
        paths["data"][0],
        paths["source_manifest"][0],
        paths["capture_acceptance"][0],
        paths["capture_physical_closure"][0],
    )
    if values["training_source_manifest"] != expected:
        raise ValueError("operative TRAIN512 manifest changed")
    for key in (
        "capture_acceptance",
        "capture_result",
        "capture_physical_closure",
        "source_manifest",
        "training_source_manifest",
        "fit_acceptance",
        "fit_result",
        "fit_physical_closure",
        "starting_checkpoint_metadata",
        "seeded_control_metadata",
        "plan_approval",
        "data_readiness",
    ):
        false_flags(values[key])
    start = values["starting_checkpoint_metadata"]
    seed = values["seeded_control_metadata"]
    if (
        start["checkpoint"]["sha256"]
        != "0a4ef148ca330a493d107d6e36d914a1f813b934e0a4fa459190b20ff3e3e620"
        or seed["checkpoint"]["sha256"]
        != "097cb1f6192fc6755de3f675b61df60aa356815f6bca258c513fe1c5c3a61cf3"
        or start["label"] != "fit-endpoint"
        or start["step"] != 64
        or seed["label"] != "seeded-untrained"
        or seed["step"] != 0
    ):
        raise ValueError("accepted starting/control endpoint changed")
    if (
        digest(paths["checkpoint_stat_anchors"][0])
        != "7f4d3ecd4d574edd78ffcc556ad1cb74a101457d3314ddef48461110231e9394"
    ):
        raise ValueError("accepted stat-anchor content changed")
    anchors = values["checkpoint_stat_anchors"]
    if (
        anchors.get("schema")
        != "qwen-granite-generalization-checkpoint-stat-identities/v1"
        or anchors.get("accepted_fit_physical_closure_sha256")
        != PINNED_FIT["physical-closure-v1.json"]
        or anchors.get("historical_files_hashed") != 0
    ):
        raise ValueError("accepted checkpoint stat anchor changed")
    for item in (start, seed):
        matched = [
            r
            for r in anchors["files"]
            if r["path"] == item["checkpoint"]["path"]
            and r["bytes"] == item["checkpoint"]["bytes"]
        ]
        if len(matched) != 1 or set(matched[0]) != {
            "path",
            "bytes",
            "device",
            "inode",
            "mtime_ns",
        }:
            raise ValueError("historical checkpoint stat missing")
    return {"paths": paths, "values": values, "capture": capture, "fit": fit}


def protocol(resolved: Mapping[str, Any]) -> dict[str, Any]:
    fit, capture, values = resolved["fit"], resolved["capture"], resolved["values"]
    helpers = {key: fit["helpers"][key] for key in HELPERS}
    helpers["fit_probe"] = fit["code"]["driver"]
    return {
        "schema": "qwen-granite-coverage-extension-training-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": helpers,
        **{
            key: binding(path, REMOTE / name)
            for key, (path, name) in resolved["paths"].items()
        },
        "starting_checkpoint": values["starting_checkpoint_metadata"]["checkpoint"],
        "seeded_control_checkpoint": values["seeded_control_metadata"]["checkpoint"],
        "starting_adapter_manifest": value_binding(
            values["starting_checkpoint_metadata"]["adapter_manifest"],
            REMOTE / "starting-adapter-manifest.json",
        ),
        "seeded_control_manifest": value_binding(
            values["seeded_control_metadata"]["adapter_manifest"],
            REMOTE / "seeded-control-manifest.json",
        ),
        "manifest": fit["manifest"],
        "models": fit["models"],
        "dimensions": fit["dimensions"],
        "training": TRAINING,
        "tensor_budget": TENSOR_BUDGET,
        "code": {
            key: binding(ROOT / name, REMOTE / name) for key, name in CODE.items()
        },
        "cuda": capture["cuda"],
        "lock": capture["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 3600,
        "inner_timeout_seconds": 3480,
        "flags": FLAGS,
    }


def build() -> dict[str, Any]:
    for name in (
        "upload-v1",
        "protocol-gh200-v1.json",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
        "bundle-build-receipt-v1.json",
    ):
        if (ROOT / name).exists():
            raise FileExistsError("immutable build output already exists: " + name)
    resolved = inputs()
    config = protocol(resolved)
    config_path = ROOT / "protocol-gh200-v1.json"
    files = {name: path for path, name in resolved["paths"].values()}
    files.update(
        {name: ROOT / name for name in (*CODE.values(), "training-code-review-v1.json")}
    )
    derived = {
        "starting-adapter-manifest.json": resolved["values"][
            "starting_checkpoint_metadata"
        ]["adapter_manifest"],
        "seeded-control-manifest.json": resolved["values"]["seeded_control_metadata"][
            "adapter_manifest"
        ],
    }
    names = [*files, *derived, config_path.name]
    if len(names) != len(set(names)) or len(files) != len(resolved["paths"]) + 4:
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
    write(
        manifest_path,
        {
            "schema": "selected-layer-upload/v1",
            "remote_directory": str(REMOTE),
            "contains_tensors": False,
            "files": {name: binding(stage / name, REMOTE / name) for name in names},
        },
    )
    archive = ROOT / "code-config-data-v1.tar.gz"
    with (
        archive.open("xb") as stream,
        gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as compressed,
    ):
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
