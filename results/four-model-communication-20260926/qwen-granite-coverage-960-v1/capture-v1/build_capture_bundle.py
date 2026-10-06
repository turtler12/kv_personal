"""Freeze the reviewed Qwen source-only capture payload without tensors."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
BASE = STUDY.parent / "qwen-granite-generalization-v1"
REMOTE_ROOT = Path("/home/ubuntu/model-mesh-20260926/qwen-granite-coverage-960-v1/capture-v1")
REMOTE = REMOTE_ROOT / "code-v1"
BASE_REMOTE = Path("/home/ubuntu/model-mesh-20260926/qwen-granite-generalization-v1/code-v1")
BASE_CONFIG_SHA = "b4fdc2dbc898dd73f3b434c4d4c35764ef68ca442cb6d7229008b9bfe7e5418e"
BASE_DRIVER_SHA = "edbc3f2dad610fc6d1ce4fc863b2d9a39a036e87f92bcb93cc49317c93e88bdb"
PLAN_SHA = "1c7ddbc28a42d4bab1a2b18b7e9552c88b9cbe9f3a79328986c516a8f203c6a4"
INPUTS = {
    "data": "data-v1/cases-v1.json",
    "data_readiness": "data-v1/data-readiness-v1.json",
    "data_construction": "data-v1/data-construction-v1.json",
    "exclusions": "data-v1/exclusions-v1.json",
    "quartile_clarification": "quartile-clarification-v1.json",
    "data_audit": "data-audit-v1/candidate-selection-audit-v1.json",
    "data_audit_acceptance": "data-audit-independent-acceptance-v1.json",
    "preparer_review": "data-preparer-review-v1.json",
    "dependency_bindings": "data-audit-v1/dependency-bindings-v1.json",
    "exclusion_registry": "data-audit-v1/exclusion-registry-v1.json",
    "plan": "PLAN.md",
    "prospective_inputs": "prospective-inputs-v1.json",
    "plan_approval": "prospective-plan-review-v1.json",
}
CODE = {"driver": "capture_phase.py", "launcher": "launch_capture.py", "collector": "collect_capture.py"}
FLAGS = {key: False for key in ("quality_certified", "qualification_allowed", "route_qualified", "promotion_allowed", "winner_selected")}
REVIEWED_FILES = (
    *INPUTS.values(),
    "prepare_data.py",
    "test_prepare_data.py",
    "freeze_data.py",
    "test_freeze_data.py",
    "freezer-code-review-clarification-v1.json",
    "clarify_quartiles.py",
    "test_clarify_quartiles.py",
    "quartile-clarification-review-v1.json",
    *(
        "capture-v1/" + name
        for name in (
            *CODE.values(),
            "operate_capture.py",
            "build_capture_bundle.py",
            "test_capture_phase.py",
            "test_collect_capture.py",
            "test_launch_capture.py",
            "test_capture_infrastructure.py",
        )
    ),
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path: Path, destination: Path | None = None) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or path.suffix == ".pt":
        raise ValueError("expected regular code/metadata: " + str(path))
    return {"path": str(destination or path.resolve()), "bytes": path.stat().st_size, "sha256": digest(path)}


def same(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return all(left.get(key) == right.get(key) for key in ("bytes", "sha256"))


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("JSON object required")
    return value


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def validate_review() -> None:
    review = read(ROOT / "capture-code-review-v1.json")
    if (review.get("schema") != "qwen-granite-coverage-960-capture-code-review/v1"
            or review.get("verdict") != "APPROVE_SOURCE_CAPTURE_IMPLEMENTATION"
            or review.get("approved") is not True
            or any(review.get(key) is not val for key, val in FLAGS.items())
            or set(review.get("files", {})) != set(REVIEWED_FILES)):
        raise ValueError("exact independent code/data review missing")
    for name in REVIEWED_FILES:
        if not same(review["files"][name], binding(STUDY / name)):
            raise ValueError("input changed after review: " + name)


def protocol() -> dict[str, Any]:
    validate_review()
    base_path = BASE / "protocol-gh200-v1.json"
    driver_path = BASE / "eval_phase.py"
    if digest(base_path) != BASE_CONFIG_SHA or digest(driver_path) != BASE_DRIVER_SHA:
        raise ValueError("accepted base code/config changed")
    base = read(base_path)
    if not same(base["code"]["driver"], binding(driver_path)):
        raise ValueError("base driver not accepted")
    if digest(STUDY / "PLAN.md") != PLAN_SHA:
        raise ValueError("prospective plan changed")
    review = read(STUDY / INPUTS["plan_approval"])
    if (review.get("schema") != "qwen-granite-coverage-960-prospective-plan-review/v1"
            or review.get("verdict") != "APPROVE_FIXED_COVERAGE_960_PLAN"
            or review.get("approved") is not True
            or any(review.get(key) is not val for key, val in FLAGS.items())):
        raise ValueError("prospective review changed")
    for name, relative in (("plan", "PLAN.md"), ("prospective_inputs", "prospective-inputs-v1.json")):
        if not same(review["inputs"][name], binding(STUDY / relative)):
            raise ValueError("prospective evidence changed: " + name)
    data = read(STUDY / INPUTS["data"])
    storage = data.get("storage_projection", {})
    source_tokens = data.get("source_prefix_tokens_total")
    source_raw = data.get("projected_source_capture_raw_bytes")
    if (
        type(source_tokens) is not int
        or source_tokens <= 0
        or type(source_raw) is not int
        or source_raw != source_tokens * 36 * 2048 * 4
        or storage.get("source_capture_files") != 1024
        or storage.get("source_capture_raw_bytes") != source_raw
    ):
        raise ValueError("frozen source projection changed")
    source_serialized = (source_raw * 11 + 9) // 10 + 1024 * (2 << 20)
    capture = {
        "total_cases": 1024, "training_cases": 960, "dev_cases": 64,
        "reused_cases": 0, "new_cases": 1024, "content_dtype": "float32",
        "source_only": True, "scored_tokens": 64,
        "total_source_tokens": source_tokens, "total_raw_bytes": source_raw,
        "new_source_tokens": source_tokens, "new_raw_bytes": source_raw,
        "dev_prefix_preprocessing_allowed": True,
        "dev_continuation_or_target_forward_allowed": False,
        "recipient_forward_allowed": False,
    }
    tensor_budget = {
        "source_files": 1024,
        "source_raw_bytes": source_raw,
        "source_serialized_bytes_maximum": source_serialized,
        "study_serialized_bytes_maximum": storage["serialized_tensor_bytes_upper_bound"],
        "minimum_free_bytes": storage["minimum_free_bytes"],
        "disk_reserve_bytes": 30 << 30,
    }
    return {
        "schema": "qwen-granite-coverage-960-source-capture-config/v1",
        "worker_id": "gh200", "seed": 2026100222,
        "base_driver": binding(driver_path, BASE_REMOTE / "eval_phase.py"),
        "base_config": binding(base_path, BASE_REMOTE / "protocol-gh200-v1.json"),
        **{key: binding(STUDY / relative, REMOTE / Path(relative).name) for key, relative in INPUTS.items()},
        "code": {key: binding(ROOT / name, REMOTE / name) for key, name in CODE.items()},
        "cuda": base["cuda"], "lock": base["lock"], "model": base["models"]["source"],
        "capture": capture, "tensor_budget": tensor_budget,
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 3600, "inner_timeout_seconds": 3480, "flags": FLAGS,
    }


def build() -> dict[str, Any]:
    if (ROOT / "upload-v1").exists():
        raise FileExistsError("immutable bundle already exists")
    config = protocol()
    config_path = ROOT / "protocol-gh200-v1.json"
    sources = [*(STUDY / value for value in INPUTS.values()), *(ROOT / value for value in CODE.values()), ROOT / "capture-code-review-v1.json"]
    names = [source.name for source in sources] + [config_path.name]
    if len(names) != len(set(names)):
        raise ValueError("flat payload collision")
    write(config_path, config)
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for source in sources:
        shutil.copyfile(source, stage / source.name)
    shutil.copyfile(config_path, stage / config_path.name)
    manifest_path = ROOT / "upload-manifest-v1.json"
    write(manifest_path, {"schema": "selected-layer-upload/v1", "remote_directory": str(REMOTE), "contains_tensors": False,
                          "files": {name: binding(stage / name, REMOTE / name) for name in names}})
    archive = ROOT / "code-config-data-v1.tar.gz"
    with archive.open("xb") as file, gzip.GzipFile(fileobj=file, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|") as tar:
            for name in names:
                info = tar.gettarinfo(str(stage / name), arcname=name)
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ""
                with (stage / name).open("rb") as stream:
                    tar.addfile(info, stream)
    result = {"config": binding(config_path, REMOTE / config_path.name),
              "manifest": binding(manifest_path, REMOTE_ROOT / manifest_path.name),
              "archive": binding(archive, REMOTE_ROOT / archive.name)}
    write(ROOT / "bundle-build-receipt-v1.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
