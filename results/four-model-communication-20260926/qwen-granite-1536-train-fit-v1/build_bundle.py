"""Build the bounded metadata-only TRAIN-fit diagnostic bundle."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = PurePosixPath(
    "/home/ubuntu/model-mesh-20260926/qwen-granite-1536-train-fit-v1"
)
REMOTE_CODE = REMOTE_ROOT / "code-v1"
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
    "driver": "train_fit_phase.py",
    "launcher": "launch_evaluation.py",
    "collector": "collect_train_fit.py",
}
STAGED = {
    "selection-v1.json": "data-v1/selection-v1.json",
    "operative-source-manifest-v1.json": "data-v1/operative-source-manifest-v1.json",
    "dependency-bindings-v1.json": "data-v1/dependency-bindings-v1.json",
    "data-independent-acceptance-v1.json": "data-v1/data-independent-acceptance-v1.json",
    "PLAN.md": "PLAN.md",
    "prospective-inputs-v1.json": "prospective-inputs-v1.json",
    "prospective-plan-review-v1.json": "prospective-plan-review-v1.json",
    "data-preparer-review-v1.json": "data-preparer-review-v1.json",
    "train-fit-code-review-v1.json": "train-fit-code-review-v1.json",
    "compare_train_fit.py": "compare_train_fit.py",
    "train_fit_phase.py": "train_fit_phase.py",
    "launch_evaluation.py": "launch_evaluation.py",
    "collect_train_fit.py": "collect_train_fit.py",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected object: {path}")
    return value


def binding(path: Path, remote: PurePosixPath) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular input: {path}")
    return {"path": str(remote), "bytes": path.stat().st_size, "sha256": sha256(path)}


def false_flags(value: Mapping[str, Any]) -> None:
    if any(value.get(key) is not False for key in FLAGS):
        raise ValueError("qualification flags changed")


def same_content(value: Any, path: Path) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("bytes") == path.stat().st_size
        and value.get("sha256") == sha256(path)
    )


def _source(root: Path, relative: str) -> Path:
    return root / relative


def protocol(root: Path = ROOT) -> tuple[dict[str, Any], dict[str, Path]]:
    paths = {name: _source(root, relative) for name, relative in STAGED.items()}
    acceptance = read(paths["data-independent-acceptance-v1.json"])
    if (
        acceptance.get("schema")
        != "qwen-granite-1536-train-fit-data-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_FROZEN_TRAIN_FIT_COHORT"
        or acceptance.get("approved") is not True
        or acceptance.get("cases") != 64
        or acceptance.get("training_only") is not True
        or not same_content(acceptance.get("selection"), paths["selection-v1.json"])
        or not same_content(
            acceptance.get("operative_source_manifest"),
            paths["operative-source-manifest-v1.json"],
        )
        or not same_content(
            acceptance.get("dependencies"), paths["dependency-bindings-v1.json"]
        )
    ):
        raise ValueError("TRAIN-fit data is not independently accepted")
    false_flags(acceptance)
    review = read(paths["train-fit-code-review-v1.json"])
    expected_review_keys = {
        "schema",
        "verdict",
        "approved",
        "driver",
        "launcher",
        "collector",
        "comparator",
        "plan",
        "prospective_inputs",
        "data_acceptance",
        "base_driver",
        "base_config",
        *FLAGS,
    }
    if (
        set(review) != expected_review_keys
        or
        review.get("schema") != "qwen-granite-1536-train-fit-code-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_TRAIN_FIT_RUNTIME"
        or review.get("approved") is not True
        or not same_content(review.get("driver"), paths["train_fit_phase.py"])
        or not same_content(review.get("launcher"), paths["launch_evaluation.py"])
        or not same_content(review.get("collector"), paths["collect_train_fit.py"])
        or not same_content(review.get("comparator"), paths["compare_train_fit.py"])
        or not same_content(review.get("plan"), paths["PLAN.md"])
        or not same_content(
            review.get("prospective_inputs"), paths["prospective-inputs-v1.json"]
        )
        or not same_content(
            review.get("data_acceptance"), paths["data-independent-acceptance-v1.json"]
        )
    ):
        raise ValueError("TRAIN-fit runtime is not independently approved")
    false_flags(review)

    base = root.parent / "qwen-granite-coverage-960-v1" / "evaluation-v1"
    base_driver = base / "eval_phase.py"
    base_config = base / "protocol-gh200-v1.json"
    if sha256(base_driver) != "6b9069aa1f1b50adc7e6b5c3835f73c468bdd0223fefe5d14c9726a4a5b15618":
        raise ValueError("accepted base driver changed")
    if sha256(base_config) != "b57941c96eb71185cb12e1285b6154045de695f693c120e3f4573637ab6308b2":
        raise ValueError("accepted base config changed")
    paths["base-eval-phase.py"] = base_driver
    paths["base-protocol-gh200-v1.json"] = base_config
    if (
        not same_content(review.get("base_driver"), base_driver)
        or not same_content(review.get("base_config"), base_config)
    ):
        raise ValueError("reviewed accepted base runtime changed")

    remote = {name: REMOTE_CODE / name for name in paths}
    config = {
        "schema": "qwen-granite-1536-train-fit-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "base_driver": binding(base_driver, remote["base-eval-phase.py"]),
        "base_config": binding(base_config, remote["base-protocol-gh200-v1.json"]),
        "selection": binding(paths["selection-v1.json"], remote["selection-v1.json"]),
        "operative_source_manifest": binding(paths["operative-source-manifest-v1.json"], remote["operative-source-manifest-v1.json"]),
        "dependencies": binding(paths["dependency-bindings-v1.json"], remote["dependency-bindings-v1.json"]),
        "data_acceptance": binding(paths["data-independent-acceptance-v1.json"], remote["data-independent-acceptance-v1.json"]),
        "plan": binding(paths["PLAN.md"], remote["PLAN.md"]),
        "prospective_inputs": binding(paths["prospective-inputs-v1.json"], remote["prospective-inputs-v1.json"]),
        "prospective_plan_review": binding(paths["prospective-plan-review-v1.json"], remote["prospective-plan-review-v1.json"]),
        "preparer_review": binding(paths["data-preparer-review-v1.json"], remote["data-preparer-review-v1.json"]),
        "code_review": binding(paths["train-fit-code-review-v1.json"], remote["train-fit-code-review-v1.json"]),
        "comparator": binding(paths["compare_train_fit.py"], remote["compare_train_fit.py"]),
        "code": {key: binding(paths[name], remote[name]) for key, name in CODE.items()},
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 1800,
        "inner_timeout_seconds": 1680,
        "flags": FLAGS,
    }
    return config, paths


def build(root: Path = ROOT) -> dict[str, Any]:
    config, paths = protocol(root)
    upload = root / "upload-v1"
    if upload.exists():
        raise FileExistsError(upload)
    upload.mkdir()
    for name, source in paths.items():
        shutil.copyfile(source, upload / name)
    protocol_path = upload / "protocol-gh200-v1.json"
    protocol_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(protocol_path, root / "protocol-gh200-v1.json")
    files = {
        path.name: binding(path, REMOTE_CODE / path.name)
        for path in sorted(upload.iterdir())
    }
    if not 3 <= len(files) <= 40 or any(name.endswith(".pt") for name in files):
        raise ValueError("metadata-only shared transport inventory changed")
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE_CODE),
        "contains_tensors": False,
        "files": files,
        **FLAGS,
    }
    manifest_path = root / "upload-manifest-v1.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    archive_path = root / "code-config-data-v1.tar.gz"
    with archive_path.open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for name in sorted(files):
                    info = archive.gettarinfo(str(upload / name), arcname=name)
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    info.mtime = 0
                    with (upload / name).open("rb") as stream:
                        archive.addfile(info, stream)
    return {"config_sha256": sha256(root / "protocol-gh200-v1.json"), "manifest_sha256": sha256(manifest_path), "archive_sha256": sha256(archive_path), "files": len(files)}


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
