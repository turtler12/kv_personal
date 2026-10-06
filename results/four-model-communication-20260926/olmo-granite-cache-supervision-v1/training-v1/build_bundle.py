"""Freeze the additive, loss-only treatment after fresh DEV acceptance."""
from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tarfile
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
CAMPAIGN = STUDY.parent
PREDECESSOR = CAMPAIGN / "olmo-granite-selected-layer-comparison-v1/training-resource-contract-v1"
PREDECESSOR_SHA = "2e08b038bb1a3268f6cf389fe749fea09ba17ef6df6a60aac483a425fce24a3d"
REMOTE_ROOT = Path("/home/ubuntu/model-mesh-20260926/olmo-granite-cache-supervision-v1/training-v1")
REMOTE = REMOTE_ROOT / "code-v1"
FLAGS = {key: False for key in ("quality_certified", "qualification_allowed", "route_qualified", "promotion_allowed", "winner_selected")}
FILES = ("training_phase.py", "launch_training.py", "collect_training.py", "objective_switch.py", "operate.py", "build_bundle.py")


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
        if identity(before) != identity(after) or identity(after) != identity(current) or len(raw) != after.st_size:
            raise ValueError("evidence changed during read")
    finally:
        os.close(descriptor)
    return raw, binding(raw, path.resolve())


def binding(raw: bytes, destination: Path) -> dict[str, Any]:
    return {"path": str(destination), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def bind(path: Path, destination: Path | None = None) -> dict[str, Any]:
    raw, bound = read_bound(path)
    return bound if destination is None else binding(raw, destination)


def same(left: Any, right: Any) -> bool:
    return isinstance(left, Mapping) and isinstance(right, Mapping) and all(left.get(k) == right.get(k) for k in ("bytes", "sha256"))


def read(path: Path) -> dict[str, Any]:
    raw, _ = read_bound(path)
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("object required")
    return value


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def flags(value: Mapping[str, Any]) -> None:
    if any(value.get(key) is not False for key in FLAGS):
        raise ValueError("nonqualifying flags changed")


def inputs() -> dict[str, Any]:
    snapshots: dict[Path, tuple[bytes, dict[str, Any]]] = {}

    def snapshot(path: Path) -> tuple[bytes, dict[str, Any]]:
        if path not in snapshots:
            snapshots[path] = read_bound(path)
        return snapshots[path]

    def bind(path: Path) -> dict[str, Any]:
        return snapshot(path)[1]

    def read(path: Path) -> dict[str, Any]:
        value = json.loads(snapshot(path)[0])
        if not isinstance(value, dict):
            raise ValueError("object required")
        return value

    plan_path = STUDY / "PLAN.md"
    prospective_path = STUDY / "prospective-inputs-v1.json"
    approval = read(STUDY / "prospective-plan-review-v1.json")
    flags(approval)
    if (approval.get("schema") != "olmo-granite-cache-supervision-plan-review/v1"
            or approval.get("approved") is not True
            or approval.get("verdict") != "APPROVE_FIXED_CACHE_SUPERVISION_PLAN"
            or not same(approval.get("plan"), bind(plan_path))
            or not same(approval.get("prospective_inputs"), bind(prospective_path))):
        raise ValueError("prospective plan is not independently approved")
    prospective = read(prospective_path)
    predecessor_path = PREDECESSOR / "protocol-h100-v1.json"
    if bind(predecessor_path)["sha256"] != PREDECESSOR_SHA:
        raise ValueError("accepted predecessor configuration changed")
    acceptance_path = PREDECESSOR / "training-independent-acceptance-v1.json"
    accepted = read(acceptance_path)
    flags(accepted)
    if (accepted.get("approved") is not True
            or accepted.get("verdict") != "ACCEPT_VALID_SELECTED_LAYER_TRAINING_PHASE"
            or accepted.get("config_sha256") != PREDECESSOR_SHA
            or not same(prospective["accepted_evidence_bindings"]["primary_training_acceptance"], bind(acceptance_path))):
        raise ValueError("predecessor training is not accepted")
    for field, relative in (("result", "retrieved-training-resource-contract-v1/run-v1/result.json"),
                            ("physical_closure", "training-physical-closure-v1.json")):
        if not same(accepted.get(field), bind(PREDECESSOR / relative)):
            raise ValueError("predecessor acceptance binding changed: " + field)
    dev_path = STUDY / "data-v1/fresh-dev-cases-v1.json"
    dev_accepted = read(STUDY / "data-v1/fresh-dev-independent-acceptance-v1.json")
    flags(dev_accepted)
    if (dev_accepted.get("schema") != "olmo-granite-cache-supervision-fresh-dev-independent-acceptance/v1"
            or dev_accepted.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
            or dev_accepted.get("approved") is not True or dev_accepted.get("cases") != 64
            or dev_accepted.get("final_dev_frozen") is not True
            or not same(dev_accepted.get("candidate"), bind(dev_path))):
        raise ValueError("new DEV cohort is not independently accepted")
    review = read(ROOT / "code-review-v1.json")
    flags(review)
    if (review.get("schema") != "olmo-granite-cache-supervision-training-code-review/v1"
            or review.get("verdict") != "APPROVE_FIXED_CACHE_SUPERVISION_TRAINING_CODE"
            or review.get("approved") is not True or set(review.get("files", {})) != set(FILES)):
        raise ValueError("exact code review is absent")
    for name in FILES:
        if not same(review["files"][name], bind(ROOT / name)):
            raise ValueError("code changed after review: " + name)
    return {"predecessor": read(predecessor_path),
            "payloads": {name: snapshot(path)[0] for name, path in file_sources().items()}}


def file_sources() -> dict[str, Path]:
    files = {name: ROOT / name for name in FILES[:4]}
    files.update({
        "predecessor-config.json": PREDECESSOR / "protocol-h100-v1.json",
        "PLAN.md": STUDY / "PLAN.md",
        "prospective-inputs-v1.json": STUDY / "prospective-inputs-v1.json",
        "prospective-plan-review-v1.json": STUDY / "prospective-plan-review-v1.json",
        "fresh-dev-cases-v1.json": STUDY / "data-v1/fresh-dev-cases-v1.json",
        "fresh-dev-independent-acceptance-v1.json": STUDY / "data-v1/fresh-dev-independent-acceptance-v1.json",
        "code-review-v1.json": ROOT / "code-review-v1.json",
    })
    return files


def protocol(resolved: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, bytes]]:
    config = copy.deepcopy(resolved["predecessor"])
    files = dict(resolved["payloads"])
    if set(files) != set(file_sources()) or any(not isinstance(raw, bytes) for raw in files.values()):
        raise ValueError("exact frozen payload inventory required")
    def staged(name: str) -> dict[str, Any]:
        return binding(files[name], REMOTE / name)
    config.update({
        "schema": "olmo-granite-cache-supervision-training-config/v1",
        "predecessor_config": staged("predecessor-config.json"),
        "plan": staged("PLAN.md"),
        "plan_approval": staged("prospective-plan-review-v1.json"),
        "prospective_inputs": staged("prospective-inputs-v1.json"),
        "fresh_dev_cases": staged("fresh-dev-cases-v1.json"),
        "fresh_dev_acceptance": staged("fresh-dev-independent-acceptance-v1.json"),
        "code": {"driver": staged("training_phase.py"), "launcher": staged("launch_training.py")},
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 5400, "inner_timeout_seconds": 5280,
    })
    config["helpers"]["objective_switch"] = staged("objective_switch.py")
    config["training"]["objective"] = "kl_cache"
    return config, files


def build() -> dict[str, Any]:
    for name in ("protocol-h100-v1.json", "upload-v1", "upload-manifest-v1.json", "code-config-data-v1.tar.gz"):
        if (ROOT / name).exists():
            raise FileExistsError(name)
    config, files = protocol(inputs())
    config_path = ROOT / "protocol-h100-v1.json"
    config_raw = (json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with config_path.open("xb") as stream:
        stream.write(config_raw)
    files[config_path.name] = config_raw
    staging = ROOT / "upload-v1"
    staging.mkdir()
    for name, raw in files.items():
        with (staging / name).open("xb") as stream:
            stream.write(raw)
    manifest = {"schema": "selected-layer-upload/v1", "remote_directory": str(REMOTE), "contains_tensors": False,
                "files": {name: binding(files[name], REMOTE / name) for name in sorted(files)}}
    for name in files:
        if not same(manifest["files"][name], bind(staging / name)):
            raise ValueError("staged bytes changed: " + name)
    write(ROOT / "upload-manifest-v1.json", manifest)
    with (ROOT / "code-config-data-v1.tar.gz").open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for name in sorted(files):
                    info = tarfile.TarInfo(name)
                    info.size = len(files[name])
                    info.mode = 0o644
                    archive.addfile(info, io.BytesIO(files[name]))
    return {"config": bind(config_path), "manifest": bind(ROOT / "upload-manifest-v1.json"),
            "archive": {"bytes": (ROOT / "code-config-data-v1.tar.gz").stat().st_size,
                        "sha256": hashlib.sha256((ROOT / "code-config-data-v1.tar.gz").read_bytes()).hexdigest()},
            "files": len(files), **FLAGS}


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
