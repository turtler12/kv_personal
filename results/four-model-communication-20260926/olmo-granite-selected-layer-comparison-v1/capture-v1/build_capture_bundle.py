"""Build the reviewed H64 source-capture payload; never run it."""

from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import shutil
import tarfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-selected-layer-comparison-v1/capture-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
HELPER_ROOT = (
    STUDY.parent
    / "phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1"
)
FIT_CONFIG = STUDY.parent / "olmo-granite-adapter-fit-v1/protocol-h100-v1.json"
HELPER_NAMES = (
    "roster_runtime",
    "resource_guard",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
)
INPUTS = {
    "plan": STUDY / "PLAN.md",
    "plan_approval": STUDY / "prospective-plan-review-v1.json",
    "prospective_inputs": STUDY / "prospective-inputs-v1.json",
    "fresh_dev_cases": STUDY / "fresh-dev-candidate-repair-v1.json",
    "fresh_dev_acceptance": STUDY / "fresh-dev-independent-acceptance-v1.json",
    "training_acceptance": STUDY
    / "training-resource-contract-v1/training-independent-acceptance-v1.json",
    "training_result": STUDY
    / "training-resource-contract-v1/retrieved-training-resource-contract-v1/run-v1/result.json",
    "training_physical_closure": STUDY
    / "training-resource-contract-v1/training-physical-closure-v1.json",
}
SOURCES = ("capture_phase.py", "launch_capture.py")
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
)
FLAGS = {
    k: False
    for k in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path: Path, remote: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("not regular nonsymlink: " + str(path))
    return {"path": str(remote), "bytes": path.stat().st_size, "sha256": digest(path)}


def write(path: Path, value: Any) -> None:
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def validate_review() -> None:
    review = json.loads((ROOT / "code-review-v1.json").read_bytes())
    if (
        review.get("schema")
        != "olmo-granite-selected-layer-source-capture-code-review/v1"
        or review.get("verdict") != "APPROVE_H64_SOURCE_CAPTURE_IMPLEMENTATION"
        or review.get("approved") is not True
        or any(review.get(k) is not v for k, v in FLAGS.items())
        or set(review.get("files", {})) != set(REVIEWED)
    ):
        raise ValueError("exact independent code review missing")
    for name in REVIEWED:
        actual = binding(ROOT / name, ROOT / name)
        expected = review["files"][name]
        if actual["bytes"] != expected.get("bytes") or actual["sha256"] != expected.get(
            "sha256"
        ):
            raise ValueError("reviewed file changed: " + name)


def protocol() -> dict[str, Any]:
    validate_review()
    fit = json.loads(FIT_CONFIG.read_bytes())
    helpers = {}
    for name in HELPER_NAMES:
        expected = fit["helpers"][name]
        actual = binding(HELPER_ROOT / (name + ".py"), Path(expected["path"]))
        if actual != expected:
            raise ValueError("accepted helper changed: " + name)
        helpers[name] = expected
    manifest_expected = fit["manifest"]
    manifest = binding(
        HELPER_ROOT / "roster-manifest-v1.json", Path(manifest_expected["path"])
    )
    if manifest != manifest_expected:
        raise ValueError("accepted roster changed")
    data = json.loads(INPUTS["fresh_dev_cases"].read_bytes())
    tokens = sum(
        row["render_checks"]["olmo2"]["prefix_tokens"] for row in data["cases"]
    )
    raw = tokens * 32 * 8192 * 4
    if len(data["cases"]) != 64 or tokens != 25147 or raw != 26368540672:
        raise ValueError("frozen H64 capture arithmetic changed")
    inputs = {name: binding(path, REMOTE / path.name) for name, path in INPUTS.items()}
    return {
        "schema": "olmo-granite-selected-layer-source-capture-config/v1",
        "worker_id": "h100",
        "seed": 2026100222,
        "helpers": helpers,
        "code": {
            "driver": binding(ROOT / "capture_phase.py", REMOTE / "capture_phase.py"),
            "launcher": binding(
                ROOT / "launch_capture.py", REMOTE / "launch_capture.py"
            ),
        },
        "manifest": manifest,
        **inputs,
        "model": fit["models"]["source"],
        "capture": {
            "total_cases": 64,
            "training_cases": 0,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 64,
            "content_dtype": "float32",
            "source_only": True,
            "scored_tokens": 64,
            "total_source_tokens": 25147,
            "total_raw_bytes": 26368540672,
            "new_source_tokens": 25147,
            "new_raw_bytes": 26368540672,
            "dev_prefix_preprocessing_allowed": True,
            "dev_continuation_or_target_forward_allowed": False,
            "recipient_forward_allowed": False,
        },
        "tensor_budget": {
            "new_files": 64,
            "new_bytes_maximum": 64 << 30,
            "serialized_bytes_maximum": 29139612468,
            "disk_reserve_bytes": 30 << 30,
        },
        "cuda": fit["cuda"],
        "lock": fit["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 600,
        "inner_timeout_seconds": 480,
        "flags": FLAGS,
    }


def build() -> dict[str, Any]:
    if (ROOT / "upload-v1").exists():
        raise FileExistsError("immutable bundle already exists")
    config = protocol()
    path = ROOT / "protocol-h100-v1.json"
    write(path, config)
    stage = ROOT / "upload-v1"
    stage.mkdir()
    local = [
        *[str(ROOT / name) for name in SOURCES],
        *[str(p) for p in INPUTS.values()],
    ]
    names = [Path(x).name for x in local] + [path.name]
    if len(names) != len(set(names)):
        raise ValueError("flat payload collision")
    for source, name in zip(local, names[:-1], strict=True):
        shutil.copyfile(source, stage / name)
    shutil.copyfile(path, stage / path.name)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {n: binding(stage / n, REMOTE / n) for n in names},
    }
    write(ROOT / "upload-manifest-v1.json", manifest)
    archive = ROOT / "code-config-data-v1.tar.gz"
    with (
        archive.open("xb") as out,
        gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz,
    ):
        with tarfile.open(fileobj=gz, mode="w|") as tar:
            for n in names:
                info = tar.gettarinfo(str(stage / n), arcname=n)
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ""
                with (stage / n).open("rb") as src:
                    tar.addfile(info, src)
    return {
        "config": binding(path, REMOTE / path.name),
        "manifest": binding(
            ROOT / "upload-manifest-v1.json", REMOTE_ROOT / "upload-manifest-v1.json"
        ),
        "archive": binding(archive, REMOTE_ROOT / archive.name),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    print(json.dumps(protocol() if args.preview else build(), indent=2, sort_keys=True))
