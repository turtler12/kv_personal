"""Freeze one reviewed metadata-only evaluation payload; never start a job."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import tarfile
from typing import Any

ROOT = Path(__file__).resolve().parent
FLAGS = dict.fromkeys(
    (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    ),
    False,
)
REVIEW_NAMES = {
    "evaluate_phase.py",
    "launch_evaluation.py",
    "collect_evaluation.py",
    "comparator.py",
    "operate_evaluation.py",
}
PROJECTION_PATH = ROOT.parent / "resource-projection-final-v1.json"
PROJECTION_REVIEW_PATH = (
    ROOT.parent / "resource-projection-final-independent-review-v1.json"
)
PROJECTION_SHA256 = "e55062496a60f2da1a7cb61e6ea14df1b07d60d6b154d195d5c3b1ef0bb67d8a"


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def encoded(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def read_regular(path: Path) -> tuple[bytes, tuple[int, int, int, int]]:
    if path.suffix not in {".py", ".json", ".md"}:
        raise ValueError("only metadata and code are permitted")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular metadata file required")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(fd)
    finally:
        os.close(fd)
    observed = identity(after)
    if identity(before) != observed or observed != identity(path.lstat()):
        raise ValueError("input changed during read")
    return raw, observed


def revalidate(observations: dict[Path, tuple[int, int, int, int]]) -> None:
    for path, expected in observations.items():
        if identity(path.lstat()) != expected:
            raise ValueError("input changed before publication: " + str(path))


def validate_resource_projection(read: Any) -> None:
    projection_raw = read(PROJECTION_PATH)
    if hashlib.sha256(projection_raw).hexdigest() != PROJECTION_SHA256:
        raise ValueError("fixed resource projection changed")
    review = json.loads(read(PROJECTION_REVIEW_PATH))
    if (
        set(review)
        != {"schema", "verdict", "approved", "reviewed_by", "projection", *FLAGS}
        or review.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-resource-projection-review/v1"
        or review.get("verdict")
        != "APPROVE_FIXED_FRESH_DEV_EVALUATION_RESOURCE_PROJECTION"
        or review.get("approved") is not True
        or review.get("reviewed_by") != "/root/local_probe_review"
        or review.get("projection") != binding(projection_raw, PROJECTION_PATH)
        or any(review.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("exact independent resource projection review required")


def main() -> None:
    observations: dict[Path, tuple[int, int, int, int]] = {}
    cache: dict[Path, bytes] = {}

    def read(path: Path) -> bytes:
        if path in cache:
            return cache[path]
        raw, observed = read_regular(path)
        observations[path], cache[path] = observed, raw
        return raw

    def write(path: Path, raw: bytes) -> None:
        with path.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())

    for name in (
        "upload-v1",
        "protocol-gh200-v1.json",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
        "bundle-receipt-v1.json",
    ):
        if os.path.lexists(ROOT / name):
            raise FileExistsError(name)
    validate_resource_projection(read)
    builder_path = ROOT / "build_evaluation_bundle.py"
    builder_raw = read(builder_path)
    review = json.loads(read(ROOT / "builder-code-review-v1.json"))
    if (
        set(review) != {"schema", "verdict", "approved", "reviewed_by", "files", *FLAGS}
        or review["schema"]
        != "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-component-code-review/v1"
        or review["verdict"] != "APPROVE_IN_MEMORY_PAIRED_EVALUATION_BUILDER"
        or review["approved"] is not True
        or review["reviewed_by"] != "/root/local_probe_review"
        or any(review.get(k) is not v for k, v in FLAGS.items())
        or set(review["files"])
        != {"build_evaluation_bundle.py", "test_build_evaluation_bundle.py"}
    ):
        raise ValueError("exact independent builder review required")
    for name, record in review["files"].items():
        if binding(read(ROOT / name), ROOT / name) != record:
            raise ValueError("reviewed builder bytes changed")
    spec = importlib.util.spec_from_loader("frozen_p_evaluation_builder", loader=None)
    if spec is None:
        raise RuntimeError("builder module unavailable")
    builder = importlib.util.module_from_spec(spec)
    builder.__file__ = str(builder_path)
    exec(compile(builder_raw, str(builder_path), "exec"), builder.__dict__)
    sources = builder.file_sources()
    source_bytes = {name: read(path) for name, path in sources.items()}
    code_review_raw = read(ROOT / "evaluation-code-review-v1.json")
    code_review = json.loads(code_review_raw)
    if (
        set(code_review)
        != {"schema", "verdict", "approved", "reviewed_by", "files", *FLAGS}
        or code_review["schema"]
        != "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-code-review/v1"
        or code_review["verdict"] != "APPROVE_FIXED_PAIRED_FRESH_MAP_EVALUATION_CODE"
        or code_review["approved"] is not True
        or code_review["reviewed_by"] != "/root/local_probe_review"
        or any(code_review.get(k) is not v for k, v in FLAGS.items())
        or set(code_review["files"]) != REVIEW_NAMES
    ):
        raise ValueError("exact independent evaluation review required")
    operator_path = ROOT / "operate_evaluation.py"
    operator_raw = read(operator_path)
    for name, record in code_review["files"].items():
        path = operator_path if name == "operate_evaluation.py" else sources[name]
        raw = operator_raw if name == "operate_evaluation.py" else source_bytes[name]
        if binding(raw, path) != record:
            raise ValueError("reviewed evaluation bytes changed: " + name)
    built = builder.build_payload(source_bytes)
    files = {
        **built["files"],
        "operate_evaluation.py": operator_raw,
        "evaluation-code-review-v1.json": code_review_raw,
    }
    if len(built["files"]) != 22 or len(files) != 24:
        raise ValueError("fixed metadata-only inventory changed")
    for name, raw in files.items():
        if Path(name).name != name or Path(name).suffix not in {".py", ".json", ".md"}:
            raise ValueError("flat metadata-only bundle required")
        if (
            name in built["manifest"]["files"]
            and binding(raw, builder.REMOTE_CODE / name)
            != built["manifest"]["files"][name]
        ):
            raise ValueError("builder payload binding changed")
    config_raw = files["protocol-gh200-v1.json"]
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(builder.REMOTE_CODE),
        "contains_tensors": False,
        "files": {
            name: binding(raw, builder.REMOTE_CODE / name)
            for name, raw in sorted(files.items())
        },
        **FLAGS,
    }
    manifest_raw = encoded(manifest)
    archive_buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=archive_buffer, mode="wb", filename="", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name, raw in sorted(files.items()):
                item = tarfile.TarInfo(name)
                item.size, item.mtime, item.mode = len(raw), 0, 0o644
                item.uid = item.gid = 0
                item.uname = item.gname = ""
                tar.addfile(item, io.BytesIO(raw))
    archive = archive_buffer.getvalue()
    revalidate(observations)
    stage = ROOT / "upload-v1"
    stage.mkdir(exist_ok=False)
    for name, raw in sorted(files.items()):
        write(stage / name, raw)
    for name, raw in (
        ("protocol-gh200-v1.json", config_raw),
        ("upload-manifest-v1.json", manifest_raw),
        ("code-config-data-v1.tar.gz", archive),
    ):
        write(ROOT / name, raw)
    revalidate(observations)
    receipt = {
        "config": binding(config_raw, ROOT / "protocol-gh200-v1.json"),
        "manifest": binding(manifest_raw, ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive, ROOT / "code-config-data-v1.tar.gz"),
        "files": 24,
        "new_tensor_files": 0,
        "new_tensor_bytes": 0,
        **FLAGS,
    }
    write(ROOT / "bundle-receipt-v1.json", encoded(receipt))
    for directory in (stage, ROOT):
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
