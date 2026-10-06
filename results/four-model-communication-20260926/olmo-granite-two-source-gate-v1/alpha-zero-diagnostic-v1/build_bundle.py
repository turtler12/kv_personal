"""Freeze code and metadata for the no-step alpha-zero diagnostic."""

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
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "feasibility-receipt-contract-v1"
REMOTE_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1/alpha-zero-diagnostic-v1"
)
REMOTE = REMOTE_ROOT / "code-v1"
OLD_BUILDER_SHA256 = "b751b16377038169500d0cad377cca251aeb7eb5c4c621e6b163b61851e442bf"
OLD_CONFIG_SHA256 = "0d43a74f31b86eeb3205cff0a521feb765d862764c618a24dbf1804c836d2af4"
FAILURE_SHA256 = "4221f689edd71d3c7504433ac36c5b78cc548bab4ce9e95f43b4de289083c0d3"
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
PRODUCTION = (
    "diagnostic_phase.py",
    "collect_diagnostic.py",
    "build_bundle.py",
    "operate.py",
    "launch_diagnostic.py",
)
REVIEWED = PRODUCTION + (
    "test_diagnostic_phase.py",
    "test_collect_diagnostic.py",
    "test_build_bundle.py",
    "test_operate.py",
    "test_launch_diagnostic.py",
)


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read_bound(path: Path) -> tuple[bytes, dict[str, Any]]:
    if path.suffix not in {".py", ".json", ".jsonl", ".md"}:
        raise ValueError("metadata and code only")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular file required")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(fd)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise ValueError("bound file changed during snapshot")
        return raw, binding(raw, path.absolute())
    finally:
        os.close(fd)


def same(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and all(left.get(key) == right.get(key) for key in ("bytes", "sha256"))
    )


def flags(value: Mapping[str, Any]) -> None:
    if any(value.get(key) is not False for key in FLAGS):
        raise ValueError("nonqualification flags changed")


def inputs() -> dict[str, Any]:
    snapshots: dict[Path, tuple[bytes, dict[str, Any]]] = {}

    def snapshot(path: Path) -> tuple[bytes, dict[str, Any]]:
        if path not in snapshots:
            snapshots[path] = read_bound(path)
        return snapshots[path]

    def obj(path: Path) -> dict[str, Any]:
        value = json.loads(snapshot(path)[0])
        if not isinstance(value, dict):
            raise ValueError("metadata object required")
        return value

    old_raw, old_binding = snapshot(PREVIOUS / "build_bundle.py")
    if old_binding["sha256"] != OLD_BUILDER_SHA256:
        raise ValueError("accepted predecessor builder changed")
    old_builder = types.ModuleType("alpha_zero_predecessor_builder")
    old_builder.__file__ = str(PREVIOUS / "build_bundle.py")
    exec(compile(old_raw, old_builder.__file__, "exec"), old_builder.__dict__)
    replayed, _ = old_builder.protocol(old_builder.inputs())
    previous_raw, previous_binding = snapshot(PREVIOUS / "protocol-h100-v1.json")
    if (
        previous_binding["sha256"] != OLD_CONFIG_SHA256
        or json.loads(previous_raw) != replayed
    ):
        raise ValueError("accepted predecessor config changed")
    predecessor = json.loads(previous_raw)
    sources = {name: ROOT / name for name in PRODUCTION}
    sources.update(
        {
            name: ROOT / name
            for name in ("PLAN.md", "plan-review-v1.json", "code-review-v1.json")
        }
    )
    sources["identity-failure-evidence-v1.json"] = (
        PREVIOUS / "identity-failure-evidence-v1.json"
    )
    failure = obj(sources["identity-failure-evidence-v1.json"])
    failure_binding = snapshot(sources["identity-failure-evidence-v1.json"])[1]
    if failure_binding["sha256"] != FAILURE_SHA256 or failure_binding["bytes"] != 45267:
        raise ValueError("preserved identity failure changed")
    flags(failure)
    approval = obj(sources["plan-review-v1.json"])
    flags(approval)
    if (
        approval.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-diagnostic-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_ALPHA_ZERO_DIAGNOSTIC_PLAN"
        or approval.get("approved") is not True
        or not same(approval.get("plan"), snapshot(sources["PLAN.md"])[1])
        or not same(approval.get("identity_failure_evidence"), failure_binding)
    ):
        raise ValueError("diagnostic plan approval changed")
    review = obj(sources["code-review-v1.json"])
    flags(review)
    if (
        review.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-diagnostic-code-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_ALPHA_ZERO_DIAGNOSTIC_CODE"
        or review.get("approved") is not True
        or set(review.get("files", {})) != set(REVIEWED)
        or not same(review.get("plan"), snapshot(sources["PLAN.md"])[1])
        or not same(
            review.get("plan_approval"), snapshot(sources["plan-review-v1.json"])[1]
        )
        or not same(review.get("identity_failure_evidence"), failure_binding)
    ):
        raise ValueError("diagnostic code review changed")
    for name in REVIEWED:
        if not same(review["files"][name], snapshot(ROOT / name)[1]):
            raise ValueError("reviewed code changed: " + name)
    return {
        "predecessor": predecessor,
        "sources": sources,
        "raw": lambda path: snapshot(path)[0],
    }


def protocol(value: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, bytes]]:
    predecessor = value["predecessor"]
    files = {name: value["raw"](path) for name, path in value["sources"].items()}

    def bound(name: str) -> dict[str, Any]:
        return binding(files[name], REMOTE / name)

    config = {
        "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-config/v1",
        "worker_id": "h100",
        "seed": 2026100222,
        "predecessor_config": binding(
            value["raw"](PREVIOUS / "protocol-h100-v1.json"),
            Path(
                "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1/feasibility-receipt-contract-v1/code-v1/protocol-h100-v1.json"
            ),
        ),
        "identity_failure_evidence": bound("identity-failure-evidence-v1.json"),
        "plan": bound("PLAN.md"),
        "plan_approval": bound("plan-review-v1.json"),
        "helpers": {"feasibility_base": predecessor["code"]["driver"]},
        "code": {
            "driver": bound("diagnostic_phase.py"),
            "launcher": bound("launch_diagnostic.py"),
            "collector": bound("collect_diagnostic.py"),
        },
        "cuda": predecessor["cuda"],
        "lock": predecessor["lock"],
        "output_root": str(REMOTE_ROOT / "attempt-v1"),
        "timeout_seconds": 900,
        "inner_timeout_seconds": 780,
        "flags": dict(FLAGS),
    }
    return config, files


def build() -> dict[str, Any]:
    for name in (
        "protocol-h100-v1.json",
        "upload-v1",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
    ):
        if (ROOT / name).exists():
            raise FileExistsError(name)
    config, files = protocol(inputs())
    files["protocol-h100-v1.json"] = (
        json.dumps(config, indent=2, sort_keys=True) + "\n"
    ).encode()
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": {
            name: binding(raw, REMOTE / name) for name, raw in sorted(files.items())
        },
    }
    manifest_raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    stage = ROOT / "upload-v1"
    stage.mkdir()
    for name, raw in files.items():
        (stage / name).write_bytes(raw)
    (ROOT / "protocol-h100-v1.json").write_bytes(files["protocol-h100-v1.json"])
    (ROOT / "upload-manifest-v1.json").write_bytes(manifest_raw)
    archive = ROOT / "code-config-data-v1.tar.gz"
    with (
        archive.open("xb") as out,
        gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for name, raw in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(raw), 0o644, 0
            tar.addfile(info, io.BytesIO(raw))
    return {
        "config": binding(
            files["protocol-h100-v1.json"], ROOT / "protocol-h100-v1.json"
        ),
        "manifest": binding(manifest_raw, ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive.read_bytes(), archive),
        "files": len(files),
        **FLAGS,
    }


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True))
