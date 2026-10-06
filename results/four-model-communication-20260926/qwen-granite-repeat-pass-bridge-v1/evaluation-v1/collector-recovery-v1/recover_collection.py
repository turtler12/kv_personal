"""Resume the verified metadata collection using byte-exact base64 transport."""

from __future__ import annotations
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
ORIGINAL_SHA = "144aac742e400ef143dac71d708c4b5f9505676e2866b273e3d8278a0c0d42cf"
CONFIG_SHA = "b9b7f760f8ee662fc6ad9e6b89f4a285a2cd0809b781e5df0c653dbe5f54cc66"
MANIFEST_SHA = "46ad3d2faa6faf2dd92b5d3f3e51599eac5950049b39278a125bb8566d698062"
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


def raw(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        a = os.fstat(fd)
        if not stat.S_ISREG(a.st_mode):
            raise ValueError("regular metadata required")
        with os.fdopen(fd, "rb", closefd=False) as f:
            data = f.read()
        b = os.fstat(fd)
        c = path.lstat()

        def ident(x):
            return x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns

        if ident(a) != ident(b) or ident(b) != ident(c) or len(data) != a.st_size:
            raise ValueError("metadata changed")
        return data
    finally:
        os.close(fd)


def binding(path: Path) -> dict[str, Any]:
    data = raw(path)
    return {
        "path": str(path),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def load(name: str, path: Path, pin: str) -> Any:
    data = raw(path)
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError("frozen code changed")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    exec(compile(data, str(path), "exec"), module.__dict__)
    return module


def byte_transport(script: str) -> str:
    old = "'files':{n:p.read_text() for n,p in metadata.items()}"
    new = "'files':{n:base64.b64encode(p.read_bytes()).decode('ascii') for n,p in metadata.items()}"
    if script.count(old) != 1:
        raise ValueError("original transport expression changed")
    return "import base64\n" + script.replace(old, new)


def inventory(root: Path) -> set[str]:
    result = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("symlink in metadata destination")
        if path.is_file():
            result.add(str(path.relative_to(root)))
    return result


def finish(payload: dict[str, Any], destination: Path) -> dict[str, Any]:
    closure = payload["closure"]
    encoded = payload["files"]
    bindings = payload["transport_bindings"]
    if (
        closure.get("schema")
        != "qwen-granite-repeat-pass-bridge-evaluation-physical-closure/v1"
        or closure.get("verdict")
        != "PASS_REPEAT_PASS_BRIDGE_EVALUATION_PHYSICAL_CLOSURE"
        or closure.get("prehash_metadata_validated") is not True
        or closure.get("contains_tensors") is not False
        or closure.get("strict_zero_cleanup") is not True
        or closure.get("original_lock_released") is not True
        or closure.get("task_pids_absent") != [521431, 521432]
        or closure.get("source_files_statted") != 64
        or closure.get("source_files_metadata_only") != 64
        or closure.get("historical_native_files_statted") != 64
        or closure.get("checkpoint_files_statted") != 2
        or any(
            closure.get(k) != 0
            for k in (
                "historical_source_files_rehashed",
                "historical_native_files_rehashed",
                "historical_checkpoint_files_rehashed",
                "new_tensor_files",
            )
        )
        or any(closure.get(k) is not False for k in FLAGS)
        or set(encoded) != set(bindings)
        or len(encoded) != 22
        or len(closure.get("files", {})) != 16
        or set(closure["files"]) != {n for n in encoded if n.startswith("run-v1/")}
        or "run.log" not in encoded
    ):
        raise ValueError("physical transport contract changed")
    expected = set(encoded) - {"run.log"}
    if inventory(destination) != expected:
        raise ValueError("partial inventory changed")
    decoded = {}
    for name, value in encoded.items():
        path = destination / name
        if not path.resolve().is_relative_to(destination.resolve()) or Path(
            name
        ).suffix not in {".json", ".jsonl", ".log"}:
            raise ValueError("unsafe metadata path")
        data = base64.b64decode(value, validate=True)
        bound = bindings[name]
        if (
            len(data) != bound["bytes"]
            or hashlib.sha256(data).hexdigest() != bound["sha256"]
        ):
            raise ValueError("byte transport mismatch")
        if name in closure["files"] and any(
            closure["files"][name].get(k) != bound.get(k)
            for k in ("path", "bytes", "sha256")
        ):
            raise ValueError("closure binding mismatch")
        if name != "run.log" and raw(path) != data:
            raise ValueError("existing partial metadata changed")
        decoded[name] = data
    with (destination / "run.log").open("xb") as stream:
        stream.write(decoded["run.log"])
        stream.flush()
        os.fsync(stream.fileno())
    if inventory(destination) != set(encoded):
        raise ValueError("completed inventory changed")
    for name, data in decoded.items():
        if raw(destination / name) != data:
            raise ValueError("completed metadata changed")
    return closure


def main() -> None:
    receipt_path = ROOT / "evaluation-physical-closure-v1.json"
    if receipt_path.exists() or (HERE / "recovery-started-v1.json").exists():
        raise FileExistsError("recovery already attempted")
    original = load(
        "bridge_original_collector", ROOT / "collect_bridge.py", ORIGINAL_SHA
    )
    config = binding(ROOT / "protocol-gh200-v1.json")
    manifest_binding = binding(ROOT / "upload-manifest-v1.json")
    if config["sha256"] != CONFIG_SHA or manifest_binding["sha256"] != MANIFEST_SHA:
        raise ValueError("original bundle changed")
    error_binding = binding(ROOT / "evaluation-collector-error-v1.json")
    error = json.loads(raw(ROOT / "evaluation-collector-error-v1.json"))
    if (
        error.get("collector_sha256") != ORIGINAL_SHA
        or error.get("error_type") != "ValueError"
    ):
        raise ValueError("original failure changed")
    review = json.loads(raw(HERE / "recovery-review-v1.json"))
    if (
        review.get("approved") is not True
        or review.get("verdict") != "APPROVE_BYTE_EXACT_BRIDGE_COLLECTION_RECOVERY"
    ):
        raise ValueError("review absent")
    for name in ("recover_collection.py", "test_recover_collection.py"):
        if review["files"][name] != binding(HERE / name):
            raise ValueError("reviewed recovery changed")
    if (
        review["original_error"] != error_binding
        or review["original_collector"] != binding(ROOT / "collect_bridge.py")
        or any(review.get(k) is not False for k in FLAGS)
    ):
        raise ValueError("recovery review lineage changed")
    if (
        len(inventory(ROOT / "retrieved-evaluation-v1")) != 21
        or (ROOT / "retrieved-evaluation-v1/run.log").exists()
    ):
        raise ValueError("partial phase changed")
    manifest = json.loads(raw(ROOT / "upload-manifest-v1.json"))
    operator = load(
        "bridge_recovery_operator",
        ROOT / "operate.py",
        manifest["files"]["operate.py"]["sha256"],
    )
    with (HERE / "recovery-started-v1.json").open("x") as f:
        json.dump(
            {
                "original_error": error_binding,
                "original_collector_sha256": ORIGINAL_SHA,
                **FLAGS,
            },
            f,
        )
    response = operator.transport()._remote_python(
        "gh200",
        byte_transport(original.REMOTE_CHECK),
        [
            str(operator.REMOTE),
            json.dumps({n: v["sha256"] for n, v in manifest["files"].items()}),
        ],
        timeout=600,
    )
    closure = finish(json.loads(response.stdout), ROOT / "retrieved-evaluation-v1")
    closure.update(
        collector_sha256=binding(HERE / "recover_collection.py")["sha256"],
        original_collector_sha256=ORIGINAL_SHA,
        original_collection_error=error_binding,
        recovery_review=binding(HERE / "recovery-review-v1.json"),
        metadata_transport="base64-raw-bytes",
        partial_files_verified_without_rewrite=21,
        missing_files_written=["run.log"],
    )
    with receipt_path.open("x") as f:
        f.write(json.dumps(closure, sort_keys=True, indent=2, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    print(
        json.dumps(
            {
                "verdict": closure["verdict"],
                "transported_metadata": 22,
                "new_tensor_hashes": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
