"""Resolve local upload members for the immutable reviewed training collector.

Remote bindings stay remote. The original remote verifier and decoder execute
unchanged; only local staging lookup is corrected. No GPU work or tensor transfer.
"""

from __future__ import annotations
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import stat
from types import ModuleType
from typing import Mapping

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / "collect_training.py"
PIN = "26bf60a520976e99b26a01b9ceb0b25456ce309cdb2a3ad33e060fff37df6cd7"
# Read code through a nonsymlink descriptor before executing that exact snapshot.
fd = os.open(ORIGINAL, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
try:
    before = os.fstat(fd)
    raw = os.read(fd, before.st_size + 1)
    after = os.fstat(fd)
    current = ORIGINAL.lstat()
    identities = [
        (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) for s in (before, after, current)
    ]
    if len(set(identities)) != 1 or hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("immutable collector changed")
finally:
    os.close(fd)
base = ModuleType("immutable_matched_fresh_training_collector")
base.__file__ = str(ORIGINAL)
sys.modules[base.__name__] = base
exec(compile(raw, str(ORIGINAL), "exec"), base.__dict__)
operate = base.operate
ROOT = Path(operate.ROOT)
EXPECTED_INSTALL_NAMES = base.EXPECTED_INSTALL_NAMES
read_regular = base.read_regular
record_failure = base.record_failure
publish_exclusive = base.publish_exclusive
publish_metadata_tree = base.publish_metadata_tree
rollback_published_tree = base.rollback_published_tree
decode_remote_payload = base.decode_remote_payload
REMOTE_CHECK = base.REMOTE_CHECK


FAILURE_PIN = "1d911fba8f6af353a1553fe292fd70f2d31472293769df60f84e4949f72bb62c"


def identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)


def snapshot(path: Path) -> tuple[bytes, tuple[int, int, int, int]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular metadata required")
        data = os.read(descriptor, before.st_size + 1)
        current = path.lstat()
        if (
            len(data) != before.st_size
            or identity(before) != identity(os.fstat(descriptor))
            or identity(before) != identity(current)
        ):
            raise ValueError("metadata snapshot changed")
        return data, identity(before)
    finally:
        os.close(descriptor)


def raw_binding(path: Path, data: bytes) -> dict[str, object]:
    return {
        "path": str(path.resolve()),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _collect() -> None:
    destination = ROOT / "retrieved-training-v1"
    receipt_path = ROOT / "training-physical-closure-v1.json"
    error_path = ROOT / "training-collector-error-v1.json"
    recovery_path = ROOT / "training-collector-response-v1.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("training collection output already exists")
    wrapper_path = Path(__file__)
    wrapper_raw, wrapper_identity = snapshot(wrapper_path)
    failure_path = ROOT / "collector-local-preflight-failure-v1.json"
    failure_raw, failure_identity = snapshot(failure_path)
    failure = json.loads(failure_raw)
    expected = {
        "schema": "matched-fresh-training-local-collector-preflight-failure/v1",
        "collector_sha256": PIN,
        "failure_site": "_collect/read_regular(staged), before operate.transport()._remote_python",
        "remote_calls": 0,
        "new_tensor_hashes": 0,
        "historical_tensor_hashes": 0,
        "training_rerun": False,
        "preserved_original": True,
    }
    if hashlib.sha256(failure_raw).hexdigest() != FAILURE_PIN or any(
        type(failure.get(k)) is not type(v) or failure[k] != v
        for k, v in expected.items()
    ):
        raise ValueError("preserved local preflight failure changed")
    manifest_path = ROOT / "upload-manifest-v1.json"
    manifest = json.loads(read_regular(manifest_path))
    files = manifest.get("files")
    if (
        set(manifest) != {"schema", "remote_directory", "contains_tensors", "files"}
        or manifest.get("schema") != "selected-layer-upload/v1"
        or manifest.get("remote_directory")
        != str(Path(str(operate.REMOTE)) / "code-v1")
        or manifest.get("contains_tensors") is not False
        or not isinstance(files, dict)
        or set(files) != EXPECTED_INSTALL_NAMES
    ):
        raise ValueError("upload manifest inventory changed")
    installed: dict[str, str] = {}
    collector_raw = read_regular(ORIGINAL)
    collector_sha256 = hashlib.sha256(collector_raw).hexdigest()
    for name, value in files.items():
        if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
            raise ValueError("upload manifest binding changed")
        if value["path"] != str(Path(str(operate.REMOTE)) / "code-v1" / name):
            raise ValueError("upload manifest remote path changed")
        stage = ROOT / "upload-v1"
        if stage.is_symlink() or not stage.is_dir():
            raise ValueError("local upload stage must be a real directory")
        staged = stage / name
        raw = read_regular(staged)
        if (
            len(raw) != value["bytes"]
            or hashlib.sha256(raw).hexdigest() != value["sha256"]
        ):
            raise ValueError("upload member changed")
        installed[name] = value["sha256"]
    if installed["collect_training.py"] != collector_sha256:
        raise ValueError("installed collector differs from executing collector")
    if recovery_path.exists():
        raw_response = read_regular(recovery_path)
    else:
        try:
            response = operate.transport()._remote_python(
                "gh200",
                REMOTE_CHECK,
                [str(operate.REMOTE), json.dumps(installed)],
                timeout=600,
            )
        except BaseException as failure:
            record_failure(error_path, failure, collector_sha256)
            raise RuntimeError(f"training closure failed; see {error_path}") from None
        raw_response = response.stdout.encode()
        publish_exclusive(recovery_path, raw_response)
    decoded, receipt = decode_remote_payload(
        raw_response, installed, Path(str(operate.REMOTE))
    )
    receipt["collector_sha256"] = collector_sha256
    if wrapper_path.is_symlink() or identity(wrapper_path.lstat()) != wrapper_identity:
        raise ValueError("executed local adapter changed during collection")
    if failure_path.is_symlink() or identity(failure_path.lstat()) != failure_identity:
        raise ValueError("preserved failure changed during collection")
    receipt["local_stage_adapter"] = raw_binding(wrapper_path, wrapper_raw)
    receipt["local_preflight_failure"] = raw_binding(failure_path, failure_raw)
    receipt_raw = (
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    destination_identity: tuple[int, int] | None = None
    try:
        destination_identity = publish_metadata_tree(destination, decoded)
        publish_exclusive(receipt_path, receipt_raw)
    except BaseException:
        if destination_identity is not None:
            rollback_published_tree(destination, destination_identity)
        raise
    print(
        json.dumps(
            {"verdict": receipt["verdict"], "files": len(receipt["files"])},
            sort_keys=True,
        )
    )


def main() -> None:
    descriptor = os.open(ROOT, os.O_RDONLY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("training collection is already active") from error
        _collect()
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


if __name__ == "__main__":
    main()
