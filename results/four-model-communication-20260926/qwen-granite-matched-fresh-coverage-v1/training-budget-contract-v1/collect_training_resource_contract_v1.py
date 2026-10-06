"""Resolve local staging, optimizer membership and admission-only free-memory checks.

Remote bindings stay remote. The prior verifier is extended only to distinguish
trainable parameters from fixed normalization buffers. No GPU work or tensor transfer.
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
# The accepted manifest covers the entire state_dict; AdamW contains parameters only.
# This order is the accepted DirectedAdapter + PositionAwareAdapter registration order.
OPTIMIZER_OLD = (
    " expected_optimizer=[(r['name'],r['shape']) for r in start_manifest['tensors']]"
)
OPTIMIZER_NEW = """ expected_names=('encoder','decoder','bias','residual_down','residual_up','film_scale_weight','film_scale_bias','film_shift_weight','film_shift_bias')
 manifest_by_name={r['name']:r for r in start_manifest['tensors']}
 expected_state_shapes={'encoder':[40,4096,256],'decoder':[40,256,2048],'bias':[40,1,2048],'residual_down':[40,256,64],'residual_up':[40,64,2048],'film_scale_weight':[40,8,256],'film_scale_bias':[40,1,256],'film_shift_weight':[40,8,256],'film_shift_bias':[40,1,256],'x_mean':[40,1,4096],'x_scale':[40,1,4096],'y_mean':[40,1,2048],'y_scale':[40,1,2048]}
 if len(start_manifest['tensors'])!=13 or {name:r['shape'] for name,r in manifest_by_name.items()}!=expected_state_shapes: raise RuntimeError('accepted parameter/buffer inventory changed')
 expected_optimizer=[(name,manifest_by_name[name]['shape']) for name in expected_names]"""
if base.REMOTE_CHECK.count(OPTIMIZER_OLD) != 1:
    raise ValueError("original optimizer validator changed")
REMOTE_CHECK = base.REMOTE_CHECK.replace(OPTIMIZER_OLD, OPTIMIZER_NEW)
# Free GPU capacity is an admission threshold. Live rows retain all usage caps.
_start = REMOTE_CHECK.index("def resourceproof(")
_end = REMOTE_CHECK.index("def canonical(", _start)
_section = REMOTE_CHECK[_start:_end]
_old_floor = "gpu['free_bytes']<CUDA['minimum_free_bytes']"
if _section.count(_old_floor) != 1:
    raise ValueError("original live resource validator changed")
REMOTE_CHECK = (
    REMOTE_CHECK[:_start]
    + _section.replace(_old_floor, "gpu['free_bytes']<0")
    + REMOTE_CHECK[_end:]
)
CAPACITY_FAILURE_PIN = (
    "9085f216f48538496e341a376d216af6ebf07e979b68fcc2256da23381025dce"
)
CAPACITY_DIAGNOSTIC_PIN = (
    "e58020f78856ac27219d710ab58a75637b2e53aee9506019f7bdc31ab72db28d"
)
REMOTE_FAILURE_PIN = "fcbc4f36ba4f5953b3c85855f384ee83bb2b547a2f5e80727cfd1e1cabdada11"
DIAGNOSTIC_PIN = "e7a09330d98f3ad950b8701758d3753c7c822cf3f4bd5cb4b55b29c807a16ba4"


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
    error_path = ROOT / "training-collector-resource-contract-error-v1.json"
    recovery_path = ROOT / "training-collector-resource-contract-response-v1.json"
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
    remote_failure_path = ROOT / "training-collector-error-v1.json"
    remote_failure_raw, remote_failure_identity = snapshot(remote_failure_path)
    remote_failure = json.loads(remote_failure_raw)
    if (
        hashlib.sha256(remote_failure_raw).hexdigest() != REMOTE_FAILURE_PIN
        or remote_failure.get("collector_sha256") != PIN
        or remote_failure.get("returncode") != 1
        or remote_failure.get("stdout_tail") != ""
        or not remote_failure.get("stderr_tail", "").endswith(
            "RuntimeError: optimizer step1 changed\n"
        )
    ):
        raise ValueError("preserved optimizer prehash failure changed")
    diagnostic_path = ROOT / "optimizer-contract-diagnostic-v1.json"
    diagnostic_raw, diagnostic_identity = snapshot(diagnostic_path)
    if hashlib.sha256(diagnostic_raw).hexdigest() != DIAGNOSTIC_PIN:
        raise ValueError("optimizer metadata diagnostic changed")
    capacity_failure_path = ROOT / "training-collector-optimizer-contract-error-v1.json"
    capacity_failure_raw, capacity_failure_identity = snapshot(capacity_failure_path)
    capacity_failure = json.loads(capacity_failure_raw)
    if (
        hashlib.sha256(capacity_failure_raw).hexdigest() != CAPACITY_FAILURE_PIN
        or capacity_failure.get("returncode") != 1
        or capacity_failure.get("stdout_tail") != ""
        or not capacity_failure.get("stderr_tail", "").endswith(
            "RuntimeError: resource capacity changed\n"
        )
    ):
        raise ValueError("preserved live resource prehash failure changed")
    capacity_diagnostic_path = ROOT / "resource-contract-diagnostic-v1.json"
    capacity_diagnostic_raw, capacity_diagnostic_identity = snapshot(
        capacity_diagnostic_path
    )
    if hashlib.sha256(capacity_diagnostic_raw).hexdigest() != CAPACITY_DIAGNOSTIC_PIN:
        raise ValueError("resource metadata diagnostic changed")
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
    for path, expected_identity in (
        (remote_failure_path, remote_failure_identity),
        (diagnostic_path, diagnostic_identity),
    ):
        if path.is_symlink() or identity(path.lstat()) != expected_identity:
            raise ValueError("optimizer recovery lineage changed during collection")
    receipt["optimizer_prehasher_failure"] = raw_binding(
        remote_failure_path, remote_failure_raw
    )
    receipt["optimizer_metadata_diagnostic"] = raw_binding(
        diagnostic_path, diagnostic_raw
    )
    receipt["remote_verifier_sha256"] = hashlib.sha256(
        REMOTE_CHECK.encode()
    ).hexdigest()
    for path, expected_identity in (
        (capacity_failure_path, capacity_failure_identity),
        (capacity_diagnostic_path, capacity_diagnostic_identity),
    ):
        if path.is_symlink() or identity(path.lstat()) != expected_identity:
            raise ValueError("resource recovery lineage changed during collection")
    receipt["resource_prehasher_failure"] = raw_binding(
        capacity_failure_path, capacity_failure_raw
    )
    receipt["resource_metadata_diagnostic"] = raw_binding(
        capacity_diagnostic_path, capacity_diagnostic_raw
    )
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
