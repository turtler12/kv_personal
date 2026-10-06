"""Retrieve and atomically publish the metadata-only layer diagnostic closure."""

from __future__ import annotations

import argparse
import base64
import ctypes
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import stat
import subprocess
import sys
import time
import types
from typing import Any, Mapping

ROOT = Path("/home/ubuntu/model-mesh-20260926/qwen-granite-layer-correspondence-v1")
HOST = "ubuntu@192.222.58.253"
FIELDS = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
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
CLAIM_SCHEMA = "qwen-granite-layer-diagnostic-collector-claim/v1"
RESULT_SCHEMA = "qwen-granite-layer-diagnostic-remote-result/v1"
PUBLICATION = "retrieved-diagnostic-v1"


def identity(value: os.stat_result) -> dict[str, int]:
    return {key: getattr(value, key) for key in FIELDS}


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def snapshot(
    path: Path, maximum: int = 256 * 1024**2
) -> tuple[bytes, dict[str, Any], dict[str, int]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_size > maximum:
            raise ValueError("nonregular/oversize metadata")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(descriptor, min(1024 * 1024, maximum + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > maximum:
                raise ValueError("oversize metadata")
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        item = identity(after)
        if (
            len(raw) != after.st_size
            or identity(before) != item
            or identity(path.lstat()) != item
        ):
            raise ValueError("metadata changed during held-descriptor read")
        return raw, {"path": str(path), "bytes": len(raw), "sha256": _sha(raw)}, item
    finally:
        os.close(descriptor)


def read_metadata(path: Path, maximum: int = 256 * 1024**2) -> bytes:
    if path.suffix not in {".py", ".json", ".jsonl", ".log", ".md"}:
        raise ValueError("only metadata files may be read")
    return snapshot(path, maximum)[0]


def _same(binding: Mapping[str, Any], raw: bytes) -> bool:
    return binding.get("bytes") == len(raw) and binding.get("sha256") == _sha(raw)


def _false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not False for key in FLAGS):
        raise ValueError(label + " certification flags changed")


def _compile_validator(raw: bytes, filename: str):
    module = types.ModuleType("verified_validate_diagnostic")
    module.__file__ = filename
    exec(compile(raw, filename, "exec"), module.__dict__)
    return module.validate


def _expected_monitor_arguments(config_path: Path, config_sha256: str) -> list[str]:
    return [
        "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
        str(ROOT / "code-v1/launch_diagnostic.py"),
        "--config",
        str(config_path),
        "--config-sha256",
        config_sha256,
        "--monitor",
    ]


def validate_lifecycle(
    dispatch: Mapping[str, Any],
    monitor: Mapping[str, Any],
    launch: Mapping[str, Any],
    exit_row: Mapping[str, Any],
    *,
    config_path: Path,
    config_sha256: str,
) -> list[int]:
    dispatch_keys = {"schema", "monitor_pid", "unix", "config_sha256", "output", *FLAGS}
    monitor_keys = dispatch_keys | {"arguments"}
    launch_keys = {
        "pid",
        "monitor_pid",
        "started_unix",
        "timeout_seconds",
        "config_sha256",
        "cublas_workspace_config",
        *FLAGS,
    }
    exit_keys = launch_keys | {
        "finished_unix",
        "returncode",
        "timed_out",
        "signals_received",
        "signals_sent",
        "child_reaped",
    }
    if (
        set(dispatch) != dispatch_keys
        or set(monitor) != monitor_keys
        or set(launch) != launch_keys
        or set(exit_row) != exit_keys
    ):
        raise ValueError("lifecycle receipt keyset changed")
    for value, label in (
        (dispatch, "dispatch"),
        (monitor, "monitor launch"),
        (launch, "launch"),
        (exit_row, "exit"),
    ):
        _false_flags(value, label)
    if (
        dispatch["schema"] != "qwen-granite-layer-diagnostic-dispatch/v1"
        or monitor["schema"] != "qwen-granite-layer-diagnostic-monitor-launch/v1"
    ):
        raise ValueError("lifecycle schema changed")
    child, monitor_pid = launch["pid"], launch["monitor_pid"]
    if (
        any(type(pid) is not int or pid <= 0 for pid in (child, monitor_pid))
        or child == monitor_pid
    ):
        raise ValueError("lifecycle PIDs changed")
    if dispatch["monitor_pid"] != monitor_pid or monitor["monitor_pid"] != monitor_pid:
        raise ValueError("monitor PID crosslink changed")
    if any(
        value["config_sha256"] != config_sha256 for value in (dispatch, monitor, launch)
    ):
        raise ValueError("lifecycle config crosslink changed")
    if (
        dispatch["output"] != str(ROOT / "attempt-v1/run-v1")
        or monitor["output"] != dispatch["output"]
    ):
        raise ValueError("lifecycle output changed")
    if monitor["arguments"] != _expected_monitor_arguments(config_path, config_sha256):
        raise ValueError("monitor arguments changed")
    for key in launch_keys:
        if exit_row[key] != launch[key]:
            raise ValueError("exit no longer inherits launch")
    times = (
        dispatch["unix"],
        monitor["unix"],
        launch["started_unix"],
        exit_row["finished_unix"],
    )
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or value <= 0
        for value in times
    ) or not (times[0] == times[1] <= times[2] <= times[3]):
        raise ValueError("lifecycle chronology changed")
    if (
        launch["timeout_seconds"] != 900
        or launch["cublas_workspace_config"] != ":4096:8"
    ):
        raise ValueError("launch controls changed")
    if (
        exit_row["returncode"] != 0
        or exit_row["timed_out"] is not False
        or exit_row["child_reaped"] is not True
        or exit_row["signals_received"] != []
        or exit_row["signals_sent"] != []
    ):
        raise ValueError("GPU child not cleanly complete/reaped")
    return [child, monitor_pid]


def remote_collect(
    expected_sha: str, collector_sha: str, remote_script_sha: str
) -> dict[str, Any]:
    config_path = ROOT / "code-v1/protocol-gh200-v1.json"
    config_raw = read_metadata(config_path)
    if _sha(config_raw) != expected_sha:
        raise ValueError("config digest drift")
    protocol = json.loads(config_raw)
    if protocol["output"] != str(ROOT / "attempt-v1/run-v1") or any(
        protocol[k] is not False for k in FLAGS
    ):
        raise ValueError("scope/output drift")
    code_raw: dict[str, bytes] = {}
    for name, binding in protocol["code"].items():
        path = Path(binding["path"])
        if path.parent != ROOT / "code-v1":
            raise ValueError("code path escaped")
        raw = read_metadata(path)
        if not _same(binding, raw):
            raise ValueError("code drift")
        code_raw[name] = raw
    if _sha(code_raw["collect_diagnostic.py"]) != collector_sha:
        raise ValueError("installed collector differs from invoked collector")
    validator_raw = code_raw["validate_diagnostic.py"]
    data_raw = read_metadata(Path(protocol["data"]["path"]))
    if not _same(protocol["data"], data_raw):
        raise ValueError("data drift")
    edge = json.loads(data_raw)["edges"]["qwen3_to_granite"]
    parent = ROOT / "attempt-v1"
    exit_row = json.loads(read_metadata(parent / "exit.json"))
    launch = json.loads(read_metadata(parent / "launch.json"))
    dispatch = json.loads(read_metadata(parent / "dispatch.json"))
    monitor = json.loads(read_metadata(parent / "monitor-launch.json"))
    pids = validate_lifecycle(
        dispatch,
        monitor,
        launch,
        exit_row,
        config_path=config_path,
        config_sha256=expected_sha,
    )
    for pid in pids:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            pass
        else:
            raise ValueError("owned process still alive")
    lock = protocol["lock"]
    fd = os.open(lock["path"], os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) != (
            lock["device"],
            lock["inode"],
        ):
            raise ValueError("original lock changed")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15,
        )
        if [
            line
            for line in output.splitlines()
            if line.split(",")[0].strip() == protocol["gpu_uuid"]
        ]:
            raise ValueError("selected GPU has active workload")
        sources = []
        for case in edge["cases"]:
            row = case["source_current_stat"]
            path = Path(row["path"])
            source_fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            try:
                a, b, current = os.fstat(source_fd), os.fstat(source_fd), path.lstat()
                if (
                    not stat.S_ISREG(a.st_mode)
                    or identity(a) != row["stat"]
                    or identity(b) != row["stat"]
                    or identity(current) != row["stat"]
                ):
                    raise ValueError("historical current identity changed")
                sources.append(row)
            finally:
                os.close(source_fd)
        if (
            len(sources) != 128
            or len({(r["stat"]["st_dev"], r["stat"]["st_ino"]) for r in sources}) != 128
        ):
            raise ValueError("source count/physical uniqueness changed")
        files: dict[str, str] = {}
        bindings: dict[str, dict[str, Any]] = {}
        total = 0
        for path in sorted(parent.rglob("*")):
            if path.is_symlink():
                raise ValueError("symlink in output")
            if path.is_dir():
                continue
            name = path.relative_to(parent).as_posix()
            if path.suffix not in {".json", ".jsonl", ".log"}:
                raise ValueError("unexpected durable output, possible tensor: " + name)
            raw = read_metadata(path)
            total += len(raw)
            if total > 256 * 1024**2:
                raise ValueError("metadata budget exceeded")
            files[name] = base64.b64encode(raw).decode()
            bindings[name] = {"bytes": len(raw), "sha256": _sha(raw)}
        if any(
            Path(name).name
            in {"FAILED.json", "primary-error.json", "cleanup-error.json", "error.json"}
            for name in files
        ):
            raise ValueError("failure output present")
        closure = {
            "schema": "direct-layer-physical-closure/v1",
            "protocol_sha256": expected_sha,
            "collector_sha256": collector_sha,
            "remote_script_sha256": remote_script_sha,
            "checked_unix": time.time(),
            "source_current_stats": sources,
            "historical_tensor_hashes": 0,
            "new_tensor_files": 0,
            "new_tensor_bytes": 0,
            "tensor_files": [],
            "owned_pids_absent": pids,
            "lock": {**lock, "free": True},
            "gpu_owners": [],
            "exit": exit_row,
            "metadata_files": bindings,
            **FLAGS,
        }
        decoded = {name: base64.b64decode(raw) for name, raw in files.items()}
        validation = _compile_validator(
            validator_raw, str(ROOT / "code-v1/validate_diagnostic.py")
        )(protocol, edge, decoded, closure)
        return {
            "closure": closure,
            "files": files,
            "validation": validation,
            "collector_sha256": collector_sha,
            "remote_script_sha256": remote_script_sha,
        }
    finally:
        os.close(fd)


def _write_all(fd: int, raw: bytes) -> None:
    offset = 0
    while offset < len(raw):
        written = os.write(fd, raw[offset:])
        if written <= 0:
            raise OSError("short write")
        offset += written


def save(path: Path, raw: bytes) -> dict[str, int]:
    fd = os.open(
        path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600
    )
    try:
        _write_all(fd, raw)
        os.fsync(fd)
        final = os.fstat(fd)
    finally:
        os.close(fd)
    if (
        identity(final) != identity(path.lstat())
        or snapshot(path, max(len(raw), 1))[0] != raw
    ):
        raise RuntimeError("published file changed")
    return identity(final)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _rename_exclusive(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(os.fsencode(source), os.fsencode(destination), 4)
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        result = libc.renameat2(
            -100, os.fsencode(source), -100, os.fsencode(destination), 1
        )
    else:
        raise RuntimeError("exclusive atomic directory rename unavailable")
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def _tree_bytes(root: Path) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError("symlink in publication")
        if path.is_file():
            found[path.relative_to(root).as_posix()] = snapshot(path)[0]
    return found


def _owned_remove(path: Path, owned: dict[str, int], parent: Path) -> None:
    try:
        if identity(path.lstat()) != owned:
            return
        quarantine = parent / (
            ".rollback-" + str(os.getpid()) + "-" + str(time.time_ns())
        )
        _rename_exclusive(path, quarantine)
        if identity(quarantine.lstat()) == owned:
            shutil.rmtree(quarantine)
            _fsync_dir(parent)
        else:
            # The name was replaced after our identity check. Restore the
            # competitor instead of deleting or stranding an unowned tree.
            _rename_exclusive(quarantine, path)
            _fsync_dir(parent)
    except FileNotFoundError:
        return


def publish_tree(output: Path, payloads: Mapping[str, bytes]) -> Path:
    stage = output / (
        ".publication-stage-" + str(os.getpid()) + "-" + str(time.time_ns())
    )
    stage.mkdir()
    try:
        for name, raw in payloads.items():
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            save(path, raw)
        for directory in sorted(
            (p for p in stage.rglob("*") if p.is_dir()),
            key=lambda p: len(p.parts),
            reverse=True,
        ):
            _fsync_dir(directory)
        _fsync_dir(stage)
        owned = identity(stage.lstat())
        destination = output / PUBLICATION
        _rename_exclusive(stage, destination)
        _fsync_dir(output)
        try:
            if identity(destination.lstat()) != owned or _tree_bytes(
                destination
            ) != dict(payloads):
                raise RuntimeError("canonical publication changed after rename")
        except BaseException:
            _owned_remove(destination, owned, output)
            raise
        return destination
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def _revalidate(path: Path, expected: dict[str, int]) -> None:
    if identity(path.lstat()) != expected:
        raise RuntimeError("verified input identity changed")


def _remote_source(source: str) -> str:
    if source.count("    main()\n") != 1:
        raise RuntimeError("collector entrypoint transform changed")
    return source.replace("    main()\n", "    remote_main()\n")


def remote_main() -> None:
    print(
        json.dumps(
            remote_collect(sys.argv[1], sys.argv[2], sys.argv[3]),
            sort_keys=True,
            allow_nan=False,
        )
    )


def _decode_response(
    raw: bytes,
    protocol: Mapping[str, Any],
    edge: Mapping[str, Any],
    validator_raw: bytes,
    config_sha: str,
    collector_sha: str,
    remote_sha: str,
) -> tuple[dict[str, bytes], dict[str, Any], dict[str, Any]]:
    response = json.loads(raw)
    if (
        set(response)
        != {
            "closure",
            "files",
            "validation",
            "collector_sha256",
            "remote_script_sha256",
        }
        or response["collector_sha256"] != collector_sha
        or response["remote_script_sha256"] != remote_sha
    ):
        raise ValueError("remote response binding changed")
    closure = response["closure"]
    if (
        closure.get("protocol_sha256") != config_sha
        or closure.get("collector_sha256") != collector_sha
        or closure.get("remote_script_sha256") != remote_sha
    ):
        raise ValueError("physical collector binding changed")
    files: dict[str, bytes] = {}
    for name, encoded in response["files"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("unsafe retrieved path")
        files[name] = base64.b64decode(encoded, validate=True)
    lifecycle_names = (
        "dispatch.json",
        "monitor-launch.json",
        "launch.json",
        "exit.json",
    )
    try:
        lifecycle = [json.loads(files[name]) for name in lifecycle_names]
    except (KeyError, json.JSONDecodeError) as error:
        raise ValueError("retrieved lifecycle evidence changed") from error
    pids = validate_lifecycle(
        *lifecycle,
        config_path=ROOT / "code-v1/protocol-gh200-v1.json",
        config_sha256=config_sha,
    )
    if closure.get("owned_pids_absent") != pids or closure.get("exit") != lifecycle[-1]:
        raise ValueError("physical lifecycle crosslink changed")
    accepted = _compile_validator(validator_raw, "verified-validate_diagnostic.py")(
        protocol, edge, files, closure
    )
    if accepted != response["validation"]:
        raise ValueError("remote/local validation summaries differ")
    return files, closure, accepted


def _claim_raw(
    config_sha: str, collector_sha: str, validator_sha: str, remote_sha: str
) -> bytes:
    return (
        json.dumps(
            {
                "schema": CLAIM_SCHEMA,
                "protocol_sha256": config_sha,
                "collector_sha256": collector_sha,
                "validator_sha256": validator_sha,
                "remote_script_sha256": remote_sha,
                "started_unix": time.time(),
                **FLAGS,
            },
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    ).encode()


def _validate_claim(
    raw: bytes,
    *,
    config_sha: str,
    collector_sha: str,
    validator_sha: str,
    remote_sha: str,
) -> None:
    claim = json.loads(raw)
    expected = {
        "schema",
        "protocol_sha256",
        "collector_sha256",
        "validator_sha256",
        "remote_script_sha256",
        "started_unix",
        *FLAGS,
    }
    if (
        set(claim) != expected
        or claim["schema"] != CLAIM_SCHEMA
        or claim["protocol_sha256"] != config_sha
        or claim["collector_sha256"] != collector_sha
        or claim["validator_sha256"] != validator_sha
        or claim["remote_script_sha256"] != remote_sha
    ):
        raise ValueError("collector claim changed")
    _false_flags(claim, "collector claim")
    if type(claim["started_unix"]) not in (int, float) or not math.isfinite(
        claim["started_unix"]
    ):
        raise ValueError("collector claim time changed")


def _collect(args: argparse.Namespace) -> Path:
    protocol_raw, _, protocol_identity = snapshot(args.protocol)
    protocol = json.loads(protocol_raw)
    config_sha = _sha(protocol_raw)
    collector_path = Path(__file__).resolve()
    collector_raw, _, collector_identity = snapshot(collector_path)
    collector_sha = _sha(collector_raw)
    validator_path = args.protocol.parent / "validate_diagnostic.py"
    validator_raw, _, validator_identity = snapshot(validator_path)
    data_path = args.protocol.parent / Path(protocol["data"]["path"]).name
    data_raw, _, data_identity = snapshot(data_path)
    if not _same(protocol["data"], data_raw):
        raise ValueError("local exact data unavailable")
    if not _same(protocol["code"]["collect_diagnostic.py"], collector_raw) or not _same(
        protocol["code"]["validate_diagnostic.py"], validator_raw
    ):
        raise ValueError("local collector/validator differ from installed protocol")
    edge = json.loads(data_raw)["edges"][protocol["edge"]]
    remote = _remote_source(collector_raw.decode())
    remote_sha = _sha(remote.encode())
    claim_path, stdout_path = (
        args.output / "collector-claim-v1.json",
        args.output / "raw.stdout",
    )
    stderr_path, result_path = (
        args.output / "raw.stderr",
        args.output / "remote-result-v1.json",
    )
    if args.recover_from_raw:
        if not args.output.is_dir():
            raise FileNotFoundError(args.output)
        claim_raw, _, claim_identity = snapshot(claim_path)
        stdout_raw, _, stdout_identity = snapshot(stdout_path)
        stderr_raw, _, stderr_identity = snapshot(stderr_path)
        result_raw, _, result_identity = snapshot(result_path)
    else:
        args.output.mkdir()
        claim_raw = _claim_raw(
            config_sha, collector_sha, _sha(validator_raw), remote_sha
        )
        claim_identity = save(claim_path, claim_raw)
        try:
            completed = subprocess.run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=15",
                    HOST,
                    shlex.join(
                        ["python3", "-c", remote, config_sha, collector_sha, remote_sha]
                    ),
                ],
                capture_output=True,
                timeout=180,
                check=False,
            )
            stdout_raw, stderr_raw, returncode = (
                completed.stdout,
                completed.stderr,
                completed.returncode,
            )
        except subprocess.TimeoutExpired as error:
            stdout_raw, stderr_raw, returncode = (
                error.stdout or b"",
                error.stderr or b"",
                124,
            )
        stdout_identity = save(stdout_path, stdout_raw)
        stderr_identity = save(stderr_path, stderr_raw)
        result_raw = (
            json.dumps(
                {
                    "schema": RESULT_SCHEMA,
                    "returncode": returncode,
                    "protocol_sha256": config_sha,
                    "collector_sha256": collector_sha,
                    "validator_sha256": _sha(validator_raw),
                    "remote_script_sha256": remote_sha,
                    "stdout_sha256": _sha(stdout_raw),
                    "stderr_sha256": _sha(stderr_raw),
                    **FLAGS,
                },
                sort_keys=True,
                indent=2,
            )
            + "\n"
        ).encode()
        result_identity = save(result_path, result_raw)
    _validate_claim(
        claim_raw,
        config_sha=config_sha,
        collector_sha=collector_sha,
        validator_sha=_sha(validator_raw),
        remote_sha=remote_sha,
    )
    result = json.loads(result_raw)
    expected_result = {
        "schema",
        "returncode",
        "protocol_sha256",
        "collector_sha256",
        "validator_sha256",
        "remote_script_sha256",
        "stdout_sha256",
        "stderr_sha256",
        *FLAGS,
    }
    if (
        set(result) != expected_result
        or result["schema"] != RESULT_SCHEMA
        or result["returncode"] != 0
        or result["protocol_sha256"] != config_sha
        or result["collector_sha256"] != collector_sha
        or result["validator_sha256"] != _sha(validator_raw)
        or result["remote_script_sha256"] != remote_sha
        or result["stdout_sha256"] != _sha(stdout_raw)
        or result["stderr_sha256"] != _sha(stderr_raw)
    ):
        raise RuntimeError("remote result failed or changed; raw evidence preserved")
    _false_flags(result, "remote result")
    files, closure, accepted = _decode_response(
        stdout_raw,
        protocol,
        edge,
        validator_raw,
        config_sha,
        collector_sha,
        remote_sha,
    )
    payloads = {"metadata/" + name: raw for name, raw in files.items()}
    payloads["physical-closure.json"] = (
        json.dumps(closure, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    payloads["validation.json"] = (
        json.dumps(accepted, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    for path, expected_identity in (
        (args.protocol, protocol_identity),
        (collector_path, collector_identity),
        (validator_path, validator_identity),
        (data_path, data_identity),
        (claim_path, claim_identity),
        (stdout_path, stdout_identity),
        (stderr_path, stderr_identity),
        (result_path, result_identity),
    ):
        _revalidate(path, expected_identity)
    return publish_tree(args.output, payloads)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recover-from-raw", action="store_true")
    args = parser.parse_args()
    destination = _collect(args)
    print(
        json.dumps(
            {
                "output": str(destination),
                "historical_tensor_hashes": 0,
                "new_tensor_files": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
