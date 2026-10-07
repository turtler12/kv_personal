"""One-shot metadata collector for the fixed FiLM-block TRAIN diagnostic."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
from types import ModuleType
from typing import Any, Callable, Mapping, Sequence


FLAGS = {
    name: False
    for name in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
PRODUCER_FILES = (
    "RUN.json",
    "admission.json",
    "runtime-controls.json",
    "resources.jsonl",
    "model-before.json",
    "model-after.json",
    "cleanup.json",
    "result.json",
    "WORK-COMPLETE.json",
    "native/references.json",
    "native/NATIVE-REFERENCES-FROZEN.json",
    "measurement-source-identities.json",
    "checkpoint-identities.json",
    "diagnostic/LEARNED_FILM_BLOCK-measurements.jsonl",
    "diagnostic/FILM_BLOCK_BYPASS-measurements.jsonl",
    "diagnostic/adapter-before.json",
    "diagnostic/adapter-after.json",
    "diagnostic/summary.json",
)
TRANSPORT_FILES = (
    "dispatch.json",
    "monitor-launch.json",
    "monitor.log",
    "launch.json",
    "run.log",
    "exit.json",
)
MAX_RESPONSE_BYTES = 256 << 20


class FilmCollectionError(ValueError):
    pass


def _binding(raw: bytes, path: str) -> dict[str, Any]:
    return {
        "path": path,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _read_regular(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise FilmCollectionError(f"not a regular file: {path}")
        chunks = []
        total = 0
        while block := os.read(descriptor, 8 << 20):
            total += len(block)
            if total > MAX_RESPONSE_BYTES:
                raise FilmCollectionError(f"file exceeds metadata bound: {path}")
            chunks.append(block)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    current = path.lstat()

    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

    if identity(before) != identity(after) or identity(after) != identity(current):
        raise FilmCollectionError(f"file identity changed: {path}")
    return b"".join(chunks)


def _decode(raw: bytes, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FilmCollectionError(label + " is not JSON") from error
    if not isinstance(value, Mapping):
        raise FilmCollectionError(label + " is not an object")
    return value


def _false(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise FilmCollectionError(label + " flags changed")


def _module(raw: bytes, name: str) -> ModuleType:
    module = ModuleType(name)
    module.__file__ = f"<reviewed:{name}>"
    exec(compile(raw, module.__file__, "exec"), module.__dict__)
    return module


def _same_binding(binding: Any, raw: bytes) -> bool:
    return (
        isinstance(binding, Mapping)
        and set(binding) == {"path", "bytes", "sha256"}
        and binding.get("bytes") == len(raw)
        and binding.get("sha256") == hashlib.sha256(raw).hexdigest()
        and isinstance(binding.get("path"), str)
    )


def _validate_context(
    context: Mapping[str, Any],
) -> tuple[dict[str, Any], ModuleType, ModuleType, dict[str, bytes]]:
    keys = {
        "config_raw",
        "producer_raw",
        "comparator_raw",
        "collector_raw",
        "config_binding",
        "producer_binding",
        "comparator_binding",
        "collector_binding",
        "stage1_selection_raw",
        "stage1_physical_closure_raw",
        "checkpoint_stat_identity_raw",
        "accepted_target_model_manifest_raw",
        "normalized_metadata_raw",
    }
    if set(context) != keys:
        raise FilmCollectionError("collector context changed")
    raw_values: dict[str, bytes] = {}
    for name in ("config", "producer", "comparator"):
        raw = context.get(name + "_raw")
        if not isinstance(raw, bytes) or not _same_binding(
            context.get(name + "_binding"), raw
        ):
            raise FilmCollectionError(name + " reviewed binding changed")
        raw_values[name] = raw
    collector_raw = context.get("collector_raw")
    if (
        not isinstance(collector_raw, bytes)
        or not _same_binding(context.get("collector_binding"), collector_raw)
        or _read_regular(Path(__file__)) != collector_raw
    ):
        raise FilmCollectionError("executing collector binding changed")
    config = dict(_decode(raw_values["config"], "config"))
    code = config.get("code")
    if (
        not isinstance(code, Mapping)
        or code.get("driver") != context["producer_binding"]
        or code.get("collector") != context["collector_binding"]
        or config.get("film_comparator") != context["comparator_binding"]
    ):
        raise FilmCollectionError("active reviewed code binding changed")
    producer = _module(raw_values["producer"], "reviewed_film_producer")
    comparator = _module(raw_values["comparator"], "reviewed_film_comparator")
    if not callable(getattr(producer, "validate_outputs", None)):
        raise FilmCollectionError("producer replay validator missing")
    accepted = {
        key: context[key + "_raw"]
        for key in (
            "stage1_selection",
            "stage1_physical_closure",
            "checkpoint_stat_identity",
            "accepted_target_model_manifest",
            "normalized_metadata",
        )
    }
    if any(
        not isinstance(raw, bytes) or not _same_binding(config.get(key), raw)
        for key, raw in accepted.items()
    ):
        raise FilmCollectionError("accepted replay context binding changed")
    return config, producer, comparator, accepted


def _remote_source(remote_root: str, lock: Mapping[str, Any]) -> str:
    producer = json.dumps(PRODUCER_FILES)
    transport = json.dumps(TRANSPORT_FILES)
    root = json.dumps(remote_root)
    lock_json = json.dumps(dict(lock), sort_keys=True)
    return f"""import base64, fcntl, json, os, pathlib, stat, subprocess
ROOT = pathlib.Path({root})
LOCK = {lock_json}
PRODUCER = {producer}
TRANSPORT = {transport}
LIMIT = {MAX_RESPONSE_BYTES}

def read(path):
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode): raise RuntimeError("not regular: " + str(path))
        chunks=[]; total=0
        while True:
            block=os.read(fd, 8 << 20)
            if not block: break
            total += len(block)
            if total > LIMIT: raise RuntimeError("metadata bound exceeded")
            chunks.append(block)
        after=os.fstat(fd)
    finally: os.close(fd)
    current=path.lstat(); ident=lambda x:(x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns)
    if ident(before)!=ident(after) or ident(after)!=ident(current): raise RuntimeError("identity changed")
    return b"".join(chunks)

def records(base, names):
    return [{{"name":name,"raw_base64":base64.b64encode(read(base/name)).decode("ascii")}} for name in names]

metadata=records(ROOT/"run-v1", PRODUCER)
transport=records(ROOT, TRANSPORT)
decoded={{r["name"]:json.loads(base64.b64decode(r["raw_base64"])) for r in transport if r["name"].endswith(".json")}}
pids=sorted({{decoded["dispatch.json"]["monitor_pid"], decoded["launch.json"]["pid"]}})
for pid in pids:
    try: os.kill(pid, 0)
    except ProcessLookupError: pass
    else: raise RuntimeError("task pid remains alive")
lock_fd=os.open(LOCK["path"], os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
try:
    lock_stat=os.fstat(lock_fd)
    if (lock_stat.st_dev,lock_stat.st_ino)!=(LOCK["device"],LOCK["inode"]): raise RuntimeError("lock identity changed")
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock_free=True
finally:
    os.close(lock_fd)
query=subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
if query.returncode != 0: raise RuntimeError("GPU ownership query failed")
owners=query.stdout.decode("utf-8","strict").strip().splitlines()
print(json.dumps({{"schema":"qwen-granite-film-block-bypass-train-remote-collection/v1","metadata":metadata,"transport":transport,"task_pids_absent":pids,"lock_free":lock_free,"gpu_owners":owners}},sort_keys=True,separators=(",",":")))
"""


def _result_bytes(value: Any, field: str) -> bytes:
    if value is None:
        return b""
    if isinstance(value, bytes):
        return value
    raise FilmCollectionError(field + " was not bytes")


def _transport_result(value: Any) -> tuple[int, bytes, bytes]:
    if isinstance(value, subprocess.CompletedProcess):
        if isinstance(value.returncode, bool) or not isinstance(value.returncode, int):
            raise FilmCollectionError("transport returncode changed")
        return (
            int(value.returncode),
            _result_bytes(value.stdout, "stdout"),
            _result_bytes(value.stderr, "stderr"),
        )
    if isinstance(value, Mapping) and set(value) == {"returncode", "stdout", "stderr"}:
        if isinstance(value["returncode"], bool) or not isinstance(
            value["returncode"], int
        ):
            raise FilmCollectionError("transport returncode changed")
        return (
            int(value["returncode"]),
            _result_bytes(value["stdout"], "stdout"),
            _result_bytes(value["stderr"], "stderr"),
        )
    raise FilmCollectionError("transport result changed")


def _write_raw(path: Path, raw: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        os.close(descriptor)
    directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    if _read_regular(path) != raw:
        raise FilmCollectionError("raw observation publication changed")


def _unpack(records: Any, expected: Sequence[str], label: str) -> dict[str, bytes]:
    if not isinstance(records, list) or len(records) != len(expected):
        raise FilmCollectionError(label + " inventory changed")
    result: dict[str, bytes] = {}
    for record, name in zip(records, expected, strict=True):
        if (
            not isinstance(record, Mapping)
            or set(record) != {"name", "raw_base64"}
            or record.get("name") != name
        ):
            raise FilmCollectionError(label + " record changed")
        encoded = record.get("raw_base64")
        if not isinstance(encoded, str):
            raise FilmCollectionError(label + " record changed")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError) as error:
            raise FilmCollectionError(label + " base64 changed") from error
        result[name] = raw
    return result


def _lifecycle(
    transport: Mapping[str, bytes],
    config_sha: str,
    config: Mapping[str, Any],
    config_path: str,
) -> tuple[list[int], Mapping[str, Any], Mapping[str, Any]]:
    objects = {
        name: _decode(raw, name)
        for name, raw in transport.items()
        if name.endswith(".json")
    }
    dispatch, monitor = objects["dispatch.json"], objects["monitor-launch.json"]
    launch, exit_ = objects["launch.json"], objects["exit.json"]
    dispatch_keys = {
        "schema",
        "monitor_pid",
        "unix",
        "config_sha256",
        "output",
        *FLAGS,
    }
    for value, label in (
        (dispatch, "dispatch"),
        (monitor, "monitor"),
        (launch, "launch"),
        (exit_, "exit"),
    ):
        _false(value, label)
        if value.get("config_sha256") != config_sha:
            raise FilmCollectionError(label + " config binding changed")
    if (
        set(dispatch) != dispatch_keys
        or set(monitor) != dispatch_keys | {"arguments"}
        or dispatch.get("schema") != "qwen-granite-film-block-bypass-train-dispatch/v1"
        or monitor.get("schema")
        != "qwen-granite-film-block-bypass-train-monitor-launch/v1"
        or set(launch)
        != {
            "pid",
            "monitor_pid",
            "started_unix",
            "timeout_seconds",
            "config_sha256",
            "cublas_workspace_config",
            *FLAGS,
        }
        or set(exit_)
        != {
            *set(launch),
            "finished_unix",
            "returncode",
            "timed_out",
            "signals_received",
            "signals_sent",
            "child_reaped",
        }
        or dispatch.get("monitor_pid") != monitor.get("monitor_pid")
        or dispatch.get("monitor_pid") != launch.get("monitor_pid")
        or launch.get("pid") != exit_.get("pid")
        or launch.get("monitor_pid") != exit_.get("monitor_pid")
        or exit_.get("returncode") != 0
        or exit_.get("timed_out") is not False
        or exit_.get("child_reaped") is not True
        or launch.get("timeout_seconds") != 600.0
        or launch.get("cublas_workspace_config") != ":4096:8"
        or exit_.get("signals_received") != []
        or exit_.get("signals_sent") != []
        or dispatch.get("output") != str(config.get("output_root")) + "/run-v1"
        or monitor.get("arguments")
        != [
            "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
            config.get("code", {}).get("launcher", {}).get("path"),
            "--config",
            config_path,
            "--config-sha256",
            config_sha,
            "--monitor",
        ]
        or any(
            monitor.get(key) != dispatch.get(key) for key in dispatch_keys - {"schema"}
        )
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in (launch.get("monitor_pid"), launch.get("pid"))
        )
        or launch.get("monitor_pid") == launch.get("pid")
        or not isinstance(launch.get("started_unix"), (int, float))
        or isinstance(launch.get("started_unix"), bool)
        or not isinstance(exit_.get("finished_unix"), (int, float))
        or isinstance(exit_.get("finished_unix"), bool)
        or exit_["finished_unix"] < launch["started_unix"]
    ):
        raise FilmCollectionError("launcher lifecycle changed")
    return (
        sorted((int(launch["monitor_pid"]), int(launch["pid"]))),
        launch,
        exit_,
    )


def _finish(
    raw: bytes, context: Mapping[str, Any]
) -> tuple[dict[str, bytes], dict[str, Any]]:
    config, producer, comparator, accepted = _validate_context(context)
    response = _decode(raw, "remote collection")
    if (
        set(response)
        != {
            "schema",
            "metadata",
            "transport",
            "task_pids_absent",
            "lock_free",
            "gpu_owners",
        }
        or response.get("schema")
        != "qwen-granite-film-block-bypass-train-remote-collection/v1"
    ):
        raise FilmCollectionError("remote collection envelope changed")
    producer_metadata = _unpack(
        response["metadata"], PRODUCER_FILES, "producer metadata"
    )
    transport = _unpack(response["transport"], TRANSPORT_FILES, "transport metadata")
    config_sha = hashlib.sha256(context["config_raw"]).hexdigest()
    pids, launch, exit_ = _lifecycle(
        transport,
        config_sha,
        config,
        str(context["config_binding"]["path"]),
    )
    if (
        response.get("task_pids_absent") != pids
        or response.get("lock_free") is not True
        or response.get("gpu_owners") != []
    ):
        raise FilmCollectionError("physical lifecycle closure changed")
    summary = producer.validate_outputs(
        config,
        producer_metadata,
        accepted_context=accepted,
        comparator=comparator,
    )
    for name in ("RUN.json", "result.json", "WORK-COMPLETE.json"):
        if _decode(producer_metadata[name], name).get("config_sha256") != config_sha:
            raise FilmCollectionError(name + " active config binding changed")
    run = _decode(producer_metadata["RUN.json"], "RUN.json")
    work = _decode(producer_metadata["WORK-COMPLETE.json"], "WORK-COMPLETE.json")
    if (
        run.get("pid") != launch.get("pid")
        or work.get("pid") != launch.get("pid")
        or not isinstance(run.get("started_unix"), (int, float))
        or isinstance(run.get("started_unix"), bool)
        or not isinstance(work.get("completed_unix"), (int, float))
        or isinstance(work.get("completed_unix"), bool)
        or run["started_unix"] < launch["started_unix"]
        or work["completed_unix"] < run["started_unix"]
        or work["completed_unix"] > exit_["finished_unix"]
    ):
        raise FilmCollectionError("producer and launcher lifecycle changed")
    metadata = {
        **{f"run-v1/{name}": raw for name, raw in producer_metadata.items()},
        **transport,
    }
    physical = {
        "schema": "qwen-granite-film-block-bypass-train-physical-closure/v1",
        "verdict": "PASS_FILM_BLOCK_BYPASS_TRAIN_PHYSICAL_CLOSURE",
        "config": context["config_binding"],
        "collector": context["collector_binding"],
        "metadata_files": len(PRODUCER_FILES) + len(TRANSPORT_FILES),
        "producer_files": len(PRODUCER_FILES),
        "transport_files": len(TRANSPORT_FILES),
        "files": {name: _binding(value, name) for name, value in metadata.items()},
        "summary": summary,
        "cases": 32,
        "condition_rows": 64,
        "arm_rows": 320,
        "forwards": 416,
        "resource_rows": 102,
        "historical_source_files_statted": 32,
        "historical_checkpoint_files_statted": 1,
        "historical_tensor_files_hashed": 0,
        "new_tensor_files_written": 0,
        "task_pids_absent": pids,
        "original_lock_released": True,
        "gpu_owners_absent": True,
        "contains_tensors": False,
        **FLAGS,
    }
    validate_collected(metadata, physical, context=context)
    return metadata, physical


def collect(
    root: Path,
    transport: Callable[[str], Any],
    context: Mapping[str, Any],
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Collect once. Raw stdout/stderr are durable before any decode."""
    root.mkdir(parents=True, exist_ok=True)
    stdout_path = root / "collection-v1.stdout"
    stderr_path = root / "collection-v1.stderr"
    if stdout_path.exists() or stderr_path.exists():
        raise FilmCollectionError("collection observation already exists; use recovery")
    config = _decode(context.get("config_raw", b""), "config")
    output_root = config.get("output_root")
    if not isinstance(output_root, str):
        raise FilmCollectionError("remote output root changed")
    lock = config.get("lock")
    if (
        not isinstance(lock, Mapping)
        or set(lock) != {"path", "device", "inode"}
        or not isinstance(lock.get("path"), str)
        or any(
            isinstance(lock.get(key), bool) or not isinstance(lock.get(key), int)
            for key in ("device", "inode")
        )
    ):
        raise FilmCollectionError("remote lock binding changed")
    returncode, stdout, stderr = _transport_result(
        transport(_remote_source(output_root, lock))
    )
    _write_raw(stdout_path, stdout)
    _write_raw(stderr_path, stderr)
    if len(stdout) > MAX_RESPONSE_BYTES or len(stderr) > MAX_RESPONSE_BYTES:
        raise FilmCollectionError("remote collection exceeded metadata bound")
    if returncode != 0:
        raise FilmCollectionError(f"remote collection failed with {returncode}")
    return _finish(stdout, context)


def recover_from_raw(
    root: Path, context: Mapping[str, Any]
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Replay a completed raw observation without invoking transport."""
    stdout = _read_regular(root / "collection-v1.stdout")
    _read_regular(root / "collection-v1.stderr")
    return _finish(stdout, context)


def validate_collected(
    metadata: Mapping[str, bytes],
    physical: Mapping[str, Any],
    *,
    context: Mapping[str, Any],
) -> None:
    config, producer, comparator, accepted = _validate_context(context)
    expected_names = {f"run-v1/{name}" for name in PRODUCER_FILES} | set(
        TRANSPORT_FILES
    )
    if set(metadata) != expected_names:
        raise FilmCollectionError("collected metadata inventory changed")
    producer_metadata = {name: metadata[f"run-v1/{name}"] for name in PRODUCER_FILES}
    summary = producer.validate_outputs(
        config,
        producer_metadata,
        accepted_context=accepted,
        comparator=comparator,
    )
    config_sha = hashlib.sha256(context["config_raw"]).hexdigest()
    for name in ("RUN.json", "result.json", "WORK-COMPLETE.json"):
        if _decode(producer_metadata[name], name).get("config_sha256") != config_sha:
            raise FilmCollectionError(name + " active config binding changed")
    transport = {name: metadata[name] for name in TRANSPORT_FILES}
    pids, launch, exit_ = _lifecycle(
        transport,
        config_sha,
        config,
        str(context["config_binding"]["path"]),
    )
    run = _decode(producer_metadata["RUN.json"], "RUN.json")
    work = _decode(producer_metadata["WORK-COMPLETE.json"], "WORK-COMPLETE.json")
    if (
        run.get("pid") != launch.get("pid")
        or work.get("pid") != launch.get("pid")
        or not isinstance(run.get("started_unix"), (int, float))
        or isinstance(run.get("started_unix"), bool)
        or not isinstance(work.get("completed_unix"), (int, float))
        or isinstance(work.get("completed_unix"), bool)
        or run["started_unix"] < launch["started_unix"]
        or work["completed_unix"] < run["started_unix"]
        or work["completed_unix"] > exit_["finished_unix"]
    ):
        raise FilmCollectionError("producer and launcher lifecycle changed")
    expected_keys = {
        "schema",
        "verdict",
        "config",
        "collector",
        "metadata_files",
        "producer_files",
        "transport_files",
        "files",
        "summary",
        "cases",
        "condition_rows",
        "arm_rows",
        "forwards",
        "resource_rows",
        "historical_source_files_statted",
        "historical_checkpoint_files_statted",
        "historical_tensor_files_hashed",
        "new_tensor_files_written",
        "task_pids_absent",
        "original_lock_released",
        "gpu_owners_absent",
        "contains_tensors",
        *FLAGS,
    }
    if (
        set(physical) != expected_keys
        or physical.get("schema")
        != "qwen-granite-film-block-bypass-train-physical-closure/v1"
        or physical.get("verdict") != "PASS_FILM_BLOCK_BYPASS_TRAIN_PHYSICAL_CLOSURE"
        or physical.get("config") != context["config_binding"]
        or physical.get("collector") != context["collector_binding"]
        or physical.get("metadata_files") != 24
        or physical.get("producer_files") != 18
        or physical.get("transport_files") != 6
        or physical.get("files")
        != {name: _binding(raw, name) for name, raw in metadata.items()}
        or physical.get("summary") != summary
        or [
            physical.get(name)
            for name in (
                "cases",
                "condition_rows",
                "arm_rows",
                "forwards",
                "resource_rows",
            )
        ]
        != [32, 64, 320, 416, 102]
        or physical.get("historical_source_files_statted") != 32
        or physical.get("historical_checkpoint_files_statted") != 1
        or physical.get("historical_tensor_files_hashed") != 0
        or physical.get("new_tensor_files_written") != 0
        or physical.get("original_lock_released") is not True
        or physical.get("gpu_owners_absent") is not True
        or physical.get("contains_tensors") is not False
        or not isinstance(physical.get("task_pids_absent"), list)
        or physical.get("task_pids_absent") != pids
    ):
        raise FilmCollectionError("physical closure changed")
    _false(physical, "physical closure")
