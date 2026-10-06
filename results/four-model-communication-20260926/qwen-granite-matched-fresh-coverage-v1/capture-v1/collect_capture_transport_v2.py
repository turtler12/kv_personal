"""Collect matched-fresh-coverage capture metadata and close all 1,024 new DEV-first/TRAIN tensors."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import ctypes
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import operate_capture as operate  # pyright: ignore[reportMissingImports]  # noqa: E402

ROOT = operate.ROOT
DEVICE_TOTALS_CONTRACT_NOTE = (
    "torch_cuda_device_total_memory_and_nvidia_smi_physical_total_are_"
    "separate_stable_positive_observations"
)
ORIGINAL_COLLECTOR_SHA256 = (
    "82b6f4648c5098278da575ae3a17762eac58c5055683d83d36ea8bc57d1e2c46"
)
DEVICE_TOTALS_AMENDMENT_SHA256 = (
    "1ce454a86c09f40bee1bd8c1b0d85f90cd38375893bc51383f1159e242a38a62"
)
DEVICE_TOTAL_MISMATCH_EVIDENCE_SHA256 = (
    "9c14f612548d4b5e12dd0d1c8c824f366dd0ce52524d8e67ae608bbfc03fb709"
)
FAILED_ADDITIVE_COLLECTOR_SHA256 = (
    "7279b03483ca83f532e7deb251f1eeaab36a893fa1f31ca78ae6b431a8f81231"
)
TRANSPORT_RECOVERY_AMENDMENT_SHA256 = (
    "f94b287cc52a9821983d6cfca5414fbc12fb0bcfa99018c92ff9e74e0ad34217"
)
LOCAL_DECODE_FAILURE_SHA256 = (
    "0604354d3dcac1a03992e8056168630052704f800630aa50a1afb9ef4bbef0a6"
)


FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}

METADATA_NAMES = {
    "dispatch.json",
    "monitor-launch.json",
    "monitor.log",
    "launch.json",
    "run.log",
    "exit.json",
    "run-v1/RUN.json",
    "run-v1/admission.json",
    "run-v1/storage-admission.json",
    "run-v1/runtime-controls.json",
    "run-v1/resources.jsonl",
    "run-v1/parameter-before.json",
    "run-v1/parameter-after.json",
    "run-v1/source-cleanup.json",
    "run-v1/tensor-inventory.json",
    "run-v1/result.json",
    "run-v1/WORK-COMPLETE.json",
    "run-v1/source/new-captures.jsonl",
    "run-v1/source/combined-manifest.json",
    "run-v1/source/SOURCE-CAPTURES-FROZEN.json",
    "run-v1/source/timings.json",
}

CUDA_CONTRACT = {
    "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
    "device": "cuda:0",
    "external_owner_baseline": [],
    "minimum_free_bytes": 50 << 30,
    "allocator_limit_bytes": 44 << 30,
    "process_ceiling_bytes": 43 << 30,
    "minimum_host_available_bytes": 64 << 30,
    "process_rss_ceiling_bytes": 64 << 30,
    "disk_reserve_bytes": 30 << 30,
}


def validate_cuda_contract(value: Mapping[str, Any]) -> None:
    if dict(value) != CUDA_CONTRACT:
        raise ValueError("capture CUDA contract changed")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def read_regular(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

        if (
            not stat.S_ISREG(before.st_mode)
            or identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise ValueError(f"file changed during read: {path}")
        return raw
    finally:
        os.close(descriptor)


def raw_binding(path: Path, raw: bytes) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def validate_additive_lineage(
    *,
    original_collector_path: Path = HERE / "collect_capture.py",
    amendment_path: Path = HERE / "DEVICE-TOTALS-AMENDMENT.md",
    evidence_path: Path = HERE / "device-total-mismatch-evidence-v1.json",
    failed_collector_path: Path = HERE / "collect_capture_device_totals_v1.py",
    recovery_amendment_path: Path = HERE / "COLLECTION-TRANSPORT-RECOVERY-AMENDMENT.md",
    decode_failure_path: Path = HERE / "device-total-collector-local-decode-failure-v1.json",
    collector_path: Path = Path(__file__),
) -> dict[str, dict[str, Any]]:
    paths = {
        "original_collector": original_collector_path,
        "device_totals_amendment": amendment_path,
        "device_total_mismatch_evidence": evidence_path,
        "collector": collector_path,
        "failed_additive_collector": failed_collector_path,
        "transport_recovery_amendment": recovery_amendment_path,
        "local_decode_failure": decode_failure_path,
    }
    snapshots = {name: read_regular(path) for name, path in paths.items()}
    bindings = {
        name: raw_binding(paths[name], raw) for name, raw in snapshots.items()
    }
    if bindings["original_collector"]["sha256"] != ORIGINAL_COLLECTOR_SHA256:
        raise ValueError("original collector binding changed")
    if (
        bindings["device_totals_amendment"]["sha256"]
        != DEVICE_TOTALS_AMENDMENT_SHA256
    ):
        raise ValueError("device totals amendment binding changed")
    if (
        bindings["device_total_mismatch_evidence"]["sha256"]
        != DEVICE_TOTAL_MISMATCH_EVIDENCE_SHA256
    ):
        raise ValueError("device total mismatch evidence binding changed")
    if bindings["failed_additive_collector"]["sha256"] != FAILED_ADDITIVE_COLLECTOR_SHA256:
        raise ValueError("failed additive collector binding changed")
    if bindings["transport_recovery_amendment"]["sha256"] != TRANSPORT_RECOVERY_AMENDMENT_SHA256:
        raise ValueError("transport recovery amendment binding changed")
    if bindings["local_decode_failure"]["sha256"] != LOCAL_DECODE_FAILURE_SHA256:
        raise ValueError("local decode failure binding changed")
    evidence = json.loads(snapshots["device_total_mismatch_evidence"])
    expected_keys = {
        "schema",
        "collector",
        "collector_equality_would_fail",
        "config_sha256",
        "domains",
        "first_resource_row",
        "observed_unix",
        "original_collector_invoked",
        "resource_gpu_total_bytes",
        "resource_stage",
        "runtime_controls",
        "runtime_controls_device_total_memory",
        "tensor_files_copied",
        "tensor_files_hashed",
        "tensor_values_read",
        "values_equal",
        *FLAGS,
    }
    collector = evidence.get("collector")
    runtime_controls = evidence.get("runtime_controls")
    resource = evidence.get("first_resource_row")
    if (
        not isinstance(evidence, dict)
        or set(evidence) != expected_keys
        or evidence.get("schema")
        != "qwen-granite-matched-fresh-coverage-source-capture-device-total-mismatch-evidence/v1"
        or collector
        != {
            "path": collector.get("path") if isinstance(collector, dict) else None,
            "bytes": bindings["original_collector"]["bytes"],
            "sha256": ORIGINAL_COLLECTOR_SHA256,
        }
        or not isinstance(collector, dict)
        or Path(str(collector["path"])).name != "collect_capture.py"
        or evidence.get("config_sha256")
        != "91e87fbe5ca58940401c066da680a8f1b54e27e14286dccd0d4f91663029e25d"
        or evidence.get("original_collector_invoked") is not False
        or evidence.get("collector_equality_would_fail") is not True
        or evidence.get("values_equal") is not False
        or evidence.get("runtime_controls_device_total_memory") != 101468602368
        or evidence.get("resource_gpu_total_bytes") != 102625181696
        or evidence.get("resource_stage") != "source-model-loaded"
        or evidence.get("tensor_files_copied") != 0
        or evidence.get("tensor_files_hashed") != 0
        or evidence.get("tensor_values_read") is not False
        or any(evidence.get(key) is not value for key, value in FLAGS.items())
        or not isinstance(runtime_controls, dict)
        or not isinstance(resource, dict)
    ):
        raise ValueError("device total mismatch evidence changed")
    runtime_raw = base64.b64decode(runtime_controls.get("base64", ""), validate=True)
    resource_raw = base64.b64decode(resource.get("base64", ""), validate=True)
    for value, raw in ((runtime_controls, runtime_raw), (resource, resource_raw)):
        if (
            set(value) != {"base64", "bytes", "path", "sha256"}
            or value["bytes"] != len(raw)
            or value["sha256"] != hashlib.sha256(raw).hexdigest()
        ):
            raise ValueError("device total mismatch raw evidence changed")
    if (
        json.loads(runtime_raw).get("device_total_memory") != 101468602368
        or json.loads(resource_raw).get("gpu", {}).get("total_bytes")
        != 102625181696
    ):
        raise ValueError("device total mismatch observation changed")
    return bindings


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_exclusive_file(path: Path, raw: bytes) -> None:
    temporary: Path | None = None
    linked = False
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        linked = True
        fsync_directory(path.parent)
    except BaseException:
        if linked:
            path.unlink(missing_ok=True)
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def decode_remote_payload(
    raw_response: bytes, installed: Mapping[str, str], remote_root: Path
) -> tuple[dict[str, bytes], dict[str, Any]]:
    payload = json.loads(raw_response)
    files = payload.get("files")
    closure = payload.get("closure")
    closure_keys = {
        "schema",
        "verdict",
        "unix",
        "config",
        "result",
        "work",
        "exit",
        "installed",
        "device_totals_contract_note",
        "torch_device_total_memory_bytes",
        "nvidia_total_memory_bytes",
        "prehash_metadata_validated",
        "new_tensor_files_rehashed",
        "new_tensor_bytes_rehashed",
        "new_tensor_bindings",
        "producer_tensor_file_hashes",
        "failed_collector_tensor_file_hashes",
        "current_collector_tensor_file_hashes",
        "total_collector_tensor_file_hashes",
        "total_tensor_file_hash_observations",
        "historical_tensor_files_statted",
        "historical_tensor_files_rehashed",
        "historical_tensor_files_transported",
        "task_pids_absent",
        "original_lock_released",
        "external_owner_baseline",
        "strict_zero_cleanup",
        "contains_tensors",
        "files",
        *FLAGS,
    }
    if (
        not isinstance(files, dict)
        or not isinstance(closure, dict)
        or set(closure) != closure_keys
        or set(files) != METADATA_NAMES
        or set(files) != set(closure.get("files", {}))
        or closure.get("schema")
        != "qwen-granite-matched-fresh-coverage-source-capture-physical-closure/v1"
        or closure.get("verdict")
        != "PASS_MATCHED_FRESH_COVERAGE_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or closure.get("contains_tensors") is not False
        or closure.get("installed") != dict(installed)
        or closure.get("device_totals_contract_note") != DEVICE_TOTALS_CONTRACT_NOTE
        or type(closure.get("torch_device_total_memory_bytes")) is not int
        or closure["torch_device_total_memory_bytes"] <= 0
        or type(closure.get("nvidia_total_memory_bytes")) is not int
        or closure["nvidia_total_memory_bytes"] <= 0
        or closure.get("prehash_metadata_validated") is not True
        or closure.get("new_tensor_files_rehashed") != 1024
        or closure.get("producer_tensor_file_hashes") != 1024
        or closure.get("failed_collector_tensor_file_hashes") != 1024
        or closure.get("current_collector_tensor_file_hashes") != 1024
        or closure.get("total_collector_tensor_file_hashes") != 2048
        or closure.get("total_tensor_file_hash_observations") != 3072
        or closure.get("historical_tensor_files_statted") != 0
        or closure.get("historical_tensor_files_rehashed") != 0
        or closure.get("historical_tensor_files_transported") != 0
        or closure.get("original_lock_released") is not True
        or closure.get("external_owner_baseline") != []
        or closure.get("strict_zero_cleanup") is not True
        or any(closure.get(key) is not value for key, value in FLAGS.items())
        or not isinstance(closure.get("unix"), (int, float))
        or isinstance(closure.get("unix"), bool)
        or not math.isfinite(closure["unix"])
        or closure["unix"] <= 0
    ):
        raise ValueError("metadata transport inventory changed")
    remote_attempt = remote_root / "attempt-v1"
    expected_binding_paths = {
        "config": remote_root / "code-v1/protocol-gh200-v1.json",
        "result": remote_attempt / "run-v1/result.json",
        "work": remote_attempt / "run-v1/WORK-COMPLETE.json",
        "exit": remote_attempt / "exit.json",
    }
    for key, path in expected_binding_paths.items():
        value = closure[key]
        if (
            not isinstance(value, Mapping)
            or set(value) != {"path", "bytes", "sha256"}
            or value.get("path") != str(path)
            or type(value.get("bytes")) is not int
            or value["bytes"] <= 0
            or not isinstance(value.get("sha256"), str)
            or len(value["sha256"]) != 64
        ):
            raise ValueError("closure binding changed")
    if closure["config"]["sha256"] != installed.get("protocol-gh200-v1.json"):
        raise ValueError("closure config binding changed")
    pids = closure.get("task_pids_absent")
    tensor_bindings = closure.get("new_tensor_bindings")
    if (
        not isinstance(pids, list)
        or len(pids) != 2
        or len(set(pids)) != 2
        or pids != sorted(pids)
        or any(type(pid) is not int or pid <= 0 for pid in pids)
        or not isinstance(tensor_bindings, list)
        or len(tensor_bindings) != 1024
    ):
        raise ValueError("physical closure counts changed")
    tensor_bytes = 0
    for index, value in enumerate(tensor_bindings):
        if (
            not isinstance(value, Mapping)
            or set(value) != {"path", "bytes", "sha256"}
            or value.get("path")
            != str(remote_attempt / f"run-v1/source/new/{index:04d}.pt")
            or type(value.get("bytes")) is not int
            or value["bytes"] <= 0
            or not isinstance(value.get("sha256"), str)
            or len(value["sha256"]) != 64
        ):
            raise ValueError("new tensor closure binding changed")
        tensor_bytes += value["bytes"]
    if closure.get("new_tensor_bytes_rehashed") != tensor_bytes:
        raise ValueError("new tensor closure bytes changed")
    decoded: dict[str, bytes] = {}
    for name, content in files.items():
        relative = Path(str(name))
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or str(relative) != str(name)
        ):
            raise ValueError("metadata path escaped")
        if not isinstance(content, str):
            raise ValueError("metadata transport encoding changed")
        raw = base64.b64decode(content, validate=True)
        expected = closure["files"][name]
        if (
            not isinstance(expected, Mapping)
            or set(expected) != {"path", "bytes", "sha256"}
            or expected.get("path") != str(remote_attempt / name)
            or len(raw) != expected["bytes"]
            or hashlib.sha256(raw).hexdigest() != expected["sha256"]
        ):
            raise ValueError("metadata transport changed")
        decoded[name] = raw
    for key, name in {
        "result": "run-v1/result.json",
        "work": "run-v1/WORK-COMPLETE.json",
        "exit": "exit.json",
    }.items():
        if closure[key] != closure["files"][name]:
            raise ValueError("closure metadata binding changed")
    return decoded, closure


def publish_metadata_tree(
    destination: Path, decoded: Mapping[str, bytes]
) -> tuple[int, int]:
    if destination.exists():
        raise FileExistsError(f"capture metadata destination exists: {destination}")
    staging = Path(
        tempfile.mkdtemp(dir=destination.parent, prefix=".capture-metadata-")
    )
    published = False
    try:
        for name, raw in decoded.items():
            path = staging / name
            if not path.resolve().is_relative_to(staging.resolve()):
                raise ValueError("metadata path escaped")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        directories = sorted(
            (path for path in staging.rglob("*") if path.is_dir()),
            key=lambda value: len(value.parts),
            reverse=True,
        )
        for directory in directories:
            fsync_directory(directory)
        fsync_directory(staging)
        staged = staging.lstat()
        identity = (staged.st_dev, staged.st_ino)
        _rename_noreplace(staging, destination)
        published = True
        fsync_directory(destination.parent)
        value = destination.lstat()
        if (value.st_dev, value.st_ino) != identity:
            raise RuntimeError("published capture metadata tree was replaced")
        return identity
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)


def _rename_noreplace(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    source_raw = os.fsencode(source)
    destination_raw = os.fsencode(destination)
    if sys.platform == "darwin":
        function = getattr(libc, "renamex_np", None)
        if function is None:
            raise RuntimeError("atomic no-replace directory publication unsupported")
        result = function(source_raw, destination_raw, 0x00000004)
    else:
        function = getattr(libc, "renameat2", None)
        if function is None:
            raise RuntimeError("atomic no-replace directory publication unsupported")
        result = function(-100, source_raw, -100, destination_raw, 1)
    if result != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(destination))


def rollback_published_tree(destination: Path, identity: tuple[int, int]) -> None:
    if not destination.exists():
        return
    marker = tempfile.NamedTemporaryFile(dir=destination.parent, delete=False)
    quarantine = Path(marker.name)
    marker.close()
    quarantine.unlink()
    _rename_noreplace(destination, quarantine)
    observed = quarantine.lstat()
    if (observed.st_dev, observed.st_ino) != identity:
        try:
            _rename_noreplace(quarantine, destination)
        finally:
            fsync_directory(destination.parent)
        raise RuntimeError("refusing to remove unowned capture metadata tree")
    shutil.rmtree(quarantine)
    fsync_directory(destination.parent)


def validate_combined_manifest(
    combined: Mapping[str, Any], ordered_ids: Sequence[str]
) -> list[Mapping[str, Any]]:
    if (
        set(combined)
        != {
            "schema",
            "records",
            "case_ids_sha256",
            "total_cases",
            "training_cases",
            "dev_cases",
            "reused_cases",
            "new_cases",
            "new_bytes",
            "historical_files_rehashed",
            "new_file_hashes_computed_once",
            "source_model",
            "content_dtype",
            "source_only",
            "dev_continuation_or_target_forward_performed",
            "recipient_forward_performed",
            *FLAGS,
        }
        or combined.get("schema")
        != "qwen-granite-matched-fresh-coverage-source-combined-manifest/v1"
        or combined.get("case_ids_sha256") != canonical(list(ordered_ids))
        or combined.get("total_cases") != 1024
        or combined.get("training_cases") != 960
        or combined.get("dev_cases") != 64
        or combined.get("reused_cases") != 0
        or combined.get("new_cases") != 1024
        or combined.get("historical_files_rehashed") != 0
        or combined.get("new_file_hashes_computed_once") != 1024
        or combined.get("content_dtype") != "float32"
        or combined.get("source_only") is not True
        or combined.get("dev_continuation_or_target_forward_performed") is not False
        or combined.get("recipient_forward_performed") is not False
        or any(combined.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("combined capture manifest changed")
    records = combined.get("records")
    if not isinstance(records, list) or [row.get("case_id") for row in records] != list(
        ordered_ids
    ):
        raise ValueError("combined capture order changed")
    new = [
        row
        for row in records
        if row.get("provenance") == "matched_fresh_new_source_capture"
    ]
    if (
        len(new) != 1024
        or any(row.get("order_index") != index for index, row in enumerate(records))
        or any(
            row.get("content_hash_computed_once_at_finalization") is not True
            for row in new
        )
    ):
        raise ValueError("combined capture provenance changed")
    return new


def hash_new_files(
    records: Sequence[Mapping[str, Any]], *, maximum_workers: int = 4
) -> list[dict[str, Any]]:
    """Hash new tensors once with bounded parallelism, preserving record order."""

    if maximum_workers != 4:
        raise ValueError("physical hash worker bound changed")

    def observe(record: Mapping[str, Any]) -> dict[str, Any]:
        expected = record.get("file")
        if not isinstance(expected, Mapping) or set(expected) != {
            "path",
            "bytes",
            "sha256",
        }:
            raise ValueError("new tensor binding changed")
        path = Path(str(expected["path"]))
        if path.is_symlink() or not path.is_file():
            raise ValueError("new tensor is not regular")
        observed = binding(path)
        if observed != expected:
            raise ValueError("new tensor content changed")
        return observed

    with ThreadPoolExecutor(max_workers=maximum_workers) as executor:
        return list(executor.map(observe, records))


REMOTE_CHECK = r"""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import base64,fcntl,hashlib,json,math,os,pathlib,signal,subprocess,sys,time,types
root=pathlib.Path(sys.argv[1]); installed=json.loads(sys.argv[2]); code=root/'code-v1'; parent=root/'attempt-v1'; run=parent/'run-v1'
config_path=code/'protocol-gh200-v1.json'; FLAGS={'quality_certified':False,'qualification_allowed':False,'route_qualified':False,'promotion_allowed':False,'winner_selected':False}
def deadline(_signum,_frame): raise TimeoutError('physical closure exceeded 3600 seconds')
signal.signal(signal.SIGALRM,deadline); signal.alarm(3600)
snapshots={}
def snapshot(path):
 path=pathlib.Path(path)
 if path in snapshots:
  raw,identity=snapshots[path]; current=path.lstat()
  if path.is_symlink() or (current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns)!=identity: raise RuntimeError('snapshotted file changed: '+str(path))
  return raw
 descriptor=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))
 try:
  before=os.fstat(descriptor)
  if not pathlib.Path(path).is_file(): raise RuntimeError('nonregular path: '+str(path))
  chunks=[]
  while True:
   block=os.read(descriptor,8<<20)
   if not block: break
   chunks.append(block)
  raw=b''.join(chunks); after=os.fstat(descriptor); current=path.lstat()
  first=(before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns); final=(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns); now=(current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns)
  if first!=final or final!=now or len(raw)!=after.st_size: raise RuntimeError('file changed during snapshot: '+str(path))
  snapshots[path]=(raw,final); return raw
 finally: os.close(descriptor)
def sha(path):
 return hashlib.sha256(snapshot(path)).hexdigest()
def bind(path):
 raw=snapshot(path); return {'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
def stat(path):
 value=path.lstat()
 if path.is_symlink() or not path.is_file(): raise RuntimeError('nonregular path: '+str(path))
 return {'path':str(path),'bytes':value.st_size,'device':value.st_dev,'inode':value.st_ino,'mtime_ns':value.st_mtime_ns}
def read(path):
 value=json.loads(snapshot(path).decode('utf8'))
 if not isinstance(value,dict): raise RuntimeError('metadata object changed: '+str(path))
 return value
def lines(path):
 return [json.loads(line) for line in snapshot(path).decode('utf8').splitlines() if line]
def exact(value,keys,label):
 if set(value)!=set(keys): raise RuntimeError(label+' keys changed')
def flags(value,label):
 if any(value.get(key) is not expected for key,expected in FLAGS.items()): raise RuntimeError(label+' flags changed')
def finite(value): return not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value)
def nonnegative_integer(value): return type(value) is int and value>=0
def canonical(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def check_binding(value,path):
 if value!=bind(path): raise RuntimeError('binding changed: '+str(path))
def manifest(value,label):
 exact(value,{'tensor_count','finite','tensors','manifest_sha256'},label); body={key:value[key] for key in ('tensor_count','finite','tensors')}
 if value['finite'] is not True or value['tensor_count']!=len(value['tensors']) or value['manifest_sha256']!=canonical(body): raise RuntimeError(label+' digest changed')
 for row in value['tensors']:
  if set(row)!={'name','shape','count','dtype','device','native_sha256','finite'} or row['finite'] is not True or len(row['native_sha256'])!=64: raise RuntimeError(label+' tensor changed')
for name,want in installed.items():
 path=code/name
 if path.is_symlink() or not path.is_file() or sha(path)!=want: raise RuntimeError('installed file changed: '+name)
config=read(config_path); config_sha=sha(config_path)
top={'schema','worker_id','seed','base_driver','base_config','data','data_acceptance','plan','prospective_inputs','plan_approval','code','cuda','lock','output_root','timeout_seconds','inner_timeout_seconds','model','capture','tensor_budget','flags'}
if (set(config)!=top or config['schema']!='qwen-granite-matched-fresh-coverage-source-capture-config/v1' or config['worker_id']!='gh200' or config['seed']!=2026100222 or config['timeout_seconds']!=3600 or config['inner_timeout_seconds']!=3480 or config['flags']!=FLAGS): raise RuntimeError('config contract changed')
cuda=config['cuda']; capture=config['capture']
if (config['output_root']!=str(parent) or config['model']!={'alias':'qwen3','identity':'Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554','artifact_manifest_sha256':'52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553','load_dtype':'float16','execution_dtype':'float32'}
 or set(capture)!={'total_cases','training_cases','dev_cases','reused_cases','new_cases','content_dtype','source_only','scored_tokens','total_source_tokens','total_raw_bytes','new_source_tokens','new_raw_bytes','dev_prefix_preprocessing_allowed','dev_continuation_or_target_forward_allowed','recipient_forward_allowed'}
 or any(capture.get(key)!=value for key,value in {'total_cases':1024,'training_cases':960,'dev_cases':64,'reused_cases':0,'new_cases':1024,'content_dtype':'float32','source_only':True,'scored_tokens':64,'dev_prefix_preprocessing_allowed':True,'dev_continuation_or_target_forward_allowed':False,'recipient_forward_allowed':False}.items())
 or capture.get('total_source_tokens')!=capture.get('new_source_tokens') or capture.get('total_raw_bytes')!=capture.get('new_raw_bytes') or type(capture.get('total_source_tokens')) is not int or capture['total_source_tokens']<=0 or type(capture.get('total_raw_bytes')) is not int or capture['total_raw_bytes']<=0
 or set(config['tensor_budget'])!={'source_files','source_raw_bytes','source_serialized_bytes_maximum','study_serialized_bytes_maximum','minimum_free_bytes','disk_reserve_bytes'} or config['tensor_budget']['source_files']!=1024 or config['tensor_budget']['source_raw_bytes']!=capture['total_raw_bytes'] or type(config['tensor_budget']['source_serialized_bytes_maximum']) is not int or not capture['total_raw_bytes']<config['tensor_budget']['source_serialized_bytes_maximum']<=768<<30 or type(config['tensor_budget']['study_serialized_bytes_maximum']) is not int or config['tensor_budget']['study_serialized_bytes_maximum']<config['tensor_budget']['source_serialized_bytes_maximum'] or config['tensor_budget']['minimum_free_bytes']!=config['tensor_budget']['study_serialized_bytes_maximum']+(30<<30) or config['tensor_budget']['disk_reserve_bytes']!=30<<30
 or config['lock']!={'path':'/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock','device':64769,'inode':19190451}
 or cuda!={'gpu_uuid':'GPU-6921986c-762e-7cca-b03f-abc354e13109','device':'cuda:0','external_owner_baseline':[],'minimum_free_bytes':50<<30,'allocator_limit_bytes':44<<30,'process_ceiling_bytes':43<<30,'minimum_host_available_bytes':64<<30,'process_rss_ceiling_bytes':64<<30,'disk_reserve_bytes':30<<30}): raise RuntimeError('fixed capture contract changed')
for key in ('base_driver','base_config','data','data_acceptance','plan','prospective_inputs','plan_approval'): check_binding(config[key],pathlib.Path(config[key]['path']))
for value in config['code'].values(): check_binding(value,pathlib.Path(value['path']))
phase_path=code/'capture_phase.py'; phase=types.ModuleType('matched_fresh_capture_phase_collector'); phase.__file__=str(phase_path); sys.modules[phase.__name__]=phase; exec(compile(snapshot(phase_path),str(phase_path),'exec'),phase.__dict__)
validated=phase.validate_config(config); inputs=phase.load_inputs(config,validated['snapshots']); ordered=inputs['ordered_ids']; indexed=inputs['by_id']
if len(ordered)!=1024 or len(indexed)!=1024: raise RuntimeError('frozen cohort count changed')
dispatch=read(parent/'dispatch.json'); monitor=read(parent/'monitor-launch.json'); launch=read(parent/'launch.json'); end=read(parent/'exit.json'); runrow=read(run/'RUN.json'); work=read(run/'WORK-COMPLETE.json'); result=read(run/'result.json')
for label,row in (('dispatch',dispatch),('monitor',monitor),('launch',launch),('exit',end),('run',runrow),('work',work),('result',result)): flags(row,label)
exact(dispatch,{'schema','monitor_pid','unix','config_sha256','output',*FLAGS},'dispatch'); exact(monitor,{*dispatch,'arguments'},'monitor')
exact(launch,{'pid','monitor_pid','started_unix','timeout_seconds','config_sha256','cublas_workspace_config',*FLAGS},'launch'); exact(end,{*launch,'finished_unix','returncode','timed_out','signals_received','signals_sent','child_reaped'},'exit')
exact(runrow,{'schema','pid','started_unix','config_sha256',*FLAGS},'RUN'); exact(work,{'schema','pid','completed_unix','config_sha256','result',*FLAGS},'WORK')
if (dispatch['schema']!='qwen-granite-matched-fresh-coverage-source-capture-dispatch/v1' or monitor['schema']!='qwen-granite-matched-fresh-coverage-source-capture-monitor-launch/v1' or runrow['schema']!='qwen-granite-matched-fresh-coverage-source-capture-run/v1' or work['schema']!='qwen-granite-matched-fresh-coverage-source-capture-work-complete/v1'
 or dispatch['output']!=str(run) or monitor['output']!=str(run) or not dispatch['config_sha256']==monitor['config_sha256']==launch['config_sha256']==runrow['config_sha256']==work['config_sha256']==config_sha
 or not dispatch['monitor_pid']==monitor['monitor_pid']==launch['monitor_pid'] or not launch['pid']==end['pid']==runrow['pid']==work['pid'] or launch['timeout_seconds']!=3600 or launch['cublas_workspace_config']!=':4096:8' or end['returncode']!=0 or end['timed_out'] is not False or end['signals_received']!=[] or end['signals_sent']!=[] or end['child_reaped'] is not True or work['result']!=bind(run/'result.json')): raise RuntimeError('lifecycle changed')
times=[dispatch['unix'],monitor['unix'],launch['started_unix'],runrow['started_unix'],work['completed_unix'],end['finished_unix']]
if any(not finite(value) or value<=0 for value in times) or dispatch['unix']!=monitor['unix'] or not dispatch['unix']<=launch['started_unix']<=runrow['started_unix']<=work['completed_unix']<=end['finished_unix']: raise RuntimeError('lifecycle chronology changed')
for name in ('FAILED.json','primary-error.json','cleanup-error.json'):
 if (run/name).exists(): raise RuntimeError('failure marker present: '+name)
if (parent/'error.json').exists(): raise RuntimeError('launcher failure marker present')
input_keys=('base_driver','base_config','data','data_acceptance','plan','prospective_inputs','plan_approval')
result_keys={'schema','config_sha256','total_cases','training_cases','dev_cases','reused_cases','new_cases','new_bytes','runtime_seconds','source_only','source_model_loaded_then_cleaned','target_model_loaded','training_performed','dev_continuation_or_target_forward_performed','recipient_forward_performed','model_frozen',*input_keys,'admission','storage_admission','runtime_controls','parameter_before','parameter_after','resources','timings','new_captures','combined_manifest','captures_frozen','tensor_inventory','cleanup','strict_zero',*FLAGS}
exact(result,result_keys,'result')
if (result['schema']!='qwen-granite-matched-fresh-coverage-source-capture-result/v1' or result['config_sha256']!=config_sha or result['total_cases']!=1024 or result['training_cases']!=960 or result['dev_cases']!=64 or result['reused_cases']!=0 or result['new_cases']!=1024 or not finite(result['runtime_seconds']) or result['runtime_seconds']<=0 or result['source_only'] is not True or result['source_model_loaded_then_cleaned'] is not True or result['target_model_loaded'] is not False or result['training_performed'] is not False or result['dev_continuation_or_target_forward_performed'] is not False or result['recipient_forward_performed'] is not False or result['model_frozen'] is not True or result['strict_zero'] is not True): raise RuntimeError('result contract changed')
for key in input_keys:
 if result[key]!=config[key]: raise RuntimeError('result input binding changed: '+key)
bound={'admission':'admission.json','storage_admission':'storage-admission.json','runtime_controls':'runtime-controls.json','parameter_before':'parameter-before.json','parameter_after':'parameter-after.json','resources':'resources.jsonl','timings':'source/timings.json','new_captures':'source/new-captures.jsonl','combined_manifest':'source/combined-manifest.json','captures_frozen':'source/SOURCE-CAPTURES-FROZEN.json','tensor_inventory':'tensor-inventory.json','cleanup':'source-cleanup.json'}
for key,name in bound.items(): check_binding(result[key],run/name)
combined=read(run/'source/combined-manifest.json'); flags(combined,'combined manifest'); records=combined.get('records')
exact(combined,{'schema','records','case_ids_sha256','total_cases','training_cases','dev_cases','reused_cases','new_cases','new_bytes','historical_files_rehashed','new_file_hashes_computed_once','source_model','content_dtype','source_only','dev_continuation_or_target_forward_performed','recipient_forward_performed',*FLAGS},'combined manifest')
if (combined['schema']!='qwen-granite-matched-fresh-coverage-source-combined-manifest/v1' or combined['case_ids_sha256']!=canonical(ordered) or combined['total_cases']!=1024 or combined['training_cases']!=960 or combined['dev_cases']!=64
 or combined['reused_cases']!=0 or combined['new_cases']!=1024 or combined['historical_files_rehashed']!=0 or combined['new_file_hashes_computed_once']!=1024
 or combined['source_model']!=config['model'] or combined['content_dtype']!='float32' or combined['source_only'] is not True or combined['dev_continuation_or_target_forward_performed'] is not False or combined['recipient_forward_performed'] is not False
 or not isinstance(records,list) or [row.get('case_id') for row in records]!=ordered): raise RuntimeError('combined manifest changed')
new=[]
for order_index,(case_id,row) in enumerate(zip(ordered,records)):
 flags(row,'capture row'); case=indexed[case_id]
 keys={'case_id','order_index','study_split','provenance','file','stat_identity','shape','dtype','article_sha256','source_model_identity','source_artifact_manifest_sha256','source_geometry','render_check','prefix_ids_sha256','source_only_trace','prefill_proof','content_hash_computed_once_at_finalization',*FLAGS}
 if set(row)!=keys: raise RuntimeError('capture row keys changed')
 expected_render=case['render_checks']['qwen3']; trace=row.get('source_only_trace'); proof=row.get('prefill_proof'); geometry=row.get('source_geometry'); regions=None if not isinstance(geometry,dict) else geometry.get('regions')
 if (row.get('case_id')!=case_id or row.get('order_index')!=order_index or row.get('study_split')!=case['study_split'] or row.get('article_sha256')!=case['article_sha256']
  or row.get('shape')!=[36,expected_render['prefix_tokens'],2048] or row.get('dtype')!='torch.float32' or row.get('render_check')!=expected_render
  or row.get('prefix_ids_sha256')!=expected_render['prefix_ids']['sha256'] or row.get('source_model_identity')!=config['model']['identity']
  or row.get('source_artifact_manifest_sha256')!=config['model']['artifact_manifest_sha256'] or row.get('provenance')!='matched_fresh_new_source_capture'
  or row.get('content_hash_computed_once_at_finalization') is not True or not isinstance(trace,list) or len(trace)!=1 or not isinstance(proof,dict)): raise RuntimeError('capture row geometry changed')
 if (set(geometry or {})!={'schema_version','token_count','character_count','region_count','regions'} or geometry['schema_version']!='mesh-render-geometry/v1'
  or geometry['token_count']!=expected_render['prefix_tokens'] or geometry['region_count']!=1 or not isinstance(regions,list) or len(regions)!=1
  or regions[0].get('kind')!='semantic' or regions[0].get('name')!='document' or regions[0].get('char_start')!=0 or regions[0].get('char_end')!=geometry['character_count']
  or regions[0].get('added_points')!=[] or not isinstance(regions[0].get('token_pieces'),list) or len(regions[0]['token_pieces'])!=expected_render['prefix_tokens']
  or [piece.get('token') for piece in regions[0]['token_pieces']]!=list(range(expected_render['prefix_tokens']))): raise RuntimeError('source geometry changed')
 trace_row=trace[0]; trace_keys={'model_id','purpose','process_id','input_tokens','input_ids_sha256','cache_present','cache_seq_length','prefix_tokens_forwarded','generated_native_prefix','used_native_prefix','model_artifacts_sha256'}
 if (set(trace_row)!=trace_keys or trace_row['model_id']!='qwen3' or trace_row['purpose']!='source-prefix-capture' or trace_row['process_id']!=launch['pid']
  or trace_row['input_tokens']!=expected_render['prefix_tokens'] or trace_row['input_ids_sha256']!=proof.get('input_ids_sha256') or trace_row['cache_present'] is not False
  or trace_row['cache_seq_length']!=0 or trace_row['prefix_tokens_forwarded']!=expected_render['prefix_tokens'] or trace_row['generated_native_prefix'] is not True or trace_row['used_native_prefix'] is not True
  or trace_row['model_artifacts_sha256']!=config['model']['artifact_manifest_sha256'] or set(proof)!={'consumed_input_ids','input_ids_sha256','input_tokens','resulting_cache_tokens'}
  or proof['input_ids_sha256']!=canonical([proof['consumed_input_ids']]) or canonical(proof['consumed_input_ids'])!=expected_render['prefix_ids']['sha256']
  or proof['input_tokens']!=expected_render['prefix_tokens'] or proof['resulting_cache_tokens']!=expected_render['prefix_tokens']): raise RuntimeError('source-only trace changed')
 expected=run/f'source/new/{order_index:04d}.pt'; value=row.get('file')
 if (not isinstance(value,dict) or set(value)!={'path','bytes','sha256'} or value['path']!=str(expected)
  or row.get('stat_identity',{}).get('path')!=str(expected) or row.get('stat_identity',{}).get('bytes')!=value['bytes']): raise RuntimeError('new capture identity changed')
 new.append(row)
if len(new)!=1024: raise RuntimeError('capture counts changed')
new_rows=lines(run/'source/new-captures.jsonl')
if new_rows!=new: raise RuntimeError('new capture journal changed')
frozen=read(run/'source/SOURCE-CAPTURES-FROZEN.json'); flags(frozen,'capture freeze')
exact(frozen,{'schema','manifest','new_manifest','new_files','new_bytes','source_only','target_model_loaded','training_performed','dev_continuation_or_target_forward_performed','recipient_forward_performed','frozen_unix',*FLAGS},'capture freeze')
if (frozen['schema']!='qwen-granite-matched-fresh-coverage-source-captures-frozen/v1' or frozen['manifest']!=bind(run/'source/combined-manifest.json') or frozen['new_manifest']!=bind(run/'source/new-captures.jsonl')
 or frozen['new_files']!=1024 or frozen['new_bytes']!=combined['new_bytes'] or frozen['source_only'] is not True or frozen['target_model_loaded'] is not False or frozen['training_performed'] is not False
 or frozen['dev_continuation_or_target_forward_performed'] is not False or frozen['recipient_forward_performed'] is not False or not finite(frozen['frozen_unix']) or frozen['frozen_unix']<=0): raise RuntimeError('capture freeze changed')
inventory=read(run/'tensor-inventory.json'); flags(inventory,'tensor inventory')
if (inventory['schema']!='qwen-granite-matched-fresh-coverage-source-tensor-inventory/v1' or inventory['records']!=[{'case_id':row['case_id'],'file':row['file']} for row in new]
 or inventory['files']!=1024 or inventory['bytes']!=sum(row['file']['bytes'] for row in new) or inventory['new_content_hashes_computed_once_at_finalization'] is not True
 or inventory['historical_content_rehashed'] is not False or inventory['bytes']!=combined['new_bytes'] or result['new_bytes']!=inventory['bytes']
 or inventory['bytes']>config['tensor_budget']['source_serialized_bytes_maximum']): raise RuntimeError('tensor inventory changed')
before=read(run/'parameter-before.json'); after=read(run/'parameter-after.json'); manifest(before,'model before'); manifest(after,'model after')
if before!=after: raise RuntimeError('source model changed')
cleanup=read(run/'source-cleanup.json')
if set(cleanup)!={'allocated_bytes','reserved_bytes','strict_zero'} or cleanup.get('strict_zero') is not True or cleanup.get('allocated_bytes')!=0 or cleanup.get('reserved_bytes')!=0: raise RuntimeError('strict cleanup changed')
controls=read(run/'runtime-controls.json'); flags(controls,'runtime controls')
exact(controls,{'schema','seed','cuda_seeded','cublas_workspace_config','cuda_visible_devices','deterministic_algorithms','matmul_allow_tf32','cudnn_allow_tf32','allocator_limit_bytes','device_total_memory',*FLAGS},'runtime controls')
if (controls['schema']!='qwen-granite-matched-fresh-coverage-source-runtime-controls/v1' or controls['seed']!=2026100222 or controls['cuda_seeded'] is not True
 or controls['cublas_workspace_config']!=':4096:8' or controls['cuda_visible_devices']!=config['cuda']['gpu_uuid'] or controls['deterministic_algorithms'] is not True
 or controls['matmul_allow_tf32'] is not False or controls['cudnn_allow_tf32'] is not False or controls['allocator_limit_bytes']!=config['cuda']['allocator_limit_bytes']
 or type(controls['device_total_memory']) is not int or controls['device_total_memory']<=config['cuda']['allocator_limit_bytes']): raise RuntimeError('runtime controls changed')
cuda=config['cuda']; admission=read(run/'admission.json')
exact(admission,{'schema','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix'},'admission')
owners={row['pid'] for row in admission['processes']}
if (set(admission['gpu'])!={'uuid','free_bytes','total_bytes'} or set(admission['host_memory'])!={'available_bytes','process_rss_bytes'}
 or any(set(row)!={'pid','used_bytes'} or type(row['pid']) is not int or row['pid']<=0 or not nonnegative_integer(row['used_bytes']) for row in admission['processes'])
 or admission['schema']!='qwen-granite-matched-fresh-coverage-source-capture-admission/v1' or owners!=set()
 or any(not nonnegative_integer(value) for value in (admission['own_bytes'],admission['free_disk_bytes'],admission['gpu']['free_bytes'],admission['gpu']['total_bytes'],admission['host_memory']['available_bytes'],admission['host_memory']['process_rss_bytes']))
 or admission['gpu']['free_bytes']>admission['gpu']['total_bytes']
 or admission['own_bytes']!=sum(row['used_bytes'] for row in admission['processes'] if row['pid']==launch['pid']) or admission['gpu']['uuid']!=cuda['gpu_uuid']
 or admission['gpu']['free_bytes']<cuda['minimum_free_bytes'] or admission['host_memory']['available_bytes']<cuda['minimum_host_available_bytes']
 or admission['host_memory']['process_rss_bytes']>cuda['process_rss_ceiling_bytes'] or admission['free_disk_bytes']<cuda['disk_reserve_bytes']
 or not finite(admission['unix']) or not runrow['started_unix']<=admission['unix']<=work['completed_unix']): raise RuntimeError('admission changed')
storage=read(run/'storage-admission.json'); flags(storage,'storage admission')
exact(storage,{'schema','source_serialized_bytes_maximum','study_serialized_bytes_maximum','minimum_free_bytes','reserve_bytes','free_bytes','passed',*FLAGS},'storage admission')
if (storage['schema']!='qwen-granite-matched-fresh-coverage-source-capture-storage-admission/v1' or storage['source_serialized_bytes_maximum']!=config['tensor_budget']['source_serialized_bytes_maximum'] or storage['study_serialized_bytes_maximum']!=config['tensor_budget']['study_serialized_bytes_maximum'] or storage['minimum_free_bytes']!=config['tensor_budget']['minimum_free_bytes']
 or storage['reserve_bytes']!=config['tensor_budget']['disk_reserve_bytes'] or storage['free_bytes']<storage['minimum_free_bytes'] or storage['passed'] is not True): raise RuntimeError('storage admission changed')
resources=lines(run/'resources.jsonl'); expected=['source-model-loaded',*[f'source-{value}-before-write' for value in range(1,1025)],'source-captures-frozen']
if [row.get('stage') for row in resources]!=expected: raise RuntimeError('resource stages changed')
resource_times=[]
for row in resources:
 exact(row,{'stage','gpu','host_memory','processes','own_bytes','free_disk_bytes','unix','allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes'},'resource row')
 processes=row['processes']; process_ids=[item.get('pid') for item in processes]
 if (set(row['gpu'])!={'uuid','free_bytes','total_bytes'} or set(row['host_memory'])!={'available_bytes','process_rss_bytes'}
  or any(set(item)!={'pid','used_bytes'} or type(item['pid']) is not int or item['pid']<=0 or not nonnegative_integer(item['used_bytes']) for item in processes)
  or len(process_ids)!=1 or len(set(process_ids))!=len(process_ids) or process_ids!=[launch['pid']]
  or any(not nonnegative_integer(value) for value in (row['own_bytes'],row['free_disk_bytes'],row['gpu']['free_bytes'],row['gpu']['total_bytes'],row['host_memory']['available_bytes'],row['host_memory']['process_rss_bytes'],row['allocated_bytes'],row['reserved_bytes'],row['peak_allocated_bytes'],row['peak_reserved_bytes']))
  or not finite(row['unix']) or not runrow['started_unix']<=row['unix']<=work['completed_unix']
  or row['gpu']['free_bytes']>row['gpu']['total_bytes'] or row['gpu']['total_bytes']!=admission['gpu']['total_bytes'] or row['own_bytes']>cuda['process_ceiling_bytes'] or row['host_memory']['process_rss_bytes']>cuda['process_rss_ceiling_bytes']
  or row['host_memory']['available_bytes']<cuda['minimum_host_available_bytes'] or row['free_disk_bytes']<cuda['disk_reserve_bytes'] or row['gpu']['uuid']!=cuda['gpu_uuid']
  or row['allocated_bytes']>cuda['allocator_limit_bytes'] or row['reserved_bytes']>cuda['allocator_limit_bytes'] or row['peak_allocated_bytes']>cuda['allocator_limit_bytes']
  or row['peak_reserved_bytes']>cuda['allocator_limit_bytes'] or row['allocated_bytes']>row['reserved_bytes'] or row['allocated_bytes']>row['peak_allocated_bytes'] or row['reserved_bytes']>row['peak_reserved_bytes'] or row['peak_allocated_bytes']>row['peak_reserved_bytes']
  or row['own_bytes']!=sum(item['used_bytes'] for item in processes if item['pid']==launch['pid'])): raise RuntimeError('resource cap changed')
 resource_times.append(row['unix'])
if resource_times!=sorted(resource_times): raise RuntimeError('resource chronology changed')
timings=read(run/'source/timings.json'); flags(timings,'timings')
exact(timings,{'schema','model_load_seconds','parameter_manifest_before_seconds','capture_seconds','parameter_manifest_after_seconds','total_seconds',*FLAGS},'timings')
if timings.get('schema')!='qwen-granite-matched-fresh-coverage-source-capture-timings/v1' or any(not finite(timings.get(key)) or timings[key]<=0 for key in ('model_load_seconds','capture_seconds','total_seconds')) or any(not finite(timings.get(key)) or timings[key]<0 for key in ('parameter_manifest_before_seconds','parameter_manifest_after_seconds')) or timings['total_seconds']<timings['model_load_seconds']+timings['capture_seconds']: raise RuntimeError('timings changed')
pids={launch['pid'],launch['monitor_pid']}
if len(pids)!=2 or any(pathlib.Path('/proc',str(pid)).exists() for pid in pids): raise RuntimeError('task still alive')
with pathlib.Path(config['lock']['path']).open('r') as lock:
 identity=os.fstat(lock.fileno())
 if (identity.st_dev,identity.st_ino)!=(config['lock']['device'],config['lock']['inode']): raise RuntimeError('lock changed')
 fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB); fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15)
gpu_owners={int(parts[1].strip()) for line in raw.splitlines() if line.strip() for parts in [line.split(',')] if parts[0].strip()==cuda['gpu_uuid']}
if gpu_owners!=set(): raise RuntimeError('GPU owner closure changed')
metadata={};metadata_bindings={}
for path in sorted(parent.rglob('*')):
 if path.is_symlink(): raise RuntimeError('symlink in output')
 if path.is_file() and path.suffix!='.pt':
  if path.suffix not in {'.json','.jsonl','.log'}: raise RuntimeError('unexpected output file')
  name=str(path.relative_to(parent)); raw=snapshot(path); metadata[name]=base64.b64encode(raw).decode('ascii'); metadata_bindings[name]={'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
expected_metadata={'dispatch.json','monitor-launch.json','monitor.log','launch.json','run.log','exit.json','run-v1/RUN.json','run-v1/admission.json','run-v1/storage-admission.json','run-v1/runtime-controls.json','run-v1/resources.jsonl','run-v1/parameter-before.json','run-v1/parameter-after.json','run-v1/source-cleanup.json','run-v1/tensor-inventory.json','run-v1/result.json','run-v1/WORK-COMPLETE.json','run-v1/source/new-captures.jsonl','run-v1/source/combined-manifest.json','run-v1/source/SOURCE-CAPTURES-FROZEN.json','run-v1/source/timings.json'}
if set(metadata)!=expected_metadata or sum(value['bytes'] for value in metadata_bindings.values())>256*1024*1024: raise RuntimeError('metadata inventory changed')
print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)
def observe(row):
 path=pathlib.Path(row['file']['path'])
 if path.is_symlink() or not path.is_file(): raise RuntimeError('new source tensor is not regular: '+str(path))
 if stat(path)!=row['stat_identity']: raise RuntimeError('new source tensor stat changed: '+str(path))
 value=bind(path)
 if value!=row['file']: raise RuntimeError('new source tensor changed: '+str(path))
 return value
executor=ThreadPoolExecutor(max_workers=4)
try:
 new_bindings=[]
 for value in executor.map(observe,new):
  new_bindings.append(value)
  if len(new_bindings)%64==0 or len(new_bindings)==1024:
   print(json.dumps({'phase':'new-tensor-hash-progress','verified_files':len(new_bindings),'total_files':1024}),file=sys.stderr,flush=True)
except BaseException:
 executor.shutdown(wait=False,cancel_futures=True)
 raise
else:
 executor.shutdown(wait=True,cancel_futures=True)
if sum(value['bytes'] for value in new_bindings)!=inventory['bytes']: raise RuntimeError('new tensor total changed')
print(json.dumps({'phase':'new-tensor-hashes-complete','files':1024}),file=sys.stderr,flush=True)
receipt={'schema':'qwen-granite-matched-fresh-coverage-source-capture-physical-closure/v1','verdict':'PASS_MATCHED_FRESH_COVERAGE_SOURCE_CAPTURE_PHYSICAL_CLOSURE','unix':time.time(),'config':bind(config_path),'result':bind(run/'result.json'),'work':bind(run/'WORK-COMPLETE.json'),'exit':bind(parent/'exit.json'),'installed':installed,'device_totals_contract_note':'torch_cuda_device_total_memory_and_nvidia_smi_physical_total_are_separate_stable_positive_observations','torch_device_total_memory_bytes':controls['device_total_memory'],'nvidia_total_memory_bytes':admission['gpu']['total_bytes'],'prehash_metadata_validated':True,'new_tensor_files_rehashed':1024,'new_tensor_bytes_rehashed':inventory['bytes'],'new_tensor_bindings':new_bindings,'producer_tensor_file_hashes':1024,'failed_collector_tensor_file_hashes':1024,'current_collector_tensor_file_hashes':1024,'total_collector_tensor_file_hashes':2048,'total_tensor_file_hash_observations':3072,'historical_tensor_files_statted':0,'historical_tensor_files_rehashed':0,'historical_tensor_files_transported':0,'task_pids_absent':sorted(pids),'original_lock_released':True,'external_owner_baseline':cuda['external_owner_baseline'],'strict_zero_cleanup':True,'contains_tensors':False,'files':metadata_bindings,**FLAGS}
signal.alarm(0)
print(json.dumps({'files':metadata,'closure':receipt},sort_keys=True))
"""


def _collect() -> None:
    destination = ROOT / "retrieved-capture-v1"
    receipt_path = ROOT / "capture-physical-closure-v1.json"
    error_path = ROOT / "capture-collector-transport-v2-error-v1.json"
    recovery_path = ROOT / "capture-collector-transport-v2-response.json"
    if destination.exists() or receipt_path.exists() or error_path.exists():
        raise FileExistsError("capture collection output already exists")
    lineage = validate_additive_lineage()
    manifest = json.loads(read_regular(ROOT / "upload-manifest-v1.json"))
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("upload manifest inventory changed")
    installed = {name: value["sha256"] for name, value in files.items()}
    if recovery_path.exists():
        raw_response = read_regular(recovery_path)
    else:
        try:
            response = operate.transport()._remote_python(
                "gh200",
                REMOTE_CHECK,
                [str(operate.REMOTE), json.dumps(installed)],
                timeout=3600,
            )
        except BaseException as error:
            failure = error

            def bounded(name: str) -> str | None:
                value = getattr(failure, name, None)
                if value is None:
                    return None
                if isinstance(value, bytes):
                    value = value.decode("utf8", errors="replace")
                return str(value)[-65536:]

            publish_exclusive_file(
                error_path,
                (
                    json.dumps(
                        {
                            "schema": "qwen-granite-matched-fresh-coverage-source-capture-collector-error/v1",
                            "error_type": type(failure).__name__,
                            "returncode": getattr(failure, "returncode", None),
                            "stdout_tail": bounded("stdout"),
                            "stderr_tail": bounded("stderr"),
                            "collector_sha256": lineage["collector"]["sha256"],
                            "original_collector": lineage["original_collector"],
                            "device_totals_amendment": lineage[
                                "device_totals_amendment"
                            ],
                            "device_total_mismatch_evidence": lineage[
                                "device_total_mismatch_evidence"
                            ],
                            **FLAGS,
                        },
                        indent=2,
                        sort_keys=True,
                        allow_nan=False,
                    )
                    + "\n"
                ).encode(),
            )
            raise RuntimeError(f"remote closure failed; see {error_path}") from None
        raw_response = response.stdout.encode()
        publish_exclusive_file(recovery_path, raw_response)
    decoded, receipt = decode_remote_payload(
        raw_response, installed, Path(str(operate.REMOTE))
    )
    receipt["collector_sha256"] = lineage["collector"]["sha256"]
    receipt["original_collector"] = lineage["original_collector"]
    receipt["device_totals_amendment"] = lineage["device_totals_amendment"]
    receipt["device_total_mismatch_evidence"] = lineage[
        "device_total_mismatch_evidence"
    ]
    receipt["failed_additive_collector"] = lineage["failed_additive_collector"]
    receipt["transport_recovery_amendment"] = lineage[
        "transport_recovery_amendment"
    ]
    receipt["local_decode_failure"] = lineage["local_decode_failure"]
    receipt["transport_response"] = raw_binding(recovery_path, raw_response)
    receipt_raw = (
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    destination_identity: tuple[int, int] | None = None
    receipt_published = False
    try:
        destination_identity = publish_metadata_tree(destination, decoded)
        publish_exclusive_file(receipt_path, receipt_raw)
        receipt_published = True
    except BaseException:
        if destination_identity is not None:
            rollback_published_tree(destination, destination_identity)
        if receipt_published:
            receipt_path.unlink()
        fsync_directory(ROOT)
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
            raise RuntimeError("capture collection is already active") from error
        _collect()
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


if __name__ == "__main__":
    main()
