"""One-shot, hash-bound evaluation staging and dispatch on the authorized GH200 host."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import time
from typing import Any, Callable, Iterable, Mapping, TypeVar

ROOT = Path(__file__).resolve().parent
HOST = "ubuntu@192.222.58.253"
REMOTE = "/home/ubuntu/model-mesh-20260926/qwen-granite-fresh-map-initialization-v1/fresh-dev-evaluation-manifest-repair-v1"
PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
PROJECTION_SHA256 = "e55062496a60f2da1a7cb61e6ea14df1b07d60d6b154d195d5c3b1ef0bb67d8a"
HOST_ADMISSION_BYTES = 70_170_189_394
HELPERS = sorted(
    [
        "resource_guard",
        "roster_runtime",
        "mesh_architectures",
        "mesh_rendering",
        "continuation_scoring",
        "mesh_adapter",
        "transfer_controls",
        "transfer_runtime",
        "selected_layer_training",
        "fit_probe",
        "exact_map_initializer",
    ]
)
PAYLOAD_NAMES = frozenset(
    [
        "historical_evaluation_config.json",
        "data.json",
        "data-acceptance.json",
        "capture-acceptance.json",
        "capture-result.json",
        "capture-physical-closure.json",
        "source-manifest.json",
        "training-acceptance.json",
        "training-result.json",
        "training-physical-closure.json",
        "fresh-normalized-depth-metadata.json",
        "fresh-direct-map-metadata.json",
        "accepted-target-model-manifest.json",
        "proposal.md",
        "proposal-review.json",
        "comparator.py",
        "exact_map_initializer.py",
        "evaluate_phase.py",
        "launch_evaluation.py",
        "collect_evaluation.py",
        "checkpoint-stat-identities.json",
        "protocol-gh200-v1.json",
        "operate_evaluation.py",
        "evaluation-code-review-v1.json",
    ]
)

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
RECEIPT_KEYS = {
    "schema",
    "stage",
    "started_unix",
    "finished_unix",
    "returncode",
    "stdout",
    "stderr",
    "config_sha256",
    "config",
    "bundle",
    "operator",
    "dispatch_review",
    "raw_stdout",
    "raw_stderr",
    "error_type",
    "error",
    *FLAGS,
}
T = TypeVar("T")


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def _binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


class Snapshots:
    def __init__(self) -> None:
        self._values: dict[Path, tuple[bytes, tuple[int, int, int, int]]] = {}

    def get(self, path: Path) -> tuple[bytes, dict[str, Any]]:
        if path not in self._values:
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            try:
                before = os.fstat(descriptor)
                if not stat.S_ISREG(before.st_mode):
                    raise ValueError("regular dispatch prerequisite required")
                chunks: list[bytes] = []
                while chunk := os.read(descriptor, 1 << 20):
                    chunks.append(chunk)
                after = os.fstat(descriptor)
            finally:
                os.close(descriptor)
            current = path.lstat()
            raw = b"".join(chunks)
            if (
                _identity(before) != _identity(after)
                or _identity(after) != _identity(current)
                or len(raw) != after.st_size
            ):
                raise ValueError("dispatch prerequisite changed during read")
            self._values[path] = raw, _identity(after)
        raw = self._values[path][0]
        return raw, _binding(raw, path)

    def revalidate(self) -> None:
        for path, (_, identity) in self._values.items():
            if _identity(path.lstat()) != identity:
                raise ValueError("dispatch prerequisite changed: " + str(path))


def binding(path: Path) -> dict[str, Any]:
    return Snapshots().get(path)[1]


def _object(raw: bytes, label: str) -> dict[str, Any]:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(label + " must be an object")
    return value


def _same(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and set(left) == set(right) == {"path", "bytes", "sha256"}
        and left == right
    )


def _same_content(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and type(left.get("bytes")) is int
        and left.get("bytes") == right.get("bytes")
        and isinstance(left.get("sha256"), str)
        and left.get("sha256") == right.get("sha256")
    )


def _false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError(label + " flags changed")


def require_projection(snapshots: Snapshots) -> dict[str, dict[str, Any]]:
    _, projection = snapshots.get(ROOT.parent / "resource-projection-final-v1.json")
    raw, review_binding = snapshots.get(
        ROOT.parent / "resource-projection-final-independent-review-v1.json"
    )
    review = _object(raw, "resource projection review")
    if (
        projection["sha256"] != PROJECTION_SHA256
        or set(review)
        != {"schema", "verdict", "approved", "reviewed_by", "projection", *FLAGS}
        or review.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-resource-projection-review/v1"
        or review.get("verdict")
        != "APPROVE_FIXED_FRESH_DEV_EVALUATION_RESOURCE_PROJECTION"
        or review.get("approved") is not True
        or review.get("reviewed_by") != "/root/local_probe_review"
        or not _same(review.get("projection"), projection)
        or any(review.get(k) is not v for k, v in FLAGS.items())
    ):
        raise ValueError("exact independently approved resource projection required")
    return {
        "resource_projection": projection,
        "resource_projection_review": review_binding,
    }


def remote(script: str, *args: str, timeout: int = 180):
    return subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            HOST,
            shlex.join([PYTHON, "-c", script, *args]),
        ],
        capture_output=True,
        text=False,
        timeout=timeout,
        check=True,
    )


class _Transport:
    def _remote_python(
        self, worker: str, script: str, args: list[str], timeout: int = 180
    ) -> subprocess.CompletedProcess[str]:
        if worker != "gh200":
            raise ValueError("only the reviewed GH200 worker is allowed")
        result = remote(script, *args, timeout=timeout)
        return subprocess.CompletedProcess(
            result.args,
            result.returncode,
            result.stdout.decode("utf-8"),
            result.stderr.decode("utf-8"),
        )


def transport() -> _Transport:
    """Return the exact remote-Python interface used by the collector."""
    return _Transport()


INSTALL = """import sys,pathlib,hashlib,json,tarfile
root=pathlib.Path(sys.argv[1]);ar=root/'code-config-data-v1.tar.gz';mf=root/'upload-manifest-v1.json'
assert hashlib.sha256(ar.read_bytes()).hexdigest()==sys.argv[2]
assert hashlib.sha256(mf.read_bytes()).hexdigest()==sys.argv[3]
m=json.loads(mf.read_text());dest=root/'code-v1';dest.mkdir(exist_ok=False)
assert m['contains_tensors'] is False and m['remote_directory']==str(dest)
with tarfile.open(ar,'r:gz') as t:
 members=t.getmembers();assert len(members)==len(m['files']) and {x.name for x in members}==set(m['files'])
 for x in members:
  assert x.isfile() and '/' not in x.name and x.name not in {'.','..'} and pathlib.Path(x.name).suffix in {'.py','.md','.json'}
  raw=t.extractfile(x).read();e=m['files'][x.name]
  assert len(raw)==e['bytes'] and hashlib.sha256(raw).hexdigest()==e['sha256'] and e['path']==str(dest/x.name)
  with (dest/x.name).open('xb') as f:f.write(raw)
 for n,e in m['files'].items():assert hashlib.sha256((dest/n).read_bytes()).hexdigest()==e['sha256']
print(json.dumps({'installed_files':len(m['files']),'archive_sha256':sys.argv[2],'manifest_sha256':sys.argv[3],'tensor_files':0}))
"""

CAPACITY = """import sys,pathlib,json,hashlib,fcntl,os,subprocess,shutil,time
raw=pathlib.Path(sys.argv[1]).read_bytes();assert hashlib.sha256(raw).hexdigest()==sys.argv[2];p=json.loads(raw)
lock=p['lock'];fd=os.open(lock['path'],os.O_RDONLY|os.O_NOFOLLOW)
try:
 s=os.fstat(fd);assert (s.st_dev,s.st_ino)==(lock['device'],lock['inode']);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free,memory.total','--format=csv,noheader,nounits'],text=True)
 owners=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
 assert not [x for x in owners.splitlines() if x.split(',')[0].strip()==p['cuda']['gpu_uuid']]
 free=int(next(x for x in gpu.splitlines() if x.split(',')[0].strip()==p['cuda']['gpu_uuid']).split(',')[1])*1024**2;assert free>=p['cuda']['minimum_free_bytes']
 mem={r.split(':')[0]:int(r.split()[1])*1024 for r in pathlib.Path('/proc/meminfo').read_text().splitlines()};assert mem['MemAvailable']>=70170189394
 disk=shutil.disk_usage(pathlib.Path(sys.argv[1]).parent).free;assert disk>=p['cuda']['disk_reserve_bytes']
 assert not pathlib.Path(p['output_root']).exists()
 print(json.dumps({'observed_unix':time.time(),'free_bytes':free,'host_available_bytes':mem['MemAvailable'],'disk_free_bytes':disk,'gpu_owners':owners,'lock_free':True,'lock':lock,'attempt_absent':True}))
finally:os.close(fd)
"""

STATUS = """import pathlib,json,subprocess,sys,time
root=pathlib.Path(sys.argv[1])/'attempt-v1';files={}
for n in ['dispatch.json','launch.json','exit.json','error.json','run-v1/FAILED.json','run-v1/WORK-COMPLETE.json']:
 p=root/n
 if p.exists():files[n]=json.loads(p.read_text())
pairs=('fresh_normalized_depth_endpoint_00960','fresh_evaluated_direct_primary_monotone_2ff7d727_endpoint_00960')
rows=sum([((root/'run-v1'/f'{label}-measurements.jsonl').read_text().splitlines() if (root/'run-v1'/f'{label}-measurements.jsonl').exists() else []) for label in pairs],[])
print(json.dumps({'observed_unix':time.time(),'files':files,'evaluations_complete':len(rows),'gpu_owners':subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)}))
"""

CHILD = """import os,subprocess,sys
timeout=float(sys.argv[1]);command=sys.argv[2:]
env={**os.environ,'HF_HUB_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1','TOKENIZERS_PARALLELISM':'false'}
try:r=subprocess.run(command,env=env,capture_output=True,text=False,timeout=timeout)
except subprocess.TimeoutExpired as error:
 sys.stdout.buffer.write(error.stdout or b'');sys.stderr.buffer.write(error.stderr or b'');raise SystemExit(124)
sys.stdout.buffer.write(r.stdout);sys.stderr.buffer.write(r.stderr);raise SystemExit(r.returncode)
"""


def _last_json(stdout: str, label: str) -> dict[str, Any]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError(label + " returned no JSON")
    return _object(lines[-1].encode(), label)


def _validate_dispatch_review(
    review: Mapping[str, Any], operator: Mapping[str, Any], tests: Mapping[str, Any]
) -> None:
    _false_flags(review, "dispatch review")
    files = review.get("files")
    if (
        set(review) != {"schema", "verdict", "approved", "reviewed_by", "files", *FLAGS}
        or review.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-operator-code-review/v1"
        or review.get("verdict") != "APPROVE_BOUND_FRESH_MAP_EVALUATION_OPERATOR"
        or review.get("approved") is not True
        or not isinstance(review.get("reviewed_by"), str)
        or not review.get("reviewed_by")
        or not isinstance(files, Mapping)
        or set(files) != {"operate_evaluation.py", "test_operate_evaluation.py"}
        or not _same(files.get("operate_evaluation.py"), operator)
        or not _same(files.get("test_operate_evaluation.py"), tests)
    ):
        raise ValueError("exact dispatch code review is absent")


def _validate_payload_review(review: Mapping[str, Any], snapshots: Snapshots) -> None:
    names = {
        "evaluate_phase.py",
        "launch_evaluation.py",
        "collect_evaluation.py",
        "comparator.py",
        "operate_evaluation.py",
    }
    _false_flags(review, "evaluation code review")
    files = review.get("files")
    if (
        set(review) != {"schema", "verdict", "approved", "reviewed_by", "files", *FLAGS}
        or review.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-code-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_PAIRED_FRESH_MAP_EVALUATION_CODE"
        or review.get("approved") is not True
        or not isinstance(review.get("reviewed_by"), str)
        or not review.get("reviewed_by")
        or not isinstance(files, Mapping)
        or set(files) != names
        or any(
            not _same(
                files[name],
                snapshots.get(
                    ROOT
                    / (
                        {
                            "comparator.py": "compare_fresh_map.py",
                            "launch_evaluation.py": "bounded_launcher.py",
                        }.get(name, name)
                    )
                )[1],
            )
            for name in names
        )
    ):
        raise ValueError("exact evaluation payload code review is absent")


def _validate_bundle(
    bundle: Mapping[str, Any],
    config_binding: Mapping[str, Any],
    manifest_binding: Mapping[str, Any],
    archive_binding: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> None:
    _false_flags(bundle, "bundle")
    files = manifest.get("files")
    expected = PAYLOAD_NAMES
    if (
        set(bundle)
        != {
            "config",
            "manifest",
            "archive",
            "files",
            "new_tensor_files",
            "new_tensor_bytes",
            *FLAGS,
        }
        or not _same(bundle.get("config"), config_binding)
        or not _same(bundle.get("manifest"), manifest_binding)
        or not _same(bundle.get("archive"), archive_binding)
        or bundle.get("files") != 24
        or bundle.get("new_tensor_files") != 0
        or bundle.get("new_tensor_bytes") != 0
        or set(manifest)
        != {
            "schema",
            "remote_directory",
            "contains_tensors",
            "files",
            *FLAGS,
        }
        or manifest.get("schema") != "selected-layer-upload/v1"
        or manifest.get("remote_directory") != REMOTE + "/code-v1"
        or manifest.get("contains_tensors") is not False
        or any(manifest.get(key) is not value for key, value in FLAGS.items())
        or not isinstance(files, Mapping)
        or set(files) != expected
    ):
        raise ValueError("exact metadata-only evaluation bundle changed")
    for name, record in files.items():
        if (
            not isinstance(record, Mapping)
            or set(record) != {"path", "bytes", "sha256"}
            or record.get("path") != REMOTE + "/code-v1/" + name
            or type(record.get("bytes")) is not int
            or record["bytes"] <= 0
            or not isinstance(record.get("sha256"), str)
            or len(record["sha256"]) != 64
            or Path(name).suffix not in {".py", ".json", ".md"}
        ):
            raise ValueError("upload member binding changed: " + name)


def _validate_receipt_common(
    value: Mapping[str, Any],
    stage: str,
    config_sha: str,
    bindings: Mapping[str, Mapping[str, Any]],
) -> None:
    _false_flags(value, stage + " receipt")
    if (
        set(value) != RECEIPT_KEYS
        or value.get("schema")
        != f"qwen-granite-fresh-map-initialization-fresh-dev-evaluation-{stage}-observation/v1"
        or value.get("stage") != stage
        or value.get("returncode") != 0
        or value.get("error_type") is not None
        or value.get("error") is not None
        or value.get("config_sha256") != config_sha
        or not _same(value.get("config"), bindings["config"])
        or not _same(value.get("bundle"), bindings["bundle"])
        or not _same(value.get("operator"), bindings["operator"])
        or not _same(value.get("dispatch_review"), bindings["dispatch_review"])
        or not _same(value.get("raw_stdout"), bindings["raw_stdout"])
        or not _same(value.get("raw_stderr"), bindings["raw_stderr"])
        or type(value.get("started_unix")) not in {int, float}
        or type(value.get("finished_unix")) not in {int, float}
        or value["finished_unix"] < value["started_unix"]
        or not isinstance(value.get("stdout"), str)
        or not isinstance(value.get("stderr"), str)
    ):
        raise ValueError("invalid successful stage: " + stage)


def require_run_prerequisites(
    config: Mapping[str, Any],
    config_sha: str,
    snapshots: Snapshots,
    bindings: Mapping[str, Mapping[str, Any]],
) -> None:
    acceptance_raw, acceptance_binding = snapshots.get(
        ROOT / "upload-v1/training-acceptance.json"
    )
    acceptance = _object(acceptance_raw, "training acceptance")
    _false_flags(acceptance, "training acceptance")
    if (
        acceptance.get("schema")
        != "qwen-granite-fresh-map-initialization-paired-training-independent-acceptance/v1"
        or acceptance.get("verdict")
        != "ACCEPT_VALID_FRESH_MAP_INITIALIZATION_PAIRED_TRAINING"
        or acceptance.get("approved") is not True
        or not isinstance(
            acceptance.get("reviewed_by", acceptance.get("reviewer")), str
        )
        or not acceptance.get("reviewed_by", acceptance.get("reviewer"))
        or not _same_content(config.get("training_acceptance"), acceptance_binding)
    ):
        raise ValueError("accepted direct-map training prerequisite changed")
    receipts = {
        stage: _object(snapshots.get(ROOT / f"root-{stage}-v1.json")[0], stage)
        for stage in ("upload", "validate", "capacity")
    }
    for stage, value in receipts.items():
        stdout_raw, stdout_binding = snapshots.get(
            ROOT / f"root-{stage}-v1.json.raw.stdout"
        )
        stderr_raw, stderr_binding = snapshots.get(
            ROOT / f"root-{stage}-v1.json.raw.stderr"
        )
        stage_bindings = {
            **bindings,
            "raw_stdout": stdout_binding,
            "raw_stderr": stderr_binding,
        }
        _validate_receipt_common(value, stage, config_sha, stage_bindings)
        if value["stdout"] != _text(stdout_raw) or value["stderr"] != _text(stderr_raw):
            raise ValueError("stage raw output binding changed: " + stage)
    bundle = _object(snapshots.get(ROOT / "bundle-receipt-v1.json")[0], "bundle")
    installed = _last_json(receipts["upload"]["stdout"], "upload")
    if installed != {
        "installed_files": 24,
        "archive_sha256": bundle["archive"]["sha256"],
        "manifest_sha256": bundle["manifest"]["sha256"],
        "tensor_files": 0,
    }:
        raise ValueError("upload installation evidence changed")
    cpu = _last_json(receipts["validate"]["stdout"], "CPU validation")
    _false_flags(cpu, "CPU validation")
    if (
        cpu.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-cpu-validation/v1"
        or cpu.get("config_sha256") != config_sha
        or cpu.get("cpu_validation_passed") is not True
        or cpu.get("evaluation_cases_verified") != 64
        or cpu.get("source_files_statted") != 64
        or cpu.get("checkpoint_files_statted") != 2
        or cpu.get("tensor_values_loaded") != 0
        or cpu.get("imported_helpers") != HELPERS
        or cpu.get("torch_imported") is not True
        or cpu.get("cuda_initialized") is not False
    ):
        raise ValueError("CPU validation evidence changed")
    observed = _last_json(receipts["capacity"]["stdout"], "capacity")
    cuda, lock = config["cuda"], config["lock"]
    owner_lines = [
        line
        for line in str(observed.get("gpu_owners", "")).splitlines()
        if line.strip()
    ]
    if (
        type(observed.get("observed_unix")) not in {int, float}
        or not 0 <= time.time() - observed["observed_unix"] <= 180
        or observed.get("free_bytes", -1) < cuda["minimum_free_bytes"]
        or observed.get("host_available_bytes", -1) < HOST_ADMISSION_BYTES
        or observed.get("disk_free_bytes", -1) < cuda["disk_reserve_bytes"]
        or any(line.split(",")[0].strip() == cuda["gpu_uuid"] for line in owner_lines)
        or observed.get("lock_free") is not True
        or observed.get("lock") != lock
        or observed.get("attempt_absent") is not True
    ):
        raise ValueError("fresh capacity observation changed")
    readiness = _object(snapshots.get(ROOT / "root-readiness-v1.json")[0], "readiness")
    _false_flags(readiness, "readiness")
    stages = readiness.get("stages")
    if (
        set(readiness)
        != {
            "schema",
            "verdict",
            "approved",
            "config",
            "bundle",
            "operator",
            "dispatch_review",
            "training_acceptance",
            "resource_projection",
            "resource_projection_review",
            "stages",
            *FLAGS,
        }
        or readiness.get("schema")
        != "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-root-readiness/v1"
        or readiness.get("verdict") != "APPROVE_FRESH_MAP_EVALUATION_GPU_DISPATCH"
        or readiness.get("approved") is not True
        or not _same(readiness.get("config"), bindings["config"])
        or not _same(readiness.get("bundle"), bindings["bundle"])
        or not _same(readiness.get("operator"), bindings["operator"])
        or not _same(readiness.get("dispatch_review"), bindings["dispatch_review"])
        or not _same(readiness.get("training_acceptance"), acceptance_binding)
        or any(
            not _same(readiness.get(key), bindings[key])
            for key in ("resource_projection", "resource_projection_review")
        )
        or not isinstance(stages, Mapping)
        or set(stages) != {"upload", "validate", "capacity"}
        or any(
            not _same(stages[name], snapshots.get(ROOT / f"root-{name}-v1.json")[1])
            for name in stages
        )
    ):
        raise ValueError("exact root readiness is absent")


def _text(value: Any) -> str:
    if value is None:
        return ""
    return (
        value.decode("utf-8", errors="replace")
        if isinstance(value, bytes)
        else str(value)
    )


def _write_all(descriptor: int, raw: bytes) -> None:
    offset = 0
    while offset < len(raw):
        written = os.write(descriptor, raw[offset:])
        if written <= 0:
            raise OSError("short observation write")
        offset += written


def _publish(path: Path, value: Mapping[str, Any]) -> None:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    descriptor = os.open(
        path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644
    )
    try:
        _write_all(descriptor, raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _publish_raw(path: Path, raw: bytes) -> dict[str, Any]:
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o644,
    )
    try:
        _write_all(descriptor, raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return _binding(raw, path)


def _act(snapshots: Snapshots, action: Callable[[], T]) -> T:
    snapshots.revalidate()
    return action()


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=("upload", "validate", "capacity", "run", "status")
    )
    parser.add_argument("--observation", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    output = args.observation or ROOT / f"root-{args.stage}-v1.json"
    if output.exists():
        raise FileExistsError(output)
    snapshots = Snapshots()
    projection_bindings = require_projection(snapshots)
    _, operator_binding = snapshots.get(Path(__file__))
    _, tests_binding = snapshots.get(ROOT / "test_operate_evaluation.py")
    review_raw, review_binding = snapshots.get(ROOT / "dispatch-code-review-v1.json")
    _validate_dispatch_review(
        _object(review_raw, "dispatch review"), operator_binding, tests_binding
    )
    config_raw, config_binding = snapshots.get(ROOT / "protocol-gh200-v1.json")
    config = _object(config_raw, "protocol")
    config_sha = config_binding["sha256"]
    bundle_raw, bundle_binding = snapshots.get(ROOT / "bundle-receipt-v1.json")
    bundle = _object(bundle_raw, "bundle")
    manifest_raw, manifest_binding = snapshots.get(ROOT / "upload-manifest-v1.json")
    _, archive_binding = snapshots.get(ROOT / "code-config-data-v1.tar.gz")
    _validate_bundle(
        bundle,
        config_binding,
        manifest_binding,
        archive_binding,
        _object(manifest_raw, "upload manifest"),
    )
    payload_review_raw, _ = snapshots.get(
        ROOT / "upload-v1/evaluation-code-review-v1.json"
    )
    _validate_payload_review(
        _object(payload_review_raw, "evaluation code review"), snapshots
    )
    bindings = {
        **projection_bindings,
        "config": config_binding,
        "bundle": bundle_binding,
        "operator": operator_binding,
        "dispatch_review": review_binding,
    }
    started = time.time()
    if args.stage == "run":
        require_run_prerequisites(config, config_sha, snapshots, bindings)
    result: subprocess.CompletedProcess[bytes] | None = None
    error: BaseException | None = None
    try:
        if args.stage == "upload":
            _act(
                snapshots,
                lambda: remote(
                    "import pathlib,sys;pathlib.Path(sys.argv[1]).mkdir(parents=True,exist_ok=False)",
                    REMOTE,
                ),
            )
            _act(
                snapshots,
                lambda: subprocess.run(
                    [
                        "scp",
                        "-q",
                        str(ROOT / "code-config-data-v1.tar.gz"),
                        str(ROOT / "upload-manifest-v1.json"),
                        HOST + ":" + REMOTE + "/",
                    ],
                    capture_output=True,
                    text=False,
                    timeout=180,
                    check=True,
                ),
            )
            result = _act(
                snapshots,
                lambda: remote(
                    INSTALL,
                    REMOTE,
                    bundle["archive"]["sha256"],
                    bundle["manifest"]["sha256"],
                ),
            )
        elif args.stage == "capacity":
            result = _act(
                snapshots,
                lambda: remote(
                    CAPACITY, REMOTE + "/code-v1/protocol-gh200-v1.json", config_sha
                ),
            )
        elif args.stage == "status":
            result = _act(snapshots, lambda: remote(STATUS, REMOTE))
        else:
            driver = (
                "evaluate_phase.py"
                if args.stage == "validate"
                else "launch_evaluation.py"
            )
            command = [
                PYTHON,
                REMOTE + "/code-v1/" + driver,
                "--config",
                REMOTE + "/code-v1/protocol-gh200-v1.json",
                "--config-sha256",
                config_sha,
            ]
            if args.stage == "validate":
                command += [
                    "--output",
                    REMOTE + "/attempt-v1/run-v1",
                    "--validate-only",
                ]
            result = _act(
                snapshots,
                lambda: remote(
                    CHILD,
                    "120",
                    *command,
                ),
            )
    except BaseException as caught:
        error = caught
    stdout_raw = result.stdout if result is not None else getattr(error, "stdout", b"")
    stderr_raw = result.stderr if result is not None else getattr(error, "stderr", b"")
    if isinstance(stdout_raw, str):
        stdout_raw = stdout_raw.encode()
    if isinstance(stderr_raw, str):
        stderr_raw = stderr_raw.encode()
    raw_stdout_binding = _publish_raw(
        output.with_name(output.name + ".raw.stdout"), stdout_raw
    )
    raw_stderr_binding = _publish_raw(
        output.with_name(output.name + ".raw.stderr"), stderr_raw
    )
    receipt = {
        "schema": f"qwen-granite-fresh-map-initialization-fresh-dev-evaluation-{args.stage}-observation/v1",
        "stage": args.stage,
        "started_unix": started,
        "finished_unix": time.time(),
        "returncode": result.returncode
        if result is not None
        else getattr(error, "returncode", -1),
        "stdout": _text(stdout_raw),
        "stderr": _text(stderr_raw),
        "config_sha256": config_sha,
        "config": config_binding,
        "bundle": bundle_binding,
        "operator": operator_binding,
        "dispatch_review": review_binding,
        "raw_stdout": raw_stdout_binding,
        "raw_stderr": raw_stderr_binding,
        "error_type": type(error).__name__ if error is not None else None,
        "error": str(error) if error is not None else None,
        **FLAGS,
    }
    snapshots.revalidate()
    _publish(output, receipt)
    if error is not None:
        raise error
    print(json.dumps({"receipt": str(output), **receipt}))


if __name__ == "__main__":
    main(sys.argv[1:])
