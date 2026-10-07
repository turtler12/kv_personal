"""Metadata-only staging and single bounded dispatch for the fixed FiLM diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parent
HOST = "ubuntu@192.222.58.253"
REMOTE = "/home/ubuntu/model-mesh-20260926/qwen-granite-fresh-map-initialization-v1/film-block-bypass-train-v1"
PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"


def module(name: str):
    path = ROOT / (name + ".py")
    spec = importlib.util.spec_from_file_location("film_operator_" + name, path)
    assert spec and spec.loader
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def write_json(path: Path, value: Any) -> None:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    write_atomic(path, raw)


def write_atomic(path: Path, raw: bytes) -> None:
    temporary = None
    published_identity = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        published_identity = (temporary.stat().st_dev, temporary.stat().st_ino)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except BaseException:
        if published_identity is not None and path.exists():
            value = path.lstat()
            if (value.st_dev, value.st_ino) == published_identity:
                path.unlink()
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def check_review() -> dict[str, Any]:
    builder = module("build_film_bundle")
    review = json.loads(
        builder.read_metadata(ROOT / "runtime-independent-review-v1.json")
    )
    if (
        set(review)
        != {
            "schema",
            "approved",
            "verdict",
            "reviewed_by",
            "code",
            "scope",
            *builder.FLAGS,
        }
        or review.get("schema")
        != "qwen-granite-film-block-bypass-train-runtime-review/v1"
        or review.get("verdict") != "APPROVE"
        or review.get("approved") is not True
        or review.get("reviewed_by") != "/root/local_probe_review"
        or any(review.get(key) is not value for key, value in builder.FLAGS.items())
    ):
        raise ValueError("Independent runtime approval required")
    expected = {
        "diagnose_film.py",
        "compare_film.py",
        "collect_film.py",
        "bounded_launcher.py",
        "build_film_bundle.py",
        "operate_film.py",
    }
    if set(review.get("code", {})) != expected:
        raise ValueError("Exact runtime review inventory required")
    for name in expected:
        if not builder.same(review["code"][name], builder.read_metadata(ROOT / name)):
            raise ValueError("Runtime changed after independent review: " + name)
    return review


def freeze() -> dict[str, Any]:
    check_review()
    builder = module("build_film_bundle")
    built = builder.build_payload(builder.snapshot_sources())
    files = built["files"]
    manifest = {
        name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        for name, raw in sorted(files.items())
    }
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, raw in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            info.mode = 0o600
            archive.addfile(info, io.BytesIO(raw))
    raw_archive = buffer.getvalue()
    bundle = {
        "schema": "qwen-granite-film-block-bypass-train-bundle/v1",
        "config": built["config_binding"],
        "archive": builder.binding(raw_archive, ROOT / "payload-v1.tar"),
        "files": manifest,
        "tensor_files": 0,
    }
    archive_path = ROOT / "payload-v1.tar"
    if os.path.lexists(archive_path) or os.path.lexists(ROOT / "bundle-v1.json"):
        raise FileExistsError("Frozen payload already exists")
    write_atomic(archive_path, raw_archive)
    identity = archive_path.lstat()
    try:
        write_json(ROOT / "bundle-v1.json", bundle)
    except BaseException:
        current = archive_path.lstat()
        if (current.st_dev, current.st_ino) == (identity.st_dev, identity.st_ino):
            archive_path.unlink()
        raise
    return bundle


def bundle() -> dict[str, Any]:
    check_review()
    builder = module("build_film_bundle")
    value = json.loads(builder.read_metadata(ROOT / "bundle-v1.json"))
    rebuilt = builder.build_payload(builder.snapshot_sources())
    expected_files = {
        name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        for name, raw in rebuilt["files"].items()
    }
    if (
        value.get("config") != rebuilt["config_binding"]
        or value.get("files") != expected_files
    ):
        raise ValueError(
            "Frozen payload differs from accepted inputs and reviewed code"
        )
    if value.get("tensor_files") != 0:
        raise ValueError("Tensor payload forbidden")
    raw = (ROOT / "payload-v1.tar").read_bytes()
    if not builder.same(value.get("archive"), raw):
        raise ValueError("Frozen archive changed")
    for name, record in value["files"].items():
        if Path(name).name != name or Path(name).suffix not in {".py", ".json", ".md"}:
            raise ValueError("Code and metadata inventory changed")
        if not builder.same(record, rebuilt["files"][name]):
            raise ValueError("Frozen payload member changed: " + name)
    return value


def remote(script: str, *args: str, timeout: int = 180) -> bytes:
    result = subprocess.run(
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
        timeout=timeout,
        check=False,
    )
    if result.returncode:
        stamp = str(time.time_ns())
        (ROOT / ("failed-remote-" + stamp + ".stdout")).write_bytes(result.stdout)
        (ROOT / ("failed-remote-" + stamp + ".stderr")).write_bytes(result.stderr)
        raise RuntimeError(
            result.stderr.decode(errors="replace")
            + result.stdout.decode(errors="replace")
        )
    return result.stdout


PUBLISH = r"""
import ctypes,hashlib,io,json,os,shutil,stat,sys,tarfile,tempfile
from pathlib import Path
root=Path(sys.argv[1]); expected=json.loads(sys.argv[2]); p=root/'payload-v1.tar'
fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
try:
 before=os.fstat(fd)
 with os.fdopen(fd,'rb',closefd=False) as stream: raw=stream.read()
 after=os.fstat(fd)
 identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
 assert stat.S_ISREG(before.st_mode) and identity(before)==identity(after)==identity(p.lstat())
finally: os.close(fd)
assert len(raw)==expected['archive']['bytes'] and hashlib.sha256(raw).hexdigest()==expected['archive']['sha256']
files={}
with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
 members=archive.getmembers(); assert len(members)==len(expected['files'])
 assert set(m.name for m in members)==set(expected['files'])
 for m in members:
  assert m.isfile() and Path(m.name).name==m.name and Path(m.name).suffix in {'.py','.json','.md'}
  data=archive.extractfile(m).read(); entry=expected['files'][m.name]
  assert len(data)==m.size==entry['bytes'] and hashlib.sha256(data).hexdigest()==entry['sha256']
  files[m.name]=data
code=root/'code-v1';stage=Path(tempfile.mkdtemp(prefix='.code-',dir=root));identity=stage.stat();published=False
try:
 for name,data in files.items():
  with (stage/name).open('xb') as stream:
   stream.write(data);stream.flush();os.fsync(stream.fileno())
 directory=os.open(stage,os.O_RDONLY)
 try:os.fsync(directory)
 finally:os.close(directory)
 # Linux renameat2 publishes the completed tree atomically without replacing a peer.
 libc=ctypes.CDLL(None,use_errno=True)
 if sys.platform=='linux':
  rename=libc.renameat2;rename.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
  status=rename(-100,os.fsencode(stage),-100,os.fsencode(code),1)
 elif sys.platform=='darwin':
  rename=libc.renamex_np;rename.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.c_uint]
  status=rename(os.fsencode(stage),os.fsencode(code),4)
 else:raise RuntimeError('Unsupported atomic directory publication host')
 if status:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
 published=True
 directory=os.open(root,os.O_RDONLY)
 try:os.fsync(directory)
 finally:os.close(directory)
except BaseException:
 if published and code.exists():
  current=code.lstat()
  if (current.st_dev,current.st_ino)==(identity.st_dev,identity.st_ino):shutil.rmtree(code)
 raise
finally:
 if stage.exists():shutil.rmtree(stage)
print(json.dumps({'files':len(files),'tensor_files':0,'archive_sha256':expected['archive']['sha256']}))
"""

VERIFY_AND_ACTION = r"""
import fcntl,hashlib,json,os,stat,subprocess,sys,time,types
from pathlib import Path
root=Path(sys.argv[1]); expected=json.loads(sys.argv[2]); action=sys.argv[3]; code=root/'code-v1'
def read(name):
 p=code/name; fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
 try:
  a=os.fstat(fd)
  with os.fdopen(fd,'rb',closefd=False) as stream: raw=stream.read()
  b=os.fstat(fd); c=p.lstat()
  identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
  assert stat.S_ISREG(a.st_mode) and identity(a)==identity(b)==identity(c)
 finally: os.close(fd)
 entry=expected['files'][name]
 assert len(raw)==entry['bytes'] and hashlib.sha256(raw).hexdigest()==entry['sha256']
 return raw
for name in expected['files']: read(name)
config=json.loads(read('protocol-gh200-v1.json')); sha=expected['config']['sha256']
def capacity():
 ref=types.ModuleType('bound_film_reference');ref.__file__=str(code/'reference_evaluator.py')
 exec(compile(read('reference_evaluator.py'),ref.__file__,'exec'),ref.__dict__)
 observation=ref.resource_snapshot(config,admission=True)
 selection=json.loads(read('stage1-selection.json'))
 maximum=max(r['file']['bytes'] for r in selection['measurement']['records'])
 required=config['cuda']['minimum_host_available_bytes']+config['tensor_budget']['native_reference_cpu_bytes_maximum']+2*maximum+32768
 assert observation['host_memory']['available_bytes']>=required
 lock=os.open(config['lock']['path'],os.O_RDONLY|os.O_NOFOLLOW)
 try:
  s=os.fstat(lock);assert (s.st_dev,s.st_ino)==(config['lock']['device'],config['lock']['inode'])
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock,fcntl.LOCK_UN)
 finally:os.close(lock)
 assert not Path(config['output_root']).exists()
 return {**observation,'required_host_bytes':required,'lock_free':True,'original_lock_identity':config['lock']}
if action=='capacity': print(json.dumps(capacity(),sort_keys=True))
else:
 name='diagnose_film.py' if action=='validate' else 'bounded_launcher.py'
 if action=='run': capacity()
 argv=[sys.executable,str(code/name),'--config',str(code/'protocol-gh200-v1.json'),'--config-sha256',sha]
 if action=='validate':argv.append('--validate-only')
 result=subprocess.run(argv,capture_output=True,timeout=150,check=False)
 sys.stdout.buffer.write(result.stdout);sys.stderr.buffer.write(result.stderr);sys.exit(result.returncode)
"""


def validate_run_prerequisites(value: dict[str, Any]) -> None:
    builder = module("build_film_bundle")
    built = builder.build_payload(builder.snapshot_sources())
    validated = json.loads(builder.read_metadata(ROOT / "validate-response-v1.json"))
    raw_validated = json.loads(
        builder.read_metadata(ROOT / "validate-raw-response-v1.json")
    )
    expected = {
        "schema": "qwen-granite-film-block-bypass-train-cpu-validation/v1",
        "config_sha256": value["config"]["sha256"],
        "cpu_validation_passed": True,
        "cases": 32,
        "buckets": {"approximately-256": 16, "approximately-512": 16},
        "conditions": ["LEARNED_FILM_BLOCK", "FILM_BLOCK_BYPASS"],
        "forwards": 416,
        "resource_rows": 102,
        "historical_tensor_files_statted": 33,
        "tensor_values_loaded": 0,
        "historical_tensor_files_hashed": 0,
        "gpu_started": False,
        "imported_helpers": sorted(built["config"]["helpers"]),
        "torch_imported": True,
        "cuda_initialized": False,
        **builder.FLAGS,
    }
    if builder.encode(validated) != builder.encode(expected) or builder.encode(
        raw_validated
    ) != builder.encode(expected):
        raise ValueError("Exact actual CPU preflight receipt required")
    capacity = json.loads(builder.read_metadata(ROOT / "capacity-response-v1.json"))
    raw_capacity = json.loads(
        builder.read_metadata(ROOT / "capacity-raw-response-v1.json")
    )
    if capacity != raw_capacity or not 0 <= time.time() - capacity["unix"] <= 120:
        raise ValueError("Fresh actual capacity evidence required")


def action(stage: str) -> dict[str, Any]:
    value = bundle()
    if stage == "run":
        validate_run_prerequisites(value)
    # Validate local prerequisites before consuming the one-shot dispatch claim.
    write_json(
        ROOT / (stage + "-once.claim.json"),
        {"stage": stage, "unix": time.time(), "config": value["config"]},
    )
    if stage == "upload":
        remote(
            "from pathlib import Path;import sys;Path(sys.argv[1]).mkdir(parents=True,exist_ok=False)",
            REMOTE,
        )
        subprocess.run(
            [
                "scp",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                str(ROOT / "payload-v1.tar"),
                HOST + ":" + REMOTE + "/payload-v1.tar",
            ],
            timeout=180,
            check=True,
        )
        raw = remote(PUBLISH, REMOTE, json.dumps(value), timeout=180)
    else:
        raw = remote(VERIFY_AND_ACTION, REMOTE, json.dumps(value), stage, timeout=180)
    with (ROOT / (stage + "-raw-response-v1.json")).open("xb") as stream:
        stream.write(raw)
    response = json.loads(raw)
    write_json(ROOT / (stage + "-response-v1.json"), response)
    return response


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=("freeze", "upload", "validate", "capacity", "run")
    )
    args = parser.parse_args()
    print(
        json.dumps(
            freeze() if args.stage == "freeze" else action(args.stage), sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
