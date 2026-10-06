"""Run the reviewed collector once, or recover solely from its cached response."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
from typing import Any

ROOT = Path(__file__).resolve().parent
REVIEW_FILENAME = "training-code-review-v2.json"
HISTORICAL_UPLOAD = (
    ROOT.parents[1] / "qwen-granite-cache-supervision-v1/training-v1/upload-v1"
)
HOST = "ubuntu@192.222.58.253"
PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
REMOTE_ROOT = (
    "/home/ubuntu/model-mesh-20260926/qwen-granite-direct-map-quality-v1/training-v1"
)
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


def read(path: Path) -> bytes:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular metadata/code file required")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)

    def identity(row: os.stat_result) -> tuple[int, int, int, int]:
        return row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns

    if identity(before) != identity(after) or identity(after) != identity(path.lstat()):
        raise ValueError("metadata/code changed while reading")
    return raw


def binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def prepare() -> tuple[Any, bytes, dict[str, str], dict[str, bytes]]:
    config_raw = read(ROOT / "protocol-gh200-v1.json")
    config = json.loads(config_raw)
    manifest = json.loads(read(ROOT / "upload-manifest-v1.json"))
    review_raw = read(ROOT / REVIEW_FILENAME)
    review = json.loads(review_raw)
    if (
        set(review) != {"schema", "verdict", "approved", "reviewed_by", "files", *FLAGS}
        or set(review.get("files", {}))
        != {
            "training_phase.py",
            "bounded_launcher.py",
            "collect_training.py",
            "dispatch_training.py",
            "train_one_arm.py",
            "direct_map_initialization.py",
        }
        or set(manifest)
        != {
            "schema",
            "remote_directory",
            "contains_tensors",
            "files",
            "historical_tensor_files_hashed",
            "historical_tensor_files_copied",
            *FLAGS,
        }
        or manifest.get("schema")
        != "qwen-granite-direct-map-quality-training-payload/v1"
        or len(manifest.get("files", {})) != 32
        or manifest.get("historical_tensor_files_hashed") != 0
        or manifest.get("historical_tensor_files_copied") != 0
        or any(manifest.get(key) is not False for key in FLAGS)
        or review.get("schema")
        != "qwen-granite-direct-map-quality-training-code-review/v1"
        or review.get("verdict") != "APPROVE_FIXED_ONE_ARM_DIRECT_MAP_TRAINING_CODE"
        or review.get("approved") is not True
        or review.get("reviewed_by") != "/root/local_probe_review"
        or any(review.get(key) is not False for key in FLAGS)
        or manifest.get("contains_tensors") is not False
        or manifest.get("remote_directory") != REMOTE_ROOT + "/code-v1"
    ):
        raise ValueError("reviewed metadata-only payload required")
    files = manifest["files"]
    if files.get("training-code-review-v1.json") != binding(
        review_raw, Path(REMOTE_ROOT) / "code-v1/training-code-review-v1.json"
    ):
        raise ValueError("detached training review binding changed")
    installed = {}
    for name, record in files.items():
        if Path(name).name != name or Path(name).suffix not in {".py", ".json", ".md"}:
            raise ValueError("flat metadata/code payload required")
        raw = read(ROOT / "upload-v1" / name)
        if binding(raw, Path(REMOTE_ROOT) / "code-v1" / name) != record:
            raise ValueError("staged member changed")
        installed[name] = record["sha256"]
    collector_path = ROOT / "collect_training.py"
    collector_raw = read(collector_path)
    if (
        review["files"]["collect_training.py"] != binding(collector_raw, collector_path)
        or installed.get("collect_training.py")
        != hashlib.sha256(collector_raw).hexdigest()
        or installed.get("protocol-gh200-v1.json")
        != hashlib.sha256(config_raw).hexdigest()
    ):
        raise ValueError("collector or protocol review binding changed")
    spec = importlib.util.spec_from_loader("reviewed_direct_map_collector", loader=None)
    if spec is None:
        raise RuntimeError("collector module unavailable")
    collector = importlib.util.module_from_spec(spec)
    collector.__file__ = str(collector_path)
    exec(compile(collector_raw, str(collector_path), "exec"), collector.__dict__)
    original_read = collector.read_regular
    remote_collector_path = Path(REMOTE_ROOT) / "code-v1/collect_training.py"

    def local_metadata_read(path: Path) -> bytes:
        if path == remote_collector_path:
            return collector_raw
        return original_read(path)

    setattr(collector, "read_regular", local_metadata_read)
    collector.validate_protocol(config, config_raw, installed, Path(REMOTE_ROOT))
    external = {
        key: read(HISTORICAL_UPLOAD / Path(config[key]["path"]).name)
        for key in (
            "data",
            "training_source_manifest",
            "accepted_target_model_manifest",
        )
    }
    external = collector.staged_metadata(config, staged_payloads=external)
    return collector, config_raw, installed, external


REMOTE = r"""
import hashlib,importlib.util,json,os,pathlib,stat,sys
root=pathlib.Path(sys.argv[1]); installed=json.loads(sys.argv[2]); code=root/'code-v1'
def read(path):
 fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
 try:
  before=os.fstat(fd)
  if not stat.S_ISREG(before.st_mode):raise ValueError('regular input required')
  with os.fdopen(fd,'rb',closefd=False) as stream:raw=stream.read()
  after=os.fstat(fd)
 finally:os.close(fd)
 ident=lambda x:(x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns)
 if ident(before)!=ident(after) or ident(after)!=ident(path.lstat()):raise ValueError('changed input')
 return raw
cached={}
for name,digest in installed.items():
 if pathlib.Path(name).name!=name or pathlib.Path(name).suffix not in {'.py','.json','.md'}:raise ValueError('bad member')
 raw=read(code/name)
 if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('installed code changed')
 cached[name]=raw
end=json.loads(read(root/'attempt-v1/exit.json'))
if end.get('returncode')!=0 or end.get('child_reaped') is not True:raise ValueError('successful reaped run required')
path=code/'collect_training.py'
spec=importlib.util.spec_from_loader('reviewed_direct_map_collector_remote',loader=None)
module=importlib.util.module_from_spec(spec);module.__file__=str(path)
exec(compile(cached[path.name],str(path),'exec'),module.__dict__)
print(json.dumps(module.remote_collect(root,installed),sort_keys=True))
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recover-from-raw", action="store_true")
    args = parser.parse_args()
    collector, config_raw, installed, external = prepare()
    output = ROOT / "collection-v1"
    if args.recover_from_raw:
        if not (output / "response.json").is_file():
            raise ValueError("recovery requires persisted raw response")
    else:
        output.mkdir(exist_ok=False)

    def fetch() -> bytes:
        if args.recover_from_raw:
            raise RuntimeError("network is forbidden during raw recovery")
        try:
            result = subprocess.run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=10",
                    HOST,
                    shlex.join(
                        [
                            PYTHON,
                            "-c",
                            REMOTE,
                            REMOTE_ROOT,
                            json.dumps(installed, sort_keys=True),
                        ]
                    ),
                ],
                capture_output=True,
                timeout=600,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            collector.publish_exclusive(output / "remote.stderr", error.stderr or b"")
            collector.publish_exclusive(
                output / "failed-remote.stdout", error.stdout or b""
            )
            raise
        collector.publish_exclusive(output / "remote.stderr", result.stderr)
        if result.returncode != 0:
            collector.publish_exclusive(output / "failed-remote.stdout", result.stdout)
            raise RuntimeError(
                f"remote collection exited {result.returncode}; evidence preserved"
            )
        return result.stdout

    try:
        closure = collector.collect_once(
            config_raw=config_raw,
            installed=installed,
            remote_root=Path(REMOTE_ROOT),
            staged_payloads=external,
            fetch_remote=fetch,
            recovery=output / "response.json",
            claim=output / "collector.claim",
            destination=output / "metadata",
            physical_closure=output / "physical-closure.json",
        )
    except BaseException as error:
        collector.publish_exclusive(
            output
            / ("recovery-failure.json" if args.recover_from_raw else "failure.json"),
            (
                json.dumps(
                    {"error_type": type(error).__name__, "error": str(error), **FLAGS},
                    sort_keys=True,
                )
                + "\n"
            ).encode(),
        )
        raise
    print(
        json.dumps(
            {
                "metadata_files": len(closure["files"]),
                "new_endpoint_hashes": closure["new_endpoint_files_rehashed"],
                "historical_tensor_hashes": 0,
                "output": str(output),
                **FLAGS,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
