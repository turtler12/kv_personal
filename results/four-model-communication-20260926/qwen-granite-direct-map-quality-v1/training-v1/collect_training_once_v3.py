"""Run the reviewed collector once, or recover solely from its cached response."""

from __future__ import annotations

import argparse
import base64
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


def _load_module(name: str, raw: bytes, path: Path) -> Any:
    spec = importlib.util.spec_from_loader(name, loader=None, origin=str(path))
    if spec is None:
        raise RuntimeError("reviewed module unavailable")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def _verify_failure_gate(gate: dict[str, Any]) -> None:
    evidence = gate.get("evidence")
    expected_names = {
        "collect_training.py",
        "collect_training_once_v2.py",
        "collection-v1/collector.claim",
        "collection-v1/failed-remote.stdout",
        "collection-v1/failure.json",
        "collection-v1/remote.stderr",
        "collector-wrapper-code-review-v2.json",
        "root-status-v5.json",
        "unaccepted-metadata-v2/observation.json",
        "unaccepted-metadata-v2/raw.stdout",
    }
    if (
        set(gate)
        != {
            "schema",
            "accepted",
            "control_flow_proof",
            "evidence",
            "execution_session",
            "failed_before_endpoint_hash",
            "failure",
            "new_endpoint_independent_hashes",
            "original_run_and_payload_preserved",
            "returncode",
            *FLAGS,
        }
        or gate.get("schema")
        != "qwen-granite-direct-map-quality-training-collection-failure/v1"
        or gate.get("accepted") is not False
        or gate.get("failed_before_endpoint_hash") is not True
        or gate.get("new_endpoint_independent_hashes") != 0
        or gate.get("original_run_and_payload_preserved") is not True
        or gate.get("returncode") != 1
        or any(gate.get(key) is not False for key in FLAGS)
        or not isinstance(evidence, dict)
        or set(evidence) != expected_names
    ):
        raise ValueError("exact prehash collection failure gate required")
    for name, record in evidence.items():
        path = ROOT / name
        raw = read(path)
        if record != binding(raw, path):
            raise ValueError("collection failure evidence changed: " + name)
    if evidence["collection-v1/failed-remote.stdout"]["bytes"] != 0:
        raise ValueError("original collector unexpectedly returned endpoint evidence")


def prepare() -> tuple[
    Any,
    bytes,
    dict[str, str],
    dict[str, bytes],
    bytes,
    dict[str, Any],
    dict[Path, dict[str, Any]],
]:
    paths = {
        "original_wrapper": ROOT / "collect_training_once_v2.py",
        "failure_gate": ROOT / "collection-failure-v1.json",
        "collector": ROOT / "collect_training_v2.py",
        "collector_test": ROOT / "test_collect_training_v2.py",
        "wrapper": Path(__file__),
        "wrapper_test": ROOT / "test_collect_training_once_v3.py",
        "review": ROOT / "collector-compatibility-code-review-v2.json",
        "wrapper_review": ROOT / "collector-wrapper-code-review-v3.json",
    }
    raws = {name: read(path) for name, path in paths.items()}
    bindings = {path: binding(raws[name], path) for name, path in paths.items()}
    gate = json.loads(raws["failure_gate"])
    _verify_failure_gate(gate)
    review = json.loads(raws["review"])
    if (
        set(review) != {"schema", "verdict", "approved", "reviewed_by", "files", *FLAGS}
        or review.get("schema")
        != "qwen-granite-direct-map-quality-training-collector-compatibility-review/v2"
        or review.get("verdict") != "APPROVE_STRICT_PRODUCER_SCHEMA_COMPATIBILITY"
        or review.get("approved") is not True
        or review.get("reviewed_by") != "/root/local_probe_review"
        or set(review.get("files", {}))
        != {"collect_training_v2.py", "test_collect_training_v2.py"}
        or review["files"].get("collect_training_v2.py") != bindings[paths["collector"]]
        or review["files"].get("test_collect_training_v2.py")
        != bindings[paths["collector_test"]]
        or any(review.get(key) is not False for key in FLAGS)
    ):
        raise ValueError("exact compatibility collector review required")
    wrapper_review = json.loads(raws["wrapper_review"])
    if (
        set(wrapper_review)
        != {
            "schema",
            "verdict",
            "approved",
            "reviewed_by",
            "failure_gate",
            "compatibility_review",
            "files",
            *FLAGS,
        }
        or wrapper_review.get("schema")
        != "qwen-granite-direct-map-quality-training-collector-wrapper-review/v3"
        or wrapper_review.get("verdict")
        != "APPROVE_ADDITIVE_COMPATIBILITY_COLLECTION_WRAPPER_V3"
        or wrapper_review.get("approved") is not True
        or wrapper_review.get("reviewed_by") != "/root/local_probe_review"
        or wrapper_review.get("failure_gate") != bindings[paths["failure_gate"]]
        or wrapper_review.get("compatibility_review") != bindings[paths["review"]]
        or set(wrapper_review.get("files", {}))
        != {"collect_training_once_v3.py", "test_collect_training_once_v3.py"}
        or wrapper_review["files"].get("collect_training_once_v3.py")
        != bindings[paths["wrapper"]]
        or wrapper_review["files"].get("test_collect_training_once_v3.py")
        != bindings[paths["wrapper_test"]]
        or any(wrapper_review.get(key) is not False for key in FLAGS)
    ):
        raise ValueError("exact compatibility wrapper review required")
    original = _load_module(
        "reviewed_direct_map_collection_wrapper_v2",
        raws["original_wrapper"],
        paths["original_wrapper"],
    )
    _, config_raw, installed, external = original.prepare()
    old_claim = json.loads(read(ROOT / "collection-v1/collector.claim"))
    if (
        old_claim.get("schema")
        != "qwen-granite-direct-map-quality-training-collector-claim/v1"
        or old_claim.get("collector_sha256")
        != hashlib.sha256(read(ROOT / "collect_training.py")).hexdigest()
        or old_claim.get("config_sha256") != hashlib.sha256(config_raw).hexdigest()
        or old_claim.get("installed") != installed
    ):
        raise ValueError("original failed collector claim changed")
    collector = _load_module(
        "reviewed_direct_map_collector_compatibility_v2",
        raws["collector"],
        paths["collector"],
    )
    original_read = collector.read_regular
    remote_collector_path = Path(REMOTE_ROOT) / "code-v1/collect_training.py"
    frozen_collector_raw = read(ROOT / "collect_training.py")

    def local_metadata_read(path: Path) -> bytes:
        if path == remote_collector_path:
            return frozen_collector_raw
        return original_read(path)

    setattr(collector, "read_regular", local_metadata_read)
    collector.validate_protocol(
        json.loads(config_raw), config_raw, installed, Path(REMOTE_ROOT)
    )
    return (
        collector,
        config_raw,
        installed,
        external,
        raws["collector"],
        bindings[paths["review"]],
        bindings,
    )


REMOTE_PREFIX = r"""
import base64,hashlib,json,os,pathlib,stat,sys
root=pathlib.Path(sys.argv[1]);installed=json.loads(sys.argv[2]);code=root/'code-v1'
def read(path):
 fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
 try:
  before=os.fstat(fd)
  if not stat.S_ISREG(before.st_mode):raise ValueError('regular installed input required')
  chunks=[]
  while True:
   chunk=os.read(fd,1<<20)
   if not chunk:break
   chunks.append(chunk)
  after=os.fstat(fd)
 finally:os.close(fd)
 current=path.lstat();identity=lambda x:(x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns);raw=b''.join(chunks)
 if identity(before)!=identity(after) or identity(after)!=identity(current) or len(raw)!=after.st_size:raise ValueError('installed input changed')
 return raw
if len(installed)!=32:raise ValueError('installed32 contract changed')
for name,digest in installed.items():
 if pathlib.Path(name).name!=name or pathlib.Path(name).suffix not in {'.py','.json','.md'}:raise ValueError('installed member changed')
 if hashlib.sha256(read(code/name)).hexdigest()!=digest:raise ValueError('installed member digest changed')
collector_raw=base64.b64decode(sys.argv[3],validate=True)
if hashlib.sha256(collector_raw).hexdigest()!=sys.argv[5]:raise ValueError('reviewed compatibility collector changed')
old=root/'collector-once.claim'
fd=os.open(old,os.O_RDONLY|os.O_NOFOLLOW)
try: raw=os.read(fd,4096); extra=os.read(fd,1)
finally: os.close(fd)
if raw != b'direct-map-training-collector-v1\n' or extra: raise ValueError('original remote collector claim changed')
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recover-from-raw", action="store_true")
    args = parser.parse_args()
    (
        collector,
        config_raw,
        installed,
        external,
        collector_raw,
        repair_review,
        snapshots,
    ) = prepare()
    output = ROOT / "collection-compatible-v2"
    if args.recover_from_raw:
        if not (output / "response.json").is_file():
            raise ValueError("recovery requires persisted raw response")
    else:
        output.mkdir(exist_ok=False)

    def revalidate_inputs() -> None:
        for path, expected in snapshots.items():
            if binding(read(path), path) != expected:
                raise ValueError("reviewed compatibility input changed: " + str(path))

    original_verify = collector.verify_published_tree

    def verify_published_tree(*args: Any, **kwargs: Any) -> None:
        original_verify(*args, **kwargs)
        revalidate_inputs()

    setattr(collector, "verify_published_tree", verify_published_tree)

    def fetch() -> bytes:
        if args.recover_from_raw:
            raise RuntimeError("network is forbidden during raw recovery")
        revalidate_inputs()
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
                            REMOTE_PREFIX + collector.REMOTE,
                            REMOTE_ROOT,
                            json.dumps(installed, sort_keys=True),
                            base64.b64encode(collector_raw).decode(),
                            json.dumps(repair_review, sort_keys=True),
                            hashlib.sha256(collector_raw).hexdigest(),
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
            destination=ROOT / "collection-v1/metadata",
            physical_closure=ROOT / "collection-v1/physical-closure.json",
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
