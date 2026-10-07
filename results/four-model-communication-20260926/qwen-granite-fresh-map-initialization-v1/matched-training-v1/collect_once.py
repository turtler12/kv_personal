"""Collect the one completed paired-training run after a clean child exit."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import time
import types
from typing import Any


ROOT = Path(__file__).resolve().parent
OPERATOR_SHA256 = "6d42d62061892a835be2f81ef4b383ec173db51446a4914249aed158c7b93db9"
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


def _read_operator() -> bytes:
    path = ROOT / "operate_training.py"
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("regular operator required")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        after = os.fstat(descriptor)
        current = path.lstat()
        identity = lambda value: (  # noqa: E731
            value.st_dev,
            value.st_ino,
            value.st_size,
            value.st_mtime_ns,
            value.st_mode,
        )
        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != before.st_size
            or hashlib.sha256(raw).hexdigest() != OPERATOR_SHA256
        ):
            raise ValueError("reviewed operator changed")
        return raw
    finally:
        os.close(descriptor)


def _load_operator() -> Any:
    path = ROOT / "operate_training.py"
    raw = _read_operator()
    module = types.ModuleType("reviewed_paired_training_operator")
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module


def _validate_collector_alias(local: dict[str, Any], remote: dict[str, Any]) -> None:
    if (
        local.get("path") != str(ROOT / "collect_training.py")
        or remote.get("path") != str(Path(REMOTE_ALIAS) / "code-v1/collect_training.py")
        or set(local) != {"path", "bytes", "sha256"}
        or set(remote) != {"path", "bytes", "sha256"}
        or local.get("bytes") != remote.get("bytes")
        or local.get("sha256") != remote.get("sha256")
    ):
        raise ValueError("reviewed collector detached from frozen config")


REMOTE_ALIAS = (
    "/home/ubuntu/model-mesh-20260926/"
    "qwen-granite-fresh-map-initialization-v1/matched-training-v1"
)


def collect_once(operator: Any) -> dict[str, Any]:
    """Run the reviewed collector once and durably preserve its raw response."""
    if operator.REMOTE != REMOTE_ALIAS:
        raise ValueError("paired-training remote namespace changed")
    durable = operator.accepted_operator()
    transport = durable.transport()
    snapshots = transport.Snapshots()
    bundle, config = operator.load_bundle(durable, snapshots)
    config_binding = bundle["config"]
    config_sha = config_binding["sha256"]
    collector_raw, collector_binding = snapshots.get(ROOT / "collect_training.py")
    _validate_collector_alias(collector_binding, config["code"]["collector"])
    run_raw, run_binding = snapshots.get(ROOT / "root-run-v1.json")
    operator.validate_receipt(json.loads(run_raw), "run", snapshots, config, bundle)
    guard = """import json,pathlib,sys
root=pathlib.Path(sys.argv[1]);x=json.loads((root/'exit.json').read_text())
assert x['returncode']==0 and x['child_reaped'] is True and x['timed_out'] is False
assert x['config_sha256']==sys.argv[2]
for key in ['pid','monitor_pid']:assert not pathlib.Path('/proc',str(x[key])).exists()
assert not (root/'run-v1/FAILED.json').exists()
assert (root/'run-v1/WORK-COMPLETE.json').is_file()
print(json.dumps(x,sort_keys=True))
"""
    check = transport.remote(guard, config["output_root"], config_sha)
    durable.durable(ROOT / "precollection-guard-v1.json", check.stdout)
    snapshots.revalidate()
    durable.durable(
        ROOT / "collection-v1.claim",
        durable.canonical(
            {
                "schema": "qwen-granite-fresh-map-initialization-paired-training-collection-claim/v1",
                "config": config_binding,
                "collector": collector_binding,
                "installed_collector": config["code"]["collector"],
                "run_receipt": run_binding,
                "unix": time.time(),
                **FLAGS,
            }
        ),
    )
    code = config["code"]["collector"]
    try:
        response = transport.remote(
            transport.CHILD,
            "300",
            transport.PYTHON,
            "-c",
            durable.RUN_BOUND,
            code["path"],
            code["sha256"],
            "--config",
            operator.REMOTE + "/code-v1/protocol-gh200-v1.json",
            "--config-sha256",
            config_sha,
            "--root",
            config["output_root"],
            timeout=330,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        durable.durable(ROOT / "collection-v1.stdout", error.stdout or b"")
        durable.durable(ROOT / "collection-v1.stderr", error.stderr or b"")
        raise
    raw_binding = durable.durable(ROOT / "collection-v1.stdout", response.stdout)
    durable.durable(ROOT / "collection-v1.stderr", response.stderr)
    result = json.loads(response.stdout)
    if (
        set(result) != {"metadata", "physical"}
        or result["metadata"].get("metadata_files") != 39
        or result["metadata"].get("tensor_files") != 0
    ):
        raise ValueError("collector response inventory changed")
    collector = types.ModuleType("frozen_paired_training_collector")
    collector.__file__ = str(ROOT / "collect_training.py")
    exec(compile(collector_raw, collector.__file__, "exec"), collector.__dict__)
    collector.validate_collected(result["metadata"], result["physical"], config=config)
    snapshots.revalidate()
    proof = {
        "schema": "qwen-granite-fresh-map-initialization-paired-training-root-collection-replay/v1",
        "passed": True,
        "raw_response": raw_binding,
        "config": config_binding,
        "collector": collector_binding,
        "installed_collector": config["code"]["collector"],
        "run_receipt": run_binding,
        "metadata_files": 39,
        "tensor_files": 0,
        "physical": result["physical"],
        **FLAGS,
    }
    durable.durable(ROOT / "root-collection-replay-v1.json", durable.canonical(proof))
    return proof


def main() -> None:
    proof = collect_once(_load_operator())
    print(
        json.dumps(
            {
                "passed": True,
                "raw_response": proof["raw_response"],
                "metadata_files": proof["metadata_files"],
                "tensor_files": proof["tensor_files"],
                "historical_tensor_files_hashed": proof["physical"][
                    "historical_tensor_files_hashed"
                ],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
