"""Admit one frozen-checkpoint K/V diagnostic while preserving other GPU jobs."""
from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
from typing import Any


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
SOURCE = ROOT / "kv-hybrid-src-v1"
OUTPUT = ROOT / "neighbor-kv-hybrid-v1"
NAME = OUTPUT.name
FILES = {
    "diagnostic_neighbor_kv_hybrids_v2.py", "supervise_neighbor_kv_hybrids_v1.py",
    "policy.json", "dev-next-iteration-analysis-v10.md",
    "independent-development-validation.json",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write_new(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def update(path: Path, value: Any) -> None:
    if read(path).get("pid") != os.getpid():
        raise RuntimeError("supervisor receipt belongs to a different process")
    temporary = path.with_suffix(".partial")
    write_new(temporary, value)
    os.replace(temporary, path)


def verify_source() -> dict[str, Any]:
    manifest = read(SOURCE / "deployment-manifest.json")
    if manifest.get("version") != SOURCE.name or set(manifest.get("files", {})) != FILES:
        raise ValueError("diagnostic source manifest differs")
    if any(sha(SOURCE / name) != digest for name, digest in manifest["files"].items()):
        raise ValueError("diagnostic source content differs")
    policy = read(SOURCE / "policy.json")
    expected = {
        "campaign": NAME, "source_version": SOURCE.name,
        "checkpoint_sha256": "430e54a5990af6fefc442e055ff4df9edb6cd4f5a3e66e4151dda93fc2c58ec2",
        "requests": 2048, "development_only": True, "training": False,
        "final_data_access": False, "serving_speed_claim": False,
        "cuda_visible_devices": "0,1,2,3",
    }
    if any(policy.get(key) != value for key, value in expected.items()):
        raise ValueError("frozen diagnostic policy differs")
    audit = ROOT / "neighbor-margin-evaluation-v1/independent-development-validation.json"
    if (sha(audit) != policy["independent_audit_sha256"]
            or sha(SOURCE / audit.name) != sha(audit)):
        raise ValueError("independent completed-development audit differs")
    for relative, digest in policy["input_sha256"].items():
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("invalid diagnostic input path")
        if sha(ROOT / relative) != digest:
            raise ValueError("diagnostic input content differs: " + relative)
    return policy


def require_fresh() -> None:
    paths = [OUTPUT] + [ROOT / f"{NAME}{suffix}" for suffix in (
        "-supervisor.json", "-exit.json", "-FAILED.json", "-worker.log",
    )]
    if any(path.exists() for path in paths):
        raise FileExistsError("diagnostic has already been admitted or attempted")


def guard_module() -> Any:
    path = ROOT / "neighbor-margin-evaluation-src-v1/supervise_neighbor_margin_evaluation_v1.py"
    if sha(path) != "cd8518e61f82e44acf827671687e1dd68449d0e98df67bfd16befbe0abb5289a":
        raise ValueError("frozen GPU admission guard differs")
    spec = importlib.util.spec_from_file_location("neighbor_hybrid_admission_guard", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    lock = (ROOT / "h100-campaign.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    require_fresh()
    policy = verify_source()
    guard = guard_module()
    guard.require_unset_numerical_overrides()
    bindings = guard.verify_sources()
    admission = guard.gpu_admission()
    command = [str(ROOT / "runtime-v2/bin/python"), "-u",
               str(SOURCE / "diagnostic_neighbor_kv_hybrids_v2.py"),
               "--root", str(ROOT), "--output", str(OUTPUT)]
    receipt_path = ROOT / f"{NAME}-supervisor.json"
    receipt = {
        "pid": os.getpid(), "status": "admitted", "started": time.time(),
        "campaign": NAME, "command": command, "admission": admission,
        "lock_inode": os.fstat(lock.fileno()).st_ino,
        "source_manifest_sha256": sha(SOURCE / "deployment-manifest.json"),
        "policy_sha256": sha(SOURCE / "policy.json"),
        "independent_audit_sha256": policy["independent_audit_sha256"],
        "frozen_source_bindings": bindings,
    }
    write_new(receipt_path, receipt)
    try:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1,2,3",
               "PYTHONPATH": str(ROOT / "src-v10/research"),
               "TOKENIZERS_PARALLELISM": "false", "USE_TF": "0", "USE_FLAX": "0",
               "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8",
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
               "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        with (ROOT / f"{NAME}-worker.log").open("x") as log:
            child = subprocess.Popen(command, cwd=SOURCE, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT,
                                     pass_fds=(lock.fileno(),))
            receipt.update(status="running", worker_pid=child.pid)
            update(receipt_path, receipt)
            code = child.wait()
        completed = {"exit_code": code, "finished": time.time(), "worker_pid": child.pid}
        done = OUTPUT / "DONE.json"
        if done.is_file():
            result = read(done)
            if (code != 0 or result.get("status") != "complete"
                    or result.get("requests") != 2048
                    or result.get("rows_sha256") != sha(OUTPUT / "rows.jsonl")
                    or result.get("script_sha256") != sha(SOURCE / "diagnostic_neighbor_kv_hybrids_v2.py")
                    or result.get("final_data_used") is not False
                    or result.get("serving_speed_claim") is not False):
                raise ValueError("diagnostic completion receipt differs")
            completed["done_sha256"] = sha(done)
        elif code == 0:
            raise ValueError("diagnostic exited zero without completion evidence")
        if verify_source() != policy or guard.verify_sources() != bindings:
            raise ValueError("diagnostic source or inputs changed during execution")
        write_new(ROOT / f"{NAME}-exit.json", completed)
        receipt.update(status="complete" if code == 0 else "failed", completed=completed)
        update(receipt_path, receipt)
        return code
    except Exception as exc:
        failure = {"error": str(exc), "traceback": traceback.format_exc(), "time": time.time()}
        write_new(ROOT / f"{NAME}-FAILED.json", failure)
        receipt.update(status="failed", failure=failure)
        update(receipt_path, receipt)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
