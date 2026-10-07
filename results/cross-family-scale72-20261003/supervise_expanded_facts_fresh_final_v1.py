"""Single-attempt supervisor for expanded-facts fresh-final evaluation."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

sys.dont_write_bytecode = True

ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
SOURCE = ROOT / "expanded-facts-fresh-final-src-v1"
OUTPUT = ROOT / "expanded-facts-fresh-final-v1"
BASE_SOURCE = ROOT / "expanded-facts-evaluation-src-v1"
BASE_OUTPUT = ROOT / "expanded-facts-evaluation-v1"
PYTHON = ROOT / "runtime-v2/bin/python"
LOCK_ENV = "EXPANDED_FACTS_LOCK_FD"
SOURCE_FILES = {
    "evaluate_expanded_facts_fresh_final_v1.py",
    "supervise_expanded_facts_fresh_final_v1.py",
}
BASE_MANIFEST_SHA256 = "d9a79e658128c45d30eb6d66d928b7465dd17eb163ea62a422ffa983e26d2128"
BASE_FILES = {"evaluate_expanded_facts_v1.py", "supervise_expanded_facts_evaluation_v1.py"}
BASE_EVALUATOR_SHA256 = "eb7d24f62c372b61dca9267aa5aeaa068c2746225474bb791b0e0b3b94c523a2"
BASE_SUPERVISOR_SHA256 = "b5e52683191d912384219a88bb2fd6163e84c1ce7a4098981fda4747f060caa8"
SELECTED_CHECKPOINT_SHA256 = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
EXPECTED_ROWS = 3840
ACCEPTANCE_GATE_COUNT = 79


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def update_owned(path: Path, value: dict[str, Any]) -> None:
    if read(path).get("pid") != os.getpid():
        raise RuntimeError("fresh-final receipt is owned by another supervisor")
    partial = path.with_suffix(path.suffix + ".partial")
    with partial.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    os.replace(partial, path)


def inherited_lock_fd() -> int:
    raw = os.environ.get(LOCK_ENV)
    if raw is None or not raw.isdecimal():
        raise RuntimeError("fresh-final requires inherited campaign lock")
    fd = int(raw)
    lock_stat = os.fstat(fd)
    path_stat = (ROOT / "h100-campaign.lock").stat()
    if (lock_stat.st_dev, lock_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino):
        raise RuntimeError("inherited campaign lock descriptor differs")
    with (ROOT / "h100-campaign.lock").open("a+") as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            raise RuntimeError("inherited campaign lock is not held")
    return fd


def _manifest(directory: Path, version: str, files: set[str], expected_hash: str | None = None) -> str:
    path = directory / "deployment-manifest.json"
    value = read(path)
    actual = sha(path)
    if (value.get("version") != version or set(value.get("files", {})) != files
            or set(item.name for item in directory.iterdir()) != files | {"deployment-manifest.json"}
            or any(sha(directory / name) != digest for name, digest in value["files"].items())
            or (expected_hash is not None and actual != expected_hash)):
        raise RuntimeError("immutable source manifest differs: " + version)
    return actual


def verify_sources() -> dict[str, str]:
    fresh = _manifest(SOURCE, SOURCE.name, SOURCE_FILES)
    base = _manifest(BASE_SOURCE, BASE_SOURCE.name, BASE_FILES, BASE_MANIFEST_SHA256)
    manifest = read(BASE_SOURCE / "deployment-manifest.json")
    if (manifest["files"].get("evaluate_expanded_facts_v1.py") != BASE_EVALUATOR_SHA256
            or manifest["files"].get("supervise_expanded_facts_evaluation_v1.py")
            != BASE_SUPERVISOR_SHA256):
        raise RuntimeError("frozen development source component hashes differ")
    return {
        "fresh_final_source_manifest_sha256": fresh,
        "development_source_manifest_sha256": base,
        "fresh_final_evaluator_sha256": sha(SOURCE / "evaluate_expanded_facts_fresh_final_v1.py"),
    }


def _module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import immutable module: " + path.name)
    module = importlib.util.module_from_spec(spec)
    prior = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prior
    if Path(module.__file__ or "").resolve() != path.resolve():
        raise RuntimeError("immutable module origin differs: " + path.name)
    return module


def evaluator_module() -> Any:
    return _module(SOURCE / "evaluate_expanded_facts_fresh_final_v1.py",
                   "expanded_facts_fresh_final_frozen")


def metadata_admission(evaluator: Any) -> dict[str, Any]:
    """Complete metadata-only admission. This function must not bind final cases."""
    _base, config, selection, lineage = evaluator.verify_final_inputs(ROOT)
    training = lineage["verified_training"]
    if (config.get("candidate") != "expanded-facts-v1"
            or selection.get("step") != 512
            or selection.get("checkpoint_sha256") != SELECTED_CHECKPOINT_SHA256
            or training.get("checkpoint_sha256", {}).get("step-00512.pt")
            != SELECTED_CHECKPOINT_SHA256):
        raise RuntimeError("fresh-final training or accepted selection differs")
    return {
        "verified_training": training,
        "accepted_development": {
            "campaign": BASE_OUTPUT.name,
            "accepted_sha256": lineage["development_accepted_sha256"],
            "selected_step": 512,
            "selected_checkpoint_sha256": SELECTED_CHECKPOINT_SHA256,
        },
        "independent_development_audit": {
            "sha256": lineage["independent_development_validation_sha256"],
            "acceptance_gate_count": lineage["independent_acceptance_gate_count"],
        },
        "completed_cpu_audits": lineage["completed_cpu_audit_sha256"],
        "pinned_admission_sha256": lineage["pinned_admission_sha256"],
        "final_data_read": False,
    }


def gpu_admission() -> dict[str, Any]:
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    devices = [[part.strip() for part in line.split(",")] for line in query.splitlines() if line]
    selected = [row for row in devices if int(row[0]) in range(4)]
    chosen = {row[1] for row in selected}
    if (len(selected) != 4 or {int(row[0]) for row in selected} != set(range(4))
            or any(int(row[2]) < 74000 for row in selected)):
        raise RuntimeError("GPUs 0-3 lack fresh-final capacity")
    processes = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True,
    ).stdout
    if any(line.split(",")[0].strip() in chosen for line in processes.splitlines()):
        raise RuntimeError("selected fresh-final GPU already has a compute process")
    return {"time": time.time(), "gpus": selected,
            "compute_processes_sha256": hashlib.sha256(processes.encode()).hexdigest()}


def require_fresh() -> None:
    paths = [
        OUTPUT,
        ROOT / f"{OUTPUT.name}-final-supervisor.json",
        ROOT / f"{OUTPUT.name}-final-exit.json",
        ROOT / f"{OUTPUT.name}-final-FAILED.json",
        ROOT / f"{OUTPUT.name}-final-supervisor.log",
        BASE_OUTPUT / "final",
        ROOT / f"{BASE_OUTPUT.name}-final-supervisor.json",
        ROOT / f"{BASE_OUTPUT.name}-final-exit.json",
        ROOT / f"{BASE_OUTPUT.name}-final-FAILED.json",
    ]
    if any(path.exists() for path in paths):
        raise FileExistsError("fresh-final or predecessor final attempt already exists")


def validate_done() -> dict[str, Any]:
    final = OUTPUT / "final"
    done = read(final / "DONE.json")
    gates = done.get("quality_gates")
    artifacts = done.get("artifact_sha256")
    expected = {
        "rows": final / "rows.jsonl", "summary": final / "summary.json",
        "warmup": final / "warmup-8k.json", "provenance": OUTPUT / "provenance.json",
    }
    if (done.get("schema_version") != "scale72-expanded-facts-fresh-final/v1"
            or done.get("status") != "complete" or type(done.get("exit_code")) is not int
            or done.get("exit_code") != 0 or done.get("evaluation_completed") is not True
            or type(done.get("quality_passed")) is not bool
            or done.get("raw_rows") != EXPECTED_ROWS or done.get("cases") != 256
            or done.get("selected_step") != 512
            or done.get("checkpoint_sha256") != SELECTED_CHECKPOINT_SHA256
            or not isinstance(gates, dict) or len(gates) != ACCEPTANCE_GATE_COUNT
            or any(type(value) is not bool for value in gates.values())
            or done["quality_passed"] != all(gates.values())
            or not isinstance(artifacts, dict)
            or any(artifacts.get(name) != sha(path) for name, path in expected.items())
            or len((final / "rows.jsonl").read_text().splitlines()) != EXPECTED_ROWS):
        raise RuntimeError("fresh-final DONE contract differs")
    return done


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("final",), default="final")
    parser.parse_args(argv)
    lock_fd = inherited_lock_fd()
    require_fresh()
    sources = verify_sources()
    evaluator = evaluator_module()
    admission = metadata_admission(evaluator)
    gpu = gpu_admission()
    receipt_path = ROOT / f"{OUTPUT.name}-final-supervisor.json"
    receipt: dict[str, Any] = {
        "campaign": OUTPUT.name, "phase": "final", "status": "running",
        "pid": os.getpid(), "started": time.time(), "source_version": SOURCE.name,
        **sources, **admission, "gpu_admission": gpu, "attempt": 1,
        "retry_allowed": False,
    }
    write_new(receipt_path, receipt)
    command = [str(PYTHON), "-u", str(SOURCE / "evaluate_expanded_facts_fresh_final_v1.py"),
               "--root", str(ROOT), "--output", str(OUTPUT), "--stage", "final"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1,2,3", LOCK_ENV: str(lock_fd),
           "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    log_path = ROOT / f"{OUTPUT.name}-final-supervisor.log"
    try:
        started = time.time()
        with log_path.open("x") as log:
            child = subprocess.Popen(command, cwd=SOURCE, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,))
            receipt["worker_pid"] = child.pid
            update_owned(receipt_path, receipt)
            code = child.wait()
        done_path = OUTPUT / "final/DONE.json"
        exit_record: dict[str, Any] = {
            "stage": "final", "worker_pid": child.pid, "exit_code": code,
            "started": started, "finished": time.time(),
        }
        if done_path.is_file():
            exit_record["done_sha256"] = sha(done_path)
        write_new(ROOT / f"{OUTPUT.name}-final-exit.json", exit_record)
        if code != 0 or not done_path.is_file():
            raise RuntimeError("fresh-final runtime failed; immutable attempt preserved")
        done = validate_done()
        post_sources = verify_sources()
        if post_sources != sources:
            raise RuntimeError("fresh-final source changed during evaluation")
        post_admission = evaluator.recheck_pinned_admission(
            ROOT, admission["pinned_admission_sha256"])
        receipt.update({
            "status": "complete", "finished": time.time(), "exit": exit_record,
            "final_done_sha256": sha(done_path),
            "final_artifact_sha256": done["artifact_sha256"],
            "quality_passed": done["quality_passed"],
            "postrun_source_recheck": post_sources,
            "postrun_admission_recheck": post_admission,
        })
        update_owned(receipt_path, receipt)
        return 0
    except Exception as error:
        failure = {
            "campaign": OUTPUT.name, "phase": "final", "status": "failed",
            "time": time.time(), "error_type": type(error).__name__,
            "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
            "partial_output_preserved": True, "retry_allowed": False,
        }
        write_new(ROOT / f"{OUTPUT.name}-final-FAILED.json", failure)
        receipt.update(failure)
        update_owned(receipt_path, receipt)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
