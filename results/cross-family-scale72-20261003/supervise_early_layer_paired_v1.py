"""Admit one frozen early-layer paired-cache diagnostic under the campaign lock."""
from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
SOURCE = ROOT / "early-layer-paired-src-v1"
OUTPUT = ROOT / "early-layer-paired-v1"
NAME = OUTPUT.name
FILES = {
    "diagnostic_early_layer_paired_v1.py",
    "supervise_early_layer_paired_v1.py",
    "policy.json",
    "dev-next-iteration-analysis-v14.md",
    "independent-development-validation.json",
}
POLICY_SHA256 = "8a480c0423e3a7f244f47a9cbb08f36fa9a15f5c7ca6285801198d772c1a62d0"
PLAN_SHA256 = "d37b92f8bff988fa1451528881d5a8e766dc76d802c6a7e70084df36def5f255"
AUDIT_SHA256 = "47626d45e6eabca058f2c4ceeb00d4b234bd7cb6bb462483ed1bee6b0bd4c9da"
EVALUATION_SOURCE_MANIFEST_SHA256 = "2b2f9ef460d4079dba3d3e00022e81bbab71ee4ba6c2f453e19c7e9c199ed06f"
EVALUATOR_SHA256 = "0922941fc74e9e4af4b0099189bdfe4f567e53ec9c50971bdefeacca8d4ad608"
EVALUATION_SUPERVISOR_SHA256 = "045ee57cc83ef03a39fcf37701ccb1cd2c80b99c6e3bfc657e5965c9c890eaf3"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write_new(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def update_owned(path: Path, value: dict[str, Any]) -> None:
    if read(path).get("pid") != os.getpid():
        raise RuntimeError("supervisor receipt belongs to a different process")
    temporary = path.with_suffix(".partial")
    write_new(temporary, value)
    os.replace(temporary, path)


def safe(relative: str) -> Path:
    path = ROOT.resolve() / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts or path.resolve() != path:
        raise ValueError("unsafe or symlinked diagnostic path")
    return path


def evaluation_guard() -> Any:
    source = safe("hardest-record-color-evaluation-src-v1")
    manifest = source / "deployment-manifest.json"
    supervisor = source / "supervise_hardest_record_color_evaluation_v1.py"
    evaluator = source / "evaluate_hardest_record_color_v1.py"
    if (sha(manifest) != EVALUATION_SOURCE_MANIFEST_SHA256
            or sha(supervisor) != EVALUATION_SUPERVISOR_SHA256
            or sha(evaluator) != EVALUATOR_SHA256):
        raise ValueError("frozen hardest-record-color evaluation source differs")
    spec = importlib.util.spec_from_file_location("early_layer_hardest_guard", supervisor)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import frozen evaluation admission guard")
    module = importlib.util.module_from_spec(spec)
    previous_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous_bytecode
    return module


def verify_source() -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = read(SOURCE / "deployment-manifest.json")
    if (manifest.get("version") != SOURCE.name or set(manifest.get("files", {})) != FILES
            or set(path.name for path in SOURCE.iterdir()) != {*FILES, "deployment-manifest.json"}
            or any(sha(SOURCE / name) != digest for name, digest in manifest["files"].items())):
        raise ValueError("immutable early-layer source manifest differs")
    if (sha(SOURCE / "policy.json") != POLICY_SHA256
            or sha(SOURCE / "dev-next-iteration-analysis-v14.md") != PLAN_SHA256
            or sha(SOURCE / "independent-development-validation.json") != AUDIT_SHA256):
        raise ValueError("frozen early-layer policy, plan, or audit differs")
    audit_path = safe("hardest-record-color-evaluation-v1/independent-development-validation.json")
    if sha(audit_path) != AUDIT_SHA256 or audit_path.read_bytes() != (
            SOURCE / "independent-development-validation.json").read_bytes():
        raise ValueError("canonical hardest-record-color audit differs")
    audit = read(audit_path)
    policy = read(SOURCE / "policy.json")
    expected = {
        "campaign": NAME, "source_version": SOURCE.name,
        "checkpoint_sha256": "e765e262ef457144df08233bb3392078d1f0aaf87f2a568b7f940ccd3bac4425",
        "independent_audit_sha256": AUDIT_SHA256, "requests": 2816,
        "development_only": True, "training": False, "final_data_access": False,
        "serving_speed_claim": False, "partial_native_prefill": False,
        "cuda_visible_devices": "0,1,2,3", "early_native_layers": 20,
        "target_layers": 80,
    }
    if (any(policy.get(key) != value for key, value in expected.items())
            or audit.get("campaign") != "hardest-record-color-evaluation-v1"
            or audit.get("protocol_valid") is not True
            or audit.get("scientific_acceptance_passed") is not False
            or audit.get("selected_checkpoint_sha256") != expected["checkpoint_sha256"]):
        raise ValueError("frozen early-layer policy or rejection identity differs")
    inputs = policy.get("input_sha256")
    if not isinstance(inputs, dict):
        raise ValueError("frozen diagnostic inputs are missing")
    verified: dict[str, str] = {}
    for relative, digest in inputs.items():
        path = safe(relative)
        if sha(path) != digest:
            raise ValueError("completed original-host input differs: " + relative)
        verified[relative] = digest
    if (inputs.get("hardest-record-color-evaluation-v1/development/paired-cases.json")
            != audit.get("paired_cases_sha256")):
        raise ValueError("paired cases are not derived from the canonical audit")
    return policy, verified


def require_fresh() -> None:
    paths = [OUTPUT] + [safe(f"{NAME}{suffix}") for suffix in (
        "-supervisor.json", "-exit.json", "-FAILED.json", "-worker.log", "-supervisor.log",
    )]
    if any(path.exists() for path in paths):
        raise FileExistsError("diagnostic has already been admitted or attempted")


def refuse_final_artifacts() -> None:
    evaluation = "hardest-record-color-evaluation-v1"
    forbidden = [safe(f"{evaluation}/final")]
    forbidden += [safe(f"{evaluation}-final{suffix}") for suffix in (
        "-supervisor.json", "-exit.json", "-FAILED.json", ".log", "-supervisor.log",
        "-launch.json", "-launch-reserved.json", "-launch-FAILED.json",
    )]
    if any(path.exists() for path in forbidden):
        raise ValueError("early-layer diagnostic refuses final artifacts")


def validate_done(done: Path, script: Path, code: int) -> dict[str, Any]:
    result = read(done)
    if (code != 0 or result.get("schema_version") != "scale72-early-layer-paired-diagnostic/v1"
            or result.get("status") != "complete" or result.get("requests") != 2816
            or result.get("rows_sha256") != sha(OUTPUT / "rows.jsonl")
            or result.get("provenance_sha256") != sha(OUTPUT / "provenance.json")
            or result.get("script_sha256") != sha(script)
            or result.get("unmixed_reference_parity_required") is not True
            or result.get("diagnostic_only") is not True
            or result.get("general_language_claim") is not False
            or result.get("serving_speed_claim") is not False
            or result.get("partial_native_prefill") is not False
            or result.get("final_data_used") is not False):
        raise ValueError("diagnostic completion receipt differs")
    return result


def main() -> int:
    lock = safe("h100-campaign.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    require_fresh()
    refuse_final_artifacts()
    policy, input_hashes = verify_source()
    guard = evaluation_guard()
    guard.require_unset_numerical_overrides()
    bindings = guard.verify_sources()
    evaluator = guard.evaluator_module()
    verified_training = guard.verify_completed_training(evaluator)
    admission = guard.gpu_admission()
    script = SOURCE / "diagnostic_early_layer_paired_v1.py"
    command = [str(ROOT / "runtime-v2/bin/python"), "-u", str(script),
               "--root", str(ROOT), "--output", str(OUTPUT)]
    receipt_path = safe(f"{NAME}-supervisor.json")
    receipt: dict[str, Any] = {
        "pid": os.getpid(), "status": "admitted", "started": time.time(),
        "campaign": NAME, "command": command, "admission": admission,
        "lock_inode": os.fstat(lock.fileno()).st_ino,
        "source_manifest_sha256": sha(SOURCE / "deployment-manifest.json"),
        "policy_sha256": POLICY_SHA256, "independent_audit_sha256": AUDIT_SHA256,
        "verified_inputs": input_hashes, "verified_training": verified_training,
        "frozen_source_bindings": bindings,
    }
    write_new(receipt_path, receipt)
    try:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1,2,3",
               "EARLY_LAYER_PAIRED_LOCK_FD": str(lock.fileno()),
               "PYTHONPATH": str(ROOT / "src-v10/research"),
               "TOKENIZERS_PARALLELISM": "false", "USE_TF": "0", "USE_FLAX": "0",
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8",
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
               "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        with safe(f"{NAME}-worker.log").open("x") as log:
            child = subprocess.Popen(command, cwd=SOURCE, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT,
                                     pass_fds=(lock.fileno(),))
            receipt.update(status="running", worker_pid=child.pid)
            update_owned(receipt_path, receipt)
            code = child.wait()
        completed: dict[str, Any] = {"exit_code": code, "finished": time.time(),
                                     "worker_pid": child.pid}
        done = OUTPUT / "DONE.json"
        if done.is_file():
            validate_done(done, script, code)
            completed["done_sha256"] = sha(done)
        elif code == 0:
            raise ValueError("diagnostic exited zero without completion evidence")
        elif not (OUTPUT / "ERROR.json").is_file():
            raise ValueError("failed diagnostic omitted preserved error evidence")
        if verify_source() != (policy, input_hashes):
            raise ValueError("diagnostic source or inputs changed during execution")
        if guard.verify_sources() != bindings or guard.verify_completed_training(evaluator) != verified_training:
            raise ValueError("hardest-record-color bindings changed during execution")
        write_new(safe(f"{NAME}-exit.json"), completed)
        receipt.update(status="complete" if code == 0 else "failed", completed=completed)
        update_owned(receipt_path, receipt)
        return code
    except BaseException as error:
        failure = {"error": repr(error), "traceback": traceback.format_exc(), "time": time.time()}
        write_new(safe(f"{NAME}-FAILED.json"), failure)
        receipt.update(status="failed", has_failure=True)
        update_owned(receipt_path, receipt)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
