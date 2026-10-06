"""Deploy one immutable hardest-record-color bundle or launch prepare, audit, or smoke/train."""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = "/home/ubuntu/cross-family-scale72-20261003"
HOST = "ubuntu@209.20.157.40"
SOURCE = "hardest-record-color-src-v1"
CANDIDATE = "hardest-record-color-v1"
PHASES = ("deploy", "prepare", "audit", "gpu")
ATTENTION_AUDIT = "attention-response-evaluation-v1/independent-development-validation.json"
ATTENTION_AUDIT_SHA256 = "265f577b8abe9b749af3d4b6e2f50083d0993d012c0fbe9497685a4cb56b0aa4"
CURRENT_EVIDENCE = {
    "record-order-evaluation-v2/independent-development-validation.json":
        "1ef88650fffb6849da27e15b02c78a8de4386e4be36278ada97f6cb1035e3f88",
    "alignment-identifiability-v1/RESULT.json":
        "97c2d22d1da8d0b40ac7b974ab5e25ecca18a9cf8c4a2c445a361a60fc5025ec",
    "alignment-identifiability-v1/DONE.json":
        "b71f290c62260421e837e573f17201b12da4c773b660efc0ce0368c4afb694bf",
}
FILES = {name: HERE / name for name in (
    "train_hardest_record_color_v1.py", "hardest_record_color_objective_v1.py", "neighbor_margin_objective_v1.py",
    "supervise_hardest_record_color_v1.py", "audit_hardest_record_color_preparation_v1.py", "dev-next-iteration-analysis-v13.md",
)}
FILES.update({
    "policy.json": HERE / "hardest-record-color-policy-v1.json",
    "independent-development-validation-lower-lr-v2.json": HERE / "remote-evidence"
    / "length-adaptation-evaluation-v3/independent-development-validation.json",
})
EXPECTED_FILES = frozenset(FILES)


def serialized(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load local source contract")
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def build_bundle(phase: str) -> dict[str, Any]:
    if phase not in PHASES or set(FILES) != EXPECTED_FILES:
        raise ValueError("hardest-record-color phase or source inventory differs")
    raw = {name: path.read_bytes() for name, path in FILES.items()}
    for name, contents in raw.items():
        if Path(name).name != name:
            raise ValueError("source filename must be a basename")
        if name.endswith(".py"):
            ast.parse(contents)
    manifest = {"version": SOURCE, "files": {
        name: hashlib.sha256(contents).hexdigest() for name, contents in raw.items()}}
    policy = json.loads(raw["policy.json"])
    trainer = load_module("hardest_record_color_deployment_trainer", FILES["train_hardest_record_color_v1.py"])
    supervisor = load_module("hardest_record_color_deployment_supervisor", FILES["supervise_hardest_record_color_v1.py"])
    trainer._validate_policy_fields(policy)
    if supervisor.MANIFEST_FILES != EXPECTED_FILES:
        raise ValueError("supervisor source inventory differs")
    for field, name in {
        "candidate_script_sha256": "train_hardest_record_color_v1.py",
        "objective_script_sha256": "hardest_record_color_objective_v1.py",
        "neighbor_margin_objective_script_sha256": "neighbor_margin_objective_v1.py",
        "plan_sha256": "dev-next-iteration-analysis-v13.md",
        "rationale_sha256": "dev-next-iteration-analysis-v13.md",
        "lower_lr_audit_sha256": "independent-development-validation-lower-lr-v2.json",
    }.items():
        if policy.get(field) != manifest["files"][name]:
            raise ValueError("policy source binding differs: " + field)
    if policy.get("attention_audit_sha256") != ATTENTION_AUDIT_SHA256:
        raise ValueError("completed attention audit binding differs")
    return {
        "root": ROOT, "source": SOURCE, "candidate": CANDIDATE, "phase": phase,
        "manifest": manifest, "manifest_sha256": hashlib.sha256(serialized(manifest)).hexdigest(),
        "policy_sha256": manifest["files"]["policy.json"],
        "files": {name: base64.b64encode(contents).decode() for name, contents in raw.items()},
    }


REMOTE = r'''
import ast, base64, fcntl, hashlib, importlib.util, json, os, subprocess, sys, time, traceback
from pathlib import Path
bundle = json.loads(base64.b64decode(__BUNDLE__))
root = Path(bundle["root"]); source = root / bundle["source"]; candidate = bundle["candidate"]; phase = bundle["phase"]
expected_files = {"train_hardest_record_color_v1.py", "hardest_record_color_objective_v1.py", "neighbor_margin_objective_v1.py",
    "supervise_hardest_record_color_v1.py", "audit_hardest_record_color_preparation_v1.py", "policy.json",
    "independent-development-validation-lower-lr-v2.json", "dev-next-iteration-analysis-v13.md"}
manifest = bundle["manifest"]
def serialized(value): return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + chr(10)).encode()
def read(path): return json.loads(path.read_text())
def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""): digest.update(chunk)
    return digest.hexdigest()
def write(path, value):
    with path.open("xb") as stream: stream.write(serialized(value))
def absent(paths):
    existing = [str(path) for path in paths if path.exists() or path.is_symlink()]
    if existing: raise FileExistsError("preserve attempted hardest-record-color phase: " + ", ".join(existing))
def phase_name(value): return {"prepare": "prepare-" + candidate, "audit": "audit-" + candidate, "gpu": candidate}[value]
def launch_paths(value):
    name = phase_name(value)
    return [root / (name + suffix) for suffix in
        ("-launch-reserved.json", "-launch.json", "-launch-FAILED.json", "-supervisor.log", "-supervisor.json", "-FAILED.json")]
if (bundle["source"] != "hardest-record-color-src-v1" or candidate != "hardest-record-color-v1" or phase not in ("deploy", "prepare", "audit", "gpu")
        or set(bundle) != {"root", "source", "candidate", "phase", "manifest", "manifest_sha256", "policy_sha256", "files"}
        or manifest.get("version") != source.name or set(manifest.get("files", {})) != expected_files
        or set(bundle["files"]) != expected_files
        or hashlib.sha256(serialized(manifest)).hexdigest() != bundle["manifest_sha256"]
        or manifest["files"]["policy.json"] != bundle["policy_sha256"]):
    raise ValueError("hardest-record-color bundle identity/inventory/hash differs")
for key in ("CUBLAS_WORKSPACE_CONFIG", "CUDA_LAUNCH_BLOCKING", "NVIDIA_TF32_OVERRIDE"):
    if key in os.environ: raise RuntimeError("unexpected numerical override: " + key)
os.environ.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8",
    "USE_TF": "0", "USE_FLAX": "0", "TOKENIZERS_PARALLELISM": "false", "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONHASHSEED": "0", "HF_HUB_OFFLINE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
sys.dont_write_bytecode = True
lock = (root / "h100-campaign.lock").open("a+")
fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
absent([root / candidate / stage for stage in ("development", "final")])
if sha(root / "attention-response-evaluation-v1/independent-development-validation.json") != "265f577b8abe9b749af3d4b6e2f50083d0993d012c0fbe9497685a4cb56b0aa4":
    raise ValueError("staged completed attention audit differs")
for relative, expected in __CURRENT_EVIDENCE__.items():
    if sha(root / relative) != expected:
        raise ValueError("completed record-order or diagnostic evidence differs")
if (root / 'record-order-evaluation-v2/final').exists():
    raise ValueError("rejected predecessor final must remain unused")
base = {"pid": os.getpid(), "started": time.time(), "phase": phase, "candidate": candidate,
    "source_version": source.name, "source_manifest_sha256": bundle["manifest_sha256"],
    "policy_sha256": bundle["policy_sha256"], "lock_inode": os.fstat(lock.fileno()).st_ino}
deployment_path = root / (candidate + "-deployment.json")
if phase == "deploy":
    reserved = root / (candidate + "-deploy-reserved.json"); failed = root / (candidate + "-deploy-FAILED.json")
    absent([source, root / candidate, deployment_path, reserved, failed,
            *[path for value in ("prepare", "audit", "gpu") for path in launch_paths(value)],
            *[root / (candidate + "-" + stage + suffix) for stage in ("prepare", "smoke", "train") for suffix in (".log", "-exit.json")]])
    decoded = {}
    for name, encoded in bundle["files"].items():
        contents = base64.b64decode(encoded, validate=True)
        if Path(name).name != name or hashlib.sha256(contents).hexdigest() != manifest["files"][name]:
            raise ValueError("hardest-record-color source upload differs")
        if name.endswith(".py"): ast.parse(contents)
        decoded[name] = contents
    policy = json.loads(decoded["policy.json"])
    for field, name in {"candidate_script_sha256": "train_hardest_record_color_v1.py", "objective_script_sha256": "hardest_record_color_objective_v1.py",
            "neighbor_margin_objective_script_sha256": "neighbor_margin_objective_v1.py", "plan_sha256": "dev-next-iteration-analysis-v13.md",
            "rationale_sha256": "dev-next-iteration-analysis-v13.md", "lower_lr_audit_sha256": "independent-development-validation-lower-lr-v2.json"}.items():
        if policy.get(field) != manifest["files"][name]: raise ValueError("uploaded policy source binding differs")
    if (policy.get("candidate") != candidate or policy.get("source_version") != source.name
            or policy.get("schema_version") != "scale72-hardest-record-color-policy/v1"
            or policy.get("attention_audit_sha256") != sha(root / "attention-response-evaluation-v1/independent-development-validation.json")):
        raise ValueError("uploaded policy identity/evidence differs")
    write(reserved, {**base, "status": "deployment_reserved"})
    try:
        source.mkdir()
        for name, contents in decoded.items():
            with (source / name).open("xb") as stream: stream.write(contents)
            (source / name).chmod(0o444)
        write(source / "deployment-manifest.json", manifest); (source / "deployment-manifest.json").chmod(0o444)
        receipt = {**base, "status": "deployed", "finished": time.time(), "source": str(source),
            "reservation_sha256": sha(reserved), "private_tensors_transferred": False,
            "frozen_datasets_transferred": False, "files": manifest["files"]}
        write(deployment_path, receipt)
    except BaseException as exc:
        write(failed, {**base, "status": "failed", "error": repr(exc), "traceback": traceback.format_exc()})
        raise
else:
    if read(source / "deployment-manifest.json") != manifest or sha(source / "deployment-manifest.json") != bundle["manifest_sha256"]:
        raise ValueError("deployed source manifest differs")
    for name, digest in manifest["files"].items():
        if sha(source / name) != digest: raise ValueError("deployed source differs: " + name)
    deployment = read(deployment_path)
    if (deployment.get("status") != "deployed" or deployment.get("files") != manifest["files"]
            or deployment.get("source_manifest_sha256") != bundle["manifest_sha256"]
            or deployment.get("policy_sha256") != bundle["policy_sha256"] or deployment.get("source") != str(source)
            or deployment.get("private_tensors_transferred") is not False or deployment.get("frozen_datasets_transferred") is not False
            or deployment.get("reservation_sha256") != sha(root / (candidate + "-deploy-reserved.json"))):
        raise ValueError("completed source deployment receipt differs")
    absent([root / (candidate + "-deploy-FAILED.json")])
    reserved, launched, failed, log_path, supervisor_receipt, supervisor_failed = launch_paths(phase)
    absent(launch_paths(phase))
    write(reserved, {**base, "status": "launch_reserved", "deployment_receipt_sha256": sha(deployment_path)})
    child = None
    try:
        import torch
        if torch.cuda.is_initialized(): raise RuntimeError("CPU launch admission began with CUDA initialized")
        path = source / "supervise_hardest_record_color_v1.py"
        spec = importlib.util.spec_from_file_location("hardest_record_color_deployment_guard", path)
        if spec is None or spec.loader is None: raise RuntimeError("cannot import bound supervisor")
        supervisor = importlib.util.module_from_spec(spec); spec.loader.exec_module(supervisor)
        if supervisor.ROOT != root or supervisor.SOURCE != source or supervisor.OUTPUT != root / candidate or supervisor.MANIFEST_FILES != expected_files:
            raise ValueError("supervisor targets a different campaign/source inventory")
        source_bindings = supervisor.verify_source()
        if source_bindings[0] != bundle["manifest_sha256"]: raise ValueError("verified source manifest differs")
        if phase == "prepare":
            absent([root / candidate]); supervisor.require_fresh_stage("prepare")
            admission = {"cpu_only": True}
        elif phase == "audit":
            supervisor.verify_preparation_receipt(bundle["manifest_sha256"])
            absent([root / candidate / "prepare/independent-audit.json"])
            admission = {"cpu_only": True}
        else:
            supervisor.verify_independent_preparation(bundle["manifest_sha256"])
            supervisor.require_fresh_stage("smoke"); supervisor.require_fresh_stage("train")
            admission = supervisor.gpu_admission()
        if torch.cuda.is_initialized(): raise RuntimeError("CPU launch admission initialized CUDA")
        if supervisor.verify_source() != source_bindings or sha(source / "policy.json") != bundle["policy_sha256"]:
            raise ValueError("source or policy changed during admission")
        command = [str(root / "runtime-v2/bin/python"), "-u", str(path), "--phase", phase]
        with log_path.open("x") as log:
            # The supervisor reacquires this lock and rechecks all proofs before any model work.
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            child = subprocess.Popen(command, cwd=source, env=dict(os.environ), stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        receipt = {**base, "status": "launched", "worker_pid": child.pid, "finished": time.time(),
            "command": command, "admission": admission, "source_bindings": source_bindings,
            "cuda_initialized": False, "deployment_receipt_sha256": sha(deployment_path), "reservation_sha256": sha(reserved)}
        write(launched, receipt)
    except BaseException as exc:
        write(failed, {**base, "status": "failed", "worker_pid": child.pid if child is not None else None,
            "finished": time.time(), "error": repr(exc), "traceback": traceback.format_exc()})
        raise
print(json.dumps(receipt, sort_keys=True))
'''


def render_remote(bundle: dict[str, Any]) -> str:
    encoded = base64.b64encode(json.dumps(bundle, allow_nan=False).encode()).decode()
    result = REMOTE.replace("__BUNDLE__", repr(encoded)).replace("__CURRENT_EVIDENCE__", repr(CURRENT_EVIDENCE))
    ast.parse(result)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    phase = parser.parse_args(argv).phase
    output = HERE / "remote-evidence" / f"{CANDIDATE}-{phase}-receipt.json"
    reserved = output.with_name(f"{CANDIDATE}-{phase}-client-RESERVED.json")
    failed = output.with_name(f"{CANDIDATE}-{phase}-client-FAILED.json")
    if any(path.exists() for path in (output, reserved, failed)):
        raise FileExistsError("preserve local phase attempt")
    bundle = build_bundle(phase)
    output.parent.mkdir(parents=True, exist_ok=True)
    with reserved.open("xb") as stream:
        stream.write(serialized({"phase": phase, "source_manifest_sha256": bundle["manifest_sha256"], "policy_sha256": bundle["policy_sha256"]}))
    try:
        result = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=20",
             "-o", "ServerAliveCountMax=3", HOST, "env", "CUDA_VISIBLE_DEVICES=", "PYTHONDONTWRITEBYTECODE=1",
             "PYTHONHASHSEED=0", f"{ROOT}/runtime-v2/bin/python", "-"],
            input=render_remote(bundle), text=True, capture_output=True, timeout=600)
        if result.returncode:
            raise RuntimeError(result.stderr)
        receipt = json.loads(result.stdout)
        if receipt.get("source_manifest_sha256") != bundle["manifest_sha256"] or receipt.get("policy_sha256") != bundle["policy_sha256"]:
            raise ValueError("remote receipt source/policy binding differs")
        with output.open("xb") as stream:
            stream.write(serialized(receipt))
    except BaseException as exc:
        with failed.open("xb") as stream:
            stream.write(serialized({"phase": phase, "error": repr(exc), "remote_state_must_be_inspected": True}))
        raise
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
