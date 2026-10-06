"""Deploy frozen evaluation source, verify training on CPU, or launch development once."""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any


HERE = Path(__file__).resolve().parent
ROOT = "/home/ubuntu/cross-family-scale72-20261003"
HOST = "ubuntu@209.20.157.40"
SOURCE = "record-order-evaluation-src-v2"
CANDIDATE = "record-order-evaluation-v2"
PHASES = ("deploy", "preflight", "development")
EVALUATION_MANIFEST_SHA256 = "4455c86b3fd167582504d88b555eb682eeca9ec3175399d3155586c4938944e9"
TRAINING_MANIFEST_SHA256 = "fc3d560b98b8cb164fdb7e1865c4cf3fe5f14d6267126e51b5d76a7f8bf5ef66"
TRAINING_CONFIG_SHA256 = "c1a468265c3c8241c66c8b15676d3512546bb05ba31b5f5ccf584ea9abc260c5"
SOURCE_HASHES = {
    "evaluate_record_order_v2.py":
        "52108f4d03a4517bc5db70018aa2ccffd8c6d38aec1498bb5510b71583160b28",
    "supervise_record_order_evaluation_v2.py":
        "e5504965f37dffe2265a08f5699f83fb88eea20d4e7695d309da82eb6c680efe",
}
FILES = {name: HERE / name for name in SOURCE_HASHES}


REMOTE = r'''
import ast, base64, fcntl, hashlib, importlib.util, json, os, subprocess, sys, time, traceback
from pathlib import Path

bundle = json.loads(base64.b64decode(__BUNDLE__))
root = Path(bundle["root"])
source = root / bundle["source"]
candidate = bundle["candidate"]
phase = bundle["phase"]
if (bundle["source"] != "record-order-evaluation-src-v2"
        or candidate != "record-order-evaluation-v2"
        or phase not in ("deploy", "preflight", "development")):
    raise ValueError("evaluation deployment identity or phase differs")
expected_files = {"evaluate_record_order_v2.py", "supervise_record_order_evaluation_v2.py"}
manifest = bundle["manifest"]
if (manifest.get("version") != source.name or set(manifest.get("files", {})) != expected_files
        or set(bundle["files"]) != expected_files):
    raise ValueError("evaluation source file set differs")
pins = bundle["pins"]
manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + chr(10)).encode()
if hashlib.sha256(manifest_bytes).hexdigest() != pins["evaluation_manifest_sha256"]:
    raise ValueError("frozen evaluation manifest differs")

def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def read(path):
    return json.loads(path.read_text())

def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write(chr(10))

def require_absent(paths):
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError("preserve prior evaluation attempt: " + ", ".join(existing))

RECOVERY = {'artifact_sha256': {'record-order-evaluation-v1-deployment.json': '98b46c0a793c4cdbba52dcc9e3bbb3907adb48f45b5b99ffcb39b39387c0b7a3', 'record-order-evaluation-v1-preflight-FAILED.json': '99474c6139a03efed53d1914ff7de65cf5110c28753206737f616c2dc763cf08', 'record-order-evaluation-v1-preflight-reserved.json': '53e8465f2c54cde0387d5a6afa2ab59e95a110d2be678cc52ed2a73b842cd8bf'}, 'failure_error': 'ModuleNotFoundError("No module named \'record_order_objective_v1\'")', 'failure_stage': 'cpu_preflight', 'predecessor_campaign': 'record-order-evaluation-v1', 'predecessor_gpu_evaluation_started': False, 'predecessor_source_manifest_sha256': '5b70c9697b8556ff4fcf876e84a8b6d20cb96f84debd2e6d05b8557ff02d9fbc', 'schema_version': 'scale72-record-order-runtime-recovery/v1', 'training_reused_without_modification': True, 'validation_passed': True}

def verify_runtime_recovery():
    for name, expected in RECOVERY["artifact_sha256"].items():
        if sha(root / name) != expected:
            raise RuntimeError("frozen predecessor failure evidence differs: " + name)
    deployment = read(root / "record-order-evaluation-v1-deployment.json")
    reserved = read(root / "record-order-evaluation-v1-preflight-reserved.json")
    failed = read(root / "record-order-evaluation-v1-preflight-FAILED.json")
    if (deployment.get("status") != "deployed"
            or deployment.get("source_manifest_sha256") != RECOVERY["predecessor_source_manifest_sha256"]
            or reserved.get("status") != "preflight_reserved" or failed.get("status") != "failed"
            or reserved.get("phase") != "preflight" or failed.get("phase") != "preflight"
            or failed.get("error") != RECOVERY["failure_error"]
            or reserved.get("campaign") != RECOVERY["predecessor_campaign"]
            or failed.get("campaign") != RECOVERY["predecessor_campaign"]
            or reserved.get("source_version") != "record-order-evaluation-src-v1"
            or failed.get("source_version") != "record-order-evaluation-src-v1"
            or reserved.get("deployment_receipt_sha256") != RECOVERY["artifact_sha256"]["record-order-evaluation-v1-deployment.json"]
            or failed.get("deployment_receipt_sha256") != reserved.get("deployment_receipt_sha256")
            or failed.get("source_bindings") != reserved.get("source_bindings")
            or failed.get("source_bindings", {}).get("evaluation_source_manifest_sha256") != RECOVERY["predecessor_source_manifest_sha256"]
            or failed.get("source_bindings", {}).get("training_source_manifest_sha256") != pins["training_manifest_sha256"]
            or failed.get("pid") != reserved.get("pid") or failed.get("started") != reserved.get("started")):
        raise RuntimeError("predecessor failure receipt chain differs")
    paths = [root / "record-order-evaluation-v1", root / "record-order-evaluation-v1-preflight.json"]
    for stage in ("development", "final"):
        paths += [root / ("record-order-evaluation-v1-" + stage + suffix) for suffix in
                  ("-supervisor.json", "-exit.json", "-FAILED.json", ".log", "-supervisor.log",
                   "-launch.json", "-launch-reserved.json", "-launch-FAILED.json")]
    require_absent(paths)
    return RECOVERY

def preflight_paths():
    return [root / (candidate + suffix) for suffix in
            ("-preflight-reserved.json", "-preflight.json", "-preflight-FAILED.json")]

def launch_paths():
    return [root / (candidate + "-development" + suffix) for suffix in
            ("-launch-reserved.json", "-launch.json", "-launch-FAILED.json", "-supervisor.log")]

def development_paths():
    return [root / candidate] + [root / (candidate + "-development" + suffix) for suffix in
            ("-supervisor.json", "-FAILED.json", ".log", "-exit.json")]

def configure_cpu_environment():
    for key in ("CUBLAS_WORKSPACE_CONFIG", "CUDA_LAUNCH_BLOCKING", "NVIDIA_TF32_OVERRIDE"):
        if key in os.environ:
            raise RuntimeError("unexpected numerical override: " + key)
    os.environ.update({
        "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8",
        "USE_TF": "0", "USE_FLAX": "0", "TOKENIZERS_PARALLELISM": "false",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": str(root / "src-v10/research"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    sys.dont_write_bytecode = True

def supervisor_module():
    path = source / "supervise_record_order_evaluation_v2.py"
    spec = importlib.util.spec_from_file_location("record_order_evaluation_deployment_guard", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import frozen evaluation supervisor")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if (Path(module.__file__).resolve() != path.resolve() or module.ROOT != root
            or module.SOURCE != source or module.OUTPUT != root / candidate):
        raise RuntimeError("evaluation supervisor targets a different campaign")
    module.require_unset_numerical_overrides()
    return module

def verify_cpu_training(supervisor):
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preflight began with CUDA initialized")
    training = supervisor.verify_completed_training(supervisor.evaluator_module())
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU training preflight initialized CUDA")
    if (training.get("candidate") != "record-order-v1"
            or training.get("config_sha256") != pins["training_config_sha256"]):
        raise RuntimeError("frozen completed training identity/config differs")
    return training

lock = (root / "h100-campaign.lock").open("a+")
fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
runtime_recovery = verify_runtime_recovery()
if phase == "deploy":
    deployment = root / (candidate + "-deployment.json")
    require_absent([source, deployment, *development_paths(), *preflight_paths(), *launch_paths()])
    decoded = {}
    for name, encoded in bundle["files"].items():
        raw = base64.b64decode(encoded, validate=True)
        if Path(name).name != name or hashlib.sha256(raw).hexdigest() != manifest["files"][name]:
            raise ValueError("evaluation source upload checksum differs")
        ast.parse(raw)
        decoded[name] = raw
    source.mkdir()
    for name, raw in decoded.items():
        with (source / name).open("xb") as stream:
            stream.write(raw)
        (source / name).chmod(0o444)
    write(source / "deployment-manifest.json", manifest)
    (source / "deployment-manifest.json").chmod(0o444)
    receipt = {
        "status": "deployed", "time": time.time(), "source": str(source),
        "source_manifest_sha256": sha(source / "deployment-manifest.json"),
        "private_tensors_transferred": False, "frozen_datasets_transferred": False,
        "files": manifest["files"], "runtime_recovery": runtime_recovery,
    }
    write(deployment, receipt)
else:
    if read(source / "deployment-manifest.json") != manifest:
        raise ValueError("deployed evaluation manifest differs")
    for name, digest in manifest["files"].items():
        if sha(source / name) != digest:
            raise ValueError("deployed evaluation source differs: " + name)
    deployment_path = root / (candidate + "-deployment.json")
    deployment = read(deployment_path)
    if (deployment.get("status") != "deployed" or deployment.get("source") != str(source)
            or deployment.get("source_manifest_sha256") != sha(source / "deployment-manifest.json")
            or deployment.get("files") != manifest["files"]
            or deployment.get("private_tensors_transferred") is not False
            or deployment.get("frozen_datasets_transferred") is not False):
        raise RuntimeError("completed source deployment receipt differs")
    configure_cpu_environment()
    supervisor = supervisor_module()
    source_bindings = supervisor.verify_sources()
    if (source_bindings["evaluation_source_manifest_sha256"] != sha(source / "deployment-manifest.json")
            or source_bindings["evaluation_source_manifest_sha256"] != pins["evaluation_manifest_sha256"]
            or source_bindings["training_source_manifest_sha256"] != pins["training_manifest_sha256"]):
        raise ValueError("verified evaluation/training manifest differs")
    supervisor.require_fresh_phase("development")
    require_absent(launch_paths())
    base = {
        "pid": os.getpid(), "started": time.time(), "phase": phase, "campaign": candidate,
        "source_version": source.name, "source_bindings": source_bindings,
        "deployment_receipt_sha256": sha(deployment_path),
        "lock_inode": os.fstat(lock.fileno()).st_ino, "runtime_recovery": runtime_recovery,
    }
    if phase == "preflight":
        reserved, completed, failed = preflight_paths()
        require_absent([reserved, completed, failed])
        write(reserved, {**base, "status": "preflight_reserved"})
        try:
            training = verify_cpu_training(supervisor)
            if supervisor.verify_sources() != source_bindings:
                raise RuntimeError("evaluation source changed during CPU preflight")
            receipt = {
                **base, "status": "complete", "finished": time.time(),
                "cpu_only": True, "cuda_initialized": False, "verified_training": training,
                "reservation_sha256": sha(reserved),
            }
            write(completed, receipt)
        except BaseException as exc:
            write(failed, {**base, "status": "failed", "finished": time.time(),
                          "error": repr(exc), "traceback": traceback.format_exc()})
            raise
    else:
        preflight_reserved, preflight_path, preflight_failed = preflight_paths()
        require_absent([preflight_failed])
        preflight = read(preflight_path)
        reserved_preflight = read(preflight_reserved)
        if (preflight.get("status") != "complete" or preflight.get("phase") != "preflight"
                or preflight.get("campaign") != candidate or preflight.get("source_version") != source.name
                or preflight.get("cpu_only") is not True or preflight.get("cuda_initialized") is not False
                or preflight.get("source_bindings") != source_bindings
                or preflight.get("deployment_receipt_sha256") != sha(deployment_path)
                or preflight.get("reservation_sha256") != sha(preflight_reserved)
                or reserved_preflight.get("status") != "preflight_reserved"
                or reserved_preflight.get("source_bindings") != source_bindings):
            raise RuntimeError("completed CPU preflight differs")
        training = verify_cpu_training(supervisor)
        if preflight.get("verified_training") != training:
            raise RuntimeError("training evidence changed after CPU preflight")
        if supervisor.verify_sources() != source_bindings:
            raise RuntimeError("evaluation source changed during development admission")
        admission = supervisor.gpu_admission()
        command = [str(root / "runtime-v2/bin/python"), "-u",
                   str(source / "supervise_record_order_evaluation_v2.py"),
                   "--phase", "development"]
        reserved, launched, failed, log_path = launch_paths()
        reservation = {
            **base, "status": "launch_reserved", "command": command, "admission": admission,
            "preflight_sha256": sha(preflight_path), "verified_training": training,
        }
        write(reserved, reservation)
        try:
            with log_path.open("x") as log:
                # The supervisor reacquires the campaign lock and rechecks all admission proofs.
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
                child = subprocess.Popen(
                    command, cwd=source, env=dict(os.environ), stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
            receipt = {**reservation, "status": "launched", "worker_pid": child.pid,
                       "finished": time.time(), "reservation_sha256": sha(reserved)}
            write(launched, receipt)
        except BaseException as exc:
            write(failed, {**reservation, "status": "failed", "finished": time.time(),
                          "error": repr(exc), "traceback": traceback.format_exc()})
            raise
print(json.dumps(receipt, sort_keys=True))
'''


def build_bundle(phase: str) -> dict[str, Any]:
    if phase not in PHASES:
        raise ValueError("only deploy, preflight, and development phases are allowed")
    if set(FILES) != set(SOURCE_HASHES):
        raise ValueError("local evaluation source file set differs")
    payload = {}
    for name, path in FILES.items():
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != SOURCE_HASHES[name]:
            raise ValueError("frozen local evaluation source differs: " + name)
        ast.parse(raw)
        payload[name] = base64.b64encode(raw).decode()
    manifest = {"version": SOURCE, "files": dict(SOURCE_HASHES)}
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if hashlib.sha256(manifest_bytes).hexdigest() != EVALUATION_MANIFEST_SHA256:
        raise ValueError("frozen local evaluation manifest differs")
    return {
        "root": ROOT, "source": SOURCE, "candidate": CANDIDATE, "phase": phase,
        "manifest": manifest, "files": payload,
        "pins": {
            "evaluation_manifest_sha256": EVALUATION_MANIFEST_SHA256,
            "training_manifest_sha256": TRAINING_MANIFEST_SHA256,
            "training_config_sha256": TRAINING_CONFIG_SHA256,
        },
    }


def render_remote(bundle: dict[str, Any]) -> str:
    encoded = base64.b64encode(json.dumps(bundle, allow_nan=False).encode()).decode()
    script = REMOTE.replace("__BUNDLE__", repr(encoded))
    ast.parse(script)
    return script


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    phase = parser.parse_args(argv).phase
    out = HERE / "remote-evidence" / f"{CANDIDATE}-{phase}-receipt.json"
    if out.exists():
        raise FileExistsError("preserve existing local phase receipt: " + str(out))
    script = render_remote(build_bundle(phase))
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=20",
         "-o", "ServerAliveCountMax=3", HOST, "env", "CUDA_VISIBLE_DEVICES=",
         "PYTHONDONTWRITEBYTECODE=1", "PYTHONHASHSEED=0", f"{ROOT}/runtime-v2/bin/python", "-"],
        input=script, text=True, capture_output=True, timeout=600,
    )
    if result.returncode:
        raise RuntimeError(result.stderr)
    receipt = json.loads(result.stdout)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
