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
SOURCE = "hardest-record-color-evaluation-src-v1"
CANDIDATE = "hardest-record-color-evaluation-v1"
PHASES = ("deploy", "preflight", "development")
EVALUATION_MANIFEST_SHA256 = '2b2f9ef460d4079dba3d3e00022e81bbab71ee4ba6c2f453e19c7e9c199ed06f'
TRAINING_MANIFEST_SHA256 = "06565608728663d20a3c27aa3e07f6a679faa989eeee91b79dfa0d8e5b761184"
TRAINING_CONFIG_SHA256 = "b9e3a6afe77b6700e1ba3627502c22f1368e0c53cf67ee748c14f2205efae2e3"
TRAINING_DONE_SHA256 = 'aa1aac1c521f9eb0143d35d2b21115c95ce3c202b9dcd8faaa729408297b0c3c'
TRAINING_CHECKPOINT_SHA256 = {
    "step-00000.pt": "00c606e5e845bc4a0260da5638284516e1fcea3f8d97881db5019c84cf0f3db8",
    "step-00032.pt": "5bd31666f1cbcbb6ca0f635ed164ea1a0a27e95a08c29e866b543c1fbd12097c",
    "step-00064.pt": "2a1f949badf237775434b429f11fc62b1799dd7f5e3c5e77737ad8b89d1669d7",
    "step-00096.pt": "e765e262ef457144df08233bb3392078d1f0aaf87f2a568b7f940ccd3bac4425",
    "step-00128.pt": "5495bc4eacd2028bc75fca568210846bc7c0490305d29308bdd2b123b582f266"
}
PRODUCTION_MANIFEST_SHA256 = "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6"
HISTORICAL_CANONICAL_AUDIT = "record-order-evaluation-v2/independent-development-validation.json"
HISTORICAL_CANONICAL_AUDIT_SHA256 = "1ef88650fffb6849da27e15b02c78a8de4386e4be36278ada97f6cb1035e3f88"
SOURCE_HASHES: dict[str, str | None] = {
    "evaluate_hardest_record_color_v1.py": "0922941fc74e9e4af4b0099189bdfe4f567e53ec9c50971bdefeacca8d4ad608",
    "supervise_hardest_record_color_evaluation_v1.py": "045ee57cc83ef03a39fcf37701ccb1cd2c80b99c6e3bfc657e5965c9c890eaf3",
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
if (bundle["source"] != "hardest-record-color-evaluation-src-v1"
        or candidate != "hardest-record-color-evaluation-v1"
        or phase not in ("deploy", "preflight", "development")):
    raise ValueError("evaluation deployment identity or phase differs")
expected_files = {"evaluate_hardest_record_color_v1.py", "supervise_hardest_record_color_evaluation_v1.py"}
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

def verify_historical_canonical_audit():
    path = root / pins["historical_canonical_audit"]
    if sha(path) != pins["historical_canonical_audit_sha256"]:
        raise RuntimeError("historical canonical audit differs")
    audit = read(path)
    if (audit.get("campaign") != "record-order-evaluation-v2"
            or audit.get("protocol_valid") is not True
            or audit.get("scientific_acceptance_passed") is not False
            or audit.get("verdict") != "REJECTED.json"):
        raise RuntimeError("historical canonical audit identity/verdict differs")
    return {"path": pins["historical_canonical_audit"],
            "sha256": pins["historical_canonical_audit_sha256"],
            "campaign": audit["campaign"], "verdict": audit["verdict"]}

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
    path = source / "supervise_hardest_record_color_evaluation_v1.py"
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
    if (training.get("candidate") != "hardest-record-color-v1"
            or training.get("config_sha256") != pins["training_config_sha256"]
            or training.get("train_done_sha256") != pins["training_done_sha256"]
            or training.get("checkpoint_sha256") != pins["training_checkpoint_sha256"]):
        raise RuntimeError("frozen completed training identity/artifacts differ")
    return training

lock = (root / "h100-campaign.lock").open("a+")
fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
historical_canonical_audit = verify_historical_canonical_audit()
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
        "files": manifest["files"], "historical_canonical_audit": historical_canonical_audit,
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
            or source_bindings["training_source_manifest_sha256"] != pins["training_manifest_sha256"]
            or source_bindings["production_source_manifest_sha256"] != pins["production_manifest_sha256"]):
        raise ValueError("verified evaluation/training manifest differs")
    supervisor.require_fresh_phase("development")
    require_absent(launch_paths())
    base = {
        "pid": os.getpid(), "started": time.time(), "phase": phase, "campaign": candidate,
        "source_version": source.name, "source_bindings": source_bindings,
        "deployment_receipt_sha256": sha(deployment_path),
        "lock_inode": os.fstat(lock.fileno()).st_ino,
        "historical_canonical_audit": historical_canonical_audit,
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
                   str(source / "supervise_hardest_record_color_evaluation_v1.py"),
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
    unresolved = {
        "evaluation_manifest_sha256": EVALUATION_MANIFEST_SHA256,
        "training_config_sha256": TRAINING_CONFIG_SHA256,
        "training_done_sha256": TRAINING_DONE_SHA256,
        "training_checkpoint_sha256": TRAINING_CHECKPOINT_SHA256,
        **{f"source_hashes.{name}": digest for name, digest in SOURCE_HASHES.items()},
    }
    missing = sorted(name for name, value in unresolved.items() if value is None)
    if missing:
        raise RuntimeError("unresolved immutable evaluation pins: " + ", ".join(missing))
    assert EVALUATION_MANIFEST_SHA256 is not None
    assert TRAINING_CONFIG_SHA256 is not None
    assert TRAINING_DONE_SHA256 is not None
    if (not isinstance(TRAINING_CHECKPOINT_SHA256, dict)
            or set(TRAINING_CHECKPOINT_SHA256) != {
                f"step-{step:05d}.pt" for step in (0, 32, 64, 96, 128)
            }):
        raise ValueError("frozen five-checkpoint pin set differs")
    source_hashes = {name: digest for name, digest in SOURCE_HASHES.items()
                     if digest is not None}
    if set(FILES) != set(SOURCE_HASHES):
        raise ValueError("local evaluation source file set differs")
    payload = {}
    for name, path in FILES.items():
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != source_hashes[name]:
            raise ValueError("frozen local evaluation source differs: " + name)
        ast.parse(raw)
        payload[name] = base64.b64encode(raw).decode()
    manifest = {"version": SOURCE, "files": source_hashes}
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
            "training_done_sha256": TRAINING_DONE_SHA256,
            "training_checkpoint_sha256": TRAINING_CHECKPOINT_SHA256,
            "production_manifest_sha256": PRODUCTION_MANIFEST_SHA256,
            "historical_canonical_audit": HISTORICAL_CANONICAL_AUDIT,
            "historical_canonical_audit_sha256": HISTORICAL_CANONICAL_AUDIT_SHA256,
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
