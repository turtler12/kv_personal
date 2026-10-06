"""Deploy and launch the once-only early-layer paired diagnostic on the original host."""
from __future__ import annotations

import argparse
import base64
import hashlib
import inspect
import json
from pathlib import Path
import re
import time
from typing import Any

import retrieve_record_order_training_v1 as transfer


HERE = Path(__file__).resolve().parent
ROOT = "/home/ubuntu/cross-family-scale72-20261003"
HOST = "ubuntu@209.20.157.40"
SOURCE = "early-layer-paired-src-v1"
OUTPUT = "early-layer-paired-v1"
MACHINE_ID_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
MANIFEST_SHA256: str | None = "4544867dbd4a48e381c89ceb6c9ed2521f90e373daa6b7a81ea61b828e957b42"
SOURCE_HASHES: dict[str, str | None] = {
    "diagnostic_early_layer_paired_v1.py": "ded11f2cbb4bf9cd1e184c4f29addc1f54aee1992afcc579c62e5d99c038b588",
    "supervise_early_layer_paired_v1.py": "0a81d0f7eb9c54026ebc1d1314ad7babefb4cca1653f51a1b0165cd0a5fff314",
    "policy.json": "8a480c0423e3a7f244f47a9cbb08f36fa9a15f5c7ca6285801198d772c1a62d0",
    "dev-next-iteration-analysis-v14.md": "d37b92f8bff988fa1451528881d5a8e766dc76d802c6a7e70084df36def5f255",
    "independent-development-validation.json": "47626d45e6eabca058f2c4ceeb00d4b234bd7cb6bb462483ed1bee6b0bd4c9da",
}
MANIFEST_FILE = HERE / "deployment-manifest-early-layer-paired-v1.json"
LOCAL_FILES = {
    "diagnostic_early_layer_paired_v1.py": HERE / "diagnostic_early_layer_paired_v1.py",
    "supervise_early_layer_paired_v1.py": HERE / "supervise_early_layer_paired_v1.py",
    "policy.json": HERE / "early-layer-paired-policy-v1.json",
    "dev-next-iteration-analysis-v14.md": HERE / "dev-next-iteration-analysis-v14.md",
    "independent-development-validation.json": HERE / "remote-evidence"
    / "hardest-record-color-evaluation-v1/independent-development-validation.json",
}
AUDIT = "hardest-record-color-evaluation-v1/independent-development-validation.json"
AUDIT_SHA256 = "47626d45e6eabca058f2c4ceeb00d4b234bd7cb6bb462483ed1bee6b0bd4c9da"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def require_pins() -> None:
    values = (MANIFEST_SHA256, *SOURCE_HASHES.values())
    if any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
           for value in values):
        raise RuntimeError("reviewed early-layer source pins are unresolved")


def safe(root: Path, relative: str) -> Path:
    path = root.resolve() / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts or path.resolve() != path:
        raise ValueError("unsafe or symlinked diagnostic path")
    return path


def verify_machine() -> None:
    if hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest() != MACHINE_ID_SHA256:
        raise ValueError("early-layer diagnostic requires the original machine")


def verify_prerequisites(root: Path, policy_raw: bytes, audit_raw: bytes,
                         allow_missing_audit: bool = False) -> dict[str, Any]:
    verify_machine()
    if (hashlib.sha256(policy_raw).hexdigest() != SOURCE_HASHES["policy.json"]
            or hashlib.sha256(audit_raw).hexdigest() != AUDIT_SHA256):
        raise ValueError("frozen diagnostic policy or audit payload differs")
    policy, audit = json.loads(policy_raw), json.loads(audit_raw)
    canonical = safe(root, AUDIT)
    if canonical.exists() and (sha(canonical) != AUDIT_SHA256 or canonical.read_bytes() != audit_raw):
        raise ValueError("canonical hardest-record-color audit differs")
    if not canonical.exists() and not allow_missing_audit:
        raise ValueError("canonical hardest-record-color audit is missing")
    if (policy.get("campaign") != OUTPUT or policy.get("source_version") != SOURCE
            or policy.get("independent_audit_sha256") != AUDIT_SHA256
            or policy.get("requests") != 2816 or policy.get("training") is not False
            or policy.get("final_data_access") is not False
            or policy.get("cuda_visible_devices") != "0,1,2,3"
            or audit.get("protocol_valid") is not True
            or audit.get("scientific_acceptance_passed") is not False):
        raise ValueError("frozen diagnostic identity differs")
    inputs = policy.get("input_sha256")
    if not isinstance(inputs, dict):
        raise ValueError("frozen diagnostic input map differs")
    for relative, digest in inputs.items():
        if sha(safe(root, relative)) != digest:
            raise ValueError("completed original-host input differs: " + relative)
    if inputs.get("hardest-record-color-evaluation-v1/development/paired-cases.json") != audit.get(
            "paired_cases_sha256"):
        raise ValueError("paired cases are not canonical-audit derived")
    evaluation = "hardest-record-color-evaluation-v1"
    forbidden = [safe(root, f"{evaluation}/final")]
    forbidden += [safe(root, f"{evaluation}-final{suffix}") for suffix in (
        "-supervisor.json", "-exit.json", "-FAILED.json", ".log", "-supervisor.log",
        "-launch.json", "-launch-reserved.json", "-launch-FAILED.json",
    )]
    if any(path.exists() for path in forbidden):
        raise ValueError("early-layer diagnostic refuses final artifacts")
    return {"policy_sha256": hashlib.sha256(policy_raw).hexdigest(),
            "independent_audit_sha256": AUDIT_SHA256, "input_sha256": dict(inputs)}


def source_binding(root: Path) -> dict[str, Any]:
    require_pins()
    source = safe(root, SOURCE)
    manifest = source / "deployment-manifest.json"
    if (sha(manifest) != MANIFEST_SHA256
            or read(manifest) != {"version": SOURCE, "files": SOURCE_HASHES}
            or set(path.name for path in source.iterdir()) != {*SOURCE_HASHES, "deployment-manifest.json"}
            or any(sha(source / name) != digest for name, digest in SOURCE_HASHES.items())):
        raise ValueError("immutable early-layer source differs")
    return {"source_version": SOURCE, "source_manifest_sha256": MANIFEST_SHA256,
            "source_files_sha256": dict(SOURCE_HASHES)}


def remote_action(payload: dict[str, Any]) -> dict[str, Any]:
    import fcntl
    import importlib.util
    import os
    import subprocess
    import sys

    require_pins()
    verify_machine()
    root = Path(ROOT)
    phase = payload.get("phase")
    if phase not in {"deploy", "launch"}:
        raise ValueError("only deploy and launch are authorized")
    if payload.get("manifest_sha256") != MANIFEST_SHA256 or payload.get("files") != SOURCE_HASHES:
        raise ValueError("diagnostic payload pins differ")
    manifest_raw = base64.b64decode(payload["manifest"], validate=True)
    if (hashlib.sha256(manifest_raw).hexdigest() != MANIFEST_SHA256
            or json.loads(manifest_raw) != {"version": SOURCE, "files": SOURCE_HASHES}):
        raise ValueError("diagnostic manifest payload differs")
    policy_raw = base64.b64decode(payload["policy"], validate=True)
    audit_raw = base64.b64decode(payload["audit"], validate=True)
    lock = safe(root, "h100-campaign.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    anchors = verify_prerequisites(root, policy_raw, audit_raw, phase == "deploy")
    source, output = safe(root, SOURCE), safe(root, OUTPUT)
    deployment = safe(root, f"{SOURCE}-deployment.json")
    if phase == "deploy":
        reserved = safe(root, f"{SOURCE}-deploy-RESERVED.json")
        failed = safe(root, f"{SOURCE}-deploy-FAILED.json")
        if any(path.exists() for path in (source, output, deployment, reserved, failed)):
            raise FileExistsError("diagnostic source deployment already attempted")
        decoded = {name: base64.b64decode(raw, validate=True) for name, raw in payload["source"].items()}
        if (set(decoded) != set(SOURCE_HASHES)
                or any(hashlib.sha256(raw).hexdigest() != SOURCE_HASHES[name]
                       for name, raw in decoded.items())):
            raise ValueError("diagnostic source payload differs")
        attempt = {"phase": phase, "started": time.time(), "lock_inode": os.fstat(lock.fileno()).st_ino,
                   "source_manifest_sha256": MANIFEST_SHA256, **anchors}
        write(reserved, attempt)
        try:
            canonical = safe(root, AUDIT)
            if not canonical.exists():
                canonical.parent.mkdir(parents=True, exist_ok=True)
                with canonical.open("xb") as stream:
                    stream.write(audit_raw)
                canonical.chmod(0o444)
            source.mkdir()
            for name, raw in {**decoded, "deployment-manifest.json": manifest_raw}.items():
                with (source / name).open("xb") as stream:
                    stream.write(raw)
                (source / name).chmod(0o444)
            source.chmod(0o555)
            result = {**attempt, **source_binding(root), "status": "deployed", "finished": time.time(),
                      "reservation_sha256": sha(reserved), "diagnostic_launched": False,
                      "checkpoint_payloads_transferred": False, "private_tensors_transferred": False,
                      "frozen_datasets_transferred": False, "private_training_arrays_transferred": False,
                      "final_artifacts_transferred": False}
            write(deployment, result)
            return result
        except BaseException as error:
            write(failed, {**attempt, "error": repr(error), "finished": time.time()})
            raise
    binding = source_binding(root)
    deployed = read(deployment)
    if any(deployed.get(key) != value for key, value in {**anchors, **binding}.items()):
        raise ValueError("deployment receipt differs")
    supervisor_path = source / "supervise_early_layer_paired_v1.py"
    spec = importlib.util.spec_from_file_location("early_layer_launch_guard", supervisor_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import deployed diagnostic supervisor")
    supervisor = importlib.util.module_from_spec(spec)
    previous_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(supervisor)
        supervisor.verify_source()
        guard = supervisor.evaluation_guard()
        guard.require_unset_numerical_overrides()
        guard.verify_sources()
        guard.verify_completed_training(guard.evaluator_module())
        admission = guard.gpu_admission()
    finally:
        sys.dont_write_bytecode = previous_bytecode
    reserved = safe(root, f"{OUTPUT}-launch-RESERVED.json")
    failed = safe(root, f"{OUTPUT}-launch-FAILED.json")
    launch = safe(root, f"{OUTPUT}-launch.json")
    attempted = [output, reserved, failed, launch] + [safe(root, f"{OUTPUT}{suffix}") for suffix in (
        "-supervisor.json", "-exit.json", "-FAILED.json", "-worker.log", "-launcher.log")]
    if any(path.exists() for path in attempted):
        raise FileExistsError("diagnostic launch already attempted")
    command = [str(root / "runtime-v2/bin/python"), "-u", str(supervisor_path)]
    attempt = {"phase": phase, "started": time.time(), **binding, **anchors,
               "deployment_receipt_sha256": sha(deployment), "admission": admission,
               "lock_inode": os.fstat(lock.fileno()).st_ino}
    write(reserved, attempt)
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8",
               "USE_TF": "0", "USE_FLAX": "0", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"}
        with safe(root, f"{OUTPUT}-launcher.log").open("x") as log:
            child = subprocess.Popen(command, cwd=source, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        result = {**attempt, "status": "launched", "pid": child.pid,
                  "reservation_sha256": sha(reserved), "finished": time.time()}
        write(launch, result)
        return result
    except BaseException as error:
        write(failed, {**attempt, "error": repr(error), "finished": time.time()})
        raise


def build_bundle(phase: str) -> dict[str, Any]:
    require_pins()
    if phase not in {"deploy", "launch"}:
        raise ValueError("only deploy and launch are authorized")
    manifest = MANIFEST_FILE.read_bytes()
    if (hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256
            or json.loads(manifest) != {"version": SOURCE, "files": SOURCE_HASHES}):
        raise ValueError("reviewed source manifest pin differs")
    policy = LOCAL_FILES["policy.json"].read_bytes()
    audit = LOCAL_FILES["independent-development-validation.json"].read_bytes()
    bundle: dict[str, Any] = {"phase": phase, "manifest": base64.b64encode(manifest).decode(),
                              "manifest_sha256": MANIFEST_SHA256, "files": SOURCE_HASHES,
                              "policy": base64.b64encode(policy).decode(),
                              "audit": base64.b64encode(audit).decode()}
    if phase == "deploy":
        bundle["source"] = {}
        for name, expected in SOURCE_HASHES.items():
            raw = LOCAL_FILES[name].read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("local reviewed diagnostic source differs: " + name)
            bundle["source"][name] = base64.b64encode(raw).decode()
    return bundle


def remote_prelude() -> str:
    constants = {name: globals()[name] for name in (
        "ROOT", "SOURCE", "OUTPUT", "MACHINE_ID_SHA256", "MANIFEST_SHA256", "SOURCE_HASHES",
        "AUDIT", "AUDIT_SHA256")}
    return ("import base64,hashlib,json,re,time\nfrom pathlib import Path\nfrom typing import Any\n"
            + "\n".join(f"{key}={value!r}" for key, value in constants.items()) + "\n"
            + "\n".join(inspect.getsource(function) for function in
                        (sha, read, write, require_pins, safe, verify_machine,
                         verify_prerequisites, source_binding)))


def render_remote(payload: dict[str, Any]) -> str:
    return (remote_prelude() + "\n" + inspect.getsource(remote_action)
            + "\nprint(json.dumps(remote_action(" + repr(payload) + "),sort_keys=True,allow_nan=False))\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("deploy", "launch"))
    args = parser.parse_args(argv)
    payload = build_bundle(args.phase)
    evidence = HERE / "remote-evidence"
    prefix = f"{OUTPUT}-{args.phase}-client"
    reserved, failed, receipt = (evidence / f"{prefix}-{kind}.json"
                                 for kind in ("RESERVED", "FAILED", "receipt"))
    if any(path.exists() for path in (reserved, failed, receipt)):
        raise FileExistsError("diagnostic client phase already attempted; inspect preserved evidence")
    write(reserved, {"phase": args.phase, "started": time.time(), "manifest_sha256": MANIFEST_SHA256})
    try:
        result = transfer.run_remote(render_remote(payload))
        write(receipt, result)
    except BaseException as error:
        write(failed, {"error": repr(error), "remote_state_must_be_inspected": True})
        raise
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
