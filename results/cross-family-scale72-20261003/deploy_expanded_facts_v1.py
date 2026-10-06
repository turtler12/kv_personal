"""Deploy or launch the once-only expanded-facts training candidate."""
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
SOURCE = "expanded-facts-src-v1"
OUTPUT = "expanded-facts-v1"
LOCK_ENV = "EXPANDED_FACTS_LOCK_FD"
MACHINE_ID_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
PLAN_SHA256 = "f0ed226167b5effac6bc6849b0e72dbc137c9528842f58f9a7b29f1a645eaa29"
EARLY_LAYER_AUDIT = "expanded-facts-src-v1/independent-early-layer-validation.json"
EARLY_LAYER_AUDIT_SHA256 = "a86be4c7551b1fc1720ddeea10394ebecf304bbfc063af542ba6560915acfc11"
HARDEST_AUDIT = "hardest-record-color-evaluation-v1/independent-development-validation.json"
HARDEST_AUDIT_SHA256 = "47626d45e6eabca058f2c4ceeb00d4b234bd7cb6bb462483ed1bee6b0bd4c9da"
MANIFEST_SHA256: str | None = "2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d"
SOURCE_HASHES: dict[str, str | None] = {
    "prepare_expanded_facts_v1.py": "526936d386d01ef6175d7aa78d07c9fb34d55e08208dc56070e7703f8ad32c7d",
    "build_expanded_facts_policy_v1.py": "ae46f1ca7ebb67e0b6bcb658eda34a116c6873251551c7ca0f909645bdf84aba",
    "build_training_identity_registry_v1.py": "a468f072cf4a66bbf6c7a4ef5c06bf4c41af64a22c9586ef3cc7fd926483200e",
    "audit_expanded_facts_preparation_v1.py": "f17508eeb65d3d6c99a9c55afcae1e5c8a0e16758dc08ff8bd227d8fdea79b2c",
    "train_expanded_facts_v1.py": "68e960ad8b5b2772d8b161fc5d2373c7846142f22bf4f352ea1145a3fd70de35",
    "supervise_expanded_facts_v1.py": "deff61712ad04869cf8521129c1de25ae8a849c4ffa21708e241290c270ea41f",
    "policy.json": "88a831a77866a538a1b5e6a242cf7ad0016e8c0984e44669773478a23a99ff03",
    "dev-next-iteration-analysis-v15.md": PLAN_SHA256,
    "independent-early-layer-validation.json": EARLY_LAYER_AUDIT_SHA256,
}
MANIFEST_FILE = HERE / "deployment-manifest-expanded-facts-v1.json"
LOCAL_FILES = {
    "prepare_expanded_facts_v1.py": HERE / "prepare_expanded_facts_v1.py",
    "build_expanded_facts_policy_v1.py": HERE / "build_expanded_facts_policy_v1.py",
    "build_training_identity_registry_v1.py": HERE / "build_training_identity_registry_v1.py",
    "audit_expanded_facts_preparation_v1.py": HERE / "audit_expanded_facts_preparation_v1.py",
    "train_expanded_facts_v1.py": HERE / "train_expanded_facts_v1.py",
    "supervise_expanded_facts_v1.py": HERE / "supervise_expanded_facts_v1.py",
    "policy.json": HERE / "expanded-facts-policy-v1.json",
    "dev-next-iteration-analysis-v15.md": HERE / "dev-next-iteration-analysis-v15.md",
    "independent-early-layer-validation.json": HERE / "independent-early-layer-validation.json",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def require_pins() -> None:
    if any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
           for value in (MANIFEST_SHA256, *SOURCE_HASHES.values())):
        raise RuntimeError("reviewed expanded-facts source pins are unresolved")


def safe(root: Path, relative: str) -> Path:
    path = root.resolve() / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts or path.resolve() != path:
        raise ValueError("unsafe or symlinked campaign path")
    return path


def verify_machine() -> None:
    if hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest() != MACHINE_ID_SHA256:
        raise ValueError("expanded-facts candidate requires the original machine")


def verify_prerequisites(root: Path, policy_raw: bytes, audit_raw: bytes) -> dict[str, Any]:
    verify_machine()
    if (hashlib.sha256(policy_raw).hexdigest() != SOURCE_HASHES["policy.json"]
            or hashlib.sha256(audit_raw).hexdigest() != EARLY_LAYER_AUDIT_SHA256):
        raise ValueError("expanded-facts policy or predecessor audit payload differs")
    policy, audit = json.loads(policy_raw), json.loads(audit_raw)
    if (audit.get("protocol_valid") is not True or audit.get("diagnostic_only") is not True
            or audit.get("final_data_used") is not False):
        raise ValueError("bundled early-layer diagnostic audit differs")
    if (policy.get("candidate") != OUTPUT or policy.get("source_version") != SOURCE
            or policy.get("plan_sha256") != PLAN_SHA256
            or policy.get("schema_version") != "scale72-expanded-facts-policy/v1"
            or policy.get("input_sha256", {}).get(EARLY_LAYER_AUDIT) != EARLY_LAYER_AUDIT_SHA256
            or policy.get("source_files_sha256")
            != {name: digest for name, digest in SOURCE_HASHES.items() if name != "policy.json"}):
        raise ValueError("expanded-facts policy identity differs")
    inputs = policy.get("input_sha256")
    if not isinstance(inputs, dict):
        raise ValueError("expanded-facts input bindings differ")
    for relative, digest in inputs.items():
        if relative == EARLY_LAYER_AUDIT:
            actual = hashlib.sha256(audit_raw).hexdigest()
        else:
            actual = sha(safe(root, relative))
        if actual != digest:
            raise ValueError("expanded-facts frozen input differs: " + relative)
    hard = read(safe(root, HARDEST_AUDIT))
    if (sha(safe(root, HARDEST_AUDIT)) != HARDEST_AUDIT_SHA256
            or policy.get("input_sha256", {}).get(HARDEST_AUDIT) != HARDEST_AUDIT_SHA256
            or hard.get("protocol_valid") is not True
            or hard.get("scientific_acceptance_passed") is not False):
        raise ValueError("canonical hardest-record-color rejection differs")
    done = safe(root, "early-layer-paired-v1/DONE.json")
    rows = safe(root, "early-layer-paired-v1/rows.jsonl")
    provenance = safe(root, "early-layer-paired-v1/provenance.json")
    done_value = read(done)
    if (sha(done) != audit.get("diagnostic_done_sha256")
            or sha(rows) != audit.get("rows_sha256")
            or done_value.get("rows_sha256") != sha(rows)
            or done_value.get("provenance_sha256") != sha(provenance)
            or done_value.get("requests") != 2816):
        raise ValueError("completed early-layer diagnostic anchors differ")
    for campaign in ("hardest-record-color-evaluation-v1", "early-layer-paired-v1", OUTPUT,
                     "expanded-facts-evaluation-v1"):
        if (safe(root, f"{campaign}/final").exists()
                or any(root.glob(f"{campaign}-final-*"))):
            raise ValueError("expanded-facts candidate refuses final artifacts")
    if safe(root, f"{OUTPUT}/development").exists():
        raise ValueError("expanded-facts candidate refuses development artifacts")
    return {"policy_sha256": hashlib.sha256(policy_raw).hexdigest(),
            "early_layer_audit_sha256": EARLY_LAYER_AUDIT_SHA256}


def source_binding(root: Path) -> dict[str, Any]:
    require_pins()
    source = safe(root, SOURCE)
    manifest = source / "deployment-manifest.json"
    if (sha(manifest) != MANIFEST_SHA256
            or read(manifest) != {"version": SOURCE, "files": SOURCE_HASHES}
            or set(path.name for path in source.iterdir()) != {*SOURCE_HASHES, "deployment-manifest.json"}
            or any(sha(source / name) != digest for name, digest in SOURCE_HASHES.items())):
        raise ValueError("immutable expanded-facts source differs")
    return {"source_version": SOURCE, "source_manifest_sha256": MANIFEST_SHA256,
            "source_files_sha256": dict(SOURCE_HASHES)}


def attempted_paths(root: Path) -> list[Path]:
    result = [safe(root, OUTPUT), safe(root, "training-identity-registry-v1"),
              safe(root, f"{OUTPUT}-launch-RESERVED.json"),
              safe(root, f"{OUTPUT}-launch.json"), safe(root, f"{OUTPUT}-launch-FAILED.json"),
              safe(root, f"{OUTPUT}-launcher.log"), safe(root, f"{OUTPUT}-supervisor.json"),
              safe(root, f"{OUTPUT}-FAILED.json")]
    for stage in ("registry", "prepare", "audit", "smoke", "train", "development", "final"):
        result.extend((safe(root, f"{OUTPUT}-{stage}.log"), safe(root, f"{OUTPUT}-{stage}-exit.json")))
    return result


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
        raise ValueError("expanded-facts payload pins differ")
    manifest_raw = base64.b64decode(payload["manifest"], validate=True)
    if (hashlib.sha256(manifest_raw).hexdigest() != MANIFEST_SHA256
            or json.loads(manifest_raw) != {"version": SOURCE, "files": SOURCE_HASHES}):
        raise ValueError("expanded-facts manifest payload differs")
    policy_raw = base64.b64decode(payload["policy"], validate=True)
    audit_raw = base64.b64decode(payload["audit"], validate=True)
    lock = safe(root, "h100-campaign.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    anchors = verify_prerequisites(root, policy_raw, audit_raw)
    source = safe(root, SOURCE)
    deployment = safe(root, f"{SOURCE}-deployment.json")
    if phase == "deploy":
        reserved = safe(root, f"{SOURCE}-deploy-RESERVED.json")
        failed = safe(root, f"{SOURCE}-deploy-FAILED.json")
        if any(path.exists() for path in (source, deployment, reserved, failed, *attempted_paths(root))):
            raise FileExistsError("expanded-facts deployment or candidate already attempted")
        decoded = {name: base64.b64decode(raw, validate=True) for name, raw in payload["source"].items()}
        if (set(decoded) != set(SOURCE_HASHES)
                or any(hashlib.sha256(raw).hexdigest() != SOURCE_HASHES[name]
                       for name, raw in decoded.items())):
            raise ValueError("expanded-facts source payload differs")
        for name, raw in decoded.items():
            if name.endswith(".py"):
                compile(raw, name, "exec")
        attempt = {"phase": phase, "started": time.time(), "lock_inode": os.fstat(lock.fileno()).st_ino,
                   "source_manifest_sha256": MANIFEST_SHA256, **anchors}
        write(reserved, attempt)
        try:
            source.mkdir()
            for name, raw in {**decoded, "deployment-manifest.json": manifest_raw}.items():
                with (source / name).open("xb") as stream:
                    stream.write(raw)
                (source / name).chmod(0o444)
            source.chmod(0o555)
            result = {**attempt, **source_binding(root), "status": "deployed", "finished": time.time(),
                      "reservation_sha256": sha(reserved), "training_launched": False,
                      "checkpoint_payloads_transferred": False, "private_tensors_transferred": False,
                      "private_training_arrays_transferred": False, "frozen_datasets_transferred": False,
                      "private_text_transferred": False, "final_artifacts_transferred": False}
            write(deployment, result)
            return result
        except BaseException as error:
            write(failed, {**attempt, "status": "failed", "error": repr(error), "finished": time.time()})
            raise
    binding = source_binding(root)
    deployed = read(deployment)
    if any(deployed.get(key) != value for key, value in {**anchors, **binding}.items()):
        raise ValueError("expanded-facts deployment receipt differs")
    if any(path.exists() for path in attempted_paths(root)):
        raise FileExistsError("expanded-facts launch already attempted")
    supervisor_path = source / "supervise_expanded_facts_v1.py"
    spec = importlib.util.spec_from_file_location("expanded_facts_launch_guard", supervisor_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import deployed expanded-facts supervisor")
    previous_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(supervisor := importlib.util.module_from_spec(spec))
        if (supervisor.ROOT != root or supervisor.SOURCE != source
                or supervisor.OUTPUT != safe(root, OUTPUT) or supervisor.MANIFEST_FILES != set(SOURCE_HASHES)):
            raise ValueError("expanded-facts supervisor targets differ")
        supervisor.verify_source()
        supervisor.refuse_forbidden_artifacts()
        for stage in ("registry", "prepare", "audit", "smoke", "train"):
            supervisor.require_fresh_stage(stage)
    finally:
        sys.dont_write_bytecode = previous_bytecode
    reserved = safe(root, f"{OUTPUT}-launch-RESERVED.json")
    failed = safe(root, f"{OUTPUT}-launch-FAILED.json")
    launch = safe(root, f"{OUTPUT}-launch.json")
    command = [str(root / "runtime-v2/bin/python"), "-u", str(supervisor_path)]
    attempt = {"phase": phase, "started": time.time(), **binding, **anchors,
               "deployment_receipt_sha256": sha(deployment), "lock_inode": os.fstat(lock.fileno()).st_ino}
    write(reserved, attempt)
    child = None
    try:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", LOCK_ENV: str(lock.fileno()),
               "SCALE72_IDENTITY_REGISTRY_LOCK_FD": str(lock.fileno()), "OMP_NUM_THREADS": "8",
               "MKL_NUM_THREADS": "8", "USE_TF": "0", "USE_FLAX": "0",
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"}
        with safe(root, f"{OUTPUT}-launcher.log").open("x") as log:
            child = subprocess.Popen(command, cwd=source, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                     pass_fds=(lock.fileno(),))
        result = {**attempt, "status": "launched", "pid": child.pid,
                  "reservation_sha256": sha(reserved), "finished": time.time()}
        write(launch, result)
        return result
    except BaseException as error:
        write(failed, {**attempt, "status": "failed", "pid": child.pid if child else None,
                       "error": repr(error), "finished": time.time()})
        raise


def build_bundle(phase: str) -> dict[str, Any]:
    require_pins()
    if phase not in {"deploy", "launch"}:
        raise ValueError("only deploy and launch are authorized")
    manifest = MANIFEST_FILE.read_bytes()
    if (hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256
            or json.loads(manifest) != {"version": SOURCE, "files": SOURCE_HASHES}):
        raise ValueError("reviewed expanded-facts manifest pin differs")
    policy = LOCAL_FILES["policy.json"].read_bytes()
    audit = LOCAL_FILES["independent-early-layer-validation.json"].read_bytes()
    bundle: dict[str, Any] = {"phase": phase, "manifest": base64.b64encode(manifest).decode(),
                              "manifest_sha256": MANIFEST_SHA256, "files": SOURCE_HASHES,
                              "policy": base64.b64encode(policy).decode(),
                              "audit": base64.b64encode(audit).decode()}
    if phase == "deploy":
        bundle["source"] = {}
        for name, expected in SOURCE_HASHES.items():
            raw = LOCAL_FILES[name].read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("local reviewed expanded-facts source differs: " + name)
            if name.endswith(".py"):
                compile(raw, name, "exec")
            bundle["source"][name] = base64.b64encode(raw).decode()
    return bundle


def remote_prelude() -> str:
    constants = {name: globals()[name] for name in (
        "ROOT", "SOURCE", "OUTPUT", "LOCK_ENV", "MACHINE_ID_SHA256", "PLAN_SHA256",
        "EARLY_LAYER_AUDIT", "EARLY_LAYER_AUDIT_SHA256", "HARDEST_AUDIT", "HARDEST_AUDIT_SHA256",
        "MANIFEST_SHA256", "SOURCE_HASHES")}
    return ("import base64,hashlib,json,re,time\nfrom pathlib import Path\nfrom typing import Any\n"
            + "\n".join(f"{key}={value!r}" for key, value in constants.items()) + "\n"
            + "\n".join(inspect.getsource(function) for function in
                        (sha, read, write, require_pins, safe, verify_machine, verify_prerequisites,
                         source_binding, attempted_paths)))


def render_remote(payload: dict[str, Any]) -> str:
    script = (remote_prelude() + "\n" + inspect.getsource(remote_action)
              + "\nprint(json.dumps(remote_action(" + repr(payload) + "),sort_keys=True,allow_nan=False))\n")
    compile(script, "expanded-facts-remote", "exec")
    return script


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
        raise FileExistsError("expanded-facts client phase already attempted")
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
