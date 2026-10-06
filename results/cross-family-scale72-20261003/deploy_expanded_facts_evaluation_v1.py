"""Deploy, preflight, or launch the once-only expanded-facts development evaluation."""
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
SOURCE = "expanded-facts-evaluation-src-v1"
OUTPUT = "expanded-facts-evaluation-v1"
TRAIN_SOURCE = "expanded-facts-src-v1"
TRAIN_OUTPUT = "expanded-facts-v1"
LOCK_ENV = "EXPANDED_FACTS_LOCK_FD"
MACHINE_ID_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
TRAINING_SOURCE_SHA256 = "2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d"
MANIFEST_SHA256: str | None = None
SOURCE_HASHES: dict[str, str | None] = {
    "evaluate_expanded_facts_v1.py": None,
    "supervise_expanded_facts_evaluation_v1.py": None,
}
TRAINING_CONFIG_SHA256: str | None = None
TRAINING_DONE_SHA256: str | None = None
TRAINING_CHECKPOINT_SHA256: dict[str, str | None] = {
    f"step-{step:05d}.pt": None for step in (0, 128, 256, 384, 512)
}
TRAINING_PROOF_SHA256: dict[str, str | None] = {
    "training-identity-registry-v1/DONE.json": None,
    "expanded-facts-v1/prepare/DONE.json": None,
    "expanded-facts-v1/prepare/independent-audit.json": None,
    "expanded-facts-v1/smoke/DONE.json": None,
    "expanded-facts-v1-supervisor.json": None,
    **{f"expanded-facts-v1-{stage}-exit.json": None
       for stage in ("registry", "prepare", "audit", "smoke", "train")},
}
MANIFEST_FILE = HERE / "deployment-manifest-expanded-facts-evaluation-v1.json"
LOCAL_FILES = {name: HERE / name for name in SOURCE_HASHES}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def require_pins() -> None:
    expected_checkpoints = {f"step-{step:05d}.pt" for step in (0, 128, 256, 384, 512)}
    expected_proofs = {
        "training-identity-registry-v1/DONE.json", "expanded-facts-v1/prepare/DONE.json",
        "expanded-facts-v1/prepare/independent-audit.json", "expanded-facts-v1/smoke/DONE.json",
        "expanded-facts-v1-supervisor.json",
        *{f"expanded-facts-v1-{stage}-exit.json"
          for stage in ("registry", "prepare", "audit", "smoke", "train")},
    }
    values = (MANIFEST_SHA256, *SOURCE_HASHES.values(), TRAINING_CONFIG_SHA256,
              TRAINING_DONE_SHA256, *TRAINING_CHECKPOINT_SHA256.values(),
              *TRAINING_PROOF_SHA256.values())
    if (set(SOURCE_HASHES) != {"evaluate_expanded_facts_v1.py", "supervise_expanded_facts_evaluation_v1.py"}
            or set(TRAINING_CHECKPOINT_SHA256) != expected_checkpoints
            or set(TRAINING_PROOF_SHA256) != expected_proofs
            or any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
                   for value in values)):
        raise RuntimeError("expanded-facts evaluation immutable pins are unresolved")


def safe(root: Path, relative: str) -> Path:
    path = root.resolve() / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts or path.resolve() != path:
        raise ValueError("unsafe or symlinked campaign path")
    return path


def verify_machine() -> None:
    if hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest() != MACHINE_ID_SHA256:
        raise ValueError("evaluation requires the original machine")


def source_binding(root: Path) -> dict[str, Any]:
    require_pins()
    source = safe(root, SOURCE)
    manifest = source / "deployment-manifest.json"
    if (sha(manifest) != MANIFEST_SHA256
            or read(manifest) != {"version": SOURCE, "files": SOURCE_HASHES}
            or set(path.name for path in source.iterdir()) != {*SOURCE_HASHES, "deployment-manifest.json"}
            or any(sha(source / name) != digest for name, digest in SOURCE_HASHES.items())):
        raise ValueError("immutable evaluation source differs")
    return {"source_version": SOURCE, "source_manifest_sha256": MANIFEST_SHA256,
            "source_files_sha256": dict(SOURCE_HASHES)}


def attempted_paths(root: Path) -> list[Path]:
    paths = [safe(root, OUTPUT), safe(root, f"{OUTPUT}-deploy.json"),
             safe(root, f"{OUTPUT}-development-supervisor.json"),
             safe(root, f"{OUTPUT}-development-exit.json"), safe(root, f"{OUTPUT}-development-FAILED.json"),
             safe(root, f"{OUTPUT}-development-supervisor.log"), safe(root, f"{OUTPUT}-launcher.log"),
             safe(root, f"{OUTPUT}-development-launch-RESERVED.json"),
             safe(root, f"{OUTPUT}-development-launch.json"),
             safe(root, f"{OUTPUT}-development-launch-FAILED.json")]
    paths.extend((safe(root, f"{OUTPUT}-final-supervisor.json"), safe(root, f"{OUTPUT}-final-exit.json"),
                  safe(root, f"{OUTPUT}-final-FAILED.json")))
    return paths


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
    if phase not in {"deploy", "preflight", "development"}:
        raise ValueError("only development evaluation phases are authorized")
    if payload.get("manifest_sha256") != MANIFEST_SHA256 or payload.get("files") != SOURCE_HASHES:
        raise ValueError("evaluation payload pins differ")
    manifest_raw = base64.b64decode(payload["manifest"], validate=True)
    if (hashlib.sha256(manifest_raw).hexdigest() != MANIFEST_SHA256
            or json.loads(manifest_raw) != {"version": SOURCE, "files": SOURCE_HASHES}):
        raise ValueError("evaluation manifest payload differs")
    lock = safe(root, "h100-campaign.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = safe(root, SOURCE)
    deployment = safe(root, f"{SOURCE}-deployment.json")
    if any(path.exists() for path in (safe(root, f"{OUTPUT}-final-supervisor.json"),
                                      safe(root, f"{OUTPUT}-final-exit.json"), safe(root, f"{OUTPUT}/final"))):
        raise FileExistsError("expanded-facts final evaluation artifacts are forbidden")
    if phase == "deploy":
        reserved = safe(root, f"{SOURCE}-deploy-RESERVED.json")
        failed = safe(root, f"{SOURCE}-deploy-FAILED.json")
        if any(path.exists() for path in (source, deployment, reserved, failed, *attempted_paths(root))):
            raise FileExistsError("evaluation source or attempt already exists")
        decoded = {name: base64.b64decode(raw, validate=True) for name, raw in payload["source"].items()}
        if set(decoded) != set(SOURCE_HASHES) or any(
                hashlib.sha256(raw).hexdigest() != SOURCE_HASHES[name] for name, raw in decoded.items()):
            raise ValueError("evaluation source payload differs")
        for name, raw in decoded.items():
            compile(raw, name, "exec")
        attempt = {"phase": phase, "started": time.time(), "lock_inode": os.fstat(lock.fileno()).st_ino,
                   "source_manifest_sha256": MANIFEST_SHA256}
        write(reserved, attempt)
        try:
            source.mkdir()
            for name, raw in {**decoded, "deployment-manifest.json": manifest_raw}.items():
                with (source / name).open("xb") as stream:
                    stream.write(raw)
                (source / name).chmod(0o444)
            source.chmod(0o555)
            result = {**attempt, **source_binding(root), "status": "deployed", "finished": time.time(),
                      "reservation_sha256": sha(reserved), "checkpoint_payloads_transferred": False,
                      "private_data_transferred": False, "final_artifacts_transferred": False}
            write(deployment, result)
            return result
        except BaseException as error:
            write(failed, {**attempt, "status": "failed", "error_type": type(error).__name__,
                           "error_sha256": hashlib.sha256(str(error).encode()).hexdigest()})
            raise
    binding = source_binding(root)
    deployed = read(deployment)
    if any(deployed.get(key) != value for key, value in binding.items()):
        raise ValueError("evaluation deployment receipt differs")
    preflight_reserved = safe(root, f"{OUTPUT}-preflight-RESERVED.json")
    preflight_receipt = safe(root, f"{OUTPUT}-preflight.json")
    preflight_failed = safe(root, f"{OUTPUT}-preflight-FAILED.json")
    preflight: dict[str, Any] = {}
    if phase == "preflight":
        if any(path.exists() for path in (preflight_reserved, preflight_receipt, preflight_failed)):
            raise FileExistsError("evaluation preflight already attempted")
        write(preflight_reserved, {"phase": phase, **binding, "started": time.time(),
                                   "deployment_receipt_sha256": sha(deployment)})
    else:
        if preflight_failed.exists() or not preflight_reserved.is_file() or not preflight_receipt.is_file():
            raise RuntimeError("completed CPU evaluation preflight is required")
        preflight = read(preflight_receipt)
        if (preflight.get("phase") != "preflight" or preflight.get("cpu_only") is not True
                or preflight.get("cuda_initialized") is not False
                or any(preflight.get(key) != value for key, value in binding.items())
                or preflight.get("reservation_sha256") != sha(preflight_reserved)
                or preflight.get("deployment_receipt_sha256") != sha(deployment)):
            raise RuntimeError("completed CPU evaluation preflight differs")
    supervisor_path = source / "supervise_expanded_facts_evaluation_v1.py"
    spec = importlib.util.spec_from_file_location("expanded_facts_evaluation_guard", supervisor_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import deployed evaluation supervisor")
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        supervisor = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(supervisor)
        if (supervisor.ROOT != root or supervisor.SOURCE != source or supervisor.OUTPUT != safe(root, OUTPUT)
                or supervisor.SOURCE_FILES != set(SOURCE_HASHES)):
            raise ValueError("evaluation supervisor targets differ")
        if (supervisor.TRAINING_SOURCE_SHA256 != TRAINING_SOURCE_SHA256
                or supervisor.TRAINING_CONFIG_SHA256 != TRAINING_CONFIG_SHA256
                or supervisor.TRAINING_DONE_SHA256 != TRAINING_DONE_SHA256
                or supervisor.TRAINING_CHECKPOINT_SHA256 != TRAINING_CHECKPOINT_SHA256
                or supervisor.TRAINING_PROOF_SHA256 != TRAINING_PROOF_SHA256):
            raise ValueError("evaluation supervisor terminal pins differ")
        os.environ[LOCK_ENV] = str(lock.fileno())
        supervisor.require_pins()
        supervisor.verify_sources()
        evaluator = supervisor.evaluator_module()
        verified_training = supervisor.verify_completed_training(evaluator)
        supervisor.require_fresh()
        if phase == "preflight":
            import torch
            if torch.cuda.is_initialized():
                raise RuntimeError("CPU evaluation preflight initialized CUDA")
        elif preflight.get("verified_training") != verified_training:
            raise RuntimeError("training evidence changed after CPU preflight")
    except BaseException as error:
        if phase == "preflight":
            write(preflight_failed, {"phase": phase, **binding, "status": "failed",
                                     "error_type": type(error).__name__,
                                     "error_sha256": hashlib.sha256(str(error).encode()).hexdigest()})
        raise
    finally:
        sys.dont_write_bytecode = previous
    if phase == "preflight":
        result = {"phase": phase, **binding, "verified_training": verified_training,
                  "cpu_only": True, "cuda_initialized": False, "finished": time.time(),
                  "deployment_receipt_sha256": sha(deployment),
                  "reservation_sha256": sha(preflight_reserved)}
        write(preflight_receipt, result)
        return result
    if any(path.exists() for path in attempted_paths(root)):
        raise FileExistsError("expanded-facts evaluation already attempted")
    admission = supervisor.gpu_admission()
    reserved = safe(root, f"{OUTPUT}-development-launch-RESERVED.json")
    launch = safe(root, f"{OUTPUT}-development-launch.json")
    failed = safe(root, f"{OUTPUT}-development-launch-FAILED.json")
    attempt = {"phase": phase, **binding, "started": time.time(),
               "lock_inode": os.fstat(lock.fileno()).st_ino, "verified_training": verified_training,
               "gpu_admission": admission}
    write(reserved, attempt)
    child = None
    try:
        command = [str(root / "runtime-v2/bin/python"), "-u", str(supervisor_path), "--phase", "development"]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1,2,3", LOCK_ENV: str(lock.fileno()),
               "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false"}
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
                       "error_type": type(error).__name__,
                       "error_sha256": hashlib.sha256(str(error).encode()).hexdigest()})
        raise


def build_bundle(phase: str) -> dict[str, Any]:
    require_pins()
    if phase not in {"deploy", "preflight", "development"}:
        raise ValueError("only development evaluation phases are authorized")
    manifest = MANIFEST_FILE.read_bytes()
    if (hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256
            or json.loads(manifest) != {"version": SOURCE, "files": SOURCE_HASHES}):
        raise ValueError("reviewed evaluation manifest differs")
    bundle: dict[str, Any] = {"phase": phase, "manifest": base64.b64encode(manifest).decode(),
                              "manifest_sha256": MANIFEST_SHA256, "files": SOURCE_HASHES}
    if phase == "deploy":
        bundle["source"] = {}
        for name, expected in SOURCE_HASHES.items():
            raw = LOCAL_FILES[name].read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("local reviewed evaluation source differs: " + name)
            compile(raw, name, "exec")
            bundle["source"][name] = base64.b64encode(raw).decode()
    return bundle


def remote_prelude() -> str:
    names = ("ROOT", "SOURCE", "OUTPUT", "TRAIN_SOURCE", "TRAIN_OUTPUT", "LOCK_ENV",
             "MACHINE_ID_SHA256", "TRAINING_SOURCE_SHA256", "MANIFEST_SHA256", "SOURCE_HASHES",
             "TRAINING_CONFIG_SHA256", "TRAINING_DONE_SHA256", "TRAINING_CHECKPOINT_SHA256",
             "TRAINING_PROOF_SHA256")
    return ("import base64,hashlib,json,re,time\nfrom pathlib import Path\nfrom typing import Any\n"
            + "\n".join(f"{name}={globals()[name]!r}" for name in names) + "\n"
            + "\n".join(inspect.getsource(function) for function in
                        (sha, read, write, require_pins, safe, verify_machine, source_binding, attempted_paths)))


def render_remote(payload: dict[str, Any]) -> str:
    script = (remote_prelude() + "\n" + inspect.getsource(remote_action)
              + "\nprint(json.dumps(remote_action(" + repr(payload) + "),sort_keys=True,allow_nan=False))\n")
    compile(script, "expanded-facts-evaluation-remote", "exec")
    return script


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("deploy", "preflight", "development"))
    args = parser.parse_args(argv)
    payload = build_bundle(args.phase)  # Pins fail closed before any remote call.
    evidence = HERE / "remote-evidence"
    prefix = f"{OUTPUT}-{args.phase}-client"
    reserved, failed, receipt = (evidence / f"{prefix}-{kind}.json"
                                 for kind in ("RESERVED", "FAILED", "receipt"))
    if any(path.exists() for path in (reserved, failed, receipt)):
        raise FileExistsError("evaluation client phase already attempted")
    write(reserved, {"phase": args.phase, "started": time.time(), "manifest_sha256": MANIFEST_SHA256})
    try:
        result = transfer.run_remote(render_remote(payload))
        write(receipt, result)
    except BaseException as error:
        write(failed, {"error_type": type(error).__name__,
                       "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
                       "remote_state_must_be_inspected": True})
        raise
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
