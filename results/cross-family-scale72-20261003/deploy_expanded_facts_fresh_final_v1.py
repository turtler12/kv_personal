"""Deploy, preflight, or launch the once-only expanded-facts fresh-final evaluation."""
from __future__ import annotations

import argparse
import base64
import hashlib
import inspect
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = "/home/ubuntu/cross-family-scale72-20261003"
HOST = "ubuntu@209.20.157.40"
SOURCE = "expanded-facts-fresh-final-src-v1"
OUTPUT = "expanded-facts-fresh-final-v1"
TRAIN_SOURCE = "expanded-facts-src-v1"
TRAIN_OUTPUT = "expanded-facts-v1"
LOCK_ENV = "EXPANDED_FACTS_LOCK_FD"
MACHINE_ID_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
TRAINING_SOURCE_SHA256 = "2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d"
BASE_SOURCE = "expanded-facts-evaluation-src-v1"
BASE_OUTPUT = "expanded-facts-evaluation-v1"
BASE_EVALUATOR_SHA256 = "eb7d24f62c372b61dca9267aa5aeaa068c2746225474bb791b0e0b3b94c523a2"
BASE_SUPERVISOR_SHA256 = "b5e52683191d912384219a88bb2fd6163e84c1ce7a4098981fda4747f060caa8"
BASE_MANIFEST_SHA256 = "d9a79e658128c45d30eb6d66d928b7465dd17eb163ea62a422ffa983e26d2128"
SELECTED_CHECKPOINT_SHA256 = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
MANIFEST_SHA256: str | None = "3c8daec236fba00a8ee661e6a5e9f62519698650d600307348e8a5e009f4075d"
SOURCE_HASHES: dict[str, str | None] = {
    "evaluate_expanded_facts_fresh_final_v1.py": "a7c397c4c8cb6b104e527a3bedeb89147c47f8ad8627d01f2fffbd5e58579cf2",
    "supervise_expanded_facts_fresh_final_v1.py": "c20d8261ff82d4db58ab64ad5bd108c3070c56dd09929f1d04a05881945e9d66",
}
INDEPENDENT_DEVELOPMENT_SHA256: str | None = "6f9dcd8ffad1b918bc0eb6a63e4bd72582c6496094b60ea625874796de96352b"
CPU_AUDIT_SHA256: dict[str, str | None] = {
    "completed-expanded-facts-audit-src-v1/deployment-manifest.json": "089c19556dc6d3d7705ee4154183c0b70791927a5610df9fb0a97bed070635f5",
    "expanded-facts-evaluation-v1/audits-v1/development-tokenizer-audit.json": "f7701f51ba0c6737d0855c73b469cd5adcd4a4de1ff00b5eeda876d677311270",
    "expanded-facts-evaluation-v1/audits-v1/checkpoint-hash-validation.json": "b9ba2f850d4676c50532801ff35ee396bbe05c7fe747bd69ebc4965b1aedd3e0",
    "expanded-facts-evaluation-v1/audits-v1/completed-cpu-audits.json": "62f34bf7dab29897eba9ed30df1beeee8f42b2a01c2fd008f60c263be67334dd",
    "expanded-facts-evaluation-v1/audits-v1/generated-token-decode-audit.json": "2abfd4f337177f2ad5343c6d7e232e7d1e94fd4a4915788294cdae8b3efb863d",
}
CANONICAL_AUDIT_PATH = "expanded-facts-evaluation-v1/independent-development-validation.json"
TRAINING_CONFIG_SHA256: str | None = "8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd"
TRAINING_DONE_SHA256: str | None = "67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524"
TRAINING_CHECKPOINT_SHA256: dict[str, str | None] = {
    "step-00000.pt": "98c81b9346a094b091bb262bd2dbfbd2eb8d124d13dfe983893945f1a1b4e21c",
    "step-00128.pt": "9027ed70c790ab3ac624c08c50b1fe8e39f3ab7c1af7e66c8cf6d2aaa77f52fe",
    "step-00256.pt": "315091c912b3af01d31628e1baa330a04890409d7b91c47758c3f2c3c53f3fd3",
    "step-00384.pt": "d6f03bba085f611f434e4fabfee25946bb2c44c0934d564bfca98c3b195922f8",
    "step-00512.pt": "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2",
}
TRAINING_PROOF_SHA256: dict[str, str | None] = {
    "training-identity-registry-v1/DONE.json": "8be4c834cb8673314864dc25d866c0c4dfb070545639c28b2825ce2d158318bf",
    "expanded-facts-v1/prepare/DONE.json": "74b0b54341003c9663d697bbd6b5e2526aa9edf6b7baef784f49873557c89581",
    "expanded-facts-v1/prepare/independent-audit.json": "732dc13731405c1d97351c24e56ca963d6c430505f8f3c70be9ea4b526d26195",
    "expanded-facts-v1/smoke/DONE.json": "224674027ccabeb652101604354b8e64623667eb8d234dcbd0583b3f53638722",
    "expanded-facts-v1-supervisor.json": "71c3edabebf98ef0cdebcf97f7fec282112796717ff9be578063df1836fa5845",
    "expanded-facts-v1-registry-exit.json": "ecfb6d2f37ab91269f2f3a20cd445b4f2abefc8b2ba635b40072e6a4b3c129d0",
    "expanded-facts-v1-prepare-exit.json": "b0def0fde10ef3665572d107c4bdd6982cf0def66755f6f8d34a9b8173dd34c7",
    "expanded-facts-v1-audit-exit.json": "07df5f42d0bd12bc01aec9106caf6f2359a1a6fed8b23e706a5dc33e81f48589",
    "expanded-facts-v1-smoke-exit.json": "80b4bfa2095234f930cba4f6696f789d67d3b5c5d7a546cecd072bb87c435893",
    "expanded-facts-v1-train-exit.json": "edfce4c8cb4482c4dbe7c5f94934ed3416bdf6269d856a1db358cc51cf83cd22",
}
MANIFEST_FILE = HERE / "deployment-manifest-expanded-facts-fresh-final-v1.json"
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
    expected_cpu = {
        "completed-expanded-facts-audit-src-v1/deployment-manifest.json",
        *{f"{BASE_OUTPUT}/audits-v1/{name}.json" for name in (
            "development-tokenizer-audit", "checkpoint-hash-validation",
            "completed-cpu-audits", "generated-token-decode-audit")},
    }
    values = (MANIFEST_SHA256, *SOURCE_HASHES.values(), INDEPENDENT_DEVELOPMENT_SHA256,
              *CPU_AUDIT_SHA256.values(), BASE_MANIFEST_SHA256, TRAINING_SOURCE_SHA256,
              TRAINING_CONFIG_SHA256, TRAINING_DONE_SHA256, SELECTED_CHECKPOINT_SHA256,
              *TRAINING_CHECKPOINT_SHA256.values(), *TRAINING_PROOF_SHA256.values())
    if (set(SOURCE_HASHES) != {"evaluate_expanded_facts_fresh_final_v1.py",
                              "supervise_expanded_facts_fresh_final_v1.py"}
            or set(CPU_AUDIT_SHA256) != expected_cpu
            or set(TRAINING_CHECKPOINT_SHA256)
            != {f"step-{step:05d}.pt" for step in (0, 128, 256, 384, 512)}
            or any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
                   for value in values)):
        raise RuntimeError("fresh-final immutable admission pins are unresolved")


def safe(root: Path, relative: str) -> Path:
    path = root.resolve() / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts or path.resolve() != path:
        raise ValueError("unsafe or symlinked campaign path")
    return path


def verify_machine() -> None:
    if hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest() != MACHINE_ID_SHA256:
        raise ValueError("fresh-final requires the original machine")


def source_binding(root: Path) -> dict[str, Any]:
    require_pins()
    source = safe(root, SOURCE)
    manifest = source / "deployment-manifest.json"
    if (sha(manifest) != MANIFEST_SHA256
            or read(manifest) != {"version": SOURCE, "files": SOURCE_HASHES}
            or set(path.name for path in source.iterdir()) != {*SOURCE_HASHES, "deployment-manifest.json"}
            or any(sha(safe(root, f"{SOURCE}/{name}")) != digest
                   for name, digest in SOURCE_HASHES.items())):
        raise ValueError("immutable fresh-final source differs")
    return {"source_version": SOURCE, "source_manifest_sha256": MANIFEST_SHA256,
            "source_files_sha256": dict(SOURCE_HASHES)}


def validate_canonical(raw: bytes) -> None:
    if hashlib.sha256(raw).hexdigest() != INDEPENDENT_DEVELOPMENT_SHA256:
        raise ValueError("canonical independent development audit hash differs")
    value = json.loads(raw)
    gates = value.get("acceptance_gates")
    if (value.get("campaign") != BASE_OUTPUT or value.get("protocol_valid") is not True
            or value.get("scientific_acceptance_passed") is not True
            or not isinstance(gates, dict) or len(gates) != 79
            or any(item is not True for item in gates.values())):
        raise ValueError("canonical independent development audit is not accepted")


def expected_admission_hashes(root: Path) -> dict[str, Any]:
    return {
        "development_source_manifest": BASE_MANIFEST_SHA256,
        "development_evaluator": BASE_EVALUATOR_SHA256,
        "development_supervisor": BASE_SUPERVISOR_SHA256,
        "independent_development": INDEPENDENT_DEVELOPMENT_SHA256,
        "development_accepted": sha(safe(root, f"{BASE_OUTPUT}/development/ACCEPTED.json")),
        "development_done": sha(safe(root, f"{BASE_OUTPUT}/development/DONE.json")),
        "development_selection": sha(safe(root, f"{BASE_OUTPUT}/development/selection.json")),
        "development_provenance": sha(safe(root, f"{BASE_OUTPUT}/provenance.json")),
        "training_config": TRAINING_CONFIG_SHA256, "training_done": TRAINING_DONE_SHA256,
        "checkpoints": TRAINING_CHECKPOINT_SHA256, "completed_cpu_audits": CPU_AUDIT_SHA256,
    }


def validate_admission(root: Path, admission: dict[str, Any]) -> None:
    """Only hash aggregate metadata; never read final data or checkpoint payloads here."""
    validate_canonical(safe(root, CANONICAL_AUDIT_PATH).read_bytes())
    training = admission.get("verified_training", {})
    expected = {
        "candidate": TRAIN_OUTPUT, "config_sha256": TRAINING_CONFIG_SHA256,
        "train_done_sha256": TRAINING_DONE_SHA256,
        "checkpoint_sha256": TRAINING_CHECKPOINT_SHA256,

    }
    actual_metadata = {
        f"{TRAIN_SOURCE}/deployment-manifest.json": TRAINING_SOURCE_SHA256,
        f"{BASE_SOURCE}/deployment-manifest.json": BASE_MANIFEST_SHA256,
        f"{TRAIN_OUTPUT}/config.json": TRAINING_CONFIG_SHA256,
        f"{TRAIN_OUTPUT}/train/DONE.json": TRAINING_DONE_SHA256,
        **TRAINING_PROOF_SHA256, **CPU_AUDIT_SHA256,
    }
    accepted = admission.get("accepted_development", {})
    independent = admission.get("independent_development_audit", {})
    if (any(training.get(key) != value for key, value in expected.items())
            or any(sha(safe(root, name)) != digest for name, digest in actual_metadata.items())
            or accepted != {"campaign": BASE_OUTPUT, "selected_step": 512,
                            "selected_checkpoint_sha256": SELECTED_CHECKPOINT_SHA256,
                            "accepted_sha256": sha(safe(root, f"{BASE_OUTPUT}/development/ACCEPTED.json"))}
            or independent != {"sha256": INDEPENDENT_DEVELOPMENT_SHA256, "acceptance_gate_count": 79}
            or admission.get("completed_cpu_audits") != CPU_AUDIT_SHA256
            or admission.get("pinned_admission_sha256") != expected_admission_hashes(root)
            or admission.get("final_data_read") is not False):
        raise ValueError("fresh-final metadata admission differs")


def attempted_paths(root: Path) -> list[Path]:
    names = [OUTPUT, f"{OUTPUT}-launcher.log"]
    names.extend(f"{OUTPUT}-final-{suffix}" for suffix in (
        "supervisor.json", "exit.json", "FAILED.json", "supervisor.log",
        "launch-RESERVED.json", "launch.json", "launch-FAILED.json"))
    names.extend((f"{BASE_OUTPUT}/final", *(
        f"{BASE_OUTPUT}-final-{suffix}" for suffix in (
            "supervisor.json", "exit.json", "FAILED.json", "supervisor.log",
            "RESERVED.json", "launch.json", "launch-RESERVED.json", "launch-FAILED.json"))))
    return [safe(root, name) for name in names]


def remote_action(payload: dict[str, Any]) -> dict[str, Any]:
    import fcntl
    import importlib.util
    import os
    import sys

    require_pins()
    verify_machine()
    root = Path(ROOT)
    phase = payload.get("phase")
    if phase not in {"deploy", "preflight", "final"}:
        raise ValueError("only fresh-final deploy/preflight/final phases are authorized")
    if payload.get("manifest_sha256") != MANIFEST_SHA256 or payload.get("files") != SOURCE_HASHES:
        raise ValueError("fresh-final payload pins differ")
    manifest_raw = base64.b64decode(payload["manifest"], validate=True)
    if (hashlib.sha256(manifest_raw).hexdigest() != MANIFEST_SHA256
            or json.loads(manifest_raw) != {"version": SOURCE, "files": SOURCE_HASHES}):
        raise ValueError("fresh-final manifest payload differs")
    with safe(root, "h100-campaign.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(path.exists() for path in attempted_paths(root)):
            raise FileExistsError("fresh-final or predecessor final attempt already exists")
        source = safe(root, SOURCE)
        deployment = safe(root, f"{SOURCE}-deployment.json")
        if phase == "deploy":
            reserved = safe(root, f"{SOURCE}-deploy-RESERVED.json")
            failed = safe(root, f"{SOURCE}-deploy-FAILED.json")
            if any(path.exists() for path in (source, deployment, reserved, failed)):
                raise FileExistsError("fresh-final source deployment already attempted")
            decoded = {name: base64.b64decode(raw, validate=True)
                       for name, raw in payload["source"].items()}
            if set(decoded) != set(SOURCE_HASHES) or any(
                    hashlib.sha256(raw).hexdigest() != SOURCE_HASHES[name] for name, raw in decoded.items()):
                raise ValueError("fresh-final source payload differs")
            canonical_raw = base64.b64decode(payload["canonical_audit"], validate=True)
            validate_canonical(canonical_raw)
            canonical = safe(root, CANONICAL_AUDIT_PATH)
            if canonical.exists() and canonical.read_bytes() != canonical_raw:
                raise ValueError("preserve different existing canonical development audit")
            if not canonical.parent.is_dir():
                raise ValueError("completed development directory is absent")
            for name, raw in decoded.items():
                compile(raw, name, "exec")
            attempt = {"phase": phase, "started": time.time(),
                       "lock_inode": os.fstat(lock.fileno()).st_ino,
                       "source_manifest_sha256": MANIFEST_SHA256,
                       "independent_development_sha256": INDEPENDENT_DEVELOPMENT_SHA256}
            write(reserved, attempt)
            try:
                if not canonical.exists():
                    with canonical.open("xb") as stream:
                        stream.write(canonical_raw)
                    canonical.chmod(0o444)
                source.mkdir()
                for name, raw in {**decoded, "deployment-manifest.json": manifest_raw}.items():
                    with (source / name).open("xb") as stream:
                        stream.write(raw)
                    (source / name).chmod(0o444)
                source.chmod(0o555)
                result = {**attempt, **source_binding(root), "status": "deployed", "finished": time.time(),
                          "reservation_sha256": sha(reserved), "canonical_audit_path": CANONICAL_AUDIT_PATH,
                          "checkpoint_payloads_transferred": False, "private_data_transferred": False,
                          "final_input_data_transferred": False, "aggregate_audit_transferred": True}
                write(deployment, result)
                return result
            except BaseException as error:
                write(failed, {**attempt, "status": "failed", "error_type": type(error).__name__,
                               "error_sha256": hashlib.sha256(str(error).encode()).hexdigest()})
                raise
        binding = source_binding(root)
        deployed = read(deployment)
        if (deployed.get("status") != "deployed"
                or deployed.get("independent_development_sha256") != INDEPENDENT_DEVELOPMENT_SHA256
                or deployed.get("reservation_sha256") != sha(safe(root, f"{SOURCE}-deploy-RESERVED.json"))
                or safe(root, f"{SOURCE}-deploy-FAILED.json").exists()
                or any(deployed.get(key) != value for key, value in binding.items())):
            raise ValueError("fresh-final deployment receipt differs")
        reserved = safe(root, f"{OUTPUT}-preflight-RESERVED.json")
        receipt = safe(root, f"{OUTPUT}-preflight.json")
        failed = safe(root, f"{OUTPUT}-preflight-FAILED.json")
        preflight: dict[str, Any] = {}
        if phase == "preflight":
            if any(path.exists() for path in (reserved, receipt, failed)):
                raise FileExistsError("fresh-final CPU preflight already attempted")
            write(reserved, {"phase": phase, **binding, "started": time.time(),
                             "deployment_receipt_sha256": sha(deployment)})
        else:
            if failed.exists() or not reserved.is_file() or not receipt.is_file():
                raise RuntimeError("completed fresh-final CPU preflight is required")
            preflight = read(receipt)
            if (preflight.get("phase") != "preflight" or preflight.get("cpu_only") is not True
                    or preflight.get("cuda_initialized") is not False
                    or any(preflight.get(key) != value for key, value in binding.items())
                    or preflight.get("reservation_sha256") != sha(reserved)
                    or preflight.get("deployment_receipt_sha256") != sha(deployment)):
                raise RuntimeError("completed fresh-final CPU preflight differs")
        supervisor_path = source / "supervise_expanded_facts_fresh_final_v1.py"
        previous = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        os.environ.update({"CUDA_VISIBLE_DEVICES": "", LOCK_ENV: str(lock.fileno()),
                           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(root / "src-v10/research"),
                           "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1",
                           "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "8",
                           "MKL_NUM_THREADS": "8", "USE_TF": "0", "USE_FLAX": "0"})
        try:
            spec = importlib.util.spec_from_file_location("expanded_facts_fresh_final_guard", supervisor_path)
            if spec is None or spec.loader is None:
                raise RuntimeError("cannot import deployed fresh-final supervisor")
            supervisor = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(supervisor)
            if (Path(supervisor.__file__ or "").resolve() != supervisor_path.resolve()
                    or supervisor.ROOT != root or supervisor.SOURCE != source
                    or supervisor.OUTPUT != safe(root, OUTPUT) or supervisor.SOURCE_FILES != set(SOURCE_HASHES)
                    or supervisor.BASE_MANIFEST_SHA256 != BASE_MANIFEST_SHA256
                    or supervisor.SELECTED_CHECKPOINT_SHA256 != SELECTED_CHECKPOINT_SHA256):
                raise ValueError("fresh-final supervisor targets or inherited pins differ")
            supervisor.inherited_lock_fd()
            sources = supervisor.verify_sources()
            if sources.get("fresh_final_source_manifest_sha256") != MANIFEST_SHA256:
                raise ValueError("fresh-final supervisor source admission differs")
            evaluator = supervisor.evaluator_module()
            if (evaluator.INDEPENDENT_DEVELOPMENT_SHA256 != INDEPENDENT_DEVELOPMENT_SHA256
                    or evaluator.CPU_AUDIT_SHA256 != CPU_AUDIT_SHA256):
                raise ValueError("fresh-final evaluator audit pins differ")
            admission = supervisor.metadata_admission(evaluator)
            validate_admission(root, admission)
            supervisor.require_fresh()
            import torch
            if torch.cuda.is_initialized():
                raise RuntimeError("fresh-final CPU admission initialized CUDA")
            if phase == "final" and preflight.get("admission") != admission:
                raise RuntimeError("fresh-final evidence changed after CPU preflight")
            gpu = supervisor.gpu_admission() if phase == "final" else None
        except BaseException as error:
            if phase == "preflight":
                write(failed, {"phase": phase, **binding, "status": "failed",
                               "error_type": type(error).__name__,
                               "error_sha256": hashlib.sha256(str(error).encode()).hexdigest()})
            else:
                write(safe(root, f"{OUTPUT}-final-launch-FAILED.json"), {
                    "phase": phase, **binding, "status": "failed", "retry_allowed": False,
                    "error_type": type(error).__name__,
                    "error_sha256": hashlib.sha256(str(error).encode()).hexdigest()})
            raise
        finally:
            sys.dont_write_bytecode = previous
        if phase == "preflight":
            result = {"phase": phase, **binding, "admission": admission,
                      "cpu_only": True, "cuda_initialized": False, "finished": time.time(),
                      "deployment_receipt_sha256": sha(deployment), "reservation_sha256": sha(reserved)}
            write(receipt, result)
            return result
        reserved = safe(root, f"{OUTPUT}-final-launch-RESERVED.json")
        launch = safe(root, f"{OUTPUT}-final-launch.json")
        failed = safe(root, f"{OUTPUT}-final-launch-FAILED.json")
        attempt = {"phase": phase, **binding, "started": time.time(), "admission": admission,
                   "lock_inode": os.fstat(lock.fileno()).st_ino, "gpu_admission": gpu,
                   "preflight_sha256": sha(receipt), "deployment_receipt_sha256": sha(deployment)}
        write(reserved, attempt)
        child = None
        try:
            command = [str(root / "runtime-v2/bin/python"), "-u", str(supervisor_path), "--phase", "final"]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1,2,3", LOCK_ENV: str(lock.fileno())}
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
    if phase not in {"deploy", "preflight", "final"}:
        raise ValueError("only fresh-final deploy/preflight/final phases are authorized")
    manifest = MANIFEST_FILE.read_bytes()
    if (hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256
            or json.loads(manifest) != {"version": SOURCE, "files": SOURCE_HASHES}):
        raise ValueError("reviewed fresh-final manifest differs")
    bundle: dict[str, Any] = {"phase": phase, "manifest": base64.b64encode(manifest).decode(),
                              "manifest_sha256": MANIFEST_SHA256, "files": SOURCE_HASHES}
    if phase == "deploy":
        canonical = (HERE / "remote-evidence" / CANONICAL_AUDIT_PATH).read_bytes()
        validate_canonical(canonical)
        bundle["canonical_audit"] = base64.b64encode(canonical).decode()
        bundle["source"] = {}
        for name, expected in SOURCE_HASHES.items():
            raw = LOCAL_FILES[name].read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("local reviewed fresh-final source differs: " + name)
            compile(raw, name, "exec")
            bundle["source"][name] = base64.b64encode(raw).decode()
    return bundle


def remote_prelude() -> str:
    names = ("ROOT", "SOURCE", "OUTPUT", "TRAIN_SOURCE", "TRAIN_OUTPUT", "LOCK_ENV",
             "MACHINE_ID_SHA256", "TRAINING_SOURCE_SHA256", "MANIFEST_SHA256", "SOURCE_HASHES",
             "BASE_SOURCE", "BASE_OUTPUT", "BASE_MANIFEST_SHA256", "SELECTED_CHECKPOINT_SHA256",
             "BASE_EVALUATOR_SHA256", "BASE_SUPERVISOR_SHA256",
             "INDEPENDENT_DEVELOPMENT_SHA256", "CPU_AUDIT_SHA256", "CANONICAL_AUDIT_PATH",
             "TRAINING_CONFIG_SHA256", "TRAINING_DONE_SHA256", "TRAINING_CHECKPOINT_SHA256",
             "TRAINING_PROOF_SHA256")
    return ("import base64,hashlib,json,re,subprocess,time\nfrom pathlib import Path\nfrom typing import Any\n"
            + "\n".join(f"{name}={globals()[name]!r}" for name in names) + "\n"
            + "\n".join(inspect.getsource(function) for function in
                        (sha, read, write, require_pins, safe, verify_machine, source_binding,
                         validate_canonical, expected_admission_hashes, validate_admission, attempted_paths)))


def render_remote(payload: dict[str, Any]) -> str:
    script = (remote_prelude() + "\n" + inspect.getsource(remote_action)
              + "\nprint(json.dumps(remote_action(" + repr(payload) + "),sort_keys=True,allow_nan=False))\n")
    compile(script, "expanded-facts-fresh-final-remote", "exec")
    return script


def ssh_transport(script: str, timeout: int) -> dict[str, Any]:
    call = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
         "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=3",
         HOST, f"{ROOT}/runtime-v2/bin/python", "-"],
        input=script, text=True, capture_output=True, timeout=timeout, check=False,
    )
    if call.returncode:
        stderr_sha = hashlib.sha256(call.stderr.encode()).hexdigest()
        raise RuntimeError(f"fresh-final remote call failed with exit {call.returncode}; stderr_sha256={stderr_sha}")
    try:
        value = json.loads(call.stdout)
    except json.JSONDecodeError as error:
        stdout_sha = hashlib.sha256(call.stdout.encode()).hexdigest()
        raise RuntimeError(f"fresh-final remote call returned invalid JSON; stdout_sha256={stdout_sha}") from error
    if not isinstance(value, dict):
        raise RuntimeError("fresh-final remote call returned a non-object receipt")
    return value


def run_remote(script: str, phase: str) -> dict[str, Any]:
    timeouts = {"deploy": 180, "preflight": 900, "final": 900}
    if phase not in timeouts:
        raise ValueError("only fresh-final deploy/preflight/final phases are authorized")
    return ssh_transport(script, timeouts[phase])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("deploy", "preflight", "final"))
    args = parser.parse_args(argv)
    payload = build_bundle(args.phase)
    evidence = HERE / "remote-evidence"
    prefix = f"{OUTPUT}-{args.phase}-client"
    reserved, failed, receipt = (evidence / f"{prefix}-{kind}.json"
                                 for kind in ("RESERVED", "FAILED", "receipt"))
    if any(path.exists() for path in (reserved, failed, receipt)):
        raise FileExistsError("fresh-final client phase already attempted")
    write(reserved, {"phase": args.phase, "started": time.time(), "manifest_sha256": MANIFEST_SHA256})
    try:
        result = run_remote(render_remote(payload), args.phase)
        write(receipt, result)
    except BaseException as error:
        write(failed, {"error_type": type(error).__name__,
                       "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
                       "remote_state_must_be_inspected": True})
        raise
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
