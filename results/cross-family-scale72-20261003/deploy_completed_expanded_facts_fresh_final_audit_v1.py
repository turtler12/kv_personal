"""Deploy and launch the single CPU audit of a completed expanded-facts fresh final."""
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

import deploy_expanded_facts_fresh_final_v1 as host_ops

HERE = Path(__file__).resolve().parent
ROOT = "/home/ubuntu/cross-family-scale72-20261003"
SOURCE = "completed-expanded-facts-fresh-final-audit-src-v1"
RUN = "completed-expanded-facts-fresh-final-cpu-audit-run-v1"
FINAL = "expanded-facts-fresh-final-v1"
AUDITS = f"{FINAL}/audits-v1"
AUDITOR = "run_completed_expanded_facts_fresh_final_audit_v1.py"
LOCK_ENV = "EXPANDED_FACTS_LOCK_FD"
MACHINE_ID_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
SCHEMA = "scale72-expanded-facts-fresh-final-cpu-wrapper/v1"
CONFIG_SHA256 = "8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd"
TRAIN_DONE_SHA256 = "67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524"
CHECKPOINT_SHA256 = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
FRESH_FINAL_SOURCE_SHA256 = {
    "deployment-manifest.json": "3c8daec236fba00a8ee661e6a5e9f62519698650d600307348e8a5e009f4075d",
    "evaluate_expanded_facts_fresh_final_v1.py": "a7c397c4c8cb6b104e527a3bedeb89147c47f8ad8627d01f2fffbd5e58579cf2",
    "supervise_expanded_facts_fresh_final_v1.py": "c20d8261ff82d4db58ab64ad5bd108c3070c56dd09929f1d04a05881945e9d66",
}
ADMISSION_PROOF_SHA256 = {
    "expanded-facts-evaluation-v1/independent-development-validation.json": "6f9dcd8ffad1b918bc0eb6a63e4bd72582c6496094b60ea625874796de96352b",
    "expanded-facts-evaluation-v1/audits-v1/development-tokenizer-audit.json": "f7701f51ba0c6737d0855c73b469cd5adcd4a4de1ff00b5eeda876d677311270",
    "expanded-facts-evaluation-v1/audits-v1/checkpoint-hash-validation.json": "b9ba2f850d4676c50532801ff35ee396bbe05c7fe747bd69ebc4965b1aedd3e0",
    "expanded-facts-evaluation-v1/audits-v1/completed-cpu-audits.json": "62f34bf7dab29897eba9ed30df1beeee8f42b2a01c2fd008f60c263be67334dd",
    "expanded-facts-evaluation-v1/audits-v1/generated-token-decode-audit.json": "2abfd4f337177f2ad5343c6d7e232e7d1e94fd4a4915788294cdae8b3efb863d",
}
MANIFEST_SHA256: str | None = '68718058cd5dc4f5a62b7b6eada9272ae34d16bb446501d163ba3e6bedabd42d'
AUDITOR_SHA256: str | None = '0946052a3342da591ee96d0de71b01c00ca29138d954c1a2c2e372af911951d6'
FINAL_ARTIFACT_SHA256: dict[str, str | None] = {
    "expanded-facts-fresh-final-v1-final-supervisor.json": "ba5478fa5fed8b1bed1d531ad1746d36fcdc78f9fefd9fb97e8b808e697d16b1",
    "expanded-facts-fresh-final-v1-final-exit.json": "6104c7ef6384f577454d2657e171f768f107b400d186a1a4069ddf1e16239e21",
    "expanded-facts-fresh-final-v1/provenance.json": "18dc43a5e503cec5021f5f832c39e22ed19baba0870a9c07f83d880935b23210",
    "expanded-facts-fresh-final-v1/final/DONE.json": "75c3cf4b9d2523a1c947a30671a53477c4f81a73030ee16b97444f061bd75373",
    "expanded-facts-fresh-final-v1/final/warmup-8k.json": "b42cfe3a9ed8e907acc95610d61a097fa8bcda055908785e606f7aeffe7b131e",
    "expanded-facts-fresh-final-v1/final/rows.jsonl": "6a18d671b876d7748d81e20144592398f413b825f15e0e79344659987d2c4177",
    "expanded-facts-fresh-final-v1/final/summary.json": "ed8f85fd125daf212e197224dfd99c3b4b8cfeaa32ffbaad7475a042b713fb81"
}
MANIFEST_FILE = HERE / "deployment-manifest-completed-expanded-facts-fresh-final-audit-v1.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def safe(root: Path, relative: str) -> Path:
    path = root.resolve() / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts or path.resolve() != path:
        raise ValueError("unsafe or symlinked CPU audit path")
    return path


def require_pins() -> None:
    expected_final = {f"{FINAL}-final-supervisor.json", f"{FINAL}-final-exit.json",
                      f"{FINAL}/provenance.json",
                      *{f"{FINAL}/final/{name}" for name in (
                          "DONE.json", "warmup-8k.json", "rows.jsonl", "summary.json")}}
    values = (MANIFEST_SHA256, AUDITOR_SHA256, *FINAL_ARTIFACT_SHA256.values(),
              *FRESH_FINAL_SOURCE_SHA256.values(), *ADMISSION_PROOF_SHA256.values(),
              CONFIG_SHA256, TRAIN_DONE_SHA256, CHECKPOINT_SHA256, MACHINE_ID_SHA256)
    if (set(FINAL_ARTIFACT_SHA256) != expected_final
            or set(FRESH_FINAL_SOURCE_SHA256) != {"deployment-manifest.json",
                "evaluate_expanded_facts_fresh_final_v1.py", "supervise_expanded_facts_fresh_final_v1.py"}
            or set(ADMISSION_PROOF_SHA256) != {
                "expanded-facts-evaluation-v1/independent-development-validation.json",
                *{f"expanded-facts-evaluation-v1/audits-v1/{name}.json" for name in (
                    "development-tokenizer-audit", "checkpoint-hash-validation",
                    "completed-cpu-audits", "generated-token-decode-audit")}}
            or any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
                   for value in values)):
        raise RuntimeError("fresh-final CPU source or terminal pins are unresolved")


def require_host() -> None:
    import os
    import sys
    if (Path(ROOT).resolve() != Path(ROOT)
            or Path(sys.executable).absolute() != Path(ROOT) / "runtime-v2/bin/python"
            or sha(Path("/etc/machine-id")) != MACHINE_ID_SHA256):
        raise ValueError("fresh-final CPU audit requires original host and pinned runtime")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, ""):
        raise ValueError("fresh-final CPU admission requires hidden CUDA")


def verify_final(root: Path) -> dict[str, Any]:
    require_pins()
    source = "expanded-facts-fresh-final-src-v1"
    if (any(sha(safe(root, f"{source}/{name}")) != digest
            for name, digest in FRESH_FINAL_SOURCE_SHA256.items())
            or any(sha(safe(root, name)) != digest for name, digest in FINAL_ARTIFACT_SHA256.items())
            or any(sha(safe(root, name)) != digest for name, digest in ADMISSION_PROOF_SHA256.items())
            or sha(safe(root, "expanded-facts-v1/config.json")) != CONFIG_SHA256
            or sha(safe(root, "expanded-facts-v1/train/DONE.json")) != TRAIN_DONE_SHA256):
        raise ValueError("completed fresh-final immutable evidence differs")
    if any(safe(root, name).exists() for name in (
        f"{FINAL}-final-FAILED.json", f"{FINAL}/final/FAILED.json", f"{FINAL}/final-FAILED.json",
        "expanded-facts-evaluation-v1/final", "expanded-facts-evaluation-v1-final-supervisor.json",
        "expanded-facts-evaluation-v1-final-exit.json", "expanded-facts-evaluation-v1-final-FAILED.json")):
        raise ValueError("fresh-final contains a failed or predecessor final attempt")
    supervisor = read(safe(root, f"{FINAL}-final-supervisor.json"))
    terminal = read(safe(root, f"{FINAL}-final-exit.json"))
    done = read(safe(root, f"{FINAL}/final/DONE.json"))
    provenance = read(safe(root, f"{FINAL}/provenance.json"))
    gates = done.get("quality_gates")
    training = provenance.get("verified_training", {})
    artifacts = done.get("artifact_sha256", {})
    if (supervisor.get("status") != "complete" or supervisor.get("campaign") != FINAL
            or supervisor.get("phase") != "final" or supervisor.get("retry_allowed") is not False
            or supervisor.get("exit") != terminal or type(terminal.get("exit_code")) is not int
            or terminal.get("exit_code") != 0 or terminal.get("stage") != "final"
            or terminal.get("done_sha256") != FINAL_ARTIFACT_SHA256[f"{FINAL}/final/DONE.json"]
            or supervisor.get("final_done_sha256") != terminal.get("done_sha256")
            or type(supervisor.get("worker_pid")) is not int
            or supervisor.get("worker_pid") != terminal.get("worker_pid")
            or done.get("status") != "complete" or done.get("evaluation_completed") is not True
            or type(done.get("exit_code")) is not int or done.get("exit_code") != 0
            or type(done.get("quality_passed")) is not bool or not isinstance(gates, dict)
            or len(gates) != 79 or any(type(value) is not bool for value in gates.values())
            or done.get("quality_passed") != all(gates.values())
            or supervisor.get("quality_passed") is not done["quality_passed"]
            or done.get("raw_rows") != 3840 or done.get("cases") != 256
            or done.get("selected_step") != 512 or done.get("checkpoint_sha256") != CHECKPOINT_SHA256
            or training.get("config_sha256") != CONFIG_SHA256
            or training.get("train_done_sha256") != TRAIN_DONE_SHA256
            or training.get("checkpoint_sha256", {}).get("step-00512.pt") != CHECKPOINT_SHA256
            or supervisor.get("final_artifact_sha256") != artifacts
            or any(artifacts.get(key) != FINAL_ARTIFACT_SHA256[path] for key, path in {
                "rows": f"{FINAL}/final/rows.jsonl", "summary": f"{FINAL}/final/summary.json",
                "warmup": f"{FINAL}/final/warmup-8k.json", "provenance": f"{FINAL}/provenance.json"}.items())):
        raise ValueError("completed fresh-final terminal receipt differs")
    return {"final_artifact_sha256": dict(FINAL_ARTIFACT_SHA256),
            "admission_proof_sha256": dict(ADMISSION_PROOF_SHA256),
            "fresh_final_source_sha256": dict(FRESH_FINAL_SOURCE_SHA256)}


def source_binding(root: Path) -> dict[str, Any]:
    source = safe(root, SOURCE)
    expected = {"version": SOURCE, "files": {AUDITOR: AUDITOR_SHA256}}
    if (sha(source / "deployment-manifest.json") != MANIFEST_SHA256
            or read(source / "deployment-manifest.json") != expected
            or set(path.name for path in source.iterdir()) != {AUDITOR, "deployment-manifest.json"}
            or sha(safe(root, f"{SOURCE}/{AUDITOR}")) != AUDITOR_SHA256):
        raise ValueError("fresh-final CPU source binding differs")
    return {"source_version": SOURCE, "source_manifest_sha256": MANIFEST_SHA256,
            "auditor_sha256": AUDITOR_SHA256}


def inherited_lock(root: Path) -> int:
    import fcntl
    import os
    raw = os.environ.get(LOCK_ENV, "")
    if not raw.isdecimal():
        raise ValueError("CPU audit wrapper requires inherited campaign lock")
    fd = int(raw)
    actual, expected = os.fstat(fd), safe(root, "h100-campaign.lock").stat()
    if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
        raise ValueError("CPU audit inherited lock inode differs")
    with safe(root, "h100-campaign.lock").open("a+") as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return fd
        else:
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            raise ValueError("CPU audit inherited campaign lock is not held")


def cpu_environment(root: Path, fd: int) -> dict[str, str]:
    import os
    return {**os.environ, "CUDA_VISIBLE_DEVICES": "", LOCK_ENV: str(fd),
            "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "USE_TF": "0", "USE_FLAX": "0",
            "TOKENIZERS_PARALLELISM": "false", "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(root / "src-v10/research"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def auditor_command(root: Path) -> list[str]:
    return [str(root / "runtime-v2/bin/python"), "-u", str(root / SOURCE / AUDITOR), "--root", str(root)]


def run_wrapper() -> None:
    """The auditor, not this wrapper, creates the exclusive audits directory."""
    require_pins()
    require_host()
    root = Path(ROOT)
    fd = inherited_lock(root)
    run = safe(root, RUN)
    try:
        binding = source_binding(root)
        terminal = verify_final(root)
        if safe(root, AUDITS).exists():
            raise FileExistsError("fresh-final CPU audit already attempted")
        command = auditor_command(root)
        started = time.time()
        with (run / "auditor.log").open("x") as log:
            child = subprocess.Popen(command, cwd=root / SOURCE, env=cpu_environment(root, fd),
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     pass_fds=(fd,))
            launch = {"schema_version": SCHEMA, "pid": child.pid, "started": started,
                      "command": command, "cpu_only": True, **binding, **terminal}
            write(run / "auditor-launch.json", launch)
            code = child.wait()
        exit_record = {**launch, "finished": time.time(), "exit_code": code}
        write(run / "auditor-exit.json", exit_record)
        if code != 0:
            raise RuntimeError("fresh-final CPU auditor exited unsuccessfully")
        proof_path, done_path = root / AUDITS / "final-cpu-audit.json", root / AUDITS / "DONE.json"
        proof, done = read(proof_path), read(done_path)
        reservation_sha = sha(root / AUDITS / "final-cpu-audit-RESERVED.json")
        if (proof.get("validation_passed") is not True or proof.get("cpu_only") is not True
                or proof.get("cuda_initialized") is not False
                or done.get("status") != "complete" or type(done.get("exit_code")) is not int
                or done.get("exit_code") != 0 or done.get("proof_sha256") != sha(proof_path)
                or proof.get("reservation_sha256") != reservation_sha
                or done.get("reservation_sha256") != reservation_sha
                or proof.get("source") != binding
                or {key: done.get(key) for key in binding} != binding
                or verify_final(root) != terminal or source_binding(root) != binding):
            raise ValueError("fresh-final CPU audit completion binding differs")
        write(run / "DONE.json", {"schema_version": SCHEMA, "status": "complete", "task": "final-cpu-audit",
                                  "finished": time.time(), "exit_code": 0, "cpu_only": True,
                                  "proof_sha256": sha(proof_path), "audit_done_sha256": sha(done_path),
                                  **binding, **terminal})
    except BaseException as error:
        write(run / "FAILED.json", {"schema_version": SCHEMA, "status": "failed", "finished": time.time(),
                                    "error_type": type(error).__name__,
                                    "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
                                    "retry_allowed": False, "private_payloads_emitted": False})
        raise


def remote_action(payload: dict[str, Any]) -> dict[str, Any]:
    import fcntl
    import importlib.util
    import os
    import sys
    require_pins()
    require_host()
    root = Path(ROOT)
    phase = payload.get("phase")
    if phase not in {"deploy", "launch"}:
        raise ValueError("unknown fresh-final CPU audit phase")
    manifest_raw = base64.b64decode(payload["manifest"], validate=True)
    if (payload.get("manifest_sha256") != MANIFEST_SHA256
            or payload.get("auditor_sha256") != AUDITOR_SHA256
            or hashlib.sha256(manifest_raw).hexdigest() != MANIFEST_SHA256
            or json.loads(manifest_raw) != {"version": SOURCE, "files": {AUDITOR: AUDITOR_SHA256}}):
        raise ValueError("CPU audit deployment payload differs")
    with safe(root, "h100-campaign.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        terminal = verify_final(root)
        source, run = safe(root, SOURCE), safe(root, RUN)
        deployment = safe(root, f"{SOURCE}-deployment.json")
        reserved, failed = safe(root, f"{SOURCE}-deploy-RESERVED.json"), safe(root, f"{SOURCE}-deploy-FAILED.json")
        if run.exists() or safe(root, AUDITS).exists():
            raise FileExistsError("fresh-final CPU audit already attempted")
        if phase == "deploy":
            if any(path.exists() for path in (source, deployment, reserved, failed)):
                raise FileExistsError("CPU source deployment already attempted")
            raw = base64.b64decode(payload["auditor"], validate=True)
            if hashlib.sha256(raw).hexdigest() != AUDITOR_SHA256:
                raise ValueError("CPU auditor source payload differs")
            compile(raw, AUDITOR, "exec")
            attempt = {"schema_version": SCHEMA, "phase": "deploy", "started": time.time(),
                       "source_manifest_sha256": MANIFEST_SHA256, "auditor_sha256": AUDITOR_SHA256,
                       "lock_inode": os.fstat(lock.fileno()).st_ino, **terminal}
            write(reserved, attempt)
            try:
                source.mkdir()
                for name, contents in {AUDITOR: raw, "deployment-manifest.json": manifest_raw}.items():
                    with (source / name).open("xb") as stream:
                        stream.write(contents)
                    (source / name).chmod(0o444)
                source.chmod(0o555)
                result = {**attempt, **source_binding(root), "status": "deployed", "finished": time.time(),
                          "reservation_sha256": sha(reserved), "audits_launched": False,
                          "private_payloads_transferred": False}
                write(deployment, result)
                return result
            except BaseException as error:
                write(failed, {**attempt, "status": "failed", "error_type": type(error).__name__,
                               "error_sha256": hashlib.sha256(str(error).encode()).hexdigest()})
                raise
        binding = source_binding(root)
        deployed = read(deployment)
        if (failed.exists() or deployed.get("status") != "deployed"
                or deployed.get("reservation_sha256") != sha(reserved)
                or any(deployed.get(key) != value for key, value in {**binding, **terminal}.items())):
            raise ValueError("CPU audit deployment receipt differs")
        # Reserve the wrapper before admission imports, so an admission failure cannot be retried.
        run.mkdir()
        attempt = {"schema_version": SCHEMA, "phase": "launch", "started": time.time(),
                   **binding, **terminal, "cpu_only": True, "cuda_visible_devices": "",
                   "inherited_campaign_lock": True, "lock_inode": os.fstat(lock.fileno()).st_ino,
                   "deployment_receipt_sha256": sha(deployment)}
        write(run / "RESERVED.json", attempt)
        previous = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            os.environ.update(cpu_environment(root, lock.fileno()))
            spec = importlib.util.spec_from_file_location("fresh_final_cpu_admission", source / AUDITOR)
            if spec is None or spec.loader is None:
                raise RuntimeError("cannot import reviewed fresh-final CPU auditor")
            auditor = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(auditor)
            if (Path(auditor.__file__ or "").resolve() != (source / AUDITOR).resolve()
                    or auditor.FINAL_ARTIFACT_SHA256 != FINAL_ARTIFACT_SHA256
                    or auditor.FRESH_FINAL_SOURCE_SHA256 != FRESH_FINAL_SOURCE_SHA256
                    or auditor.ADMISSION_PROOF_SHA256 != ADMISSION_PROOF_SHA256):
                raise ValueError("fresh-final CPU auditor pin contract differs")
            auditor.require_pins()
            auditor.require_cpu_admission(root)
            if auditor.verify_source(root) != binding:
                raise ValueError("fresh-final CPU auditor source admission differs")
            auditor.verify_terminal(root)
            if safe(root, AUDITS).exists():
                raise FileExistsError("CPU admission unexpectedly created audit output")
            runner = payload["runner"]
            if not isinstance(runner, str) or hashlib.sha256(runner.encode()).hexdigest() != payload.get("runner_sha256"):
                raise ValueError("CPU runner payload differs")
            compile(runner, "fresh-final-cpu-runner", "exec")
            with (run / "runner.py").open("x") as stream:
                stream.write(runner)
            with (run / "runner.log").open("x") as log:
                child = subprocess.Popen([str(root / "runtime-v2/bin/python"), "-u", str(run / "runner.py")],
                                         cwd=run, env=cpu_environment(root, lock.fileno()),
                                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True, pass_fds=(lock.fileno(),))
            result = {**attempt, "status": "launched", "pid": child.pid,
                      "runner_sha256": sha(run / "runner.py"), "reservation_sha256": sha(run / "RESERVED.json")}
            write(run / "launch.json", result)
            return result
        except BaseException as error:
            write(run / "FAILED.json", {**attempt, "status": "failed", "error_type": type(error).__name__,
                                        "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
                                        "retry_allowed": False})
            raise
        finally:
            sys.dont_write_bytecode = previous


def remote_prelude() -> str:
    names = ("ROOT", "SOURCE", "RUN", "FINAL", "AUDITS", "AUDITOR", "LOCK_ENV", "MACHINE_ID_SHA256",
             "SCHEMA", "CONFIG_SHA256", "TRAIN_DONE_SHA256", "CHECKPOINT_SHA256", "FRESH_FINAL_SOURCE_SHA256",
             "ADMISSION_PROOF_SHA256", "MANIFEST_SHA256", "AUDITOR_SHA256", "FINAL_ARTIFACT_SHA256")
    return ("import base64,hashlib,json,re,subprocess,time\nfrom pathlib import Path\nfrom typing import Any\n"
            + "\n".join(f"{name}={globals()[name]!r}" for name in names) + "\n"
            + "\n".join(inspect.getsource(function) for function in (
                sha, read, write, safe, require_pins, require_host, verify_final,
                source_binding, inherited_lock, cpu_environment, auditor_command)))


def render_runner() -> str:
    script = remote_prelude() + "\n" + inspect.getsource(run_wrapper) + "\nrun_wrapper()\n"
    compile(script, "fresh-final-cpu-runner", "exec")
    return script


def build_payload(phase: str) -> dict[str, Any]:
    require_pins()
    if phase not in {"deploy", "launch"}:
        raise ValueError("unknown fresh-final CPU audit phase")
    manifest = MANIFEST_FILE.read_bytes()
    if (hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256
            or json.loads(manifest) != {"version": SOURCE, "files": {AUDITOR: AUDITOR_SHA256}}):
        raise ValueError("local reviewed CPU manifest differs")
    payload: dict[str, Any] = {"phase": phase, "manifest_sha256": MANIFEST_SHA256,
                              "auditor_sha256": AUDITOR_SHA256, "manifest": base64.b64encode(manifest).decode()}
    if phase == "deploy":
        raw = (HERE / AUDITOR).read_bytes()
        if hashlib.sha256(raw).hexdigest() != AUDITOR_SHA256:
            raise ValueError("local reviewed CPU auditor differs")
        payload["auditor"] = base64.b64encode(raw).decode()
    else:
        payload["runner"] = render_runner()
        payload["runner_sha256"] = hashlib.sha256(payload["runner"].encode()).hexdigest()
    return payload


def render_remote(payload: dict[str, Any]) -> str:
    script = (remote_prelude() + "\n" + inspect.getsource(remote_action)
              + "\nprint(json.dumps(remote_action(" + repr(payload) + "),sort_keys=True,allow_nan=False))\n")
    compile(script, "fresh-final-cpu-remote", "exec")
    return script


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("deploy", "launch"))
    args = parser.parse_args(argv)
    payload = build_payload(args.phase)
    evidence = HERE / "remote-evidence"
    prefix = f"{RUN}-{args.phase}-client"
    reserved, failed, receipt = (evidence / f"{prefix}-{name}.json" for name in ("RESERVED", "FAILED", "receipt"))
    if any(path.exists() for path in (reserved, failed, receipt)):
        raise FileExistsError("fresh-final CPU client phase already attempted")
    write(reserved, {"phase": args.phase, "started": time.time(), "source_manifest_sha256": MANIFEST_SHA256})
    try:
        result = host_ops.ssh_transport(render_remote(payload), 900)
        write(receipt, result)
    except BaseException as error:
        write(failed, {"error_type": type(error).__name__,
                       "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
                       "remote_state_must_be_inspected": True})
        raise
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
