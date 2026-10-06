"""Once-only deployment and CPU launch for the alignment identifiability diagnostic."""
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
SOURCE = "alignment-identifiability-src-v1"
OUTPUT = "alignment-identifiability-v1"
MACHINE_ID_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
MANIFEST_SHA256: str | None = "6d927b86f7e86afdd12080d6f6bec604e965cb49fa878b6694fe0848f419aeac"
FILES: dict[str, str | None] = {
    "audit_alignment_identifiability_v1.py": "ed6cc040bc63fb0cbdf7ff692f4f030934c67e02a33805ec8ec48f7402d2f1d5",
    "ALIGNMENT-IDENTIFIABILITY-v1-PLAN.md": "846d00abc3d7ce4a5f1641e0c411ccea4c14f06e6fe3836928abf4b3ef87cb98",
}
STRICT_AUDIT = "record-order-evaluation-v2/independent-development-validation.json"
STRICT_AUDIT_SHA256 = "1ef88650fffb6849da27e15b02c78a8de4386e4be36278ada97f6cb1035e3f88"
SUPERVISOR = "record-order-evaluation-v2-development-supervisor.json"
SUPERVISOR_SHA256 = "53e86dfddb750858e64b082d52e0e0d5ee37a729d67442553fb3630aa3e54cf5"
CPU_DONE = "completed-record-order-cpu-audit-run-v2/DONE.json"
CPU_DONE_SHA256 = "314a69f6c539c87ba7ef17343570b2448fbab95727c6d69d7c8f7ffd06aeb676"
EVALUATION = "record-order-evaluation-v2"


def require_pins() -> None:
    if any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
           for value in (MANIFEST_SHA256, *FILES.values())):
        raise ValueError("reviewed alignment source pins are unresolved")


def safe(root: Path, relative: str) -> Path:
    path = root.resolve() / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts or path.resolve() != path:
        raise ValueError("unsafe or symlinked diagnostic path")
    return path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def verify_machine() -> None:
    if hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest() != MACHINE_ID_SHA256:
        raise ValueError("alignment diagnostic requires the original machine")


def prerequisites(root: Path, audit_raw: bytes | None = None) -> dict[str, str]:
    verify_machine()
    if sha(safe(root, SUPERVISOR)) != SUPERVISOR_SHA256 or sha(safe(root, CPU_DONE)) != CPU_DONE_SHA256:
        raise ValueError("terminal record-order evidence differs")
    supervisor, cpu_done = read(safe(root, SUPERVISOR)), read(safe(root, CPU_DONE))
    exit_record = read(safe(root, f"{EVALUATION}-development-exit.json"))
    if (supervisor.get("status") != "development_rejected"
            or supervisor.get("campaign") != EVALUATION or supervisor.get("phase") != "development"
            or supervisor.get("completed") != [exit_record]
            or exit_record.get("stage") != "development"
            or type(exit_record.get("exit_code")) is not int or exit_record["exit_code"] != 2
            or exit_record.get("done_sha256") != sha(safe(root, f"{EVALUATION}/development/DONE.json"))
            or cpu_done.get("tasks") != ["tokenizer-checkpoints", "decode"]
            or type(cpu_done.get("exit_code")) is not int or cpu_done["exit_code"] != 0):
        raise ValueError("record-order terminal completion differs")
    for task in ("tokenizer-checkpoints", "decode"):
        receipt = read(safe(root, f"completed-record-order-cpu-audit-run-v2/{task}-exit.json"))
        if type(receipt.get("exit_code")) is not int or receipt["exit_code"] != 0:
            raise ValueError("postrun CPU audit did not complete")
    forbidden = [f"{EVALUATION}/final", "completed-record-order-cpu-audit-run-v2/FAILED.json"]
    forbidden += [f"{EVALUATION}-final{suffix}" for suffix in (
        "-supervisor.json", "-exit.json", "-FAILED.json", ".log", "-supervisor.log",
        "-launch.json", "-launch-reserved.json", "-launch-FAILED.json")]
    forbidden += [f"{EVALUATION}/audits-v2/{name}-FAILED.json"
                  for name in ("completed-cpu-audits", "generated-token-decode-audit")]
    if any(safe(root, name).exists() for name in forbidden):
        raise ValueError("diagnostic refuses final or failed CPU audit artifacts")
    audit_path = safe(root, STRICT_AUDIT)
    raw = audit_path.read_bytes() if audit_path.exists() else audit_raw
    if not isinstance(raw, bytes) or hashlib.sha256(raw).hexdigest() != STRICT_AUDIT_SHA256:
        raise ValueError("canonical strict audit differs or is missing")
    if audit_raw is not None and raw != audit_raw:
        raise ValueError("preserve existing strict audit")
    audit = json.loads(raw)
    if (audit.get("campaign") != EVALUATION or audit.get("protocol_valid") is not True
            or audit.get("scientific_acceptance_passed") is not False):
        raise ValueError("strict rejection audit identity differs")
    return {"record_order_supervisor_sha256": SUPERVISOR_SHA256,
            "record_order_cpu_done_sha256": CPU_DONE_SHA256,
            "record_order_strict_audit_sha256": STRICT_AUDIT_SHA256}


def source_binding(root: Path) -> dict[str, Any]:
    require_pins()
    source = safe(root, SOURCE)
    if (sha(safe(root, f"{SOURCE}/deployment-manifest.json")) != MANIFEST_SHA256
            or read(source / "deployment-manifest.json") != {"version": SOURCE, "files": FILES}
            or set(path.name for path in source.iterdir()) != {*FILES, "deployment-manifest.json"}
            or any(sha(safe(root, f"{SOURCE}/{name}")) != expected for name, expected in FILES.items())):
        raise ValueError("immutable alignment source differs")
    return {"source_version": SOURCE, "source_manifest_sha256": MANIFEST_SHA256,
            "source_files_sha256": dict(FILES)}


def runner_source(root: Path) -> str:
    return '''from pathlib import Path
import hashlib,json,os,subprocess,time,traceback
r=Path(ROOT_VALUE)
s=r/SOURCE_VALUE
o=r/OUTPUT_VALUE
p=r/(OUTPUT_VALUE+'-exit.json')
def write(path,value):
    with path.open('x') as stream:
        json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write('\\n')
command=[str(r/'runtime-v2/bin/python'),'-u',str(s/'audit_alignment_identifiability_v1.py')]
started=time.time()
record={'schema_version':'scale72-alignment-identifiability-process/v1','command':command,'started':started,'source_manifest_sha256':MANIFEST_VALUE,'cpu_only':True}
try:
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8','USE_TF':'0','USE_FLAX':'0','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(r/'src-v10/research'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
    with (r/(OUTPUT_VALUE+'.log')).open('x') as log:
        child=subprocess.Popen(command,cwd=s,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        record['pid']=child.pid
        code=child.wait()
    record.update(finished=time.time(),exit_code=code,artifact_sha256={name:hashlib.sha256((o/name).read_bytes()).hexdigest() for name in ('RESERVED.json','RESULT.json','DONE.json','FAILED.json') if (o/name).is_file()})
    write(p,record)
except BaseException as error:
    record.update(finished=time.time(),error=repr(error),traceback=traceback.format_exc())
    write(r/(OUTPUT_VALUE+'-process-FAILED.json'),record)
    raise
'''.replace("ROOT_VALUE", repr(str(root))).replace("SOURCE_VALUE", repr(SOURCE)).replace(
        "OUTPUT_VALUE", repr(OUTPUT)).replace("MANIFEST_VALUE", repr(MANIFEST_SHA256))


def remote_action(payload: dict[str, Any]) -> dict[str, Any]:
    import fcntl
    import os
    import subprocess

    require_pins()
    verify_machine()
    root = Path(ROOT)
    phase = payload.get("phase")
    if phase not in {"deploy", "launch"}:
        raise ValueError("unknown diagnostic phase")
    if payload.get("manifest_sha256") != MANIFEST_SHA256 or payload.get("files") != FILES:
        raise ValueError("diagnostic payload pins differ")
    manifest = base64.b64decode(payload["manifest"], validate=True)
    if (hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256
            or json.loads(manifest) != {"version": SOURCE, "files": FILES}):
        raise ValueError("manifest payload differs")
    lock = safe(root, "h100-campaign.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    source, output = safe(root, SOURCE), safe(root, OUTPUT)
    deployment = safe(root, f"{SOURCE}-deployment.json")
    if phase == "deploy":
        reserved = safe(root, f"{SOURCE}-deploy-RESERVED.json")
        failed = safe(root, f"{SOURCE}-deploy-FAILED.json")
        if any(path.exists() for path in (source, output, deployment, reserved, failed)):
            raise FileExistsError("diagnostic source deployment already attempted")
        decoded = {name: base64.b64decode(raw, validate=True) for name, raw in payload["source"].items()}
        if set(decoded) != set(FILES) or any(hashlib.sha256(raw).hexdigest() != FILES[name] for name, raw in decoded.items()):
            raise ValueError("diagnostic source payload differs")
        audit_raw = base64.b64decode(payload["strict_audit"], validate=True)
        anchors = prerequisites(root, audit_raw)
        attempt = {"phase": phase, "started": time.time(), "source_manifest_sha256": MANIFEST_SHA256,
                   "lock_inode": os.fstat(lock.fileno()).st_ino, **anchors}
        write(reserved, attempt)
        try:
            audit = safe(root, STRICT_AUDIT)
            if not audit.exists():
                with audit.open("xb") as stream:
                    stream.write(audit_raw)
                audit.chmod(0o444)
            source.mkdir()
            for name, raw in {**decoded, "deployment-manifest.json": manifest}.items():
                with (source / name).open("xb") as stream:
                    stream.write(raw)
                (source / name).chmod(0o444)
            result = {**attempt, **source_binding(root), "status": "deployed", "finished": time.time(),
                      "reservation_sha256": sha(reserved), "diagnostic_launched": False,
                      "private_tensors_transferred": False, "frozen_datasets_transferred": False,
                      "private_training_arrays_transferred": False}
            write(deployment, result)
            return result
        except BaseException as error:
            write(failed, {**attempt, "error": repr(error), "finished": time.time()})
            raise
    anchors, binding = prerequisites(root), source_binding(root)
    deployed = read(deployment)
    if any(deployed.get(key) != value for key, value in {**anchors, **binding}.items()):
        raise ValueError("deployment receipt differs")
    reserved, failure = safe(root, f"{OUTPUT}-launch-RESERVED.json"), safe(root, f"{OUTPUT}-launch-FAILED.json")
    launch, runner = safe(root, f"{OUTPUT}-launch.json"), safe(root, f"{OUTPUT}-runner.py")
    attempted = [output, reserved, failure, launch, runner] + [safe(root, f"{OUTPUT}{suffix}") for suffix in
                ("-exit.json", "-process-FAILED.json", ".log", "-runner.log")]
    if any(path.exists() for path in attempted):
        raise FileExistsError("diagnostic launch already attempted")
    script = runner_source(root)
    compile(script, str(runner), "exec")
    attempt = {"phase": phase, "started": time.time(), "cpu_only": True, **binding, **anchors,
               "deployment_receipt_sha256": sha(deployment), "lock_inode": os.fstat(lock.fileno()).st_ino,
               "runner_sha256": hashlib.sha256(script.encode()).hexdigest()}
    write(reserved, attempt)
    try:
        with runner.open("x") as stream:
            stream.write(script)
        runner.chmod(0o444)
        # The diagnostic owns its lock and output reservation. A competitor in
        # this release/spawn window makes the diagnostic refuse, never retry.
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
        with safe(root, f"{OUTPUT}-runner.log").open("x") as log:
            child = subprocess.Popen([str(root / "runtime-v2/bin/python"), "-u", str(runner)],
                                     cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "",
                                                                 "PYTHONDONTWRITEBYTECODE": "1"})
        result = {**attempt, "pid": child.pid, "reservation_sha256": sha(reserved)}
        write(launch, result)
        return result
    except BaseException as error:
        write(failure, {**attempt, "error": repr(error), "finished": time.time()})
        raise


def build_payload(phase: str) -> dict[str, Any]:
    require_pins()
    if phase not in {"deploy", "launch"}:
        raise ValueError("unknown diagnostic phase")
    manifest_path = HERE / "deployment-manifest-alignment-identifiability-v1.json"
    raw = manifest_path.read_bytes()
    if sha(manifest_path) != MANIFEST_SHA256 or json.loads(raw) != {"version": SOURCE, "files": FILES}:
        raise ValueError("local reviewed manifest differs")
    payload: dict[str, Any] = {"phase": phase, "manifest": base64.b64encode(raw).decode(),
                               "manifest_sha256": MANIFEST_SHA256, "files": FILES}
    if phase == "deploy":
        payload["source"] = {}
        for name, expected in FILES.items():
            content = (HERE / name).read_bytes()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError("local diagnostic source differs")
            payload["source"][name] = base64.b64encode(content).decode()
        audit = (HERE / "remote-evidence" / STRICT_AUDIT).read_bytes()
        if hashlib.sha256(audit).hexdigest() != STRICT_AUDIT_SHA256:
            raise ValueError("local strict audit differs")
        payload["strict_audit"] = base64.b64encode(audit).decode()
    return payload


def remote_prelude() -> str:
    constants = {name: globals()[name] for name in (
        "ROOT", "SOURCE", "OUTPUT", "MACHINE_ID_SHA256", "MANIFEST_SHA256", "FILES", "STRICT_AUDIT",
        "STRICT_AUDIT_SHA256", "SUPERVISOR", "SUPERVISOR_SHA256", "CPU_DONE", "CPU_DONE_SHA256", "EVALUATION")}
    return ("import base64,hashlib,json,re,time\nfrom pathlib import Path\nfrom typing import Any\n"
            + "\n".join(f"{key}={value!r}" for key, value in constants.items()) + "\n"
            + "\n".join(inspect.getsource(function) for function in
                        (require_pins, safe, sha, read, write, verify_machine, prerequisites, source_binding)))


def render_remote(payload: dict[str, Any]) -> str:
    return (remote_prelude() + "\n" + inspect.getsource(runner_source) + "\n" + inspect.getsource(remote_action)
            + "\nprint(json.dumps(remote_action(" + repr(payload) + "),sort_keys=True,allow_nan=False))\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("deploy", "launch"))
    args = parser.parse_args(argv)
    payload = build_payload(args.phase)
    evidence = HERE / "remote-evidence"
    prefix = f"{OUTPUT}-{args.phase}-client"
    reserved, failed, receipt = (evidence / f"{prefix}-{name}.json" for name in ("RESERVED", "FAILED", "receipt"))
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
