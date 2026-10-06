"""Deploy and launch the completed early-layer diagnostic's CPU-only decode audit."""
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
SOURCE = "early-layer-paired-audit-src-v1"
RUN = "early-layer-paired-cpu-audit-run-v1"
DIAGNOSTIC = "early-layer-paired-v1"
PROOF = f"{DIAGNOSTIC}/audits-v1"
MACHINE_ID_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
MANIFEST_SHA256: str | None = "8477324edae891ebafeb2ec51f61b0b12a3e190a2d9892483f59dd5c88e6db42"
FILES: dict[str, str | None] = {
    "audit_early_layer_paired_decode_v1.py": "94919dabae8ec3690dc03948d8259d97016e6bfffce4912498e747d28c630e6e",
}
DIAGNOSTIC_SOURCE_MANIFEST_SHA256 = "4544867dbd4a48e381c89ceb6c9ed2521f90e373daa6b7a81ea61b828e957b42"
DIAGNOSTIC_SUPERVISOR_SHA256: str | None = "a486b4b1de3618bdc0fcf09e1c0056f37b4872dbacb68f86ddfce6da5c5ca88b"
DIAGNOSTIC_EXIT_SHA256: str | None = "dfa08888aaf7ea5837de59f794e46f6e6bdbd0c4b30ba963931aeebe030cf346"
DIAGNOSTIC_DONE_SHA256: str | None = "4c4c1050e07f2e74bcb55984597b179298a0335ebbf0654091b0a4a75e223829"
DIAGNOSTIC_ROWS_SHA256: str | None = "c68bd005502a8426f98d844399fa4a144c093b5c979964476fe5bbc0a757ca33"
DIAGNOSTIC_PROVENANCE_SHA256: str | None = "3d612f7beff544acf3b566b12e055edcb995feeb6bcff93397584e51762e4e08"
MANIFEST_FILE = HERE / "deployment-manifest-early-layer-paired-audit-v1.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def require_pins() -> None:
    values = (MANIFEST_SHA256, *FILES.values(), DIAGNOSTIC_SUPERVISOR_SHA256,
              DIAGNOSTIC_EXIT_SHA256, DIAGNOSTIC_DONE_SHA256,
              DIAGNOSTIC_ROWS_SHA256, DIAGNOSTIC_PROVENANCE_SHA256)
    if any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
           for value in values):
        raise RuntimeError("completed early-layer CPU audit pins are unresolved")


def safe(root: Path, relative: str) -> Path:
    path = root.resolve() / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts or path.resolve() != path:
        raise ValueError("unsafe or symlinked CPU audit path")
    return path


def verify_machine() -> None:
    if hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest() != MACHINE_ID_SHA256:
        raise ValueError("early-layer CPU audit requires the original machine")


def terminal_diagnostic(root: Path) -> dict[str, str]:
    require_pins()
    supervisor_name, exit_name = f"{DIAGNOSTIC}-supervisor.json", f"{DIAGNOSTIC}-exit.json"
    done_name, rows_name = f"{DIAGNOSTIC}/DONE.json", f"{DIAGNOSTIC}/rows.jsonl"
    provenance_name = f"{DIAGNOSTIC}/provenance.json"
    source_manifest = "early-layer-paired-src-v1/deployment-manifest.json"
    expected = {supervisor_name: DIAGNOSTIC_SUPERVISOR_SHA256, exit_name: DIAGNOSTIC_EXIT_SHA256,
                done_name: DIAGNOSTIC_DONE_SHA256, rows_name: DIAGNOSTIC_ROWS_SHA256,
                provenance_name: DIAGNOSTIC_PROVENANCE_SHA256,
                source_manifest: DIAGNOSTIC_SOURCE_MANIFEST_SHA256}
    if any(sha(safe(root, name)) != digest for name, digest in expected.items()):
        raise ValueError("completed early-layer diagnostic hashes differ")
    supervisor, exit_record, done = (read(safe(root, name))
                                     for name in (supervisor_name, exit_name, done_name))
    if (supervisor.get("status") != "complete" or supervisor.get("campaign") != DIAGNOSTIC
            or supervisor.get("completed") != exit_record or exit_record.get("exit_code") != 0
            or exit_record.get("done_sha256") != DIAGNOSTIC_DONE_SHA256
            or done.get("schema_version") != "scale72-early-layer-paired-diagnostic/v1"
            or done.get("status") != "complete" or done.get("requests") != 2816
            or done.get("rows_sha256") != DIAGNOSTIC_ROWS_SHA256
            or done.get("provenance_sha256") != DIAGNOSTIC_PROVENANCE_SHA256
            or done.get("diagnostic_only") is not True or done.get("final_data_used") is not False):
        raise ValueError("early-layer diagnostic is not terminal complete")
    forbidden = [f"{DIAGNOSTIC}/ERROR.json", f"{DIAGNOSTIC}-FAILED.json"]
    evaluation = "hardest-record-color-evaluation-v1"
    forbidden += [f"{evaluation}/final"] + [f"{evaluation}-final{suffix}" for suffix in (
        "-supervisor.json", "-exit.json", "-FAILED.json", ".log", "-supervisor.log",
        "-launch.json", "-launch-reserved.json", "-launch-FAILED.json")]
    if any(safe(root, name).exists() for name in forbidden):
        raise ValueError("CPU audit refuses diagnostic failure or final artifacts")
    return {name: str(digest) for name, digest in expected.items()}


def source_binding(root: Path) -> dict[str, Any]:
    require_pins()
    source = safe(root, SOURCE)
    manifest = source / "deployment-manifest.json"
    if (sha(manifest) != MANIFEST_SHA256
            or read(manifest) != {"version": SOURCE, "files": FILES}
            or set(path.name for path in source.iterdir()) != {*FILES, "deployment-manifest.json"}
            or any(sha(source / name) != digest for name, digest in FILES.items())):
        raise ValueError("immutable early-layer CPU audit source differs")
    return {"source_version": SOURCE, "source_manifest_sha256": MANIFEST_SHA256,
            "source_files_sha256": dict(FILES)}


def runner_source(root: Path) -> str:
    return '''from pathlib import Path
import fcntl,hashlib,json,os,subprocess,time,traceback
r=Path(ROOT_VALUE);s=r/SOURCE_VALUE;o=r/RUN_VALUE;p=r/PROOF_VALUE
def write(path,value):
 with path.open('x') as stream:json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\\n')
fd_text=os.environ.get('EARLY_LAYER_PAIRED_LOCK_FD','')
if not fd_text.isdecimal():raise RuntimeError('inherited campaign lock FD required')
fd=int(fd_text);actual=os.fstat(fd);expected=(r/'h100-campaign.lock').stat()
if (actual.st_dev,actual.st_ino)!=(expected.st_dev,expected.st_ino):raise RuntimeError('wrong inherited campaign lock')
with (r/'h100-campaign.lock').open('a+') as probe:
 try:fcntl.flock(probe.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:pass
 else:raise RuntimeError('campaign lock not held by CPU audit wrapper')
command=[str(r/'runtime-v2/bin/python'),'-u',str(s/'audit_early_layer_paired_decode_v1.py'),'--root',str(r)]
record={'command':command,'started':time.time(),'cpu_only':True,'source_manifest_sha256':MANIFEST_VALUE}
try:
 env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8','USE_TF':'0','USE_FLAX':'0','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(r/'src-v10/research'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
 with (o/'auditor.log').open('x') as log:
  child=subprocess.Popen(command,cwd=s,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,))
  record['pid']=child.pid;write(o/'auditor-launch.json',record);code=child.wait()
 terminal={**record,'finished':time.time(),'exit_code':code};write(o/'auditor-exit.json',terminal)
 if code:raise SystemExit(code)
 write(o/'DONE.json',{'finished':time.time(),'exit_code':0,'task':'decode','proof_sha256':hashlib.sha256((p/'cpu-decode-audit.json').read_bytes()).hexdigest(),'audit_done_sha256':hashlib.sha256((p/'DONE.json').read_bytes()).hexdigest()})
except BaseException as error:
 write(o/'FAILED.json',{'finished':time.time(),'error':repr(error),'traceback':traceback.format_exc()});raise
'''.replace("ROOT_VALUE", repr(str(root))).replace("SOURCE_VALUE", repr(SOURCE)).replace(
        "RUN_VALUE", repr(RUN)).replace("PROOF_VALUE", repr(PROOF)).replace(
        "MANIFEST_VALUE", repr(MANIFEST_SHA256))


def remote_action(payload: dict[str, Any]) -> dict[str, Any]:
    import fcntl
    import os
    import subprocess

    require_pins()
    verify_machine()
    root = Path(ROOT)
    phase = payload.get("phase")
    if phase not in {"deploy", "launch"}:
        raise ValueError("only deploy and launch are authorized")
    if payload.get("files") != FILES or payload.get("manifest_sha256") != MANIFEST_SHA256:
        raise ValueError("CPU audit payload pins differ")
    manifest_raw = base64.b64decode(payload["manifest"], validate=True)
    if (hashlib.sha256(manifest_raw).hexdigest() != MANIFEST_SHA256
            or json.loads(manifest_raw) != {"version": SOURCE, "files": FILES}):
        raise ValueError("CPU audit manifest payload differs")
    lock = safe(root, "h100-campaign.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    terminal = terminal_diagnostic(root)
    source, run = safe(root, SOURCE), safe(root, RUN)
    deployment = safe(root, f"{SOURCE}-deployment.json")
    if phase == "deploy":
        reserved, failed = (safe(root, f"{SOURCE}-deploy-{kind}.json")
                            for kind in ("RESERVED", "FAILED"))
        if any(path.exists() for path in (source, run, deployment, reserved, failed)):
            raise FileExistsError("CPU audit source deployment already attempted")
        decoded = {name: base64.b64decode(raw, validate=True) for name, raw in payload["source"].items()}
        if (set(decoded) != set(FILES)
                or any(hashlib.sha256(raw).hexdigest() != FILES[name] for name, raw in decoded.items())):
            raise ValueError("CPU audit source payload differs")
        attempt = {"phase": phase, "started": time.time(), "lock_inode": os.fstat(lock.fileno()).st_ino,
                   "source_manifest_sha256": MANIFEST_SHA256, "terminal_sha256": terminal}
        write(reserved, attempt)
        try:
            source.mkdir()
            for name, raw in {**decoded, "deployment-manifest.json": manifest_raw}.items():
                with (source / name).open("xb") as stream:
                    stream.write(raw)
                (source / name).chmod(0o444)
            source.chmod(0o555)
            result = {**attempt, **source_binding(root), "status": "deployed", "finished": time.time(),
                      "reservation_sha256": sha(reserved), "audit_launched": False,
                      "checkpoint_payloads_transferred": False, "private_inputs_transferred": False,
                      "private_arrays_transferred": False, "logs_transferred": False}
            write(deployment, result)
            return result
        except BaseException as error:
            write(failed, {**attempt, "error": repr(error), "finished": time.time()})
            raise
    binding = source_binding(root)
    deployed = read(deployment)
    if any(deployed.get(key) != value for key, value in {**binding, "terminal_sha256": terminal}.items()):
        raise ValueError("CPU audit deployment receipt differs")
    reserved, failed = (safe(root, f"{RUN}-launch-{kind}.json") for kind in ("RESERVED", "FAILED"))
    launch = safe(root, f"{RUN}-launch.json")
    attempted = [run, safe(root, PROOF), reserved, failed, launch]
    if any(path.exists() for path in attempted):
        raise FileExistsError("CPU audit launch already attempted")
    script = runner_source(root)
    compile(script, str(run / "runner.py"), "exec")
    attempt = {"phase": phase, "started": time.time(), "cpu_only": True,
               "cuda_visible_devices": "", "lock_inode": os.fstat(lock.fileno()).st_ino,
               "runner_sha256": hashlib.sha256(script.encode()).hexdigest(),
               "terminal_sha256": terminal, **binding}
    write(reserved, attempt)
    try:
        run.mkdir()
        with (run / "runner.py").open("x") as stream:
            stream.write(script)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
               "EARLY_LAYER_PAIRED_LOCK_FD": str(lock.fileno())}
        with safe(root, f"{RUN}-launcher.log").open("x") as log:
            child = subprocess.Popen([str(root / "runtime-v2/bin/python"), "-u", str(run / "runner.py")],
                                     cwd=run, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True,
                                     pass_fds=(lock.fileno(),))
        result = {**attempt, "status": "launched", "pid": child.pid,
                  "reservation_sha256": sha(reserved), "finished": time.time()}
        write(launch, result)
        return result
    except BaseException as error:
        write(failed, {**attempt, "error": repr(error), "finished": time.time()})
        raise


def build_payload(phase: str) -> dict[str, Any]:
    require_pins()
    if phase not in {"deploy", "launch"}:
        raise ValueError("only deploy and launch are authorized")
    manifest = MANIFEST_FILE.read_bytes()
    if (hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256
            or json.loads(manifest) != {"version": SOURCE, "files": FILES}):
        raise ValueError("local reviewed CPU audit manifest differs")
    payload: dict[str, Any] = {"phase": phase, "manifest": base64.b64encode(manifest).decode(),
                              "manifest_sha256": MANIFEST_SHA256, "files": FILES}
    if phase == "deploy":
        payload["source"] = {}
        for name, digest in FILES.items():
            raw = (HERE / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("local reviewed CPU auditor differs")
            payload["source"][name] = base64.b64encode(raw).decode()
    return payload


def render_remote(payload: dict[str, Any]) -> str:
    constants = {name: globals()[name] for name in (
        "ROOT", "SOURCE", "RUN", "DIAGNOSTIC", "PROOF", "MACHINE_ID_SHA256",
        "MANIFEST_SHA256", "FILES", "DIAGNOSTIC_SOURCE_MANIFEST_SHA256",
        "DIAGNOSTIC_SUPERVISOR_SHA256", "DIAGNOSTIC_EXIT_SHA256", "DIAGNOSTIC_DONE_SHA256",
        "DIAGNOSTIC_ROWS_SHA256", "DIAGNOSTIC_PROVENANCE_SHA256")}
    functions = (sha, read, write, require_pins, safe, verify_machine,
                 terminal_diagnostic, source_binding, runner_source, remote_action)
    return ("import base64,hashlib,json,re,time\nfrom pathlib import Path\nfrom typing import Any\n"
            + "\n".join(f"{key}={value!r}" for key, value in constants.items()) + "\n"
            + "\n".join(inspect.getsource(function) for function in functions)
            + "\nprint(json.dumps(remote_action(" + repr(payload) + "),sort_keys=True,allow_nan=False))\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("deploy", "launch"))
    args = parser.parse_args(argv)
    payload = build_payload(args.phase)
    evidence = HERE / "remote-evidence"
    prefix = f"{RUN}-{args.phase}-client"
    reserved, failed, receipt = (evidence / f"{prefix}-{kind}.json"
                                 for kind in ("RESERVED", "FAILED", "receipt"))
    if any(path.exists() for path in (reserved, failed, receipt)):
        raise FileExistsError("CPU audit client phase already attempted")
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
