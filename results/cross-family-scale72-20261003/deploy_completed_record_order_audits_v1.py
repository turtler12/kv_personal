"""Deploy the frozen CPU auditors, then launch one sequential post-GPU audit run."""
from __future__ import annotations

import argparse
import base64
import hashlib
import inspect
import json
from pathlib import Path
import time
from typing import Any

import retrieve_record_order_training_v1 as transfer


HERE = Path(__file__).resolve().parent
ROOT = "/home/ubuntu/cross-family-scale72-20261003"
SOURCE = "completed-record-order-audit-src-v1"
RUN = "completed-record-order-cpu-audit-run-v1"
MANIFEST_SHA = "b99cd03330e73e01c8886f268425cd64cc114d8614d8400cc3c723f9f0f0f669"
EVALUATION_MANIFEST_SHA = "5b70c9697b8556ff4fcf876e84a8b6d20cb96f84debd2e6d05b8557ff02d9fbc"
TRAINING_MANIFEST_SHA = "fc3d560b98b8cb164fdb7e1865c4cf3fe5f14d6267126e51b5d76a7f8bf5ef66"
TRAIN_CONFIG_SHA = "c1a468265c3c8241c66c8b15676d3512546bb05ba31b5f5ccf584ea9abc260c5"
FILES = {
    "run_completed_record_order_audits_v1.py": "494a546f43bf4b40187f5e0f6b335eeae0d522edccd16ce4abcd2f74397c8638",
    "run_completed_record_order_decode_audit_v1.py": "423b7d85c80a45df8fd6d44341a1c90a076a600b0c0909dc00103b9ad32b3ee2",
}


def remote_action(payload: dict[str, Any]) -> dict[str, Any]:
    import base64
    import fcntl
    import hashlib
    import importlib.util
    import json
    import os
    from pathlib import Path
    import subprocess
    import time

    root = Path(ROOT)
    source = root / "completed-record-order-audit-src-v1"
    run = root / "completed-record-order-cpu-audit-run-v1"
    evaluation = "record-order-evaluation-v1"
    deployment = root / "completed-record-order-audit-src-v1-deployment.json"
    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def write(path: Path, value: Any) -> None:
        with path.open("x") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")

    lock = (root / "h100-campaign.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if payload.get("phase") not in {"deploy", "launch"}:
        raise ValueError("unknown CPU audit phase")
    if payload.get("files") != FILES or payload.get("manifest_sha256") != MANIFEST_SHA:
        raise ValueError("frozen CPU audit payload binding differs")
    supervisor = root / f"{evaluation}-development-supervisor.json"
    receipt = json.loads(supervisor.read_text())
    code_by_status = {"development_rejected": 2,
                      "development_complete_independent_audit_pending": 0}
    if receipt.get("status") not in code_by_status:
        raise ValueError("GPU evaluation is not terminal")
    done = root / evaluation / "development/DONE.json"
    exit_record = json.loads((root / f"{evaluation}-development-exit.json").read_text())
    if (receipt.get("completed") != [exit_record]
            or exit_record.get("done_sha256") != sha(done)
            or type(exit_record.get("exit_code")) is not int
            or exit_record.get("exit_code") != code_by_status[receipt["status"]]
            or exit_record.get("stage") != "development"
            or receipt.get("campaign") != evaluation or receipt.get("phase") != "development"
            or receipt.get("source_version") != "record-order-evaluation-src-v1"
            or receipt.get("evaluation_source_manifest_sha256") != EVALUATION_MANIFEST_SHA
            or receipt.get("training_source_manifest_sha256") != TRAINING_MANIFEST_SHA
            or receipt.get("verified_training", {}).get("candidate") != "record-order-v1"
            or receipt.get("verified_training", {}).get("config_sha256") != TRAIN_CONFIG_SHA
            or sha(root / "record-order-v1/config.json") != TRAIN_CONFIG_SHA
            or receipt.get("verified_training", {}).get("train_done_sha256") != sha(root / "record-order-v1/train/DONE.json")
            or sha(root / "record-order-evaluation-src-v1/deployment-manifest.json") != EVALUATION_MANIFEST_SHA
            or sha(root / "record-order-src-v1/deployment-manifest.json") != TRAINING_MANIFEST_SHA):
        raise ValueError("terminal evaluation evidence differs")
    final_paths = [root / evaluation / "final"] + [root / f"{evaluation}-final{suffix}" for suffix in (
        "-supervisor.json", "-exit.json", "-FAILED.json", ".log", "-supervisor.log",
        "-launch.json", "-launch-reserved.json", "-launch-FAILED.json",
    )]
    if any(path.exists() for path in final_paths):
        raise ValueError("final must remain unused during development audit")
    manifest_raw = base64.b64decode(payload["manifest"], validate=True)
    if hashlib.sha256(manifest_raw).hexdigest() != payload["manifest_sha256"]:
        raise ValueError("manifest payload changed")
    manifest = json.loads(manifest_raw)
    if manifest != {"version": source.name, "files": payload["files"]}:
        raise ValueError("manifest identity differs")
    if payload["phase"] == "deploy":
        if source.exists() or deployment.exists() or run.exists():
            raise FileExistsError("CPU source or audit run already attempted")
        decoded = {name: base64.b64decode(value, validate=True)
                   for name, value in payload["source"].items()}
        if (set(decoded) != set(manifest["files"])
                or any(Path(name).name != name or hashlib.sha256(raw).hexdigest()
                       != manifest["files"][name] for name, raw in decoded.items())):
            raise ValueError("frozen source payload differs")
        source.mkdir()
        for name, raw in {**decoded, "deployment-manifest.json": manifest_raw}.items():
            with (source / name).open("xb") as stream:
                stream.write(raw)
            (source / name).chmod(0o444)
        result = {"version": source.name, "manifest_sha256": sha(source / "deployment-manifest.json"),
                  "files": manifest["files"], "remote_time": time.time(),
                  "completed_evaluation_supervisor_sha256": sha(supervisor),
                  "lock_inode": os.fstat(lock.fileno()).st_ino, "audits_launched": False}
        write(deployment, result)
        return result
    if payload["phase"] != "launch":
        raise ValueError("unknown CPU audit phase")
    if (sha(source / "deployment-manifest.json") != payload["manifest_sha256"]
            or any(sha(source / name) != expected for name, expected in manifest["files"].items())
            or json.loads(deployment.read_text())["manifest_sha256"] != payload["manifest_sha256"]):
        raise ValueError("deployed source differs")
    spec = importlib.util.spec_from_file_location("cpu_audit_admission", source / "run_completed_record_order_audits_v1.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load CPU audit admission")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.terminal_evaluation(root)
    helper.verify_audit_source(root)
    if run.exists() or (root / evaluation / "audits-v1").exists():
        raise FileExistsError("CPU audit already attempted")
    run.mkdir()
    runner = '''from pathlib import Path
import json,os,subprocess,time,traceback
r=Path(ROOT_VALUE)
s=r/'completed-record-order-audit-src-v1'
o=r/'completed-record-order-cpu-audit-run-v1'
def write(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True);f.write('\\n')
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8','USE_TF':'0','USE_FLAX':'0','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(r/'src-v10/research'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
try:
    for task,name in [('tokenizer-checkpoints','run_completed_record_order_audits_v1.py'),('decode','run_completed_record_order_decode_audit_v1.py')]:
        cmd=[str(r/'runtime-v2/bin/python'),'-u',str(s/name)]
        started=time.time()
        with (o/(task+'.log')).open('x') as log:
            child=subprocess.Popen(cmd,cwd=s,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            write(o/(task+'-launch.json'),{'pid':child.pid,'started':started,'command':cmd})
            code=child.wait()
        write(o/(task+'-exit.json'),{'pid':child.pid,'started':started,'finished':time.time(),'exit_code':code})
        if code:raise SystemExit(code)
    write(o/'DONE.json',{'finished':time.time(),'exit_code':0,'tasks':['tokenizer-checkpoints','decode']})
except BaseException as exc:
    write(o/'FAILED.json',{'finished':time.time(),'error':repr(exc),'traceback':traceback.format_exc()})
    raise
'''.replace("ROOT_VALUE", repr(str(root)))
    compile(runner, str(run / "runner.py"), "exec")
    with (run / "runner.py").open("x") as stream:
        stream.write(runner)
    result = {"phase": "post-development-cpu-audits", "started": time.time(),
              "source_manifest_sha256": sha(source / "deployment-manifest.json"),
              "runner_sha256": sha(run / "runner.py"), "cpu_only": True,
              "completed_evaluation_supervisor_sha256": sha(supervisor)}
    write(run / "RESERVED.json", result)
    # Each frozen auditor acquires the shared nonblocking lock itself. Release
    # the admission lock before spawning; a competing job makes the child refuse.
    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    lock.close()
    with (run / "runner.log").open("x") as log:
        child = subprocess.Popen([str(root / "runtime-v2/bin/python"), "-u", str(run / "runner.py")],
                                 cwd=run, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True,
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"})
    result["pid"] = child.pid
    write(run / "launch.json", result)
    return result


def build_payload(phase: str) -> dict[str, Any]:
    if phase not in {"deploy", "launch"}:
        raise ValueError("unknown CPU audit phase")
    manifest = HERE / "deployment-manifest-completed-record-order-audits-v1.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError("local frozen manifest differs")
    payload: dict[str, Any] = {"phase": phase, "manifest_sha256": MANIFEST_SHA,
                               "manifest": base64.b64encode(manifest.read_bytes()).decode(),
                               "files": FILES}
    if phase == "deploy":
        payload["source"] = {}
        for name, expected in FILES.items():
            raw = (HERE / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("local frozen source differs")
            payload["source"][name] = base64.b64encode(raw).decode()
    return payload


def render_remote(payload: dict[str, Any]) -> str:
    constants = {"ROOT": ROOT, "FILES": FILES, "MANIFEST_SHA": MANIFEST_SHA,
                 "EVALUATION_MANIFEST_SHA": EVALUATION_MANIFEST_SHA,
                 "TRAINING_MANIFEST_SHA": TRAINING_MANIFEST_SHA, "TRAIN_CONFIG_SHA": TRAIN_CONFIG_SHA}
    return ("from typing import Any\n" + "\n".join(f"{key}={value!r}" for key, value in constants.items())
            + "\n" + inspect.getsource(remote_action)
            + "\nprint(__import__('json').dumps(remote_action(" + repr(payload) + "),sort_keys=True))\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("deploy", "launch"))
    args = parser.parse_args(argv)
    payload = build_payload(args.phase)
    evidence = HERE / "remote-evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    prefix = f"completed-record-order-audits-v1-{args.phase}"
    reservation, failure = evidence / f"{prefix}-client-RESERVED.json", evidence / f"{prefix}-client-FAILED.json"
    destination = HERE / "remote-evidence" / f"completed-record-order-audits-v1-{args.phase}-receipt.json"
    if any(path.exists() for path in (reservation, failure, destination)):
        raise FileExistsError("CPU audit client action already attempted; inspect existing evidence")
    with reservation.open("x") as stream:
        json.dump({"phase": args.phase, "started": time.time(), "manifest_sha256": MANIFEST_SHA}, stream)
    try:
        result = transfer.run_remote(render_remote(payload))
    except BaseException as error:
        with failure.open("x") as stream:
            json.dump({"error": repr(error), "remote_state_must_be_inspected": True}, stream)
        raise
    with destination.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
