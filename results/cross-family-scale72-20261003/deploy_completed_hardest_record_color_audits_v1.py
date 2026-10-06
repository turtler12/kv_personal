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
SOURCE = "completed-hardest-record-color-audit-src-v1"
RUN = "completed-hardest-record-color-cpu-audit-run-v1"
MANIFEST_SHA = '3c8838fb48ad7ac4060b31f51003bc8b67d4f3e175a88814053cc7786f561848'
EVALUATION_MANIFEST_SHA = '2b2f9ef460d4079dba3d3e00022e81bbab71ee4ba6c2f453e19c7e9c199ed06f'
TRAINING_MANIFEST_SHA = "06565608728663d20a3c27aa3e07f6a679faa989eeee91b79dfa0d8e5b761184"
TRAIN_CONFIG_SHA = "b9e3a6afe77b6700e1ba3627502c22f1368e0c53cf67ee748c14f2205efae2e3"
TRAIN_DONE_SHA = 'aa1aac1c521f9eb0143d35d2b21115c95ce3c202b9dcd8faaa729408297b0c3c'
TRAIN_CHECKPOINT_SHA = {
    "step-00000.pt": "00c606e5e845bc4a0260da5638284516e1fcea3f8d97881db5019c84cf0f3db8",
    "step-00032.pt": "5bd31666f1cbcbb6ca0f635ed164ea1a0a27e95a08c29e866b543c1fbd12097c",
    "step-00064.pt": "2a1f949badf237775434b429f11fc62b1799dd7f5e3c5e77737ad8b89d1669d7",
    "step-00096.pt": "e765e262ef457144df08233bb3392078d1f0aaf87f2a568b7f940ccd3bac4425",
    "step-00128.pt": "5495bc4eacd2028bc75fca568210846bc7c0490305d29308bdd2b123b582f266"
}
FILES: dict[str, str | None] = {
    "run_completed_hardest_record_color_audits_v1.py": "283c9e98348a5b91a04b3d068e692c93f84c858bf25b9b0cac44e8db3f8f5716",
    "run_completed_hardest_record_color_decode_audit_v1.py": "7b7592c70cf2538ed63ec208d15201cd0423c889554117a0710e8dbf4fc6b9a9",
}


def require_pins() -> None:
    checkpoints = TRAIN_CHECKPOINT_SHA
    if (not isinstance(checkpoints, dict)
            or set(checkpoints) != {f"step-{step:05d}.pt" for step in (0, 32, 64, 96, 128)}
            or any(not isinstance(value, str) or len(value) != 64
                   or any(character not in "0123456789abcdef" for character in value)
                   for value in (MANIFEST_SHA, EVALUATION_MANIFEST_SHA, TRAINING_MANIFEST_SHA,
                                 TRAIN_CONFIG_SHA, TRAIN_DONE_SHA, *FILES.values(), *checkpoints.values()))):
        raise ValueError("completed CPU audit source/training pins are unresolved")


def remote_action(payload: dict[str, Any]) -> dict[str, Any]:
    require_pins()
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
    source = root / "completed-hardest-record-color-audit-src-v1"
    run = root / "completed-hardest-record-color-cpu-audit-run-v1"
    evaluation = "hardest-record-color-evaluation-v1"
    deployment = root / "completed-hardest-record-color-audit-src-v1-deployment.json"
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
            or receipt.get("source_version") != "hardest-record-color-evaluation-src-v1"
            or receipt.get("evaluation_source_manifest_sha256") != EVALUATION_MANIFEST_SHA
            or receipt.get("training_source_manifest_sha256") != TRAINING_MANIFEST_SHA
            or receipt.get("verified_training", {}).get("candidate") != "hardest-record-color-v1"
            or receipt.get("verified_training", {}).get("config_sha256") != TRAIN_CONFIG_SHA
            or sha(root / "hardest-record-color-v1/config.json") != TRAIN_CONFIG_SHA
            or sha(root / "hardest-record-color-v1/train/DONE.json") != TRAIN_DONE_SHA
            or receipt.get("verified_training", {}).get("train_done_sha256") != TRAIN_DONE_SHA
            or receipt.get("verified_training", {}).get("checkpoint_sha256") != TRAIN_CHECKPOINT_SHA
            or json.loads((root / "hardest-record-color-v1/train/DONE.json").read_text()).get("checkpoint_sha256") != TRAIN_CHECKPOINT_SHA
            or sha(root / "hardest-record-color-evaluation-src-v1/deployment-manifest.json") != EVALUATION_MANIFEST_SHA
            or sha(root / "hardest-record-color-src-v1/deployment-manifest.json") != TRAINING_MANIFEST_SHA):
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
    spec = importlib.util.spec_from_file_location("cpu_audit_admission", source / "run_completed_hardest_record_color_audits_v1.py")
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
s=r/'completed-hardest-record-color-audit-src-v1'
o=r/'completed-hardest-record-color-cpu-audit-run-v1'
def write(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True);f.write('\\n')
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8','USE_TF':'0','USE_FLAX':'0','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(r/'src-v10/research'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
try:
    for task,name in [('tokenizer-checkpoints','run_completed_hardest_record_color_audits_v1.py'),('decode','run_completed_hardest_record_color_decode_audit_v1.py')]:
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
    require_pins()
    if phase not in {"deploy", "launch"}:
        raise ValueError("unknown CPU audit phase")
    manifest = HERE / "deployment-manifest-completed-hardest-record-color-audits-v1.json"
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
    require_pins()
    constants = {"ROOT": ROOT, "FILES": FILES, "MANIFEST_SHA": MANIFEST_SHA,
                 "EVALUATION_MANIFEST_SHA": EVALUATION_MANIFEST_SHA,
                 "TRAINING_MANIFEST_SHA": TRAINING_MANIFEST_SHA, "TRAIN_CONFIG_SHA": TRAIN_CONFIG_SHA,
                 "TRAIN_DONE_SHA": TRAIN_DONE_SHA, "TRAIN_CHECKPOINT_SHA": TRAIN_CHECKPOINT_SHA}
    return ("from typing import Any\n" + "\n".join(f"{key}={value!r}" for key, value in constants.items())
            + "\n" + inspect.getsource(require_pins) + "\n" + inspect.getsource(remote_action)
            + "\nprint(__import__('json').dumps(remote_action(" + repr(payload) + "),sort_keys=True))\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("deploy", "launch"))
    args = parser.parse_args(argv)
    payload = build_payload(args.phase)
    evidence = HERE / "remote-evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    prefix = f"completed-hardest-record-color-audits-v1-{args.phase}"
    reservation, failure = evidence / f"{prefix}-client-RESERVED.json", evidence / f"{prefix}-client-FAILED.json"
    destination = HERE / "remote-evidence" / f"completed-hardest-record-color-audits-v1-{args.phase}-receipt.json"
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
