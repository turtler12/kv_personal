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
MACHINE_ID_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
SOURCE = "completed-expanded-facts-audit-src-v1"
RUN = "completed-expanded-facts-cpu-audit-run-v1"
MANIFEST_SHA: str | None = '089c19556dc6d3d7705ee4154183c0b70791927a5610df9fb0a97bed070635f5'
EVALUATION_MANIFEST_SHA: str | None = 'd9a79e658128c45d30eb6d66d928b7465dd17eb163ea62a422ffa983e26d2128'
TRAINING_MANIFEST_SHA = "2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d"
TRAIN_CONFIG_SHA: str | None = '8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd'
TRAIN_DONE_SHA: str | None = '67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524'
TRAIN_CHECKPOINT_SHA: dict[str, str | None] = {
    "step-00000.pt": "98c81b9346a094b091bb262bd2dbfbd2eb8d124d13dfe983893945f1a1b4e21c",
    "step-00128.pt": "9027ed70c790ab3ac624c08c50b1fe8e39f3ab7c1af7e66c8cf6d2aaa77f52fe",
    "step-00256.pt": "315091c912b3af01d31628e1baa330a04890409d7b91c47758c3f2c3c53f3fd3",
    "step-00384.pt": "d6f03bba085f611f434e4fabfee25946bb2c44c0934d564bfca98c3b195922f8",
    "step-00512.pt": "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
}
FILES: dict[str, str | None] = {'run_completed_expanded_facts_audits_v1.py': '12f56af4a5b5849d35cdeb8c2f977f1b59b6f81ba04174519f0d32c4154f6da7', 'run_completed_expanded_facts_decode_audit_v1.py': 'ddbbc0ed458a732e654b16d3e7d8c87babdd5e813b153ba20d13fa15bbbd14f7'}


def require_pins() -> None:
    checkpoints = TRAIN_CHECKPOINT_SHA
    if (set(FILES) != {"run_completed_expanded_facts_audits_v1.py", "run_completed_expanded_facts_decode_audit_v1.py"}
            or not isinstance(checkpoints, dict)
            or set(checkpoints) != {f"step-{step:05d}.pt" for step in (0, 128, 256, 384, 512)}
            or any(not isinstance(value, str) or len(value) != 64
                   or any(character not in "0123456789abcdef" for character in value)
                   for value in (MACHINE_ID_SHA256, MANIFEST_SHA, EVALUATION_MANIFEST_SHA, TRAINING_MANIFEST_SHA,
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
    import sys
    sys.dont_write_bytecode = True
    from pathlib import Path
    import subprocess
    import time

    if hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest() != MACHINE_ID_SHA256:
        raise ValueError("CPU audit deployment requires the original host")
    root = Path(ROOT)
    source = root / "completed-expanded-facts-audit-src-v1"
    run = root / "completed-expanded-facts-cpu-audit-run-v1"
    evaluation = "expanded-facts-evaluation-v1"
    deployment = root / "completed-expanded-facts-audit-src-v1-deployment.json"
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
            or receipt.get("source_version") != "expanded-facts-evaluation-src-v1"
            or receipt.get("evaluation_source_manifest_sha256") != EVALUATION_MANIFEST_SHA
            or receipt.get("training_source_manifest_sha256") != TRAINING_MANIFEST_SHA
            or receipt.get("verified_training", {}).get("candidate") != "expanded-facts-v1"
            or receipt.get("verified_training", {}).get("config_sha256") != TRAIN_CONFIG_SHA
            or sha(root / "expanded-facts-v1/config.json") != TRAIN_CONFIG_SHA
            or sha(root / "expanded-facts-v1/train/DONE.json") != TRAIN_DONE_SHA
            or receipt.get("verified_training", {}).get("train_done_sha256") != TRAIN_DONE_SHA
            or receipt.get("verified_training", {}).get("checkpoint_sha256") != TRAIN_CHECKPOINT_SHA
            or json.loads((root / "expanded-facts-v1/train/DONE.json").read_text()).get("checkpoint_sha256") != TRAIN_CHECKPOINT_SHA
            or sha(root / "expanded-facts-evaluation-src-v1/deployment-manifest.json") != EVALUATION_MANIFEST_SHA
            or sha(root / "expanded-facts-src-v1/deployment-manifest.json") != TRAINING_MANIFEST_SHA):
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
    spec = importlib.util.spec_from_file_location("cpu_audit_admission", source / "run_completed_expanded_facts_audits_v1.py")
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
s=r/'completed-expanded-facts-audit-src-v1'
o=r/'completed-expanded-facts-cpu-audit-run-v1'
def write(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True);f.write('\\n')
lock_fd=int(os.environ['EXPANDED_FACTS_LOCK_FD'])
lock_stat=(r/'h100-campaign.lock').stat()
if (os.fstat(lock_fd).st_dev,os.fstat(lock_fd).st_ino)!=(lock_stat.st_dev,lock_stat.st_ino):raise RuntimeError('inherited lock inode differs')
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8','USE_TF':'0','USE_FLAX':'0','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(r/'src-v10/research'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
try:
    for task,name in [('tokenizer-checkpoints','run_completed_expanded_facts_audits_v1.py'),('decode','run_completed_expanded_facts_decode_audit_v1.py')]:
        cmd=[str(r/'runtime-v2/bin/python'),'-u',str(s/name)]
        started=time.time()
        with (o/(task+'.log')).open('x') as log:
            child=subprocess.Popen(cmd,cwd=s,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock_fd,))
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
              "lock_inode": os.fstat(lock.fileno()).st_ino, "inherited_campaign_lock": True,
              "completed_evaluation_supervisor_sha256": sha(supervisor)}
    write(run / "RESERVED.json", result)
    # Keep the same locked open-file description through wrapper and both phases.
    with (run / "runner.log").open("x") as log:
        child = subprocess.Popen([str(root / "runtime-v2/bin/python"), "-u", str(run / "runner.py")],
                                 cwd=run, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(lock.fileno(),),
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
                                      "EXPANDED_FACTS_LOCK_FD": str(lock.fileno())})
    result["pid"] = child.pid
    write(run / "launch.json", result)
    return result


def build_payload(phase: str) -> dict[str, Any]:
    require_pins()
    if phase not in {"deploy", "launch"}:
        raise ValueError("unknown CPU audit phase")
    manifest = HERE / "deployment-manifest-completed-expanded-facts-audits-v1.json"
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
    constants = {"ROOT": ROOT, "MACHINE_ID_SHA256": MACHINE_ID_SHA256,
                 "FILES": FILES, "MANIFEST_SHA": MANIFEST_SHA,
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
    prefix = f"completed-expanded-facts-audits-v1-{args.phase}"
    reservation, failure = evidence / f"{prefix}-client-RESERVED.json", evidence / f"{prefix}-client-FAILED.json"
    destination = HERE / "remote-evidence" / f"completed-expanded-facts-audits-v1-{args.phase}-receipt.json"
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
