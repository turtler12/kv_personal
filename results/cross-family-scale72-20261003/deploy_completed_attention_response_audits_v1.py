"""Deploy the frozen CPU auditors, then launch one sequential post-GPU audit run."""
from __future__ import annotations

import argparse
import base64
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import retrieve_attention_response_training_v1 as transfer


HERE = Path(__file__).resolve().parent
SOURCE = "completed-attention-response-audit-src-v1"
RUN = "completed-attention-response-cpu-audit-run-v1"
MANIFEST_SHA = "f036813b1487376b19a90762fb42036b0a268d87339bd50830b3afef9482a238"
FILES = {
    "run_completed_attention_response_audits_v1.py": "82fa17fd7d564ccf35c77c53e55a2c6803168c6ffc374e5fa470a3eccf4c54b4",
    "run_completed_attention_response_decode_audit_v1.py": "60dd6d7eff4b292a0a99ff495a89f79ef03656311439c410246e569142a51299",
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

    root = Path("/home/ubuntu/cross-family-scale72-20261003")
    source = root / "completed-attention-response-audit-src-v1"
    run = root / "completed-attention-response-cpu-audit-run-v1"
    evaluation = "attention-response-evaluation-v1"
    deployment = root / "completed-attention-response-audit-src-v1-deployment.json"
    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def write(path: Path, value: Any) -> None:
        with path.open("x") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")

    lock = (root / "h100-campaign.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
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
            or exit_record.get("exit_code") != code_by_status[receipt["status"]]):
        raise ValueError("terminal evaluation evidence differs")
    if (root / evaluation / "final").exists():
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
    spec = importlib.util.spec_from_file_location("cpu_audit_admission", source / "run_completed_attention_response_audits_v1.py")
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
import hashlib,json,os,subprocess,time
r=Path('/home/ubuntu/cross-family-scale72-20261003')
s=r/'completed-attention-response-audit-src-v1'
o=r/'completed-attention-response-cpu-audit-run-v1'
def write(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True);f.write('\\n')
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'8','MKL_NUM_THREADS':'8','USE_TF':'0','USE_FLAX':'0','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(r/'src-v10/research')}
for task,name in [('tokenizer-checkpoints','run_completed_attention_response_audits_v1.py'),('decode','run_completed_attention_response_decode_audit_v1.py')]:
    cmd=[str(r/'runtime-v2/bin/python'),'-u',str(s/name)]
    started=time.time()
    with (o/(task+'.log')).open('x') as log:
        child=subprocess.Popen(cmd,cwd=s,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        write(o/(task+'-launch.json'),{'pid':child.pid,'started':started,'command':cmd})
        code=child.wait()
    write(o/(task+'-exit.json'),{'pid':child.pid,'started':started,'finished':time.time(),'exit_code':code})
    if code:raise SystemExit(code)
write(o/'DONE.json',{'finished':time.time(),'exit_code':0,'tasks':['tokenizer-checkpoints','decode']})
'''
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("deploy", "launch"))
    args = parser.parse_args()
    manifest = HERE / "deployment-manifest-completed-attention-response-audits-v1.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError("local frozen manifest differs")
    payload: dict[str, Any] = {"phase": args.phase, "manifest_sha256": MANIFEST_SHA,
                               "manifest": base64.b64encode(manifest.read_bytes()).decode(),
                               "files": FILES}
    if args.phase == "deploy":
        payload["source"] = {}
        for name, expected in FILES.items():
            raw = (HERE / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("local frozen source differs")
            payload["source"][name] = base64.b64encode(raw).decode()
    remote = ("from typing import Any\n" + inspect.getsource(remote_action)
              + "\nprint(__import__('json').dumps(remote_action("
              + repr(payload) + "),sort_keys=True))\n")
    result = transfer.run_remote(remote)
    destination = HERE / "remote-evidence" / f"completed-attention-response-audits-v1-{args.phase}-receipt.json"
    with destination.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
