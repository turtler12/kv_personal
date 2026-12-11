"""Run a token probe on existing dedicated Inkling GPU hosts.

    python -m scripts.inkling_token_remote --config site.json < request.json

The JSON site file names primary and mini SSH hosts, existing model/lock paths,
the pinned image, remote_root, ridge, engine_config, tokenizer_pin and model
revisions. All prompt bytes travel over stdin. Capture jobs hold the existing
GPU lock, verify idle GPU memory, then use separate dedicated containers. A
successful prompt's all-token captures are reused for new positions/visits.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import shlex
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.inkling_token_probe import read_request, require

SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
               "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]
REMOTE = r"""
import fcntl, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
c = json.load(sys.stdin)
root = Path(c["remote_root"]) / "probes" / c["key"]
root.mkdir(parents=True, exist_ok=True)
role = c["role"]
role_path = root / "captures" / role
done = role_path / c["artifact"] / "metadata.json"
if done.is_file():
    print(json.dumps(dict(root=str(root), cached=True)))
    raise SystemExit()
with open(c["lock"], "a") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(role.capitalize() + " GPUs are busy with another experiment. Retry when the host is free.")
    memory = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                     "--format=csv,noheader,nounits"], text=True)
    if any(int(x) > 0 for x in memory.split()):
        sys.exit(role.capitalize() + " GPUs are in use. Retry when the host is free.")
    attempt = Path(tempfile.mkdtemp(dir=root, prefix=role+"-"))
    (attempt / "incoming.json").write_text(json.dumps(c["request"]))
    name = "inkling-token-" + c["key"][:12] + "-" + attempt.name
    cmd = ["sudo", "-n", "docker", "run", "--rm", "--name", name, "--gpus", "all", "--ipc=host",
           "-e", "OMP_NUM_THREADS=4", "-e", "PYTHONPATH=/repo", "-v", c["code"]+":/repo:ro",
           "-v", str(attempt)+":/result", "-v", c["models"]+":/models:ro",
           "-v", c["engine_config"]+":/engine.json:ro", "--entrypoint", "python3", c["image"],
           "-m", "scripts.inkling_token_probe", "capture", "--request", "/result/incoming.json",
           "--tokenizer", "/models/Mini/tokenizer.json", "--tokenizer-pin", c["tokenizer_pin"],
           "--output", "/result", "--role", role, "--"+role+"-model",
           "/models/"+("Mini" if role=="mini" else "Small"), "--"+role+"-revision",
           c[role+"_revision"], "--engine-config", "/engine.json"]
    with (attempt / "container.log").open("w") as log:
        try:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        except subprocess.TimeoutExpired:
            subprocess.run(["sudo", "-n", "docker", "rm", "-f", name], capture_output=True)
            raise
    if result.returncode:
        detail = attempt / (role+".log")
        if not detail.is_file():
            detail = attempt / "container.log"
        sys.exit("Capture failed: " + detail.read_text()[-4000:])
    captured = attempt / "captures" / role
    if not (captured / c["artifact"] / "metadata.json").is_file():
        sys.exit("Capture returned without a complete token record")
    if role == "small":
        temp = root / (attempt.name + ".json")
        shutil.copyfile(attempt / "request.json", temp)
        temp.replace(root / "request.json")
    role_path.parent.mkdir(exist_ok=True)
    role_path.symlink_to(os.path.relpath(captured, role_path.parent), target_is_directory=True)
print(json.dumps(dict(root=str(root), cached=False)))
"""



def ssh(host, arguments, *, data=None, timeout=1900):
    result = subprocess.run(["ssh", *SSH_OPTIONS, host, shlex.join(arguments)],
                            input=data, capture_output=True, timeout=timeout)
    require(result.returncode == 0, result.stderr.decode(errors="replace")[-6000:])
    return result.stdout


def provision(host, root, source):
    repo = Path(__file__).resolve().parents[1]
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        files = [
            "scripts/inkling_token_probe.py", "scripts/inkling_ridge_capture.py",
            "scripts/inkling_ridge_fit.py", "scripts/inkling_state_bridge.py",
            "kvt_vllm/inkling_training_cli.py", "kvt_vllm/inkling_training.py",
            "kvt_vllm/inkling_training_connector.py", "kvt_vllm/inkling_rpc.py",
            "kvt_vllm/inkling_worker.py", "kvt_vllm/inkling_transfer.py",
        ]
        files.extend(str(path.relative_to(repo)) for path in (repo / "kvt").rglob("*.py"))
        files.extend(str(path.relative_to(repo)) for path in (repo / "configs").rglob("*.yaml"))
        for name in files:
            tar.add(repo / name, arcname=name)
    payload = gzip.compress(buffer.getvalue(), mtime=0)
    code = root + "/code-" + hashlib.sha256(source.encode() + payload).hexdigest()[:16]
    present = ssh(host, ["python3", "-c",
                         "from pathlib import Path; import sys; print(int(Path(sys.argv[1]).is_file()))",
                         code + "/.complete"], timeout=30)
    if present.strip() == b"1":
        return code
    script = (
        "import io,pathlib,shutil,sys,tarfile; p=pathlib.Path(sys.argv[1]); "
        "shutil.copytree(sys.argv[2],p,dirs_exist_ok=True); "
        "tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read()),mode='r:gz').extractall(p); "
        "p.joinpath('.complete').write_text('ok')"
    )
    ssh(host, ["python3", "-c", script, code, source], data=payload, timeout=120)
    return code


def check_availability(role, site, config, key, artifact):
    """Fail before staging code or starting either model if a required host is busy."""
    check = """
import fcntl, subprocess, sys
from pathlib import Path
root, lock_path, role, artifact = sys.argv[1:]
if (Path(root) / 'captures' / role / artifact / 'metadata.json').is_file():
    raise SystemExit(0)
with open(lock_path, 'a') as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(role.capitalize() + ' GPUs are busy with another experiment. Retry when the host is free.')
    memory = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                                      '--format=csv,noheader,nounits'], text=True)
    if any(int(x) > 0 for x in memory.split()):
        sys.exit(role.capitalize() + ' GPUs are in use. Retry when the host is free.')
"""
    root = str(Path(config["remote_root"]) / "probes" / key)
    ssh(site["host"], ["python3", "-c", check, root, site["lock"], role, artifact], timeout=30)


def run(config, request):
    from scripts.inkling_token_probe import tokenize

    started = time.monotonic()
    tokens = tokenize(request, Path(config["local_tokenizer"]))
    position, visit = request.get("position"), request.get("visit", 30)
    require(type(position) is int and 0 <= position < len(tokens["tokens"]), "select a valid token position")
    require(type(visit) is int and 1 <= visit <= 48, "visit must be 1 through 48")
    identity = dict(prompt=request["prompt"], tokenizer=config["tokenizer_pin"],
                    mini=config["mini_revision"], small=config["small_revision"])
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    ids = [t["id"] for t in tokens["tokens"]]
    ids_hash = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    artifact = hashlib.sha256(json.dumps("token-probe-" + ids_hash[:24]).encode()).hexdigest()
    jobs = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        checks = [pool.submit(check_availability, role, config["hosts"][role], config, key, artifact)
                  for role in ("mini", "small")]
        for check in checks:
            check.result()
        for role in ("mini", "small"):
            host = config["hosts"][role]
            settings = dict(config, **host, role=role, key=key, request=request,
                            artifact=artifact)
            settings["code"] = provision(host["host"], config["remote_root"], host["source"])
            jobs[role] = (settings, pool.submit(ssh, host["host"], ["python3", "-c", REMOTE],
                                               data=json.dumps(settings).encode()))
        results = {role: json.loads(job.result()) for role, (_, job) in jobs.items()}
    primary, mini = config["hosts"]["small"]["host"], config["hosts"]["mini"]["host"]
    root = results["small"]["root"]
    if primary != mini:
        marker = root + "/captures/mini/" + artifact + "/metadata.json"
        present = ssh(primary, ["python3", "-c", "import os,sys; print(int(os.path.isfile(sys.argv[1])))", marker])
        if present.strip() != b"1":
            capture = ssh(mini, ["tar", "-czhf", "-", "-C", results["mini"]["root"], "captures/mini"])
            install = """
import fcntl, os, subprocess, sys, tempfile
from pathlib import Path
root, artifact = Path(sys.argv[1]), sys.argv[2]
with (root / "install-mini.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    dest = root / "captures" / "mini"
    if not (dest / artifact / "metadata.json").is_file():
        temp = Path(tempfile.mkdtemp(dir=root, prefix="donor-"))
        subprocess.run(["tar", "-xzf", "-", "-C", str(temp)], check=True, stdin=sys.stdin.buffer)
        source = temp / "captures" / "mini"
        if not (source / artifact / "metadata.json").is_file():
            sys.exit("Incomplete donor transfer")
        os.rename(source, dest)
"""
            ssh(primary, ["python3", "-c", install, root, artifact], data=capture)
    score = [
        "sudo", "-n", "docker", "run", "--rm",
        "-e", "OMP_NUM_THREADS=4", "-e", "PYTHONPATH=/repo",
        "-v", jobs["small"][0]["code"] + ":/repo:ro",
        "-v", root + ":/result", "-v", config["ridge"] + ":/ridge:ro",
        "--entrypoint", "python3", config["image"],
        "-m", "scripts.inkling_token_probe", "score",
        "--output", "/result", "--ridge", "/ridge",
        "--position", str(position), "--visit", str(visit),
    ]
    answer = json.loads(ssh(primary, score))
    answer["remote"] = dict(capture_root=root, cached={k: v["cached"] for k, v in results.items()},
                            elapsed_seconds=round(time.monotonic() - started, 3))
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--request", default="-")
    args = parser.parse_args()
    print(json.dumps(run(json.loads(args.config.read_text()), read_request(args.request)), allow_nan=False))


if __name__ == "__main__":
    main()
