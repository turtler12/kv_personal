"""CPU waiter for six post-QA Mini TP4/TP8 requests; exclusive shared GPU lease.

Requires completed evaluator, both successful native gates, all288 fitted maps
and successful checkpoint readback. Never retries a started layout: persisted
intent precedes every container launch and every request batch. A crashed run
requires operator review, not automatic duplicate inference. Only containers
created by this invocation's exact Docker IDs are stopped. No training changes.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

INPUT_SHA = "434cf3fb28510af5d3fe3e1396e4d4f4c3b65e57049f90d6198e8f36929b38ba"
IMAGE = "sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34"
EXPECTED_IDS = ["realtext-1-32768", "realtext-1-131072", "realtext-1-262144"]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def write(path, value):
    path = Path(path)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def prerequisites(train, evaluator):
    """Return evidence only after all upstream success receipts agree."""
    paths = [evaluator / "status.json", train / "status.json", train / "ridge/index.json",
             train / "logs/readback.json", train / "eval-release.json",
             *(train / "gates" / role / "gate.json" for role in ("mini", "small"))]
    if not all(p.is_file() for p in paths):
        return None
    ev, fitted, index, readback, handoff, mini, small = [read(p) for p in paths]
    if ev.get("stage") != "complete" or fitted.get("stage") != "complete":
        return None
    require(ev.get("quality_attempts") == 64, "evaluator did not complete frozen64 panel")
    require(all(g.get("complete") is True and g.get("pass") is True for g in (mini, small)),
            "both native gates must pass; restore waivers do not authorize diagnostics")
    require(index.get("complete") is True and len(index.get("maps", {})) == 288
            and readback.get("exit_code") == 0, "fit/readback incomplete")
    index_sha = sha(train / "ridge/index.json")
    require(fitted.get("index_sha256") == handoff.get("index_sha256") == index_sha,
            "checkpoint differs from successful training handoff")
    return {str(p): sha(p) for p in paths}


def release_ready(path):
    """Secondary-node reassignment: explicit current owner lease, no implicit QA bypass."""
    if not path.is_file():
        return None
    value = read(path)
    require(value.get("released_by") == "/root/native_fwd_capture" and value.get("all_gpus") is True
            and value.get("purpose") == "six-mini-donor-diagnostics"
            and value.get("hostname") == command("hostname"), "secondary GPU release is invalid/wrong host")
    return {str(path): sha(path)}


def claim_layout(root, tp):
    """Exclusive persistent intent; never overwrite or resume an uncertain batch."""
    path = root / f"tp{tp}.intent.json"
    with path.open("x") as out:
        json.dump({"tp": tp, "ids": EXPECTED_IDS, "requests": 3, "created": time.time()}, out)
        out.flush()
        os.fsync(out.fileno())
    return path


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def idle():
    return not command("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader")


def load_collector():
    path = Path(__file__).with_name("inkling_vllm_native_timing.py")
    spec = importlib.util.spec_from_file_location("donor_collector", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_result(path):
    config = read(path / "config.json")
    rows = [json.loads(line) for line in (path / "attempts.jsonl").read_text().splitlines()]
    require(config["schedule_ids"] == EXPECTED_IDS and [r["item_id"] for r in rows] == EXPECTED_IDS
            and len(rows) == 3, "diagnostic IDs/request count mismatch")
    require(all(r["status"] == "ok" and r["metrics"]["verified"] for r in rows), "diagnostic request/metric failure")
    require(config["source_inputs_sha256"] == INPUT_SHA, "frozen source input digest differs")
    require(all(sha(path / name) == value for name, value in read(path / "checksums.json").items()),
            "diagnostic output digest mismatch")
    return read(path / "summary.json")


def run_layout(args, tp, timing):
    root = args.run
    intent = claim_layout(root, tp)
    require(idle(), "GPU lease held but devices are busy; no container launched")
    timing.configure_profile("mini", tp)
    existing = subprocess.run(["sudo", "-n", "docker", "inspect", timing.CONTAINER], capture_output=True)
    require(existing.returncode != 0, "diagnostic container already exists; no duplicate execution")
    port = 18484 if tp == 4 else 18485
    # Explicit device list is parsed by Docker's CSV option parser.
    gpu = '"device=0,1,2,3"' if tp == 4 else "all"
    argv = ["sudo", "-n", "docker", "run", "-d", "--name", timing.CONTAINER,
            "--gpus", gpu, "--shm-size", "16g", "-p", f"127.0.0.1:{port}:8000",
            "-v", f"{args.pilot / 'models/Mini'}:/models/Mini:ro", IMAGE,
            "/models/Mini", "--served-model-name", timing.MODEL, "--tensor-parallel-size", str(tp),
            "--max-model-len", "262145", "--gpu-memory-utilization", "0.8", "--max-num-seqs", "1",
            "--no-enable-prefix-caching", "--enable-chunked-prefill", "--reasoning-parser", "inkling", "--language-model-only"]
    cid = None
    try:
        cid = command(*argv)
        write(root / f"tp{tp}.launch.json", {"container_id": cid, "command": argv, "intent": str(intent)})
        deadline = time.monotonic() + 1200
        while True:
            require(command("sudo", "-n", "docker", "inspect", cid, "--format", "{{.State.Running}}") == "true",
                    "donor server exited before health")
            try:
                with urllib.request.urlopen(timing.URL + "/health", timeout=3) as response:
                    if response.status == 200:
                        break
            except (OSError, urllib.error.URLError):
                pass
            require(time.monotonic() < deadline, "donor health deadline")
            time.sleep(3)
        with (root / f"tp{tp}.requests-started.json").open("x") as out:
            json.dump({"ids": EXPECTED_IDS, "started": time.time()}, out)
            out.flush()
            os.fsync(out.fileno())
        timing.run(argparse.Namespace(profile="mini", diagnostic_tp=tp, items=args.items,
                                      quality_output=args.quality, output=root / f"tp{tp}"))
        report = verify_result(root / f"tp{tp}")
        write(root / f"tp{tp}.complete.json", {"summary": report, "completed": time.time()})
        return report
    finally:
        if cid is not None:
            with (root / f"tp{tp}.server.log").open("wb") as log:
                subprocess.run(["sudo", "-n", "docker", "logs", cid], stdout=log, stderr=subprocess.STDOUT)
            subprocess.run(["sudo", "-n", "docker", "stop", "--timeout", "30", cid], check=True)
            deadline = time.monotonic() + 60
            while not idle():
                require(time.monotonic() < deadline, "GPU processes remain after retiring own donor")
                time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--evaluator", type=Path)
    parser.add_argument("--gpu-release", type=Path, help="secondary-node owner release replacing primary QA prerequisite")
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--quality", type=Path, required=True)
    args = parser.parse_args()
    require(bool(args.gpu_release) != bool(args.train or args.evaluator)
            and (args.gpu_release is not None or (args.train is not None and args.evaluator is not None)),
            "select explicit secondary GPU release OR both primary training/evaluator gates")
    args.run.mkdir(parents=True, exist_ok=True)
    process_lock = (args.run / "process.lock").open("a")
    fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(sha(args.items) == INPUT_SHA, "input source changed")
    identity = {p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("inkling_vllm_native_timing.py"))}
    if (args.run / "identity.json").exists():
        require(read(args.run / "identity.json") == identity, "queued code changed")
    else:
        write(args.run / "identity.json", identity)
    if (args.run / "complete.json").exists():
        for tp in (4, 8):
            verify_result(args.run / f"tp{tp}")
        return
    require(not list(args.run.glob("tp*.intent.json")), "prior diagnostic intent exists; stop rather than retry")
    timing = load_collector()
    timing.configure_profile("mini")
    timing.quality_evidence(args.quality)
    rows = [json.loads(line) for line in args.items.read_text().splitlines() if line.strip()]
    require([r["id"] for r in timing.diagnostic_inputs(rows)] == EXPECTED_IDS, "diagnostic schedule changed")
    del rows
    status = args.run / "status.json"
    ready = (lambda: release_ready(args.gpu_release)) if args.gpu_release else (lambda: prerequisites(args.train, args.evaluator))
    write(status, {"stage": "waiting_for_secondary_owner_release" if args.gpu_release else "waiting_for_training_and_staged_qa",
                   "gpu_work_started": False})
    while ready() is None:
        time.sleep(30)
    with (args.pilot / "postqa-gpu.lock").open("a") as lease:
        write(status, {"stage": "waiting_for_shared_gpu_lease", "gpu_work_started": False})
        fcntl.flock(lease, fcntl.LOCK_EX)
        evidence = ready()
        require(evidence is not None, "upstream state changed while waiting for lease")
        require(idle(), "GPUs are busy despite lease; preserve other workloads and stop")
        require(identity == {p.name: sha(p) for p in
                             (Path(__file__), Path(__file__).with_name("inkling_vllm_native_timing.py"))},
                "queued code changed while waiting")
        write(args.run / "prerequisites.json", evidence)
        reports = {}
        for tp in (4, 8):
            write(status, {"stage": f"diagnostic_tp{tp}", "gpu_work_started": True})
            reports[str(tp)] = run_layout(args, tp, timing)
        write(args.run / "complete.json", {"requests": 6, "reports": reports, "utc_completed": time.time()})
        write(status, {"stage": "complete", "requests": 6, "gpus_released": True})
    # Archive after releasing the shared GPU lock; benchmark may now proceed.
    archive = args.pilot / "outputs/native-mini-sharded-diagnostic.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    require(not archive.exists(), "archive already exists; preserve it")
    with tarfile.open(archive.with_suffix(".tmp"), "w:gz") as output:
        output.add(args.run, arcname="native-mini-sharded-diagnostic")
    archive.with_suffix(".tmp").replace(archive)
    write(args.run / "archive.json", {"path": str(archive), "sha256": sha(archive)})


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if "--run" in sys.argv:
            root = Path(sys.argv[sys.argv.index("--run") + 1])
            if root.is_dir():
                write(root / "status.json", {"stage": "failed", "error": str(exc), "error_type": type(exc).__name__})
        raise
