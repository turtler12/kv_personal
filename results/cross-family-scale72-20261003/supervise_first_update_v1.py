"""Launch four fresh, sequential first-update replays under the campaign lock."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
from typing import Any


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
TRIALS = (
    ("A1", "campaign-v10", "src-v9"),
    ("A2", "campaign-v10", "src-v9"),
    ("B1", "campaign-v11", "src-v10"),
    ("B2", "campaign-v11", "src-v10"),
)
MANIFESTS = {
    "src-v9": "1d36e5c8b4902213ce48499c7dd96ead8ac412a5070c43a6161a9ba9c276428e",
    "src-v10": "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script-sha256", required=True)
    args = parser.parse_args()
    script = ROOT / "first-update-diagnostic-src-v1/diagnose_first_update_v1.py"
    output = ROOT / "first-update-diagnostic-v1"
    receipt = ROOT / "first-update-diagnostic-v1-supervisor.json"
    exit_path = ROOT / "first-update-diagnostic-v1-exit.json"
    if any(path.exists() for path in (output, receipt, exit_path)):
        raise FileExistsError("first-update diagnostic already exists; never duplicate")
    if sha(script) != args.script_sha256:
        raise ValueError("diagnostic source differs")
    for version, expected in MANIFESTS.items():
        manifest = ROOT / version / "deployment-manifest.json"
        if sha(manifest) != expected:
            raise ValueError(f"immutable source manifest differs: {version}")
    v11_supervisor = read(ROOT / "campaign-v11-supervisor.json")
    if (
        v11_supervisor.get("status") != "failed"
        or (ROOT / "campaign-v11/development").exists()
        or (ROOT / "campaign-v11/final").exists()
    ):
        raise ValueError("V11 must remain failed and unevaluated")
    lock = (ROOT / "h100-campaign.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    gpu_text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    gpus = [[part.strip() for part in line.split(",")] for line in gpu_text.splitlines()]
    selected = {uuid for index, uuid, _ in gpus if int(index) in range(4)}
    if len(selected) != 4 or any(
        int(free) < 70 * 1024 for index, _, free in gpus if int(index) in range(4)
    ):
        raise RuntimeError("GPUs 0-3 are not available")
    processes = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    if any(line.split(",")[0].strip() in selected for line in processes.splitlines()):
        raise RuntimeError("an existing process occupies GPUs 0-3")
    output.mkdir(parents=False, exist_ok=False)
    state: dict[str, Any] = {
        "schema_version": "scale72-first-update-reproducibility-supervisor/v1",
        "status": "admitted",
        "pid": os.getpid(),
        "started": time.time(),
        "script_sha256": args.script_sha256,
        "source_manifest_sha256": MANIFESTS,
        "lock": {"path": str(ROOT / "h100-campaign.lock"), "inode": os.fstat(lock.fileno()).st_ino},
        "admission": {"gpus": gpus, "gpu_processes": processes},
        "trials": [],
        "purpose": "diagnostic only; no quality, latency, or acceptance claim",
    }
    write(receipt, state)
    try:
        runtime_python = str(ROOT / "runtime-v2/bin/python")
        for trial, campaign, source_version in TRIALS:
            command = [
                runtime_python,
                "-u",
                str(script),
                "replay",
                "--root",
                str(ROOT),
                "--output",
                str(output / trial),
                "--campaign",
                campaign,
                "--source-version",
                source_version,
                "--trial",
                trial,
            ]
            env = {
                **os.environ,
                "PYTHONPATH": str(ROOT / source_version / "research"),
                "CUDA_VISIBLE_DEVICES": "0,1,2,3",
                "DIAGNOSTIC_LOCK_FD": str(lock.fileno()),
                "USE_TF": "0",
                "USE_FLAX": "0",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "8",
                "MKL_NUM_THREADS": "8",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
            log_path = ROOT / f"first-update-diagnostic-v1-{trial}.log"
            with log_path.open("x") as log:
                child = subprocess.Popen(
                    command,
                    cwd=ROOT / source_version,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=(lock.fileno(),),
                )
                item = {
                    "trial": trial,
                    "campaign": campaign,
                    "source_version": source_version,
                    "pid": child.pid,
                    "command": command,
                    "started": time.time(),
                    "log": str(log_path),
                }
                state["status"] = "running"
                state["trials"].append(item)
                write(receipt, state)
                code = child.wait()
            item.update(exit_code=code, finished=time.time())
            if code != 0 or not (output / trial / "DONE.json").is_file():
                raise RuntimeError(f"fresh replay failed: {trial}, exit={code}")
            item["done_sha256"] = sha(output / trial / "DONE.json")
            write(receipt, state)
        pids = [item["pid"] for item in state["trials"]]
        if len(pids) != 4 or len(set(pids)) != 4:
            raise RuntimeError("four distinct fresh replay processes were not observed")
        aggregate_command = [
            runtime_python,
            "-u",
            str(script),
            "aggregate",
            "--root",
            str(ROOT),
            "--output",
            str(output),
        ]
        aggregate_env = {
            **os.environ,
            "PYTHONPATH": str(ROOT / "src-v10/research"),
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "8",
            "MKL_NUM_THREADS": "8",
        }
        aggregate_log = ROOT / "first-update-diagnostic-v1-aggregate.log"
        with aggregate_log.open("x") as log:
            child = subprocess.Popen(
                aggregate_command,
                cwd=ROOT / "src-v10",
                env=aggregate_env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(lock.fileno(),),
            )
            state["aggregate"] = {
                "pid": child.pid,
                "command": aggregate_command,
                "started": time.time(),
                "log": str(aggregate_log),
            }
            write(receipt, state)
            code = child.wait()
        state["aggregate"].update(exit_code=code, finished=time.time())
        if code != 0 or not (output / "DONE.json").is_file():
            raise RuntimeError(f"aggregate failed: exit={code}")
        state.update(
            status="complete",
            finished=time.time(),
            aggregate_sha256=sha(output / "aggregate.json"),
            done_sha256=sha(output / "DONE.json"),
        )
        write(receipt, state)
        write(
            exit_path,
            {
                "exit_code": 0,
                "finished": time.time(),
                "supervisor_pid": os.getpid(),
                "worker_pids": pids,
                "aggregate_pid": state["aggregate"]["pid"],
            },
        )
        return 0
    except BaseException:
        state.update(status="failed", finished=time.time(), traceback=traceback.format_exc())
        write(receipt, state)
        write(
            exit_path,
            {"exit_code": 1, "finished": time.time(), "supervisor_pid": os.getpid()},
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
