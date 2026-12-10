"""Run the frozen official Mini→compact Small source capture within its granted GPU window."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from scripts.inkling_realtext_window import DOCKER, IMAGE, guard, processes, ready, stop_owned, write

LABEL = "inkling.grid.owner=official-source-window1-20261210"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(root):
    deadline = 1796924640
    while not (root / "LEASE_GRANTED").exists() and time.time() < deadline:
        time.sleep(2)
    if not (root / "LEASE_GRANTED").exists():
        return
    began = time.time()
    lease = json.loads((root / "LEASE_GRANTED").read_text())
    deadline = min(lease["expires"], deadline)
    assert (
        lease["host"] == "inkling" and lease["purpose"] == "compact-official-source300" and lease["granted_at"] <= began
    )
    assert not (root / "gpu-released.json").exists()
    result = dict(status="failed")
    names = []
    dog = None
    try:
        assert not processes() and 170 < deadline - began <= 721
        assert lease["ready_sha256"] == sha(root / "ready.json")
        ticket = json.loads((root / "ready.json").read_text())
        for rel, digest in ticket["code_pins"].items():
            assert sha(root / rel) == digest
        for job in ticket["groups"]:
            f = root / "inputs" / job["root"]
            for basename in ("capture", "source", "physical"):
                assert sha(f / (basename + "-plan.json")) == job[basename + "_file_sha256"]
        assert sha(Path(ticket["weights"]) / "index.json") == ticket["weight_index_sha256"]
        assert sha(Path(ticket["weights"]) / "weights.pt") == ticket["weights_sha256"]
        dog = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "scripts.inkling_grid_capture_window",
                "--root",
                str(root),
                "--guard",
                str(deadline - 5),
            ],
            cwd=root / "code",
            start_new_session=True,
        )
        store = "/dev/shm/inkling-official-grid-source"
        models = "/home/ubuntu/inkling-day1/models"
        cache = "/home/ubuntu/inkling-day2/kernel-cache"
        common = [
            *DOCKER,
            "run",
            "--ipc=host",
            "--uts=host",
            "--network=host",
            "--gpus",
            "all",
            "--label",
            LABEL,
            "-e",
            "PYTHONPATH=/work",
            "-e",
            "OMP_NUM_THREADS=4",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "INKLING_DONOR_VISITS=6",
            "-v",
            f"{root / 'code'}:/work:ro",
            "-v",
            "/home/ubuntu:/home/ubuntu",
            "-v",
            f"{root}:/result",
            "-v",
            models + ":/models:ro",
            "-v",
            cache + ":/root/.cache",
            "-w",
            "/work",
        ]
        for role, module, revision, chunk, kv, util, port in [
            (
                "small",
                "inkling_teacher_probe",
                "885d78bfca61a7e9a498e33cfa7ad35850533b8c",
                2048,
                4831838208,
                0.77,
                19652,
            ),
            (
                "mini",
                "inkling_depth_transfer",
                "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
                8192,
                7516192768,
                0.13,
                19653,
            ),
        ]:
            name = f"inkling-source-grid-{role}-{int(began)}"
            names.append(name)
            cmd = [
                *common,
                "--name",
                name,
                "-d",
                "--entrypoint",
                "python3",
                IMAGE,
                "-m",
                "kvt_vllm." + module,
                "serve",
                "--role",
                role,
                "--tp",
                "8",
                "--model",
                "/models/" + role.title(),
                "--revision",
                revision,
                "--max-model-len",
                "65537",
                "--kv-bytes",
                str(kv),
                "--gpu-memory-utilization",
                str(util),
                "--batch-tokens",
                str(chunk),
                "--port",
                str(port),
                "--directory",
                store,
            ]
            write(root / (role + "-command.json"), cmd)
            subprocess.run(cmd, check=True, timeout=30)
            ready(port, min(deadline - 75, time.time() + 235), root, role)
        name = f"inkling-source-grid-capture-{int(began)}"
        names.append(name)
        cmd = [
            *common,
            "--name",
            name,
            "--entrypoint",
            "python3",
            IMAGE,
            "-um",
            "scripts.inkling_grid_group_capture",
            "--root",
            str(root),
            "--directory",
            store,
            "--small-port",
            "19652",
            "--mini-port",
            "19653",
            "--stop-at",
            str(deadline - 45),
        ]
        write(root / "capture-command.json", cmd)
        with (root / "capture.log").open("a") as log:
            subprocess.run(
                cmd, check=True, timeout=max(1, deadline - time.time() - 20), stdout=log, stderr=subprocess.STDOUT
            )
        progress = json.loads((root / "progress.json").read_text())
        result = dict(status="returned", **progress)
    except Exception as e:
        result.update(error=repr(e))
        raise
    finally:
        stop_owned(LABEL)
        for name in names:
            with (root / (name + ".log")).open("w") as log:
                subprocess.run([*DOCKER, "logs", name], stdout=log, stderr=subprocess.STDOUT, timeout=10)
        for _ in range(15):
            if not processes():
                break
            time.sleep(1)
        pids = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
        ).split()
        write(root / "gpu-released.json", dict(**result, started=began, ended=time.time(), gpu_pids=pids))
        if dog:
            dog.terminate()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--guard", type=float)
    a = p.parse_args()
    if a.guard:
        guard(a.root, a.guard, LABEL)
    else:
        run(a.root)
