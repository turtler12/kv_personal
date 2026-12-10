"""Lease-bound long-context native/compact measurements on the DeepSeek host.

Uses frozen in-place CPU distilled math; the optional GPU projection audit is
independent and cannot promote a new inference recipe. No lease is created here.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

LABEL = "inkling.speed.window=20261210-long"
IMAGE = "sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34"
GLOBAL_STOP = 1796924640.0  # 2026-12-10 17:44:00 UTC
LENGTHS = (262144, 524288, 1048575)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def replace_flag(command, flag, value):
    result = list(command)
    result[result.index(flag) + 1] = str(value)
    return result


def native_args(root, length, chunk=8192):
    if length not in LENGTHS or chunk not in {8192, 16384}:
        raise ValueError("unfrozen long-context length")
    return ["--inputs", str(root / f"native-inputs-{length}.json"), "--role", "small",
            "--model", "/models/Small", "--revision", "885d78bfca61a7e9a498e33cfa7ad35850533b8c",
            "--tp", "8", "--max-model-len", str(length + 1), "--native-chunk-tokens", str(chunk),
            "--gpu-memory-utilization", "0.90", "--engine-config", str(root / "native-text-only.json"),
            "--warmup-tokens", str(length)]


def gpu_pids():
    return subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                   text=True).strip().splitlines()


def stop_owned():
    ids = subprocess.check_output(["sudo", "-n", "docker", "ps", "-q", "--filter", "label=" + LABEL],
                                  text=True).split()
    if ids:
        subprocess.run(["sudo", "-n", "docker", "stop", "-t", "3", *ids], timeout=25, check=False)


def release(root, reason):
    stop_owned()
    for _ in range(30):
        if not gpu_pids():
            break
        time.sleep(.5)
    started = read(root / "started.json")
    write(root / "gpu-released.json", dict(reason=reason, started=started["started"], ended=time.time(),
          ticket_sha256=started["ticket_sha256"], grant_sha256=started["grant_sha256"], gpu_pids=gpu_pids()))


def guard(root):
    due = read(root / "started.json")["deadline"]
    while time.time() < due - 25 and not (root / "gpu-released.json").exists():
        time.sleep(2)
    if not (root / "gpu-released.json").exists():
        release(root, "independent original-deadline guard")


class Window:
    def __init__(self, root, deadline):
        self.root, self.deadline = root, deadline

    def remaining(self):
        return self.deadline - time.time()

    def common(self, name, *, gpu=True):
        result = ["sudo", "-n", "docker", "run", "--rm", "--name", "inkling-long-" + name,
                  "--label", LABEL, "--ipc=host", "--network=host", "-e", "PYTHONPATH=/work",
                  "-e", "OMP_NUM_THREADS=4", "-e", "HF_HUB_OFFLINE=1",
                  "-v", str(self.root / "code") + ":/work:ro", "-v", "/home/ubuntu:/home/ubuntu",
                  "-v", "/home/ubuntu/inkling-mini-day1/models:/models:ro",
                  "-v", "/home/ubuntu/inkling-mini-day1/day2-cross/kernel-cache:/root/.cache", "-w", "/work"]
        if gpu:
            result += ["--gpus", "all"]
        return result

    def job(self, name, module, args, timeout, *, gpu=True):
        if self.remaining() < 60:
            write(self.root / f"{name}-status.json", dict(status="not_attempted_budget"))
            return False
        command = [*self.common(name, gpu=gpu), "--entrypoint", "python3", IMAGE, "-um", module, *args,
                   "--output", str(self.root / "results" / name)]
        if name == "projection-audit":
            command = replace_flag(command, "--gpus", "device=0")
        write(self.root / f"{name}-command.json", command)
        began, code = time.time(), 125
        try:
            with (self.root / f"{name}.log").open("w") as stream:
                code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                      timeout=min(timeout, self.remaining() - 35)).returncode
        except subprocess.TimeoutExpired:
            subprocess.run(["sudo", "-n", "docker", "stop", "-t", "3", "inkling-long-" + name],
                           timeout=15, check=False)
            code = 124
        write(self.root / f"{name}-status.json", dict(returncode=code, started=began, ended=time.time()))
        return code == 0

    def start_small(self):
        command = read(self.root / "small-command.json")
        subprocess.run(command, check=True, timeout=30)
        end = min(time.time() + 240, self.deadline - 60)
        while time.time() < end:
            try:
                with urllib.request.urlopen("http://127.0.0.1:19991/ready", timeout=2) as reply:
                    metadata = json.load(reply)
                assert metadata["scope"] == "single-request-compact-global-patch-v1"
                assert not metadata["settings"]["enable_prefix_caching"]
                assert metadata["settings"]["max_num_batched_tokens"] == 2048
                write(self.root / "small-ready.json", metadata)
                return
            except OSError:
                time.sleep(2)
        raise TimeoutError("long compact Small startup")

    def run(self):
        # This tiny arithmetic diagnostic never changes the nominated CPU route.
        self.job("projection-audit", "scripts.inkling_grid_projection_audit",
                 ["--fixtures", "/home/ubuntu/inkling-grid-projection-diagnostic-20261210", "--device", "cuda:0"], 30)
        self.start_small()
        shared = ["--config", str(self.root / "config.json"), "--directory", "/dev/shm/inkling-grid-long-20261210",
                  "--small-port", "19991", "--threads", "12"]
        try:
            assert self.job("target-gate", "scripts.inkling_grid_inplace_timing",
                            [*shared, "--plan", str(self.root / "proof-plan.json"), "--gate", "--arms", "cpu"],
                            180, gpu=False), "long receiver state gate failed"
            gate = read(self.root / "results/target-gate/summary.json")
            assert gate["complete"] and len(gate["rows"]) == 2
            assert all(sum(rank["audit"]["equal"] for rank in row["proof"]["ranks"]) == 2304
                       for row in gate["rows"]), "CPU distilled target differs from frozen reference"
            for length in LENGTHS:
                self.job(f"compact-{length}", "scripts.inkling_grid_inplace_timing",
                         [*shared, "--plan", str(self.root / "plans" / f"length-{length}-tail1024-n1.json"),
                          "--arms", "identity", "cpu"], 240, gpu=False)
        finally:
            with (self.root / "small-service.log").open("w") as stream:
                subprocess.run(["sudo", "-n", "docker", "logs", "inkling-long-small"],
                               stdout=stream, stderr=subprocess.STDOUT, timeout=20, check=False)
            subprocess.run(["sudo", "-n", "docker", "stop", "-t", "3", "inkling-long-small"],
                           timeout=20, check=False)
        controls = []
        for chunk in (8192, 16384):
            name = f"native-262144-c{chunk}"
            reserve = 240 if chunk == 8192 else 900
            if self.remaining() > reserve and self.job(name, "scripts.inkling_native_floor",
                                                   native_args(self.root, 262144, chunk), 420):
                measured = read(self.root / "results" / name / "summary.json")
                controls.append((measured["cells"][0]["median_seconds"], chunk))
            elif not (self.root / f"{name}-status.json").exists():
                write(self.root / f"{name}-status.json", dict(status="not_attempted_budget"))
        chosen = min(controls)[1] if controls else 8192
        write(self.root / "native-scheduling-selection.json", dict(controls=controls, chosen=chosen,
              scope="best measured 256K scheduling; higher lengths validate this configuration independently"))
        for length in LENGTHS[1:]:
            if self.remaining() < 240:
                write(self.root / f"native-{length}-status.json", dict(status="not_attempted_budget"))
                continue
            ok = self.job(f"native-{length}-c{chosen}", "scripts.inkling_native_floor",
                          native_args(self.root, length, chosen), 900)
            if not ok and chosen != 8192 and self.remaining() > 240:
                self.job(f"native-{length}-c8192-fallback", "scripts.inkling_native_floor",
                         native_args(self.root, length), 900)


def run(root):
    ticket, grant = read(root / "ticket.json"), read(root / "lease.json")
    assert grant["granted_by"] in {"root", "floor_timing"} and grant["owner"] == "fast_transfer"
    assert grant["host"] == "209.20.157.40" and grant["ticket_sha256"] == sha(root / "ticket.json")
    deadline = min(grant["deadline"], time.time() + 60 * ticket["max_minutes"], GLOBAL_STOP)
    assert 0 <= time.time() - grant["granted_at"] < 600 and deadline - time.time() >= 600
    assert not (root / "started.json").exists() and not gpu_pids()
    for path, expected in ticket["files"].items():
        assert sha(path) == expected, f"frozen long input changed: {path}"
    write(root / "started.json", dict(started=time.time(), deadline=deadline,
          ticket_sha256=sha(root / "ticket.json"), grant_sha256=sha(root / "lease.json"), pid=os.getpid()))
    subprocess.Popen([sys.executable, __file__, "guard", "--root", str(root)], stdin=subprocess.DEVNULL,
                     stdout=(root / "guard.log").open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    reason = "completed bounded long queue"
    try:
        (root / "results").mkdir(exist_ok=False)
        Window(root, deadline).run()
    except BaseException as exc:
        reason = "failed: " + repr(exc)
        write(root / "failure.json", dict(error=repr(exc), time=time.time()))
        raise
    finally:
        if not (root / "gpu-released.json").exists():
            release(root, reason)
        if (root / "archive.py").exists():
            subprocess.Popen([sys.executable, str(root / "archive.py")], stdin=subprocess.DEVNULL,
                             stdout=(root / "archive.log").open("w"), stderr=subprocess.STDOUT, start_new_session=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run", "guard"])
    parser.add_argument("--root", type=Path, required=True)
    parsed = parser.parse_args()
    (run if parsed.mode == "run" else guard)(parsed.root)
