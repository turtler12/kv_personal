"""On-host, resumable full-answer distillation with job-owned GPU processes.

Run this supervisor in the Linux GPU environment containing both supplied Python
executables. vLLM stages and the pinned native-HF stages use separate PYTHONPATHs.
The supervisor never stops a pre-existing service or searches for GPU processes.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import fcntl
import hashlib
import json
import math
import os
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

PREPARE = "scripts.inkling_full_answer_prepare"
TRAIN = "scripts.inkling_full_answer_train"
DONOR = "kvt_vllm.inkling_grid_reference_service"


def write(path, value):
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def environment(args, *, hf=False, donor=False):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
    paths = [str(args.repo)]
    if hf and args.hf_source:
        paths.insert(0, str(args.hf_source / "src"))
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env.setdefault("OMP_NUM_THREADS", "4")
    if donor:
        env["INKLING_DONOR_VISITS"] = "6"
    return env


def commands(args, manifest):
    common = ["--data", str(args.data), "--output", str(args.root / "prepared"),
              "--parent", str(args.parent), "--phase", args.phase, "--engine-config", str(args.engine_config)]
    receiver = ["--receiver-devices", args.receiver_devices, "--expert-storage", args.expert_storage,
                "--prefill-chunk-size", str(args.prefill_chunk_size)]
    canary = args.phase == "canary"
    steps = 1 if canary else args.steps if args.steps is not None else (160 if args.phase == "pilot" else 640)
    return {
        "answers": [str(args.vllm_python), "-m", PREPARE, "answers", *common, "--model", str(args.small),
                    "--batch", str(args.teacher_batch)],
        "donor": [str(args.vllm_python), "-m", DONOR, "serve", "--role", "mini", "--model", str(args.mini),
                  "--revision", manifest["models"]["mini"]["revision"], "--tp", "8", "--max-model-len", "32768",
                  "--kv-bytes", str(args.donor_kv_bytes), "--batch-tokens", "8192", "--gpu-memory-utilization", "0.9",
                  "--port", str(args.mini_port), "--directory", str(args.directory),
                  "--engine-config", str(args.engine_config)],
        "features": [str(args.vllm_python), "-m", PREPARE, "features", *common, "--directory", str(args.directory),
                     "--mini-port", str(args.mini_port)],
        "assemble": [str(args.hf_python), "-m", PREPARE, "assemble", *common, "--model", str(args.small), *receiver],
        "train": [str(args.hf_python), "-m", TRAIN, "--manifest",
                  str(args.root / "prepared" / "assemble" / f"{args.phase}-manifest.json"),
                  "--parent", str(args.parent), "--output", str(args.root / "train" / args.phase),
                  "--model", str(args.small), "--revision", manifest["models"]["small"]["revision"], *receiver,
                  "--adapter-device", args.adapter_device, "--steps", str(steps), "--batch", str(1 if canary else args.train_batch),
                  "--eval-every", str(1 if canary else args.eval_every), "--patience", str(args.patience),
                  "--generation-tokens", str(min(4, args.generation_tokens) if canary else args.generation_tokens)],
    }


class Processes:
    """Track only processes this supervisor created, each in a private session."""

    def __init__(self, root, repo, *, term_timeout=30):
        self.root, self.repo, self.term_timeout = root, repo, term_timeout
        self.owned = {}

    def start(self, name, command, env):
        log = (self.root / "logs" / f"{name}.log").open("a")
        try:
            proc = subprocess.Popen(command, cwd=self.repo, env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        except BaseException:
            log.close()
            raise
        self.owned[proc.pid] = (proc, log)
        write(self.root / f"{name}-process.json", dict(pid=proc.pid, process_group=proc.pid,
                                                     command=command, started=time.time(), supervisor=os.getpid()))
        return proc

    def stop(self, proc):
        owned = self.owned.get(proc.pid)
        if owned is None or owned[0] is not proc:
            raise ValueError("refusing to stop a process this job did not start")
        del self.owned[proc.pid]
        try:
            # The private group also contains vLLM worker children.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=self.term_timeout)
            except subprocess.TimeoutExpired:
                pass
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=self.term_timeout)
        finally:
            owned[1].close()

    def run(self, name, command, env):
        proc = self.start(name, command, env)
        try:
            code = proc.wait()
            if code:
                raise subprocess.CalledProcessError(code, command)
        finally:
            self.stop(proc)

    def close(self):
        for proc, _ in list(self.owned.values()):
            self.stop(proc)


def port_available(port):
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as exc:
            raise RuntimeError(f"port {port} is occupied; existing services are left untouched") from exc


def ready(proc, port, revision, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("job-owned Mini donor exited before becoming ready; inspect logs/donor.log")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=2) as response:
                metadata = json.load(response)
            if metadata["role"] != "mini" or metadata["identity"]["model_revision"] != revision:
                raise ValueError("ready endpoint belongs to another donor checkpoint")
            return metadata
        except (OSError, json.JSONDecodeError):
            time.sleep(1)
    raise TimeoutError("job-owned Mini donor did not become ready before startup timeout")


def canary_complete(root, spec):
    """Require successful actual native parity and all-pair gradient artifacts."""
    paths = [root / "canary-job.json", root / "canary-status.json",
             *[root / "train" / "canary" / name for name in ("complete.json", "native-parity.json", "gradient-check.json")]]
    if not all(path.is_file() for path in paths):
        return False
    prior, status, complete, parity, gradient = [json.loads(path.read_text()) for path in paths]
    if prior["inputs"] != spec["inputs"] or prior["runtime"] != spec["runtime"]:
        return False
    if (status["status"] != "complete" or not complete.get("complete") or parity.get("format") != "inkling-native-cache-parity-v2"
            or parity.get("passed") is not True or parity["tokens"] < 2
            or not all(math.isfinite(parity[key]) for key in ("max_absolute_error", "kl", "argmax_agreement"))):
        return False
    norms = gradient["gradient_norms"]["b"]
    return (gradient.get("full_vocabulary") is True and gradient["parameters"] == 131328
            and len(norms) == 8 and all(len(row) == 2 and all(0 < value < float("inf") for value in row) for row in norms))


def execute(args):
    manifest = json.loads(args.data.read_text())
    if manifest.get("format") != "inkling-full-answer-data-v1" or not manifest.get("complete"):
        raise ValueError("requires a complete frozen prompt corpus")
    if sha(args.data.parent / manifest["data_file"]) != manifest["data_sha256"]:
        raise ValueError("prompt corpus hash mismatch")
    plan = commands(args, manifest)
    files = [args.data, args.parent / "index.json", args.engine_config,
             *[args.repo / "scripts" / f"inkling_full_answer_{name}.py" for name in ("job", "prepare", "train")],
             *[args.repo / "kvt_vllm" / f"inkling_full_answer_{name}.py" for name in ("mapper", "receiver", "packed", "parity")]]
    if args.hf_source:
        files += [args.hf_source / "src" / "transformers" / name for name in (
            "cache_utils.py", "core_model_loading.py", "conversion_mapping.py",
            "models/inkling2/modeling_inkling2.py", "models/inkling2/configuration_inkling2.py")]
    spec = dict(format="inkling-full-answer-job-v1", commands=plan, phase=args.phase,
                inputs={str(path): sha(path) for path in files}, hf_source=str(args.hf_source) if args.hf_source else None,
                runtime=dict(vllm_python=str(args.vllm_python), hf_python=str(args.hf_python),
                             hf_source=str(args.hf_source) if args.hf_source else None,
                             receiver_devices=args.receiver_devices, expert_storage=args.expert_storage,
                             prefill_chunk_size=args.prefill_chunk_size, adapter_device=args.adapter_device),
                cohort=dict(train=1 if args.phase == "canary" else manifest["split"]["pilot" if args.phase == "pilot" else "train"],
                            validation=1 if args.phase == "canary" else manifest["split"]["heldout"]))
    if args.dry_run:
        print(json.dumps(spec, indent=2))
        return
    if args.phase != "canary" and not canary_complete(args.root, spec):
        canary = copy.copy(args)
        canary.phase = "canary"
        execute(canary)
        if not canary_complete(args.root, spec):
            raise RuntimeError("canary did not produce complete native parity and gradient proof")
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "logs").mkdir(exist_ok=True)
    with (args.root / "job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec_file = args.root / f"{args.phase}-job.json"
        if spec_file.exists() and json.loads(spec_file.read_text()) != spec:
            raise ValueError("job inputs or commands changed; use a separate job root")
        write(spec_file, spec)
        processes = Processes(args.root, args.repo, term_timeout=args.term_timeout)
        status = dict(phase=args.phase, started=time.time(), status="running", stages=[])
        status_file = args.root / f"{args.phase}-status.json"
        try:
            for stage in ("answers", "features", "assemble", "train"):
                status["current"] = stage
                write(status_file, status)
                began = time.time()
                if stage == "features":
                    port_available(args.mini_port)
                    donor = processes.start("donor", plan["donor"], environment(args, donor=True))
                    try:
                        metadata = ready(donor, args.mini_port, manifest["models"]["mini"]["revision"], args.startup_timeout)
                        write(args.root / "donor-ready.json", metadata)
                        processes.run(stage, plan[stage], environment(args, donor=True))
                    finally:
                        processes.stop(donor)
                else:
                    processes.run(stage, plan[stage], environment(args, hf=stage in {"assemble", "train"}))
                status["stages"].append(dict(stage=stage, seconds=time.time() - began))
                write(status_file, status)
            status.update(status="complete", ended=time.time())
        except BaseException as exc:
            status.update(status="failed", ended=time.time(), error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            processes.close()
            write(status_file, status)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "parent", "small", "mini", "vllm-python", "hf-python", "engine-config"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--hf-source", type=Path)
    p.add_argument("--phase", choices=("canary", "pilot", "full"), default="full")
    p.add_argument("--directory", type=Path)
    p.add_argument("--receiver-devices", default=",".join(f"cuda:{i}" for i in range(8)))
    p.add_argument("--expert-storage", choices=("cpu", "device"), default="device")
    p.add_argument("--prefill-chunk-size", type=int, default=256)
    p.add_argument("--adapter-device", default="cuda:0")
    p.add_argument("--mini-port", type=int, default=19992)
    p.add_argument("--donor-kv-bytes", type=int, default=8 * 1024**3)
    p.add_argument("--teacher-batch", type=int, choices=(8,), default=8,
                   help="native teacher policy stays fixed across reusable canary/pilot/full receipts")
    p.add_argument("--train-batch", type=int, default=8)
    p.add_argument("--steps", type=int)
    p.add_argument("--eval-every", type=int, default=32)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--generation-tokens", type=int, default=128)
    p.add_argument("--startup-timeout", type=float, default=600)
    p.add_argument("--term-timeout", type=float, default=30)
    p.add_argument("--dry-run", action="store_true")
    return p


def normalize(args):
    for name in ("root", "data", "parent", "small", "mini", "vllm_python", "hf_python", "engine_config", "repo", "hf_source", "directory"):
        value = getattr(args, name)
        if value is not None:
            # Resolving a venv python symlink would silently select system Python.
            setattr(args, name, value.absolute() if name in {"vllm_python", "hf_python"} else value.resolve())
    if args.directory is None:
        suffix = hashlib.sha256(str(args.root).encode()).hexdigest()[:12]
        args.directory = Path("/dev/shm") / f"inkling-full-answer-{suffix}"
    return args


def main():
    args = normalize(parser().parse_args())
    def interrupted(signum, frame):
        raise InterruptedError(f"supervisor received signal {signum}")
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, interrupted)
    execute(args)


if __name__ == "__main__":
    main()
