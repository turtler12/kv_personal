"""Detached primary-host day-one packed-vLLM training supervisor (stdlib only).

Requires an explicit gpu-release.json handoff in --run before launching any
container. Never stops unrelated containers/services. Uses an immutable staged
code directory, exact Docker image ID, isolated attempt logs/raw directories,
hash-verified completed captures, independent fitter shards, and final readback.
A failed gate never authorizes mapped QA. Capture may continue only after a
recorded restore-only waiver, or a fully recorded numerical restore comparison
failure; capture/startup/provenance failures remain blocking.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

REVISIONS = {"mini": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9", "small": "885d78bfca61a7e9a498e33cfa7ad35850533b8c"}
STATES = ("cached_k", "cached_v", "conv_k", "conv_v", "conv_attn", "conv_mlp")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_capture(root, role, row):
    directory = root / role / digest(row["id"])
    path = directory / "metadata.json"
    if not path.exists():
        return False
    meta = json.loads(path.read_text())
    settings = meta["settings"]
    require(settings["role"] == role and settings["document_id"] == row["id"]
            and settings["input_ids_sha256"] == row["input_ids_sha256"]
            and settings["text_sha256"] == row["prompt_sha256"]
            and settings["model"]["revision"] == REVISIONS[role]
            and settings["stride"] == 16 and settings["chunk_size"] == 1024,
            f"capture provenance mismatch: {role}/{row['id']}")
    require(len(meta["visits"]) == 48 and set(meta["states"]) == {f"{v}.{s}" for v in range(48) for s in STATES},
            "capture lacks all 288 state groups")
    for ref in [meta["shared"], *meta["states"].values()]:
        require(file_hash(directory / ref["path"]) == ref["sha256"], f"capture hash mismatch: {directory / ref['path']}")
    return True


def consolidate(shards, output, expected_ids):
    output.mkdir(parents=True, exist_ok=True)
    final = None
    for directory in shards:
        index = json.loads((directory / "index.json").read_text())
        if final is None:
            final = {"run": index["run"], "maps": {}, "complete": False}
        require(index["run"] == final["run"], "fit shards belong to different runs")
        for map_id, ref in index["maps"].items():
            require(map_id not in final["maps"], "duplicate map across fit shards")
            source, dest = directory / ref["path"], output / f"{map_id}.pt"
            require(file_hash(source) == ref["sha256"], "fit shard hash mismatch")
            if dest.exists():
                require(file_hash(dest) == ref["sha256"], "existing final map differs")
            else:
                shutil.copyfile(source, dest)
            final["maps"][map_id] = {**ref, "path": dest.name}
    require(final is not None and set(final["maps"]) == set(expected_ids) and len(expected_ids) == 288,
            "final adapter must contain exactly all 288 maps")
    final["complete"] = True
    write(output / "index.json", final)
    return final


class Supervisor:
    def __init__(self, args):
        self.args = args
        self.root = args.run.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "logs").mkdir(exist_ok=True)
        self.docs = [json.loads(line) for line in args.documents.read_text().splitlines() if line.strip()]
        self.train = [row for row in self.docs if row["split"] == "train"]
        require(len(self.train) == 24 and len(self.docs) == 30 and all(len(row["input_ids"]) == 32768 for row in self.docs),
                "require the frozen 24 train + 6 held-out 32768-token documents")
        pin = json.loads((args.code / "CODE_MANIFEST.json").read_text())
        require(pin["revision"] == args.revision, "staged source revision mismatch")
        for name, sha in pin["files"].items():
            require(file_hash(args.code / name) == sha, f"staged source changed: {name}")
        self.run_identity = {"revision": args.revision, "image": args.image, "documents_sha256": file_hash(args.documents),
                             "code_manifest_sha256": file_hash(args.code / "CODE_MANIFEST.json"),
                             "supervisor_sha256": file_hash(Path(__file__))}
        identity = self.root / "identity.json"
        if identity.exists():
            require(json.loads(identity.read_text()) == self.run_identity, "supervisor run identity changed")
        else:
            write(identity, self.run_identity)

    def status(self, stage, **extra):
        value = {"stage": stage, "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra}
        write(self.root / "status.json", value)
        print(json.dumps(value), flush=True)

    @staticmethod
    def command(argv):
        return subprocess.check_output(argv, text=True).strip()

    def wait_handoff(self):
        sentinel = self.root / "gpu-release.json"
        self.status("waiting_for_explicit_gpu_handoff", sentinel=str(sentinel))
        while not sentinel.exists():
            time.sleep(20)
        handoff = json.loads(sentinel.read_text())
        require(handoff.get("released_by") in {"/root/real_state_bridge", "/root"}
                and (handoff.get("all_primary_gpus") is True or handoff.get("all_gpus") is True),
                "GPU handoff must explicitly release all host GPUs from real_state_bridge or root")
        self.idle(allow_owned=True)
        # Finish/reap durable jobs from a prior supervisor process before replanning
        # missing documents, otherwise a partially completed lane could be duplicated.
        for path in sorted((self.root / "logs").glob("*.json")):
            job = json.loads(path.read_text())
            if "command" in job and "exit_code" not in job:
                self.run_job(job["label"], [], None)
        self.idle()

    def idle(self, *, allow_owned=False):
        # Observation only; never kill an unowned process to free a GPU.
        for _ in range(12):
            result = self.command(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"])
            if not result:
                return
            if allow_owned:
                owned = set()
                for path in (self.root / "logs").glob("*.json"):
                    job = json.loads(path.read_text())
                    if "command" not in job or "exit_code" in job:
                        continue
                    top = subprocess.run(["sudo", "-n", "docker", "top", job["name"], "-eo", "pid"],
                                         capture_output=True, text=True)
                    if top.returncode == 0:
                        owned.update(line.strip() for line in top.stdout.splitlines()[1:])
                if set(result.splitlines()) <= owned:
                    return
            time.sleep(5)
        raise RuntimeError("primary GPUs still have compute processes; refusing to launch")

    def docker_command(self, name, module_args, gpu):
        cmd = ["sudo", "-n", "docker", "run", "-d", "--name", name, "--ipc=host", "--network=host",
               "-v", f"{self.args.code.resolve()}:/workspace:ro",
               "-v", f"{self.args.models.resolve()}:/models:ro", "-v", f"{self.root}:/results",
               "-v", f"{self.args.documents.resolve().parent}:/inputs:ro", "-w", "/workspace",
               "-e", "PYTHONPATH=/workspace", "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1",
               "-e", "OMP_NUM_THREADS=4"]
        if gpu is not None:
            cmd += ["--gpus", "all" if gpu == "all" else f"device={gpu}"]
        else:
            cmd += ["-e", "NVIDIA_VISIBLE_DEVICES=void"]
        return cmd + ["--entrypoint", "python3", self.args.image, *module_args]

    def run_job(self, label, module_args, gpu, *, fresh=False):
        job_path = self.root / "logs" / f"{label}.json"
        previous = json.loads(job_path.read_text()) if job_path.exists() else None
        if previous and previous.get("exit_code") == 0 and not fresh:
            return previous
        if previous and "exit_code" not in previous:
            job = previous
        else:
            attempt = previous.get("attempt", 0) + 1 if previous else 1
            name = f"{self.args.tag}-{label}-a{attempt}"
            command = self.docker_command(name, module_args, gpu)
            job = {"name": name, "attempt": attempt, "command": command, "started": time.time(), "label": label}
            # Persist intent before launch so a supervisor crash cannot silently duplicate it.
            write(job_path, job)
        inspected = subprocess.run(["sudo", "-n", "docker", "inspect", job["name"], "--format", "{{json .State}}"],
                                   capture_output=True, text=True)
        if inspected.returncode:
            job["container_id"] = self.command(job["command"])
            write(job_path, job)
        log_path = self.root / "logs" / f"{job['name']}.log"
        with log_path.open("w") as log:
            logger = subprocess.Popen(["sudo", "-n", "docker", "logs", "--timestamps", "-f", job["name"]],
                                      stdout=log, stderr=subprocess.STDOUT)
            try:
                code = int(self.command(["sudo", "-n", "docker", "wait", job["name"]]))
            finally:
                logger.wait(timeout=30)
        job.update(exit_code=code, finished=time.time(), log=str(log_path))
        write(job_path, job)
        print(json.dumps({"job": label, "exit_code": code, "log": str(log_path)}), flush=True)
        return job

    def gate(self, role):
        directory = self.root / "gates" / role
        report_path = directory / "gate.json"
        if report_path.exists():
            report = json.loads(report_path.read_text())
            if report.get("complete") and report.get("pass"):
                return
        # Every failed attempt keeps its files. CLI requires an empty new directory.
        attempts = self.root / "gates" / f"{role}-attempts"
        attempts.mkdir(parents=True, exist_ok=True)
        prior = sorted((path for path in attempts.iterdir() if path.is_dir()), key=lambda path: int(path.name))
        for path in reversed(prior):
            saved = path / "gate.json"
            if saved.exists():
                report = json.loads(saved.read_text())
                if report.get("complete") and report.get("pass"):
                    directory.mkdir(parents=True, exist_ok=True)
                    write(report_path, {**report, "attempt_directory": str(path)})
                    return
        attempt = int(prior[-1].name) + 1 if prior else 1
        target = attempts / str(attempt)
        self.status(f"gate_{role}", attempt=attempt)
        args = ["-m", "kvt_vllm.inkling_gate", "--model", f"/models/{role.title()}", "--revision", REVISIONS[role],
                "--tp", "1" if role == "mini" else "8", "--tokens", "/results/gate-ids.json",
                "--directory", f"/results/gates/{role}-attempts/{attempt}", "--max-model-len", "2048",
                "--gpu-memory-utilization", "0.85", "--engine-config", "/results/engine.json"]
        for length in (16, 1023, 1024, 1025):
            args += ["--length", str(length)]
        job = self.run_job(f"gate-{role}-{attempt}", args, "0" if role == "mini" else "all")
        self.idle()
        report = json.loads((target / "gate.json").read_text()) if (target / "gate.json").exists() else {}
        numerical_restore_failure = bool(report.get("cases")) and any(
            not case["injected_vs_native_decode"]["pass"] for case in report["cases"])
        waiver_path = self.root / f"{role}-restore-only-waiver.json"
        waived = False
        if waiver_path.exists():
            waiver = json.loads(waiver_path.read_text())
            waived = waiver.get("restore_only") is True and bool(waiver.get("reason")) and \
                waiver.get("evidence_log_sha256") == file_hash(job["log"])
        require(job["exit_code"] == 0 or numerical_restore_failure or waived,
                f"{role} gate failed before a demonstrated restore-only failure; inspect {job['log']}")
        directory.mkdir(parents=True, exist_ok=True)
        write(report_path, {**report, "attempt_directory": str(target), "training_only_restore_failure": numerical_restore_failure,
                            "restore_only_waiver": waived, "job": job})
        if job["exit_code"]:
            self.status(f"{role}_restore_gate_failed_capture_only", gate=str(report_path), mapped_qa_authorized=False)

    def capture(self, role):
        captures = self.root / "captures"
        missing = [row for row in self.train if not verify_capture(captures, role, row)]
        if not missing:
            return
        self.status(f"capture_{role}", remaining=len(missing), total=24)
        lanes = 8 if role == "mini" else 1
        jobs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=lanes) as pool:
            for lane in range(lanes):
                rows = missing[lane::lanes]
                if not rows:
                    continue
                # Unique selection digest gives each retry/partial resume a fresh raw directory.
                selection = digest([row["id"] for row in rows])[:12]
                raw = f"raw/{role}/{selection}-{time.time_ns()}"
                args = ["-m", "kvt_vllm.inkling_training_cli", "--role", role, "--model", f"/models/{role.title()}",
                        "--revision", REVISIONS[role], "--tp", "1" if role == "mini" else "8", "--documents",
                        f"/inputs/{self.args.documents.name}", "--raw", f"/results/{raw}", "--output", "/results/captures",
                        "--engine-config", "/results/engine.json", "--gpu-memory-utilization", "0.85"]
                for row in rows:
                    args += ["--document", row["id"]]
                jobs.append(pool.submit(self.run_job, f"capture-{role}-{lane}-{selection}", args,
                                        str(lane) if role == "mini" else "all", fresh=True))
            results = [future.result() for future in concurrent.futures.as_completed(jobs)]
            failures = [job for job in results if job["exit_code"]]
        require(not failures, f"capture jobs failed: {[job['log'] for job in failures]}")
        self.idle()
        require(all(verify_capture(captures, role, row) for row in self.train), f"missing verified {role} captures")
        self.status(f"capture_{role}_complete", documents=24)

    def fit(self):
        features = self.root / "features" / "features.json"
        if not features.exists():
            self.status("assemble_features")
            job = self.run_job("assemble", ["-m", "scripts.inkling_ridge_capture", "assemble", "--documents",
                                           f"/inputs/{self.args.documents.name}", "--captures", "/results/captures",
                                           "--output", "/results/features"], None, fresh=True)
            require(job["exit_code"] == 0, f"assemble failed: {job['log']}")
        manifest = json.loads(features.read_text())
        require(manifest["manifest_sha256"] == digest({k: v for k, v in manifest.items() if k != "manifest_sha256"}),
                "feature manifest hash mismatch")
        ids = [spec["id"] for spec in manifest["maps"]]
        require(len(ids) == 288 and len(set(ids)) == 288, "expected exactly 288 maps")
        self.status("fit_288_maps", manifest_sha256=manifest["manifest_sha256"])
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            jobs = []
            for lane in range(8):
                args = ["-m", "scripts.inkling_ridge_fit", "--manifest", "/results/features/features.json",
                        "--output", f"/results/ridge-shards/{lane}", "--device", "cuda:0", "--batch-rows", "512"]
                for map_id in ids[lane::8]:
                    args += ["--map", map_id]
                jobs.append(pool.submit(self.run_job, f"fit-{lane}", args, str(lane), fresh=True))
            for future in concurrent.futures.as_completed(jobs):
                job = future.result()
                require(job["exit_code"] == 0, f"fit failed: {job['log']}")
        index = consolidate([self.root / "ridge-shards" / str(i) for i in range(8)], self.root / "ridge", ids)
        self.status("adapter_readback", maps=len(index["maps"]))
        job = self.run_job("readback", ["-m", "scripts.inkling_ridge_fit", "--manifest", "/results/features/features.json",
                                       "--output", "/results/ridge", "--device", "cpu"], None, fresh=True)
        require(job["exit_code"] == 0, f"adapter readback failed: {job['log']}")
        self.idle()
        index_sha256 = file_hash(self.root / "ridge" / "index.json")
        self.status("complete", maps=288, captures=48, checkpoint=str(self.root / "ridge"),
                    index_sha256=index_sha256,
                    manifest_sha256=manifest["manifest_sha256"])
        write(self.root / "eval-release.json", {
            "released_by": "/root/native_fwd_capture", "all_primary_gpus": True,
            "checkpoint": str(self.root / "ridge"), "index_sha256": index_sha256,
            "revision": self.args.revision,
            "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })

    def run(self):
        with (self.root / ".supervisor.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            write(self.root / "engine.json", {"language_model_only": True})
            write(self.root / "gate-ids.json", self.train[0]["input_ids"][:2048])
            self.wait_handoff()
            stage = self.args.stage
            if stage.startswith("capture-"):
                role = stage.removeprefix("capture-")
                self.gate(role)
                self.capture(role)
                self.idle()
                self.status("capture_stage_complete", role=role, documents=24)
                return
            if stage == "assemble-fit":
                require(all(verify_capture(self.root / "captures", role, row)
                            for role in ("mini", "small") for row in self.train),
                        "assembly requires all 48 hash-verified captures")
                self.fit()
                return
            self.gate("mini")
            self.gate("small")
            self.capture("mini")
            self.capture("small")
            self.fit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--tag", default="inkling-day1-train")
    parser.add_argument("--stage", choices=("all", "capture-mini", "capture-small", "assemble-fit"), default="all")
    args = parser.parse_args()
    supervisor = Supervisor(args)
    try:
        supervisor.run()
    except Exception as exc:
        supervisor.status("failed", error=str(exc), error_type=type(exc).__name__)
        raise


if __name__ == "__main__":
    main()
