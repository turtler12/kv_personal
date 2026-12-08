"""Once-only remote bounded-policy confirmation, sealed behind quality and speed gates."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from scripts.inkling_confirmation_gate import (
    SEALED_LEDGER_SHA256,
    SEALED_MANIFEST_FILE_SHA256,
    SEALED_MANIFEST_SHA256,
)
from scripts.inkling_confirmation_release import (
    CHECKPOINT_SHA256,
    MINI_REVISION,
    SMALL_REVISION,
    sha,
    timing_members,
    verify_quality,
    verify_timing,
)
from scripts.inkling_quality import digest

ARCHIVE_SHA = "60e2fd15ba21439ab5da762b25e7b10f4434a7382bcf111fdf645e16ec5caca8"
IMAGE = "sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34"
BASE = Path("/home/ubuntu/inkling-mini-day1")
R2 = "r2:onetriangle-research/inkling-2/mini-to-small/day2-20261208"


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value, *, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, sort_keys=True, indent=2) + "\n"
    if exclusive:
        with path.open("x") as stream:
            stream.write(data)
    else:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(data)
        temporary.replace(path)


def command(argv, **kwargs):
    return subprocess.run([str(a) for a in argv], check=True, **kwargs)


def publish_file(path, target):
    command(["rclone", "copyto", path, target, "--immutable", "--checksum"])
    actual = subprocess.check_output(["rclone", "hashsum", "SHA-256", target, "--download"], text=True).split()[0]
    if actual != sha(path):
        raise ValueError("R2 readback differs")


def verify_runtime(request, config):
    """Public development/timing IO only. No sealed archive access in this function."""
    if request["runtime_config_sha256"] != digest(config):
        raise ValueError("release request does not pin this runtime configuration")
    for name, pin in config["files"].items():
        if sha(name) != pin:
            raise ValueError("runtime/scorer/tokenizer/training pin differs: " + name)
    checkpoint = Path(config["checkpoint"])
    if sha(checkpoint / "index.json") != CHECKPOINT_SHA256:
        raise ValueError("checkpoint identity differs")
    index = read(checkpoint / "index.json")
    if (
        not index["complete"]
        or len(index["maps"]) != 288
        or index["run"]["manifest_sha256"] != "bc7544bb5fe4133a6fec1dbe4435fc8d892c2d9f8ee989a3df056c231bedeb99"
    ):
        raise ValueError("incomplete checkpoint")
    for item in index["maps"].values():
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts or sha(checkpoint / relative) != item["sha256"]:
            raise ValueError("checkpoint payload differs")


def qualify(request, config):
    """Public development/timing IO only. No sealed archive access in this function."""
    verify_runtime(request, config)
    dev = Path(request["development_directory"])
    receipt = read(dev / "verified.json")
    if (
        sha(dev / "verified.json") != request["development_receipt_sha256"]
        or not receipt["readback_verified"]
        or receipt["files"]["paired.jsonl"] != sha(dev / "paired.jsonl")
    ):
        raise ValueError("development paired QA lacks pinned final readback receipt")
    paired = [json.loads(line) for line in (dev / "paired.jsonl").read_text().splitlines()]
    manifest = read(config["development_plan"])["quality"]["manifest"]
    if len(manifest["items"]) != 64 or len(paired) != 64:
        raise ValueError("need complete official development64")
    quality = verify_quality(manifest, paired)
    if quality["donor_policy"] != config["donor_policy"] or quality["mapper_sha256"] != digest(
        [config["donor_policy"], CHECKPOINT_SHA256]
    ):
        raise ValueError("selected policy or actual mapper differs from staged runtime")
    directory = Path(request["timing_directory"])
    if sha(directory / "verified.json") != request["timing_receipt_sha256"]:
        raise ValueError("timing receipt differs from frozen selection")
    members, _, timing_receipt = timing_members(directory)

    def unique(suffix):
        values = [v for k, v in members.items() if k.endswith(suffix)]
        if len(values) != 1:
            raise ValueError("ambiguous timing artifact " + suffix)
        return values[0]

    deployment = unique("measurements/deployment.json")
    summary = unique("measurements/summary.json")
    attempts = [v for v in members.values() if isinstance(v, dict) and "nonce" in v and "client_ttft_ms" in v]
    timing = verify_timing(deployment, summary, attempts, quality)
    body = dict(
        format="inkling-bounded-confirmation-release-v1",
        quality_qualified=True,
        speed_qualified=True,
        sealed_manifest_sha256=SEALED_MANIFEST_SHA256,
        sealed_archive_sha256=ARCHIVE_SHA,
        checkpoint_index_sha256=CHECKPOINT_SHA256,
        donor_policy=quality["donor_policy"],
        mapper_sha256=quality["mapper_sha256"],
        development_qualification=quality["quality"],
        timing_qualification=timing,
        timing_readback_receipt=timing_receipt,
        request=request,
        runtime_config=config,
        once_only=True,
        sealed_payloads_read=False,
        confirmation_queried=False,
        native_batch_size=8,
        mapped_batch_size=1,
        rule="No tuning, alternative candidate, prompt changes or repeated uncertain model calls after release.",
    )
    return dict(body, freeze_sha256=digest(body))


def extract_released(archive, destination, freeze):
    if not freeze["quality_qualified"] or not freeze["speed_qualified"]:
        raise ValueError("release has not qualified")
    if sha(archive) != ARCHIVE_SHA:
        raise ValueError("sealed archive differs")
    names = {"confirmation.json", "confirmation-tokens.json", "quality-config.json", "scorer-pins.json"}
    selected = {}
    with tarfile.open(archive) as stream:
        for entry in stream.getmembers():
            if Path(entry.name).name not in names:
                continue
            if not entry.isfile() or Path(entry.name).is_absolute() or ".." in Path(entry.name).parts:
                raise ValueError("unsafe sealed archive entry")
            name = Path(entry.name).name
            if name in selected:
                raise ValueError("duplicate sealed archive entry")
            selected[name] = stream.extractfile(entry).read()
    if set(selected) != names:
        raise ValueError("sealed archive incomplete")
    pins = {
        "confirmation.json": SEALED_MANIFEST_FILE_SHA256,
        "confirmation-tokens.json": "6056203a0d4f575d0c633ef23db024fc3a4c038d4a2ec55a70fff4a55dfce16c",
        "quality-config.json": freeze["runtime_config"]["quality_config_sha256"],
        "scorer-pins.json": freeze["runtime_config"]["scorer_pins_sha256"],
    }
    for name, data in selected.items():
        if hashlib.sha256(data).hexdigest() != pins[name]:
            raise ValueError("sealed member hash differs")
    ledger = json.loads(selected["confirmation-tokens.json"])
    canonical = ledger.pop("ledger_sha256")
    if canonical != SEALED_LEDGER_SHA256 or digest(ledger) != canonical:
        raise ValueError("sealed canonical ledger differs")
    destination.mkdir(exist_ok=False)
    for name, data in selected.items():
        (destination / name).write_bytes(data)


class Runner:
    publication_scope = "confirmation"
    preparation_module = "kvt_vllm.inkling_confirmation_selective"
    scoring_module = "scripts.inkling_confirmation_score"

    def remote(self, suffix):
        return R2 + "/" + self.publication_scope + "/" + suffix

    def claim_release(self, freeze):
        save(
            self.root / "release-intent.json",
            dict(freeze_sha256=freeze["freeze_sha256"], released_unix=time.time(), once_only=True),
            exclusive=True,
        )
        publish_file(self.root / "release-intent.json", self.remote("release-intent.json"))

    def __init__(self, root, config):
        self.root, self.config = root, config
        self.freeze = None

    def status(self, stage, **extra):
        save(self.root / "status.json", dict(stage=stage, updated_unix=time.time(), **extra))

    def incremental(self):
        """Immutable successful raw response groups; no partial quality assertions."""
        for directory, arm, sub in (
            ("native-mini", "small", "responses"),
            ("native-small", "big", "responses"),
            ("candidate", "mapped_replay", "replay-responses"),
        ):
            source = self.root / directory / sub / arm
            records = []
            for path in sorted(source.glob("*.json")):
                try:
                    row = read(path)
                except json.JSONDecodeError:
                    continue
                if row.get("status") == "ok":
                    records.append(dict(uid=row["uid"], response_sha256=sha(path), response=row))
            for start in range(0, len(records) - 7, 8):
                group = records[start : start + 8]
                pin = digest([(v["uid"], v["response_sha256"]) for v in group])
                path = self.root / "incremental" / directory / (pin + ".json")
                marker = path.with_suffix(".published")
                if marker.exists():
                    continue
                if not path.exists():
                    save(path, dict(partial_unscored=True, arm=arm, n=8, records=group), exclusive=True)
                try:
                    publish_file(path, self.remote("incremental/" + directory + "/" + path.name))
                except (subprocess.SubprocessError, ValueError) as error:
                    save(self.root / "incremental-backup-error.json", dict(error=str(error), retry_pending=True))
                    continue
                marker.write_text(sha(path) + "\n")

    def container(self, phase, args, *, gpu=None):
        gpu_lock = None
        if gpu:
            gpu_lock = (BASE / "postqa-gpu.lock").open("a")
            while True:
                self.status("waiting_exclusive_gpu_lease", phase=phase)
                try:
                    fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(20)
                    continue
                active = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
                ).strip()
                if not active:
                    break
                fcntl.flock(gpu_lock, fcntl.LOCK_UN)
                time.sleep(20)
        try:
            # Exclusive phase intent deliberately blocks automatic restart of uncertain calls.
            if gpu:
                save(
                    self.root / "intents" / (phase + ".json"),
                    dict(phase=phase, freeze_sha256=self.freeze["freeze_sha256"], started_unix=time.time()),
                    exclusive=True,
                )
            self.status("running_" + phase)
            argv = [
                "sudo",
                "-n",
                "docker",
                "run",
                "-d",
                "--name",
                "inkling-confirmation-" + phase,
                "--ipc=host",
                "--cpus",
                "8",
                "-e",
                "PYTHONPATH=/code",
                "-e",
                "OMP_NUM_THREADS=4",
                "-e",
                "HF_HUB_OFFLINE=1",
                "-e",
                "TRANSFORMERS_OFFLINE=1",
            ]
            argv += ["--gpus", gpu] if gpu else ["--runtime", "runc", "--memory", "32g"]
            mounts = [
                (self.config["code"], "/code", True),
                (self.root, "/run", False),
                (BASE / "models", "/models", True),
                (self.config["checkpoint"], "/checkpoint", True),
                (BASE / "selective-reference-head", "/opening", True),
                (BASE / "day2-native-small/engine.json", "/engine.json", True),
                (BASE / "day2-cross/kernel-cache", "/root/.cache/flashinfer", False),
            ]
            for path, target, readonly in mounts:
                argv += ["-v", str(path) + ":" + target + (":ro" if readonly else "")]
            argv += ["--entrypoint", "python3", IMAGE, "-P", *args]
            cid = subprocess.check_output(argv, text=True).strip()
            save(self.root / "containers" / (phase + ".json"), dict(container_id=cid))
            while (
                subprocess.check_output(
                    ["sudo", "-n", "docker", "inspect", cid, "--format", "{{.State.Running}}"], text=True
                ).strip()
                == "true"
            ):
                self.incremental()
                time.sleep(20)
            with (self.root / (phase + ".log")).open("w") as stream:
                command(["sudo", "-n", "docker", "logs", cid], stdout=stream, stderr=subprocess.STDOUT)
            inspect = json.loads(subprocess.check_output(["sudo", "-n", "docker", "inspect", cid], text=True))
            save(self.root / "containers" / (phase + "-inspect.json"), inspect)
            if inspect[0]["State"]["ExitCode"] != 0:
                raise RuntimeError("phase failed; uncertain requests will not be retried: " + phase)
            self.incremental()
        finally:
            if gpu_lock:
                gpu_lock.close()

    def execute(self, freeze):
        self.freeze = freeze
        save(self.root / "freeze.json", freeze, exclusive=True)
        publish_file(self.root / "freeze.json", self.remote("freeze.json"))
        self.claim_release(freeze)
        # First and only sealed archive access occurs after both gates and durable release intent.
        archive = self.root / "sealed-panels.tar.gz"
        command(["rclone", "copyto", R2 + "/frozen-panels/panels.tar.gz", archive, "--immutable"])
        extract_released(archive, self.root / "sealed", freeze)
        self.run_phases()

    def run_phases(self):
        self.container(
            "prepare",
            [
                "-m",
                "kvt_vllm.inkling_pilot",
                "prepare",
                "--kind",
                "quality",
                "--manifest",
                "/run/sealed/confirmation.json",
                "--ledger",
                "/run/sealed/confirmation-tokens.json",
                "--config",
                "/run/sealed/quality-config.json",
                "--output",
                "/run/native-plan.json",
            ],
        )
        self.container(
            "select",
            [
                "-m",
                self.preparation_module,
                "--native-plan",
                "/run/native-plan.json",
                "--tokenizer",
                "/models/Mini/tokenizer.json",
                "--directory",
                "/run/candidate",
                "--opening",
                "/opening",
                "--checkpoint",
                "/checkpoint",
                "--release-freeze",
                "/run/freeze.json",
            ],
        )
        for phase, arm, model, revision, tp, memory in (
            ("native-mini", "small", "Mini", MINI_REVISION, 1, ".85"),
            ("native-small", "big", "Small", SMALL_REVISION, 8, ".96"),
        ):
            self.container(
                phase,
                [
                    "-m",
                    "kvt_vllm.inkling_native_batch",
                    "--plan",
                    "/run/native-plan.json",
                    "--directory",
                    "/run/" + phase,
                    "--arm",
                    arm,
                    "--model",
                    "/models/" + model,
                    "--revision",
                    revision,
                    "--tp",
                    str(tp),
                    "--batch-size",
                    "8",
                    "--batch-tokens",
                    "1024",
                    "--gpu-memory-utilization",
                    memory,
                    "--engine-config",
                    "/engine.json",
                ],
                gpu="device=0" if tp == 1 else "all",
            )
        self.container(
            "donor",
            [
                "-m",
                "kvt_vllm.inkling_selective_donor",
                "capture",
                "--model",
                "/models/Mini",
                "--revision",
                MINI_REVISION,
                "--tp",
                "1",
                "--engine-config",
                "/engine.json",
                "--plan",
                "/run/candidate/plan.json",
                "--directory",
                "/run/candidate",
            ],
            gpu="device=0",
        )
        self.container(
            "map",
            [
                "-m",
                "kvt_vllm.inkling_selective_donor",
                "map",
                "--plan",
                "/run/candidate/plan.json",
                "--directory",
                "/run/candidate",
                "--checkpoint",
                "/checkpoint",
            ],
        )
        save(self.root / "round.json", [dict(directory="/run/candidate", arms=["mapped_replay"], mapped_batch=1)])
        self.container(
            "receiver",
            [
                "-m",
                "kvt_vllm.inkling_quality_round",
                "--round",
                "/run/round.json",
                "--cache",
                "/run/receiver-cache",
                "--model",
                "/models/Small",
                "--revision",
                SMALL_REVISION,
                "--engine-config",
                "/engine.json",
            ],
            gpu="all",
        )
        self.status("official_scoring_gpu_released")
        command(
            [
                sys.executable,
                "-m",
                self.scoring_module,
                "--run",
                self.root,
                "--wrapper",
                self.config["scorer_wrapper"],
                "--scoring-config",
                self.config["scoring_config"],
            ]
        )
        self.publish_final()
        self.status("complete", n=64, sealed_once_only=True)

    def publish_final(self):
        out = self.root / "publication"
        out.mkdir(exist_ok=False)
        for directory in ("native-mini", "native-small", "candidate", "quality", "intents", "containers"):
            for path in (self.root / directory).rglob("*"):
                if path.is_file() and path.suffix in (".json", ".jsonl", ".log", ".py", ".txt"):
                    target = out / path.relative_to(self.root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
        for name in ("freeze.json", "release-intent.json", "native-plan.json", "runtime-config.json", "source.tar.gz"):
            shutil.copyfile(self.root / name, out / name)
        target = self.remote("final")
        command(["rclone", "copy", out, target, "--immutable", "--checksum"])
        command(["rclone", "check", out, target, "--download", "--one-way"])
        save(
            out / "verified.json",
            dict(
                readback_verified=True,
                n=64,
                files={str(p.relative_to(out)): sha(p) for p in out.rglob("*") if p.is_file()},
            ),
        )
        publish_file(out / "verified.json", target + "/verified.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE / "confirmation")
    parser.add_argument("--check-waiting-once", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    lock = (args.root / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (args.root / "release-intent.json").exists():
        raise ValueError("confirmation already released; no automatic relaunch")
    config = read(args.root / "runtime-config.json")
    runner = Runner(args.root, config)
    request = args.root / "release-request.json"
    while not request.exists():
        runner.status("waiting_frozen_selection_request", sealed_payloads_read=False, model_queries=0)
        if args.check_waiting_once:
            return
        time.sleep(30)
    runner.status("validating_public_development_and_timing")
    freeze = qualify(read(request), config)
    runner.execute(freeze)


if __name__ == "__main__":
    main()
