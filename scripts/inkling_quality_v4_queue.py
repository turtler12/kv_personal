"""Disconnect-safe CPU-only matched quality training on a complete v4 corpus."""

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

IMAGE = "sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34"
DEADLINE = datetime.datetime(2026, 12, 10, 17, 44, tzinfo=datetime.timezone.utc).timestamp()  # noqa: UP017 - host Python3.10 compatibility


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run(a):
    a.root.mkdir(parents=True, exist_ok=False)
    expected = read(a.capture / "inputs/manifest.json")
    assert (
        expected["format"] == "inkling-training-queries-v4" and expected["fit"] == 128 and expected["calibration"] == 32
    )
    manifest = a.capture / "captures/manifest.json"
    status = dict(
        pid=os.getpid(),
        deadline_utc="2026-12-10T17:44:00Z",
        cpu_only=True,
        runs=[],
        waiting=True,
        input_manifest_sha256=sha(a.capture / "inputs/manifest.json"),
        plan_sha256=expected["plan_sha256"],
    )
    write(a.root / "status.json", status)
    while time.time() < DEADLINE - 300:
        if manifest.exists() and read(manifest).get("complete"):
            break
        if (a.root.parent / "NO_NEW_JOBS").exists():
            raise RuntimeError("new work cutoff marker exists")
        time.sleep(10)
    else:
        raise RuntimeError("no complete corpus before training cutoff")
    captured = read(manifest)
    assert (
        len(captured["docs"]) == 160 and captured["design"]["input_manifest_sha256"] == status["input_manifest_sha256"]
    )
    status.update(
        waiting=False,
        capture_manifest_sha256=sha(manifest),
        all_hidden=all("local_hidden" in d for d in captured["docs"]),
    )
    write(a.root / "status.json", status)
    active = {}

    def launch(name, module, flags, cores, threads):
        assert time.time() < DEADLINE - 300 and not (a.root.parent / "NO_NEW_JOBS").exists()
        container = "inkling-v4-" + name + "-20261210"
        command = [
            "docker",
            "run",
            "--rm",
            "--name",
            container,
            "--runtime",
            "runc",
            "--cpuset-cpus",
            cores,
            "--label",
            "inkling.quality.owner=quality-hillclimb-20261210",
            "--ipc",
            "host",
            "--entrypoint",
            "python3",
            "-v",
            str(a.root.parent) + ":/result",
            "-v",
            str(a.capture) + ":/capture:ro",
            "-w",
            "/result/v4-quality-code",
            "-e",
            "PYTHONPATH=/result/v4-quality-code",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "NVIDIA_VISIBLE_DEVICES=void",
            "-e",
            "CUDA_VISIBLE_DEVICES=",
            "-e",
            f"OMP_NUM_THREADS={threads}",
            "-e",
            f"MKL_NUM_THREADS={threads}",
            IMAGE,
            "-m",
            module,
            *flags,
        ]
        log = open(a.root / (name + ".log"), "w")
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        active[name] = (process, log, container)
        status["runs"].append(dict(name=name, command=command, pid=process.pid, started=time.time()))
        write(a.root / "status.json", status)
        return name

    def wait(names):
        for name in names:
            process, log, container = active[name]
            while process.poll() is None:
                if time.time() >= DEADLINE - 60:
                    subprocess.run(["docker", "stop", "--timeout", "10", container], check=False)
                    raise RuntimeError("training stopped at deadline")
                time.sleep(5)
            log.close()
            row = next(r for r in status["runs"] if r["name"] == name)
            row.update(returncode=process.returncode, finished=time.time())
            write(a.root / "status.json", status)
            assert process.returncode == 0, f"{name} failed; see its retained log"
            del active[name]

    common = [
        "--data",
        "/capture/captures",
        "--queries",
        "/capture/captures/query-shards",
        "--artifact-root",
        "/capture",
    ]
    try:
        wait(
            [
                launch(
                    "matched-kv",
                    "scripts.inkling_hidden5_fit",
                    common
                    + [
                        "--features",
                        "kv-embedding",
                        "--output",
                        "/result/v4-quality-training/matched-kv",
                        "--threads",
                        "32",
                    ],
                    "24-55",
                    32,
                )
            ]
        )
        wait(
            [
                launch(
                    "package-control",
                    "scripts.inkling_package_aux_control",
                    [
                        "--source",
                        "/result/v4-quality-training/matched-kv",
                        "--output",
                        "/result/candidates/v4-small5-kv-control",
                    ],
                    "24-31",
                    8,
                )
            ]
        )
        if status["all_hidden"]:
            wait(
                [
                    launch(
                        "hidden-joint",
                        "scripts.inkling_hidden5_fit",
                        common
                        + [
                            "--features",
                            "qkv",
                            "--output",
                            "/result/v4-quality-training/hidden-joint",
                            "--threads",
                            "32",
                        ],
                        "24-55",
                        32,
                    )
                ]
            )
            for kind, label in (("affine", "hidden-affine"), ("reduced_rank", "hidden-rrr-selected")):
                wait(
                    [
                        launch(
                            "package-" + label,
                            "scripts.inkling_package_hidden5",
                            [
                                "--source",
                                "/result/v4-quality-training/hidden-joint",
                                "--base",
                                "/result/candidates/v4-small5-kv-control",
                                "--output",
                                "/result/candidates/v4-small5-" + label,
                                "--kind",
                                kind,
                            ],
                            "24-31",
                            8,
                        )
                    ]
                )
        controls = []
        for name, cores, single in (("pooled-single", "24-39", True), ("pooled-progressive", "40-55", False)):
            flags = [
                "--data",
                "/capture/captures",
                "--queries",
                "/capture/captures/query-shards",
                "--base",
                "/result/candidates/v4-small5-kv-control",
                "--output",
                "/result/v4-quality-training/" + name,
                "--threads",
                "16",
                "--steps",
                "384",
                "--interval",
                "32",
            ]
            if single:
                flags.append("--single-stage")
            controls.append(launch(name, "scripts.inkling_pooled_readout_fit", flags, cores, 16))
        wait(controls)
        for name in ("pooled-single", "pooled-progressive"):
            candidate = a.root.parent / "candidates" / ("v4-small5-" + name)
            shutil.copytree(a.root.parent / "candidates/v4-small5-kv-control", candidate)
            shutil.copytree(a.root / name, candidate / "attention")
            write(
                candidate / "candidate.json",
                dict(
                    runtime_module="kvt_vllm.inkling_pooled_aux_map",
                    base_sha256=sha(candidate / "index.json"),
                    attention_sha256=read(candidate / "attention/complete.json")["sha256"],
                    actual_answer_quality="pending",
                    live_state_parity="pending",
                    end_to_end_latency="pending",
                ),
            )
        status.update(complete=True, finished=time.time())
        write(a.root / "status.json", status)
        rclone = "/home/ubuntu/.local/bin/rclone"
        prefix = "r2:onetriangle-research/inkling-2/mini-to-small/quality-hillclimb-20261210/"
        sources = [a.root, a.root.parent / "v4-quality-code"]
        sources.extend(
            a.root.parent / "candidates" / name
            for name in ("v4-small5-kv-control", "v4-small5-pooled-single", "v4-small5-pooled-progressive")
        )
        if status["all_hidden"]:
            sources.extend(
                a.root.parent / "candidates" / ("v4-small5-" + label)
                for label in ("hidden-affine", "hidden-rrr-selected")
            )
        for source in sources:
            key = str(source.relative_to(a.root.parent))
            subprocess.run([rclone, "copy", str(source), prefix + key, "--transfers", "12"], check=True)
            subprocess.run([rclone, "check", str(source), prefix + key, "--download", "--one-way"], check=True)
        (a.root / "ARCHIVE_VERIFIED").write_text("R2 download checks passed\n")
    finally:
        for _process, log, container in active.values():
            subprocess.run(["docker", "stop", "--timeout", "10", container], check=False)
            log.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--capture", type=Path, required=True)
    run(p.parse_args())
