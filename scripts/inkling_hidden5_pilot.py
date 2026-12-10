"""Bounded partial-corpus CPU fit; yields immediately to the full v4 experiment."""

import argparse
import hashlib
import os
import subprocess
import time
from pathlib import Path

from scripts.inkling_quality_v4_queue import IMAGE, read, write


def run(extend=False, query=False):
    assert not (extend and query)
    reuse = extend or query
    q = Path("/home/ubuntu/quality-hillclimb-20261210")
    capture = Path("/home/ubuntu/inkling-reading-capture-20261210-v4")
    root = q / "hidden-v4-pilot46"
    root.mkdir(exist_ok=reuse)
    manifest_path = capture / "captures/manifest.json"
    source = read(root / "data/manifest.json") if reuse else read(manifest_path)
    assert len(source["docs"]) == 46 and (reuse or not source["complete"])
    assert read(q / "v4-quality-training/status.json")["waiting"]
    data = root / "data"
    if not reuse:
        data.mkdir()
        for doc in source["docs"]:
            for key in ("dense", "receipts", "sampled"):
                path = data / doc[key]["file"]
                if not path.exists():
                    path.symlink_to(capture / "captures" / doc[key]["file"])
        manifest = dict(
            source,
            complete=True,
            partial_corpus_pilot=True,
            expected_full_corpus=160,
            original_capture_complete=False,
            source_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        )
        write(data / "manifest.json", manifest)
    status_path = root / ("query-status.json" if query else "extension-status.json" if extend else "status.json")
    state = dict(
        pid=os.getpid(),
        cpu_only=True,
        pilot_docs=46,
        split_counts={s: sum(d["split"] == s for d in source["docs"]) for s in ("fit", "calibration")},
        runs=[],
    )
    write(status_path, state)
    jobs = (
        (
            ("kv-rank256", "kv-embedding"),
            ("hidden-lexical256", "qkv-embedding"),
            ("kv-hidden-lexical256", "kv-qkv-embedding"),
        )
        if extend
        else (("kv-control", "kv-embedding"), ("hidden", "qkv"))
    )
    if query:
        jobs = (("kv-query", "kv-embedding"),)
    for name, features in jobs:
        container = "inkling-hidden-pilot46-" + name
        cmd = [
            "docker",
            "run",
            "--rm",
            "--name",
            container,
            "--runtime",
            "runc",
            "--cpuset-cpus",
            "24-55",
            "--label",
            "inkling.quality.owner=quality-hillclimb-20261210",
            "--ipc",
            "host",
            "--entrypoint",
            "python3",
            "-v",
            "/home/ubuntu:/home/ubuntu",
            "-w",
            str(q / "v4-quality-code"),
            "-e",
            "PYTHONPATH=" + str(q / "v4-quality-code"),
            "-e",
            "NVIDIA_VISIBLE_DEVICES=void",
            "-e",
            "CUDA_VISIBLE_DEVICES=",
            "-e",
            "OMP_NUM_THREADS=32",
            "-e",
            "MKL_NUM_THREADS=32",
            IMAGE,
            "-m",
            "scripts.inkling_hidden5_fit",
            "--data",
            str(data),
            "--queries",
            str(capture / "captures/query-shards"),
            "--artifact-root",
            str(capture),
            "--output",
            str(root / name),
            "--features",
            features,
            "--threads",
            "32",
            "--ridges",
            "0.1",
            "--ranks",
            "256",
        ]
        if extend:
            cmd.append("--reduce-kv")
        if query:
            cmd = cmd[: cmd.index("-m")] + [
                "-m",
                "scripts.inkling_hidden5_query_fit",
                "--data",
                str(data),
                "--queries",
                str(capture / "captures/query-shards"),
                "--artifact-root",
                str(capture),
                "--sidecar",
                str(q / "v4-query-position-sidecar.json"),
                "--initial",
                str(q / "candidates/pilot46-small5-kv-rrr256"),
                "--output",
                str(q / "candidates/pilot46-small5-kv-rrr256-query"),
                "--threads",
                "32",
                "--steps",
                "192",
                "--interval",
                "32",
            ]
        row = dict(name=name, command=cmd, started=time.time())
        state["runs"].append(row)
        write(status_path, state)
        with (root / (name + ".log")).open("w") as log:
            process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                if not read(q / "v4-quality-training/status.json")["waiting"] or (q / "NO_NEW_JOBS").exists():
                    subprocess.run(["docker", "stop", "--timeout", "10", container], check=False)
                    state["yielded_to_full_corpus"] = True
                    write(status_path, state)
                    return
                time.sleep(5)
        row.update(returncode=process.returncode, finished=time.time())
        write(status_path, state)
        assert process.returncode == 0, name + " failed"
    state["complete"] = True
    write(status_path, state)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extend", action="store_true")
    p.add_argument("--query", action="store_true")
    a = p.parse_args()
    run(a.extend, a.query)
