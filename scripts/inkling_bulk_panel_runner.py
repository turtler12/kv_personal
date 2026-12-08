"""Opt-in bulk cold64 queue after long9; identical fixed router and question IDs."""

import argparse
import fcntl
import hashlib
import json
import subprocess
import tarfile
import time
from pathlib import Path

from scripts.inkling_compact_timing_runner import gpu_idle, save
from scripts.inkling_selective_timing_runner import CHECKPOINT_SHA, run_profile, sha


def main(config):
    root = Path(config["output"])
    quality = Path(config["quality"])
    bundle = json.loads(Path(config["inputs"]).read_text())
    frozen = json.loads(bundle["frozen_file"])
    if (
        hashlib.sha256(bundle["frozen_file"].encode()).hexdigest()
        != "4f8fe72bb9dc97e07c44c385d94244146dee92ec09616ccfeab044a1e9322263"
    ):
        raise ValueError("incorrect lexical route freeze")
    jobs = list(frozen["routes"])
    n = sum(r["route"] == "transfer" for r in frozen["routes"].values())
    if len(jobs) != 64 or n != 22 or sha(Path(config["checkpoint"]) / "index.json") != CHECKPOINT_SHA:
        raise ValueError("wrong panel or checkpoint")
    config["panel_intent"] = dict(
        planned_prompt_ids=jobs,
        planned_native_controls=64,
        planned_selective_requests=n,
        planned_native_fallback_requests=64 - n,
        additional_native_head_captures=n,
        bounded_donor_forwards=n,
        planned_candidate_arm="lexical-concentration",
        length_semantics="32768 engine capacity; 64 original lengths",
    )
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(root / "status.json", dict(stage="waiting_for_long9_complete"))
        predecessor = Path(config["long9_status"])
        while not predecessor.exists() or json.loads(predecessor.read_text()).get("stage") != "complete":
            time.sleep(15)
        save(root / "status.json", dict(stage="waiting_for_verified_complete_dev64"))
        while not (quality / "verified.json").exists():
            time.sleep(15)
        receipt = json.loads((quality / "verified.json").read_text())
        for name in ("summary.json", "paired.jsonl"):
            assert sha(quality / name) == receipt["files"][name]
        raw = [json.loads(x) for x in (quality / "paired.jsonl").read_text().splitlines()]
        assert len(raw) == 64 and {x["uid"] for x in raw} == set(jobs)
        save(
            root / "quality-gate.json",
            dict(
                valid=True,
                quality_verified_sha256=sha(quality / "verified.json"),
                paired_sha256=sha(quality / "paired.jsonl"),
                frozen_policy_sha256=hashlib.sha256(bundle["frozen_file"].encode()).hexdigest(),
                score_threshold_applied=False,
            ),
        )
        save(root / "status.json", dict(stage="waiting_for_gpu_lease"))
        with Path(config["gpu_lock"]).open("a") as lease:
            while True:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(15)
                    continue
                if gpu_idle():
                    break
                fcntl.flock(lease, fcntl.LOCK_UN)
                time.sleep(15)
            save(root / "status.json", dict(stage="timing_the_frozen_dev64_bulk_pairs"))
            run_profile(
                config,
                dict(length=32768, small_kv_bytes=config.get("small_kv_bytes", 6 * 1024**3), mini_kv_bytes=6 * 1024**3),
                root,
            )
        profile = root / "profiles/32768"
        outcome = json.loads((profile / "outcome.json").read_text())
        pkg = root / "paired-panel.tar.gz"
        if not pkg.exists():
            with tarfile.open(pkg.with_suffix(".partial"), "w:gz") as tf:
                for file in [
                    root / "config.json",
                    root / "quality-gate.json",
                    profile / "intent.json",
                    profile / "outcome.json",
                    *sorted(profile.glob("*.log")),
                    *sorted(profile.glob("*-launch.json")),
                    *sorted((profile / "measurements").glob("*.json")),
                ]:
                    tf.add(file, arcname=file.relative_to(root))
            pkg.with_suffix(".partial").replace(pkg)
        dest = config["archive"].rstrip("/") + "/paired-panel.tar.gz"
        subprocess.run(["rclone", "copyto", "--immutable", str(pkg), dest], check=True)
        with subprocess.Popen(["rclone", "cat", dest], stdout=subprocess.PIPE) as proc:
            digest = hashlib.sha256()
            for chunk in iter(lambda: proc.stdout.read(2**20), b""):
                digest.update(chunk)
            assert proc.wait() == 0 and digest.hexdigest() == sha(pkg)
        receipt = dict(
            readback_verified=True,
            archive=dest,
            sha256=sha(pkg),
            bytes=pkg.stat().st_size,
            source_revision=config["source_revision"],
            summary_sha256=sha(profile / "measurements/summary.json")
            if (profile / "measurements/summary.json").exists()
            else None,
        )
        save(root / "verified.json", receipt)
        subprocess.run(
            [
                "rclone",
                "copyto",
                "--immutable",
                str(root / "verified.json"),
                config["archive"].rstrip("/") + "/verified.json",
            ],
            check=True,
        )
        ok = outcome["status"] == "complete" and outcome["summary"]["complete_pairs"] == 64
        save(
            root / "status.json",
            dict(stage="complete" if ok else "failed", r2=dest, sha256=sha(pkg), outcome=outcome["status"]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    arg = p.parse_args()
    main(json.loads(arg.config.read_text()))
