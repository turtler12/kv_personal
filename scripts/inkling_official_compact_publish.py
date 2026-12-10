"""Publish only read-back-verified compact answers from a declared benchmark panel."""

from __future__ import annotations

import argparse
import fcntl
import subprocess
import time
from pathlib import Path

from scripts.inkling_official_compact_collect import collect
from scripts.inkling_official_compact_report import build
from scripts.inkling_official_inventory import read, save, sha


def refresh(config):
    source = config["source"]
    local = Path(source["local"])
    local.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-az", "--exclude=*.pt", "--exclude=*.tmp", "--exclude=*.log", "--exclude=*.lock",
         "-e", "ssh -o BatchMode=yes", source["host"] + ":" + source["remote"].rstrip("/") + "/",
         str(local) + "/"],
        check=True, timeout=180,
    )
    output = Path(config["output"])
    prior = read(output / "summary.json")["actual_questions"] if (output / "summary.json").exists() else 0
    result = collect([local], config["membership"], config["native"], output,
                     config["candidate_id"], config["requested_tasks"])
    if result["actual_questions"] < prior:
        raise ValueError("compact publication lost verified answers")
    if not result["actual_questions"]:
        return result
    paired = output / "paired.jsonl"
    receipt = output / "publication-verified.json"
    fingerprint = dict(paired_sha256=sha(paired), summary_sha256=sha(output / "summary.json"),
                       renderer_sha256=sha(Path(__file__).with_name("inkling_official_compact_report.py")),
                       plotter_sha256=sha(Path(__file__).with_name("inkling_official_report.py")))
    if receipt.exists() and all(read(receipt).get(k) == v for k, v in fingerprint.items()):
        return result
    figure = Path(config["figure"])
    build(paired, figure)
    remote = config["remote"].rstrip("/")
    for action in ("copy", "check"):
        subprocess.run(["rclone", action, str(output), remote + "/answers", "--exclude=*.tar.gz",
                        *(["--download", "--one-way"] if action == "check" else [])], check=True, timeout=180)
    figures = sorted(p for p in figure.parent.glob(figure.name + "*") if p.suffix in (".html", ".json", ".png", ".svg"))
    for path in figures:
        subprocess.run(["rclone", "copyto", str(path), remote + "/figures/" + path.name], check=True, timeout=120)
    subprocess.run(["rclone", "check", str(figure.parent), remote + "/figures", "--download", "--one-way",
                    "--include", figure.name + "*"], check=True, timeout=180)
    save(receipt, dict(**fingerprint, actual_questions=result["actual_questions"],
                       requested_questions=result["requested_questions"], remote=remote, readback_verified=True,
                       utc=time.time(), figures={p.name: sha(p) for p in figures}))
    subprocess.run(["rclone", "copyto", str(receipt), remote + "/answers/" + receipt.name], check=True, timeout=120)
    return result


def run(path, once=False):
    path = Path(path)
    with path.with_suffix(".publisher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = read(path)
        while time.time() < config["deadline_epoch"]:
            result = None
            try:
                result = refresh(config)
                save(path.with_suffix(".status.json"), dict(utc=time.time(), actual_questions=result["actual_questions"],
                     stage="complete" if result["complete"] else "streaming", config_sha256=sha(path)))
            except (OSError, subprocess.SubprocessError) as exc:
                save(path.with_suffix(".status.json"), dict(utc=time.time(), stage="transport_retry", error=repr(exc)))
            if once or (result and result["complete"]):
                return
            time.sleep(min(60, max(0, config["deadline_epoch"] - time.time())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    run(args.config, args.once)
