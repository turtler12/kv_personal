"""Refresh verified official answers and their three-arm figure without GPU work.

Only chunks carrying the runner's read-back receipt enter the collector. Remote
scratch tensors are excluded; actual answers, receipts and prompt IDs are kept.
"""

from __future__ import annotations

import argparse
import fcntl
import subprocess
import time
from pathlib import Path

from scripts.inkling_official_collect import collect
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_official_report import build


def refresh(config):
    roots = []
    for source in config["sources"]:
        local = Path(source["local"])
        local.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "rsync",
                "-az",
                "--exclude=*.pt",
                "--exclude=*.tmp",
                "--exclude=*.log",
                "--exclude=*.lock",
                "-e",
                "ssh -o BatchMode=yes",
                source["host"] + ":" + source["remote"].rstrip("/") + "/",
                str(local) + "/",
            ],
            check=True,
            timeout=180,
        )
        roots.append(local)
    output = Path(config["output"])
    previous = read(output / "summary.json")["actual_questions"] if (output / "summary.json").exists() else 0
    summary = collect(
        roots,
        config["suite"],
        config["index"],
        output,
        config["candidate_id"],
        config.get("aux_index"),
        config.get("attention_metadata"),
    )
    if summary["actual_questions"] < previous:
        raise ValueError("publisher source set lost previously verified answers")
    paired = output / "paired.jsonl"
    receipt = output / "publication-verified.json"
    fingerprint = sha(paired)
    summary_fingerprint = sha(output / "summary.json")
    renderer = sha(Path(__file__).with_name("inkling_official_report.py"))
    if (
        receipt.exists()
        and read(receipt)["paired_sha256"] == fingerprint
        and read(receipt).get("renderer_sha256") == renderer
        and read(receipt).get("summary_sha256") == summary_fingerprint
    ):
        return summary
    figure = Path(config["figure"])
    build(paired, figure, title=config["title"])
    remote = config["remote"].rstrip("/")
    for action in ("copy", "check"):
        subprocess.run(
            [
                "rclone",
                action,
                str(output),
                remote + "/answers",
                *(["--download", "--one-way"] if action == "check" else []),
            ],
            check=True,
            timeout=180,
        )
    for suffix in (".html", ".png", ".svg", ".json"):
        path = figure.with_suffix(suffix)
        subprocess.run(["rclone", "copyto", str(path), remote + "/figures/" + path.name], check=True, timeout=120)
    subprocess.run(
        [
            "rclone",
            "check",
            str(figure.parent),
            remote + "/figures",
            "--download",
            "--one-way",
            "--include",
            figure.stem + ".*",
        ],
        check=True,
        timeout=180,
    )
    save(
        receipt,
        dict(
            paired_sha256=fingerprint,
            summary_sha256=summary_fingerprint,
            actual_questions=summary["actual_questions"],
            remote=remote,
            readback_verified=True,
            utc=time.time(),
            figure_sha256=sha(figure),
            renderer_sha256=renderer,
        ),
    )
    subprocess.run(
        ["rclone", "copyto", str(receipt), remote + "/answers/" + receipt.name],
        check=True,
        timeout=120,
    )
    return summary


def run(config_path, once=False):
    config_path = Path(config_path)
    lock = config_path.with_suffix(".publisher.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read(config_path)
    while time.time() < config["deadline_epoch"]:
        try:
            result = refresh(config)
            save(
                config_path.with_suffix(".status.json"),
                dict(
                    stage="complete" if result["complete"] else "streaming",
                    actual_questions=result["actual_questions"],
                    config_sha256=sha(config_path),
                    utc=time.time(),
                ),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            save(
                config_path.with_suffix(".status.json"), dict(stage="transport_retry", error=repr(exc), utc=time.time())
            )
        if once or ("result" in locals() and result["complete"]):
            break
        time.sleep(min(60, max(0, config["deadline_epoch"] - time.time())))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    run(args.config, args.once)


if __name__ == "__main__":
    main()
