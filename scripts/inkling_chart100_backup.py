"""Keep completed chart100 scores and their provenance in verified private R2 storage."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--remote", required=True)
    parser.add_argument("--expected", type=int, required=True)
    parser.add_argument("--rclone", default="rclone")
    args = parser.parse_args()
    if args.expected < 1:
        parser.error("--expected must be positive")
    filters = [
        "--include",
        "scored/**",
        "--include",
        "audit.json",
        "--include",
        "prepared.json",
        "--include",
        "native-plan.json",
        "--include",
        "options.json",
        "--include",
        "*/plan.json",
        "--include",
        "*/mapping.json",
        "--include",
        "status.json",
    ]
    while True:
        done = 0
        for summary in sorted(args.root.glob("*/scored/summary.json")):
            root = summary.parent.parent
            if not json.loads(summary.read_text())["complete"]:
                continue
            pin = hashlib.sha256(summary.read_bytes()).hexdigest()
            receipt = root / "verified-backup.json"
            if receipt.exists() and json.loads(receipt.read_text()).get("summary_sha256") == pin:
                done += 1
                continue
            remote = args.remote.rstrip("/") + "/" + root.name
            try:
                subprocess.run([args.rclone, "copy", str(root), remote, *filters], check=True)
                subprocess.run(
                    [args.rclone, "check", str(root), remote, *filters, "--download", "--one-way"], check=True
                )
                value = dict(
                    complete=True,
                    remote=remote,
                    summary_sha256=pin,
                    verified_at=time.time(),
                    scope="Scores, all answers and execution receipts, frozen inputs and mapping provenance",
                )
                temporary = receipt.with_suffix(".tmp")
                temporary.write_text(json.dumps(value, indent=2) + "\n")
                os.replace(temporary, receipt)
                subprocess.run([args.rclone, "copyto", str(receipt), remote + "/verified-backup.json"], check=True)
                done += 1
                print(root.name, "verified", flush=True)
            except subprocess.CalledProcessError as error:
                print(root.name, repr(error), flush=True)
        if done >= args.expected:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
