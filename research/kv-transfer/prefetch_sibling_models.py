#!/usr/bin/env python3
"""Prefetch the frozen Qwen3 sibling checkpoints before local-only H100 runs."""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

from huggingface_hub import snapshot_download

CHECKPOINTS = (
    ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
    ("Qwen/Qwen3-4B-Thinking-2507", "768f209d9ea81521153ed38c47d515654e938aea"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="optional JSON evidence path")
    args = parser.parse_args()

    snapshots = []
    for model_id, revision in CHECKPOINTS:
        print(f"prefetching {model_id}@{revision}", flush=True)
        path = snapshot_download(repo_id=model_id, revision=revision)
        snapshots.append({"model_id": model_id, "revision": revision, "snapshot_path": path})

    payload = {
        "completed_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "snapshots": snapshots,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
