"""Freeze an exclusive training protocol after verified diversity captures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
ROOT = HERE.parents[3]
PREVIOUS = CAMPAIGN.parent / "long-context-curriculum-v1"


def bind(path: Path) -> dict[str, Any]:
    path = path.resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}


def build(output_name: str = "mps-v1") -> dict[str, Any]:
    if Path(output_name).name != output_name or output_name in ("", ".", ".."):
        raise ValueError("output name must be a single directory name")
    capture = json.loads((CAMPAIGN / "capture-protocol-v2.json").read_text())
    completed = CAMPAIGN / "capture-mps-v1/capture"
    manifest = json.loads((completed / "capture-manifest.json").read_text())
    review_path = CAMPAIGN / "independent-capture-completion-review-v1.json"
    review = json.loads(review_path.read_text())
    if (review.get("verdict") != "PASS_CAPTURE_EXECUTION"
            or review.get("captures") != 256 or review.get("quality_certified") is not False):
        raise ValueError("capture completion review is not accepted")
    done = json.loads((completed / "DONE.json").read_text())
    if done.get("captures") != 256 or done.get("manifest_sha256") != bind(completed / "capture-manifest.json")["sha256"]:
        raise ValueError("capture completion record differs from manifest")
    shards = manifest["captures"]
    if len(shards) != 256:
        raise ValueError("capture coverage is incomplete")
    max_raw = max(row["codec"]["raw"]["bytes"] for row in shards)
    if max_raw != 174575621:
        raise ValueError("verified maximum decoded spool changed")
    direct = {
        "runner": HERE / "run.py", "supervisor": HERE / "launch.py",
        "scorer": HERE / "score_development.py", "plan": CAMPAIGN / "PLAN.md",
        "data_preparer": CAMPAIGN / "prepare_data.py",
        "data_review": CAMPAIGN / "independent-data-review-v1.json",
        "train_cases": CAMPAIGN / "data-v1/train-cases.json",
        "dev_documents": CAMPAIGN / "data-v1/dev-documents.json",
        "dev_cases": CAMPAIGN / "data-v1/dev-cases.json",
        "data_manifest": CAMPAIGN / "data-v1/manifest.json",
        "capture_manifest": completed / "capture-manifest.json",
        "capture_done": completed / "DONE.json",
        "capture_completion_review": review_path,
        "capture_process_release": CAMPAIGN / "capture-process-release-v1.json",
        "capture_storage": CAMPAIGN / "capture_storage.py",
        "codec": PREVIOUS / "lossless-captures-v1/capture_codec.py",
        "curriculum_data": PREVIOUS / "training-v1/curriculum_data.py",
        "microbatch_training": PREVIOUS / "training-v1/microbatch_training_v2.py",
    }
    preparations = list(capture["preparation_files"])
    preparations.extend(bind(path) for path in (
        Path(__file__), HERE / "test_run.py", HERE / "test_score_development.py",
        HERE / "EXECUTION-CONTRACT.md", HERE / "independent-scorer-review-v1.json",
        CAMPAIGN / "capture-protocol-v2.json",
        CAMPAIGN / "capture-mps-v1/DONE.json",
        CAMPAIGN / "capture-mps-v1-supervisor-exit.json",
        CAMPAIGN / "capture_run.py", CAMPAIGN / "launch.py",
        PREVIOUS / "heldout-v1/run.py", PREVIOUS / "heldout-v1/score_heldout.py",
        PREVIOUS / "training-v1/train_runner_v2.py",
        PREVIOUS / "memory_probe.py",
    ))
    return {
        "schema": "cross-family-long-context-diversity-training/v1",
        "seed": 20261005, "development_only": True,
        "quality_certified": False, "route_qualification": False,
        "memory_fraction": 0.75, "child_timeout_seconds": 43200,
        "min_disk_free_bytes": 30 * 1024**3, "min_memory_free_percent": 70,
        "training": {"steps": 512, "epochs": 2, "questions_per_update": 8,
                     "eval_milestones": [0, 128, 256, 384, 512], "lr": 1e-5,
                     "eps": 1e-6, "weight_decay": 0.001, "mse_weight": 0.05,
                     "clip_norm": 1.0, "all_queries": True},
        "training_storage_budget": {
            "checkpoint_count": 4, "checkpoint_max_bytes": 335544320,
            "decoded_spool_max_bytes": max_raw, "journal_max_bytes": 268435456,
            "reserve_bytes": 32212254720, "concurrency_headroom_bytes": 1073741824,
            "phase_peak_bytes": 35071184901,
        },
        "output_root": str((HERE / output_name).relative_to(ROOT)),
        **{key: bind(path) for key, path in direct.items()},
        **{key: capture[key] for key in ("old_driver", "frozen_helper", "v8_checkpoint",
                                       "models", "implementation_files", "lock_path",
                                       "lock_device", "lock_inode")},
        "preparation_files": preparations,
        "conflict_process_patterns": capture["conflict_process_patterns"] + [
            "long-context-diversity-v1/training-v1/run.py --run",
            "long-context-diversity-v1/training-v1/run.py --child",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--output-name", default="mps-v1")
    args = parser.parse_args()
    protocol = build(args.output_name)
    output = args.output.resolve()
    with output.open("x") as stream:
        json.dump(protocol, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"protocol": bind(output)}))
