#!/usr/bin/env python3
"""Generate source and command provenance for the 4B confirmation bundle."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
PATHS = {
    "benchmark_source": REPO / "research/router/research/real_kv_transfer/qwen3_speculative_greedy_benchmark.py",
    "quality_source": REPO / "research/router/research/real_kv_transfer/qwen3_8b_to_32b_fp8_mc_quality.py",
    "nll_scorer": REPO / "results/kv-transfer-speculative-20260830/high-tps-b1/score_continuations.py",
    "config": REPO / "configs/kv-transfer/qwen3-4b-to-32b.yaml",
    "prompt_file": REPO / "results/kv-transfer-speculative-20260830/high-tps-b2/prompts/4b-confirmation-8k-prompts.txt",
    "prompt_manifest": REPO / "results/kv-transfer-speculative-20260830/high-tps-b2/prompts/4b-confirmation-manifest.json",
    "repeated_runner": REPO / "results/kv-transfer-speculative-20260830/high-tps-b2/run_4b_repeated_confirmation.sh",
    "quality_runner": REPO / "results/kv-transfer-speculative-20260830/high-tps-b2/run_4b_quality.sh",
    "repeated_run": HERE / "4b-three-arm-r3.json",
    "repeated_nll": HERE / "4b-three-arm-r3-target-nll.json",
    "task_quality": HERE / "4b-mc-quality-128.json",
}


def digest(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    return {
        "path": str(path.relative_to(REPO)),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def main() -> None:
    for path in PATHS.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    repeated = json.loads(PATHS["repeated_run"].read_text())
    quality = json.loads(PATHS["task_quality"].read_text())
    output = {
        "schema_version": "kv-transfer-4b-confirmation-provenance/v1",
        "result_generation": {
            "repeated_benchmark_code_revision": repeated["code_revision"],
            "quality_interface_commit": "4b3ad23",
            "first_package_commit": "520b088",
            "repeated_command": "results/kv-transfer-speculative-20260830/high-tps-b2/run_4b_repeated_confirmation.sh",
            "task_quality_command": "results/kv-transfer-speculative-20260830/high-tps-b2/run_4b_quality.sh",
            "fixed_arm_order": repeated["arms"],
            "warmups": repeated["warmups"],
            "repetitions": repeated["repetitions"],
        },
        "hardware": repeated["environment"],
        "models": {
            "draft": repeated["draft_model"],
            "target": repeated["target_model"],
            "task_quality_arm_semantics": quality["arm_semantics"],
        },
        "files": {name: digest(path) for name, path in PATHS.items()},
        "notes": [
            "The NLL and task-quality raw schemas predate native command/source-hash fields; this sidecar binds them to the retained source and exact runners.",
            "The quality CLI retains legacy 8B/FP8 arm keys for schema compatibility; arm_semantics records the actual configured 4B/BF16 models.",
            "HellaSwag and PIQA predictions maximize unnormalized full-choice log likelihood and are not canonical length-normalized acc_norm scores.",
        ],
    }
    path = HERE / "provenance.json"
    path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(path)


if __name__ == "__main__":
    main()
