#!/usr/bin/env python3
"""Summarize the validated Qwen mapper adaptation experiment artifacts."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(path: Path) -> list[dict]:
    lines = [json.loads(line) for line in path.read_text().splitlines() if line]
    return [row for row in lines if "header" not in row]


def arm_summary(path: Path) -> dict:
    data = rows(path)
    correct = sum(bool(row.get("correct")) for row in data)
    n = len(data)
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else None,
        "pred_counts": dict(Counter(str(row.get("pred")) for row in data)),
        "finish_counts": dict(Counter(str(row.get("finish")) for row in data)),
        "mean_prompt_tokens": sum(int(row.get("prompt_tokens", 0)) for row in data) / n if n else None,
        "mean_generation_tokens": sum(int(row.get("gen_tokens", 0)) for row in data) / n if n else None,
    }


def paired_summary(base_path: Path, candidate_path: Path) -> dict:
    base = {str(row["id"]): bool(row.get("correct")) for row in rows(base_path)}
    candidate = {str(row["id"]): bool(row.get("correct")) for row in rows(candidate_path)}
    common = sorted(set(base) & set(candidate))
    wins = sum(candidate[i] and not base[i] for i in common)
    losses = sum(base[i] and not candidate[i] for i in common)
    return {"n": len(common), "wins": wins, "losses": losses, "ties": len(common) - wins - losses}


def main() -> None:
    out = {
        "selection_validation": {
            "native_target": arm_summary(ROOT / "artifacts/native/results.jsonl"),
            "general_mapper": arm_summary(ROOT / "artifacts/general/results.jsonl"),
            "warmstart_mapper": arm_summary(ROOT / "artifacts/warm/results.jsonl"),
        }
    }
    lora = json.loads((ROOT / "artifacts/lora/metrics.json").read_text())
    warm = json.loads((ROOT / "artifacts/warm/record.json").read_text())
    general = json.loads((ROOT / "artifacts/general/record.json").read_text())
    out["lora_training"] = lora
    out["general_map"] = {
        "run_key": general["run_key"],
        "digest": general["digest"],
        "stage1": general["stage1"],
    }
    out["warmstart_fit"] = {
        "run_key": warm["run_key"],
        "digest": warm["digest"],
        "stage1": warm["stage1"],
        "stage2": warm["stage2"],
    }
    if (ROOT / "artifacts/scratch/results.jsonl").exists():
        out["selection_validation"]["scratch_mapper"] = arm_summary(ROOT / "artifacts/scratch/results.jsonl")
        scratch = json.loads((ROOT / "artifacts/scratch/record.json").read_text())
        out["scratch_fit"] = {
            "run_key": scratch["run_key"],
            "digest": scratch["digest"],
            "stage1": scratch["stage1"],
            "stage2": scratch["stage2"],
        }
    test_root = ROOT / "artifacts/test"
    test_paths = {name: test_root / name / "results.jsonl" for name in ("native", "general", "warm", "scratch")}
    if all(path.exists() for path in test_paths.values()):
        out["independent_test"] = {name: arm_summary(path) for name, path in test_paths.items()}
        out["independent_test"]["warm_vs_general"] = paired_summary(test_paths["general"], test_paths["warm"])
        out["independent_test"]["scratch_vs_general"] = paired_summary(test_paths["general"], test_paths["scratch"])
    (ROOT / "SUMMARY.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
