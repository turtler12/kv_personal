#!/usr/bin/env python3
"""Recompute the complete 30B rank sweep from retained metric histories."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
INITIAL_SWEEP = EXPERIMENT / "rank-sweep-r2-r8-r32"
RANKS = (2, 4, 8, 16, 32)
BASE_MODES = ("direct", "ridge")


def run_dir(base_mode: str, rank: int) -> Path:
    if rank == 8:
        return EXPERIMENT / f"{base_mode}-residual-r8"
    if rank in {2, 32}:
        return INITIAL_SWEEP / f"{base_mode}-residual-r{rank}"
    return HERE / f"{base_mode}-residual-r{rank}"


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    reference_manifest = json.loads(
        (EXPERIMENT / "direct-residual-r8" / "sample_manifest.json").read_text()
    )
    rows: list[dict[str, object]] = []
    manifest_checks: list[dict[str, object]] = []

    for base_mode in BASE_MODES:
        for rank in RANKS:
            directory = run_dir(base_mode, rank)
            metrics_path = directory / "metrics.jsonl"
            validation = [
                row for row in read_jsonl(metrics_path) if row["split"] == "val"
            ]
            best = min(
                validation,
                key=lambda row: (float(row["kl32"]), int(row["step"])),
            )
            rows.append(
                {
                    "base_mode": base_mode,
                    "rank": rank,
                    "best_validation_kl32": float(best["kl32"]),
                    "best_step": int(best["step"]),
                    "validation_top1": float(best["top1"]),
                    "validation_evaluations": len(validation),
                    "metrics_path": str(metrics_path.relative_to(EXPERIMENT)),
                    "metrics_sha256": sha256(metrics_path),
                }
            )

            manifest_path = directory / "sample_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest_checks.append(
                {
                    "base_mode": base_mode,
                    "rank": rank,
                    "manifest_path": str(manifest_path.relative_to(EXPERIMENT)),
                    "manifest_sha256": sha256(manifest_path),
                    "train_matches_rank8_reference": (
                        manifest["train"] == reference_manifest["train"]
                    ),
                    "validation_matches_rank8_reference": (
                        manifest["validation"] == reference_manifest["validation"]
                    ),
                }
            )

    rows.sort(
        key=lambda row: (
            float(row["best_validation_kl32"]),
            int(row["rank"]),
            str(row["base_mode"]),
        )
    )
    best = rows[0]
    rank8_direct = next(
        row for row in rows if row["base_mode"] == "direct" and row["rank"] == 8
    )
    payload = {
        "schema_version": "kv-transfer-30b-residual-rank-sweep/v2",
        "selection_rule": (
            "Lowest frozen four-sample validation KL32 across checkpoints saved "
            "every five steps; exact ties choose the earlier step."
        ),
        "ranks": list(RANKS),
        "base_modes": list(BASE_MODES),
        "best": best,
        "relative_improvement_vs_direct_rank8_percent": 100.0
        * (
            float(rank8_direct["best_validation_kl32"])
            - float(best["best_validation_kl32"])
        )
        / float(rank8_direct["best_validation_kl32"]),
        "results_sorted_by_validation_kl32": rows,
        "sample_manifest_checks": manifest_checks,
    }
    (HERE / "complete_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
