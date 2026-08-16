#!/usr/bin/env python3
"""Recompute the complete 30B rank sweep from retained metric histories."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
INITIAL_SWEEP = EXPERIMENT / "rank-sweep-r2-r8-r32"
RANKS = (2, 4, 8, 16, 32)
BASE_MODES = ("direct", "ridge")
EXPECTED_TRAIN_STEPS = {"direct": 40, "ridge": 80}


class ArtifactValidationError(ValueError):
    """Raised when retained experiment evidence is incomplete or inconsistent."""


def run_dir(base_mode: str, rank: int) -> Path:
    if rank == 8:
        return EXPERIMENT / f"{base_mode}-residual-r8"
    if rank in {2, 32}:
        return INITIAL_SWEEP / f"{base_mode}-residual-r{rank}"
    return HERE / f"{base_mode}-residual-r{rank}"


def read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ArtifactValidationError(
                f"{path}:{line_number}: invalid JSON: {exc.msg}"
            ) from exc
        if not isinstance(row, dict):
            raise ArtifactValidationError(
                f"{path}:{line_number}: expected a JSON object"
            )
        rows.append(row)
    return rows


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite_number(row: dict[str, object], key: str, context: str) -> float:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ArtifactValidationError(f"{context}: {key} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ArtifactValidationError(f"{context}: {key} must be finite")
    return result


def validate_metric_rows(
    rows: list[dict[str, object]], *, base_mode: str, rank: int, path: Path
) -> list[dict[str, object]]:
    """Validate a complete training/validation history and return validation rows."""

    expected_total = EXPECTED_TRAIN_STEPS[base_mode]
    expected_train_steps = list(range(1, expected_total + 1))
    expected_validation_steps = list(range(5, expected_total + 1, 5))
    train_steps: list[int] = []
    validation_steps: list[int] = []
    validation: list[dict[str, object]] = []

    for index, row in enumerate(rows, start=1):
        context = f"{path}:row {index}"
        split = row.get("split")
        if split not in {"train", "val"}:
            raise ArtifactValidationError(f"{context}: unsupported split {split!r}")
        if row.get("base_mode") != base_mode:
            raise ArtifactValidationError(
                f"{context}: base_mode does not match {base_mode!r} rank {rank}"
            )
        step = row.get("step")
        if isinstance(step, bool) or not isinstance(step, int):
            raise ArtifactValidationError(f"{context}: step must be an integer")
        kl32 = _finite_number(row, "kl32", context)
        top1 = _finite_number(row, "top1", context)
        if kl32 < 0:
            raise ArtifactValidationError(f"{context}: kl32 must be non-negative")
        if not 0 <= top1 <= 1:
            raise ArtifactValidationError(f"{context}: top1 must be in [0, 1]")
        if split == "train":
            train_steps.append(step)
        else:
            validation_steps.append(step)
            validation.append(row)

    if train_steps != expected_train_steps:
        raise ArtifactValidationError(
            f"{path}: incomplete or duplicate train steps for {base_mode} rank {rank}; "
            f"expected 1..{expected_total}, observed {train_steps}"
        )
    if validation_steps != expected_validation_steps:
        raise ArtifactValidationError(
            f"{path}: incomplete or duplicate validation steps for {base_mode} "
            f"rank {rank}; expected {expected_validation_steps}, "
            f"observed {validation_steps}"
        )
    return validation


def validate_progress(
    progress: dict[str, Any], *, base_mode: str, rank: int, path: Path
) -> None:
    expected_step = EXPECTED_TRAIN_STEPS[base_mode]
    summary = progress.get("summary")
    if progress.get("status") != "complete" or progress.get("step") != expected_step:
        raise ArtifactValidationError(
            f"{path}: expected complete step {expected_step}, got "
            f"status={progress.get('status')!r} step={progress.get('step')!r}"
        )
    if not isinstance(summary, dict):
        raise ArtifactValidationError(f"{path}: missing completion summary")
    if summary.get("base_mode") != base_mode or summary.get("rank") != rank:
        raise ArtifactValidationError(
            f"{path}: completion summary identity does not match {base_mode} rank {rank}"
        )


def validate_manifest(
    manifest: dict[str, Any],
    reference: dict[str, Any],
    *,
    base_mode: str,
    rank: int,
    path: Path,
) -> dict[str, bool]:
    if manifest.get("base_mode") != base_mode:
        raise ArtifactValidationError(
            f"{path}: manifest base_mode does not match {base_mode!r} rank {rank}"
        )
    train_matches = manifest.get("train") == reference.get("train")
    validation_matches = manifest.get("validation") == reference.get("validation")
    if not train_matches or not validation_matches:
        raise ArtifactValidationError(
            f"{path}: frozen train/validation samples drifted for {base_mode} rank {rank}"
        )
    if len(manifest["train"]) != 32 or len(manifest["validation"]) != 4:
        raise ArtifactValidationError(
            f"{path}: expected 32 train and 4 validation sample hashes"
        )
    return {
        "train_matches_rank8_reference": train_matches,
        "validation_matches_rank8_reference": validation_matches,
    }


def main(
    *,
    output_path: Path = HERE / "complete_summary.json",
    schema_version: str = "kv-transfer-30b-residual-rank-sweep/v2",
) -> None:
    reference_manifest = json.loads(
        (EXPERIMENT / "direct-residual-r8" / "sample_manifest.json").read_text()
    )
    rows: list[dict[str, object]] = []
    manifest_checks: list[dict[str, object]] = []

    for base_mode in BASE_MODES:
        for rank in RANKS:
            directory = run_dir(base_mode, rank)
            metrics_path = directory / "metrics.jsonl"
            validation = validate_metric_rows(
                read_jsonl(metrics_path),
                base_mode=base_mode,
                rank=rank,
                path=metrics_path,
            )
            progress_path = directory / "progress.json"
            progress = json.loads(progress_path.read_text())
            validate_progress(
                progress,
                base_mode=base_mode,
                rank=rank,
                path=progress_path,
            )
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
            identity_checks = validate_manifest(
                manifest,
                reference_manifest,
                base_mode=base_mode,
                rank=rank,
                path=manifest_path,
            )
            manifest_checks.append(
                {
                    "base_mode": base_mode,
                    "rank": rank,
                    "manifest_path": str(manifest_path.relative_to(EXPERIMENT)),
                    "manifest_sha256": sha256(manifest_path),
                    **identity_checks,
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
        "schema_version": schema_version,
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
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
