"""Summarize and gate the overnight Ultravox transfer experiments.

This utility reads only development-selection artifacts. It never opens the
prospective VoiceBench final data. A candidate is promoted only when its saved
artifact is complete and satisfies the frozen selection threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SELECTION_COUNT = 64
RIDGE_70B_TO_8B_CORRECT = 56
RIDGE_8B_TO_1B_CORRECT = 22


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def stable_rows(rows: object) -> bool:
    if not isinstance(rows, list) or len(rows) != SELECTION_COUNT:
        return False
    return all(
        isinstance(row, dict)
        and row.get("residual_predicted") in {"A", "B", "C", "D"}
        and isinstance(row.get("residual_output"), str)
        and bool(row["residual_output"].strip())
        for row in rows
    )


def summarize_70b_to_8b(run_root: Path) -> dict[str, Any]:
    candidates = []
    for path in sorted(run_root.glob("70b-8b-*/validation.json")):
        payload = load_json(path)
        count = int(payload.get("count", 0))
        correct = int(payload.get("residual_correct", -1))
        residual_kl = payload.get("mean_residual_source_teacher_kl")
        ridge_kl = payload.get("mean_ridge_source_teacher_kl")
        stable = stable_rows(payload.get("rows"))
        beats_ridge = count == SELECTION_COUNT and correct > RIDGE_70B_TO_8B_CORRECT
        tie_with_lower_kl = (
            count == SELECTION_COUNT
            and correct == RIDGE_70B_TO_8B_CORRECT
            and isinstance(residual_kl, (int, float))
            and isinstance(ridge_kl, (int, float))
            and residual_kl < ridge_kl
        )
        candidates.append(
            {
                "name": path.parent.name,
                "path": str(path),
                "sha256": sha256(path),
                "correct": correct,
                "accuracy": correct / count if count else None,
                "stable": stable,
                "mean_residual_source_teacher_kl": residual_kl,
                "mean_ridge_source_teacher_kl": ridge_kl,
                "promotable": stable and (beats_ridge or tie_with_lower_kl),
            }
        )
    promotable = [candidate for candidate in candidates if candidate["promotable"]]
    winner = max(
        promotable,
        key=lambda item: (
            item["correct"],
            -float(item["mean_residual_source_teacher_kl"] or float("inf")),
        ),
        default=None,
    )
    return {
        "baseline_correct": RIDGE_70B_TO_8B_CORRECT,
        "expected_candidates": 2,
        "complete_candidates": len(candidates),
        "candidates": candidates,
        "winner": winner,
    }


def summarize_8b_to_1b(run_root: Path) -> dict[str, Any]:
    candidates = []
    for path in sorted(run_root.glob("8b-1b-residual-*/summary.json")):
        payload = load_json(path)
        accuracy = float(payload.get("best_validation_actual_greedy_accuracy", -1.0))
        correct = round(accuracy * SELECTION_COUNT)
        best_epoch = int(payload.get("best_epoch", -1))
        validation_path = path.parent / f"validation-epoch-{best_epoch:03d}.json"
        validation = load_json(validation_path) if validation_path.is_file() else {}
        rows = validation.get("results")
        stable = (
            validation.get("count") == SELECTION_COUNT
            and isinstance(rows, list)
            and len(rows) == SELECTION_COUNT
            and all(
                row.get("predicted") in {"A", "B", "C", "D"}
                and isinstance(row.get("output"), str)
                and bool(row["output"].strip())
                for row in rows
            )
        )
        candidates.append(
            {
                "name": path.parent.name,
                "path": str(path),
                "sha256": sha256(path),
                "best_epoch": best_epoch,
                "correct": correct,
                "accuracy": accuracy,
                "choice_cross_entropy": payload.get(
                    "best_validation_choice_cross_entropy"
                ),
                "stable": stable,
                "promotable": stable and correct > RIDGE_8B_TO_1B_CORRECT,
            }
        )
    promotable = [candidate for candidate in candidates if candidate["promotable"]]
    winner = max(
        promotable,
        key=lambda item: (
            item["correct"],
            -float(item["choice_cross_entropy"] or float("inf")),
        ),
        default=None,
    )
    return {
        "baseline_correct": RIDGE_8B_TO_1B_CORRECT,
        "expected_candidates": 2,
        "complete_candidates": len(candidates),
        "candidates": candidates,
        "winner": winner,
    }


def summarize(run_root: Path) -> dict[str, Any]:
    large = summarize_70b_to_8b(run_root)
    small = summarize_8b_to_1b(run_root)
    return {
        "schema_version": "ultravox-audio-overnight-selection/v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_only": True,
        "prospective_final_opened": False,
        "run_root": str(run_root),
        "70b_to_8b": large,
        "8b_to_1b": small,
        "waves_complete": (
            large["complete_candidates"] == large["expected_candidates"]
            and small["complete_candidates"] == small["expected_candidates"]
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = summarize(args.run_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
