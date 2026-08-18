from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _validation_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("split") == "val" and row.get("kl32") is not None:
            rows.append(row)
    return rows


def select_screen(root: Path, *, count: int = 6) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for arm_path in sorted((root / "screen").glob("*/arm.json")):
        arm_dir = arm_path.parent
        if not (arm_dir / "COMPLETE").is_file():
            continue
        arm = _read_json(arm_path)
        rows = _validation_rows(arm_dir / "metrics.jsonl")
        if not rows:
            continue
        best = min(
            rows,
            key=lambda row: (
                float(row["kl32"]),
                -float(row.get("top1", 0.0)),
                int(row["step"]),
            ),
        )
        candidates.append(
            {
                **arm,
                "selected_step": int(best["step"]),
                "validation_kl32": float(best["kl32"]),
                "validation_top1": float(best["top1"]),
                "arm_dir": str(arm_dir),
            }
        )
    if len(candidates) != 20:
        raise ValueError(
            f"expected 20 complete screen candidates, found {len(candidates)}"
        )
    candidates.sort(
        key=lambda row: (
            row["validation_kl32"],
            -row["validation_top1"],
            row["rank"],
            row["selected_step"],
            row["arm_id"],
        )
    )
    selected = candidates[:count]
    selected_modes = {row["base_mode"] for row in selected}
    for required_mode in ("direct", "ridge"):
        if required_mode not in selected_modes:
            replacement = next(
                row for row in candidates if row["base_mode"] == required_mode
            )
            selected[-1] = replacement
            selected.sort(key=lambda row: candidates.index(row))
            selected_modes = {row["base_mode"] for row in selected}
    payload = {
        "schema_version": "minitron-llama-screen-selection/v1",
        "selection_rule": (
            "lowest validation KL32 across saved checkpoints; retain at least one "
            "direct-base and one ridge-base candidate; tie-break by higher top1, "
            "lower rank, earlier checkpoint, then arm id"
        ),
        "selected": selected,
        "candidates": candidates,
    }
    (root / "screen-selection.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def select_validation(root: Path, *, count: int = 2) -> dict[str, Any]:
    screen_selection = _read_json(root / "screen-selection.json")
    eligible = {row["arm_id"] for row in screen_selection["selected"]}
    rows: list[dict[str, Any]] = []
    for path in sorted(
        (root / "validation").glob("*-step-*/validation_scale_sweep.json")
    ):
        arm_id, step_text = path.parent.name.rsplit("-step-", 1)
        if arm_id not in eligible:
            continue
        arm = _read_json(root / "screen" / arm_id / "arm.json")
        for summary in json.loads(path.read_text(encoding="utf-8")):
            alpha = float(summary["residual_scale"])
            if alpha <= 0.0:
                continue
            rows.append(
                {
                    **arm,
                    "selected_step": int(step_text),
                    "residual_scale": alpha,
                    "validation_kl32": float(summary["validation_kl32"]),
                    "validation_kl32_se": float(summary.get("validation_kl32_se", 0.0)),
                    "validation_top1": float(summary["validation_top1"]),
                    "validation_base_kl32": float(summary["validation_ridge_kl32"]),
                    "scale_sweep": str(path),
                }
            )
    if not rows:
        raise ValueError("no positive-alpha validation candidates found")
    rows.sort(
        key=lambda row: (
            row["validation_kl32"],
            -row["validation_top1"],
            row["rank"],
            row["selected_step"],
            row["residual_scale"],
            row["arm_id"],
        )
    )
    selected: list[dict[str, Any]] = []
    seen_arms: set[str] = set()
    for row in rows:
        if row["arm_id"] in seen_arms:
            continue
        selected.append(row)
        seen_arms.add(row["arm_id"])
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(
            f"expected {count} distinct validated arms, found {len(selected)}"
        )
    payload = {
        "schema_version": "minitron-llama-validation-selection/v1",
        "selection_rule": (
            "lowest validation KL32 over positive alpha, checkpoint, and screened arm; "
            "advance two distinct configurations"
        ),
        "selected": selected,
        "candidates": rows,
    }
    (root / "validation-selection.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def select_confirmation_steps(root: Path, *, per_arm: int = 2) -> dict[str, Any]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    arm_metadata: dict[str, dict[str, Any]] = {}
    for arm_path in sorted((root / "confirmation").glob("*/arm.json")):
        run_dir = arm_path.parent
        if not (run_dir / "COMPLETE").is_file():
            continue
        arm = _read_json(arm_path)
        arm_id = str(arm["arm_id"])
        arm_metadata[arm_id] = arm
        for row in _validation_rows(run_dir / "metrics.jsonl"):
            groups[(arm_id, int(row["step"]))].append(
                {
                    "seed": int(arm["seed"]),
                    "kl32": float(row["kl32"]),
                    "top1": float(row["top1"]),
                    "run_id": run_dir.name,
                }
            )
    aggregates: list[dict[str, Any]] = []
    for (arm_id, step), rows in groups.items():
        if len({row["seed"] for row in rows}) != 3:
            continue
        aggregates.append(
            {
                **arm_metadata[arm_id],
                "step": step,
                "seed_count": 3,
                "mean_validation_kl32": statistics.fmean(row["kl32"] for row in rows),
                "mean_validation_top1": statistics.fmean(row["top1"] for row in rows),
                "per_seed": sorted(rows, key=lambda row: row["seed"]),
            }
        )
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in aggregates:
        by_arm[str(row["arm_id"])].append(row)
    if len(by_arm) != 2:
        raise ValueError(f"expected two confirmed arms, found {len(by_arm)}")
    selected: list[dict[str, Any]] = []
    for arm_id, rows in sorted(by_arm.items()):
        rows.sort(
            key=lambda row: (
                row["mean_validation_kl32"],
                -row["mean_validation_top1"],
                row["step"],
            )
        )
        if len(rows) < per_arm:
            raise ValueError(
                f"arm {arm_id} has only {len(rows)} common checkpoint steps"
            )
        selected.extend(rows[:per_arm])
    payload = {
        "schema_version": "minitron-llama-confirmation-step-selection/v1",
        "selection_rule": "two lowest mean validation KL32 checkpoint steps per arm across all three fixed seeds",
        "selected": selected,
        "candidates": sorted(
            aggregates,
            key=lambda row: (row["arm_id"], row["mean_validation_kl32"], row["step"]),
        ),
    }
    (root / "confirmation-step-selection.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def select_confirmation(root: Path) -> dict[str, Any]:
    groups: dict[tuple[str, int, float], list[dict[str, Any]]] = defaultdict(list)
    arm_metadata: dict[str, dict[str, Any]] = {}
    for path in sorted(
        (root / "confirmation-validation").glob("*-step-*/validation_scale_sweep.json")
    ):
        run_id, step_text = path.parent.name.rsplit("-step-", 1)
        arm = _read_json(root / "confirmation" / run_id / "arm.json")
        arm_id = str(arm["arm_id"])
        arm_metadata[arm_id] = arm
        for row in json.loads(path.read_text(encoding="utf-8")):
            alpha = float(row["residual_scale"])
            if alpha <= 0.0:
                continue
            groups[(arm_id, int(step_text), alpha)].append(
                {
                    "seed": int(arm["seed"]),
                    "validation_kl32": float(row["validation_kl32"]),
                    "validation_top1": float(row["validation_top1"]),
                    "validation_base_kl32": float(row["validation_ridge_kl32"]),
                    "scale_sweep": str(path),
                }
            )
    candidates: list[dict[str, Any]] = []
    for (arm_id, step, alpha), rows in groups.items():
        if len({row["seed"] for row in rows}) != 3:
            continue
        candidates.append(
            {
                **arm_metadata[arm_id],
                "selected_step": step,
                "residual_scale": alpha,
                "seed_count": 3,
                "mean_validation_kl32": statistics.fmean(
                    row["validation_kl32"] for row in rows
                ),
                "mean_validation_top1": statistics.fmean(
                    row["validation_top1"] for row in rows
                ),
                "mean_validation_base_kl32": statistics.fmean(
                    row["validation_base_kl32"] for row in rows
                ),
                "per_seed": sorted(rows, key=lambda row: row["seed"]),
            }
        )
    if not candidates:
        raise ValueError(
            "no complete three-seed positive-alpha confirmation cells found"
        )
    candidates.sort(
        key=lambda row: (
            row["mean_validation_kl32"],
            -row["mean_validation_top1"],
            row["rank"],
            row["selected_step"],
            row["residual_scale"],
            row["arm_id"],
        )
    )
    payload = {
        "schema_version": "minitron-llama-confirmation-selection/v1",
        "selection_rule": "lowest mean validation KL32 across three fixed seeds; positive alpha only",
        "selected": candidates[0],
        "candidates": candidates,
    }
    (root / "confirmation-selection.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "phase",
        choices=("screen", "validation", "confirmation-steps", "confirmation"),
    )
    args = parser.parse_args()
    if args.phase == "screen":
        payload = select_screen(args.root)
    elif args.phase == "validation":
        payload = select_validation(args.root)
    elif args.phase == "confirmation-steps":
        payload = select_confirmation_steps(args.root)
    else:
        payload = select_confirmation(args.root)
    print(json.dumps(payload["selected"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
