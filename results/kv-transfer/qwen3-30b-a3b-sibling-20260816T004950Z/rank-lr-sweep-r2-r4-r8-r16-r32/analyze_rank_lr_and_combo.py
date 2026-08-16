#!/usr/bin/env python3
"""Recompute the complete 30B rank/LR sweep and best-NN ridge result."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
SPARSE = EXPERIMENT / "rank-sweep-r2-r8-r32"
MIDDLE = HERE / "middle-ranks"
LR3E4 = HERE / "lr3e-4"
COMBO = HERE / "best-nn-ridge"
RANKS = (2, 4, 8, 16, 32)
LRS = (0.0003, 0.001)
T_CRITICAL_DF27_95 = 2.0518305164802833


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def direct_run(rank: int, lr: float) -> Path:
    if lr == 0.0003:
        return LR3E4 / f"direct-residual-r{rank}-lr3e-4"
    if rank in {2, 32}:
        return SPARSE / f"direct-residual-r{rank}"
    if rank in {4, 16}:
        return MIDDLE / f"direct-residual-r{rank}"
    return EXPERIMENT / "direct-residual-r8"


def ridge_run(rank: int) -> Path:
    if rank in {2, 32}:
        return SPARSE / f"ridge-residual-r{rank}"
    if rank in {4, 16}:
        return MIDDLE / f"ridge-residual-r{rank}"
    return EXPERIMENT / "ridge-residual-r8"


def best_validation(path: Path) -> dict[str, object]:
    values = [row for row in read_jsonl(path / "metrics.jsonl") if row["split"] == "val"]
    best = min(values, key=lambda row: (float(row["kl32"]), int(row["step"])))
    return {
        "validation_kl32": float(best["kl32"]),
        "step": int(best["step"]),
        "validation_top1": float(best["top1"]),
        "validation_evaluations": len(values),
    }


def mean_se(values: list[float]) -> tuple[float, float]:
    return statistics.fmean(values), statistics.stdev(values) / math.sqrt(len(values))


def paired(candidate: list[float], reference: list[float]) -> dict[str, object]:
    deltas = [left - right for left, right in zip(candidate, reference, strict=True)]
    mean, se = mean_se(deltas)
    return {
        "mean_candidate_minus_reference": mean,
        "standard_error": se,
        "ci95": [mean - T_CRITICAL_DF27_95 * se, mean + T_CRITICAL_DF27_95 * se],
        "candidate_wins": sum(left < right for left, right in zip(candidate, reference, strict=True)),
        "ties": sum(left == right for left, right in zip(candidate, reference, strict=True)),
        "candidate_losses": sum(left > right for left, right in zip(candidate, reference, strict=True)),
    }


def main() -> None:
    reference_manifest: tuple[list[str], list[str]] | None = None
    candidates: list[dict[str, object]] = []
    manifest_checks: list[dict[str, object]] = []
    for lr in LRS:
        for rank in RANKS:
            path = direct_run(rank, lr)
            manifest = json.loads((path / "sample_manifest.json").read_text())
            signature = (manifest["train"], manifest["validation"])
            if reference_manifest is None:
                reference_manifest = signature
            manifest_checks.append(
                {
                    "rank": rank,
                    "learning_rate": lr,
                    "matches_reference": signature == reference_manifest,
                    "manifest_sha256": sha256(path / "sample_manifest.json"),
                }
            )
            candidates.append(
                {
                    "rank": rank,
                    "learning_rate": lr,
                    "path": str(path.relative_to(EXPERIMENT)),
                    **best_validation(path),
                }
            )
    candidates.sort(
        key=lambda row: (
            float(row["validation_kl32"]),
            int(row["rank"]),
            float(row["learning_rate"]),
            int(row["step"]),
        )
    )
    selected = candidates[0]

    ridge_validation = []
    for rank in RANKS:
        path = ridge_run(rank)
        ridge_validation.append(
            {"rank": rank, "path": str(path.relative_to(EXPERIMENT)), **best_validation(path)}
        )
    ridge_validation.sort(key=lambda row: (float(row["validation_kl32"]), int(row["rank"])))

    selected_file = json.loads((COMBO / "selected_nn.json").read_text())
    combo_selection = json.loads((COMBO / "combo_selection.json").read_text())
    assert selected_file["selected"]["rank"] == selected["rank"]
    assert selected_file["selected"]["lr"] == selected["learning_rate"]
    assert selected_file["selected"]["validation_kl32"] == selected["validation_kl32"]

    final_dir = COMBO / "final-ridge-combo"
    final_rows = json.loads((final_dir / "final_samples.json").read_text())
    evaluator_summary = json.loads((final_dir / "final_summary.json").read_text())
    assert len(final_rows) == 28
    assert len({row["sample_id"] for row in final_rows}) == 28
    recomputed: dict[str, float] = {}
    for variant in ("direct", "ridge", "residual"):
        kl = [float(row[f"{variant}_kl32"]) for row in final_rows]
        top1 = [float(row[f"{variant}_top1"]) for row in final_rows]
        mean, se = mean_se(kl)
        recomputed[f"{variant}_kl32"] = mean
        recomputed[f"{variant}_kl32_se"] = se
        recomputed[f"{variant}_top1"] = statistics.fmean(top1)
        assert mean == evaluator_summary[f"{variant}_kl32"]
        assert abs(se - evaluator_summary[f"{variant}_kl32_se"]) < 1e-18
        assert recomputed[f"{variant}_top1"] == evaluator_summary[f"{variant}_top1"]

    original_rows = read_jsonl(EXPERIMENT / "sequential-final" / "final_rows.jsonl")
    assert [row["sample_id"] for row in final_rows] == [row["sample_id"] for row in original_rows]
    new_residual = [float(row["residual_kl32"]) for row in final_rows]
    static_ridge = [float(row["ridge_kl32"]) for row in final_rows]
    old_rank8_residual = [float(row["ridge_nn_kl32"]) for row in original_rows]

    payload = {
        "schema_version": "kv-transfer-30b-rank-lr-ridge-combo/v1",
        "rank_lr_selection_rule": "lowest frozen four-sample validation KL32; ties by lower rank, lower LR, earlier step",
        "ranks": list(RANKS),
        "learning_rates": list(LRS),
        "selected_direct_nn": selected,
        "direct_rank_lr_candidates": candidates,
        "ridge_original_schedule_by_rank": ridge_validation,
        "all_train_validation_manifests_match": all(row["matches_reference"] for row in manifest_checks),
        "manifest_checks": manifest_checks,
        "ridge_combo_validation_selection": combo_selection,
        "ridge_combo_final_recomputed": recomputed,
        "ridge_combo_vs_static_ridge": paired(new_residual, static_ridge),
        "ridge_combo_vs_original_rank8_ridge_nn": paired(new_residual, old_rank8_residual),
        "final_sample_ids_match_original_28_sample_evaluation": True,
        "final_summary_sha256": sha256(final_dir / "final_summary.json"),
        "final_samples_sha256": sha256(final_dir / "final_samples.json"),
        "postprocessing_note": "Scientific outputs completed before an optional plotting failure caused by an evaluation-only output with no metrics.jsonl. The regression fix is included, and the retained remote artifact was subsequently finalized successfully with complete progress metadata and plots; scientific metrics were unchanged.",
    }
    (HERE / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
