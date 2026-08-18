#!/usr/bin/env python3
"""Acceptance verifier for the complete 30B ridge plus residual campaign."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED_ARMS = {
    f"r{rank}-lr{lr}" for rank in (8, 12, 16) for lr in ("3e-5", "1e-4", "3e-4")
} | {"r12-lr1e-4-no-kv"}


def load(path: Path):
    return json.loads(path.read_text())


def check(condition: bool, name: str, detail: object) -> dict:
    if not condition:
        raise AssertionError(f"{name}: {detail}")
    return {"name": name, "status": "pass", "detail": detail}


def mean(rows: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows)


def main() -> None:
    checks: list[dict] = []
    grid_dir = ROOT / "grid"
    arms = {path.name for path in grid_dir.iterdir() if path.is_dir()}
    checks.append(check(arms == EXPECTED_ARMS, "all_grid_arms_present", sorted(arms)))

    manifest_hashes = set()
    for name in sorted(EXPECTED_ARMS):
        run = grid_dir / name
        progress = load(run / "progress.json")
        checks.append(check(progress["status"] == "complete", f"{name}_complete", progress["status"]))
        metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line]
        val_steps = [int(row["step"]) for row in metrics if row.get("split") == "val"]
        checks.append(check(val_steps == [40, 80, 120], f"{name}_matched_validation_steps", val_steps))
        manifest_hashes.add(hashlib.sha256((run / "sample_manifest.json").read_bytes()).hexdigest())
    checks.append(check(len(manifest_hashes) == 1, "grid_uses_identical_frozen_split", next(iter(manifest_hashes))))

    selection = load(ROOT / "selection.json")
    candidates = selection["candidates"]
    selected = selection["selected"]
    minimum = min(float(row["validation_kl32"]) for row in candidates)
    checks.append(check(abs(float(selected["validation_kl32"]) - minimum) < 1e-15, "selection_is_validation_minimum", minimum))
    checks.append(check(selected["name"] == "new-r8-lr3e-4-raw", "selected_expected_trajectory", selected["name"]))
    checks.append(check(bool(selection["selected_passes_paired_95_gate"]), "selected_passes_validation_paired_gate", selected["paired_ci95_upper"]))

    protocol = load(ROOT / "conservative-scale-followup" / "protocol.json")
    checks.append(check(protocol["fresh_acceptance_offsets"] == [56, 84], "fresh_offsets_predeclared", protocol["fresh_acceptance_offsets"]))
    checks.append(check(float(protocol["residual_scale"]) == 0.5, "conservative_scale_frozen", protocol["residual_scale"]))

    final_dirs = {
        0: ROOT / "conservative-scale-followup" / "development-offset0",
        28: ROOT / "conservative-scale-followup" / "development-offset28",
        56: ROOT / "conservative-scale-followup" / "acceptance-offset56",
        84: ROOT / "conservative-scale-followup" / "acceptance-offset84",
    }
    final_hashes: dict[int, set[str]] = {}
    train_val = None
    final_deltas = {}
    for offset, directory in final_dirs.items():
        progress = load(directory / "progress.json")
        checks.append(check(progress["status"] == "complete", f"offset{offset}_complete", progress["status"]))
        samples = load(directory / "final_samples.json")
        summary = load(directory / "final_summary.json")
        checks.append(check(len(samples) == 28, f"offset{offset}_sample_count", len(samples)))
        ridge = mean(samples, "ridge_kl32")
        residual = mean(samples, "residual_kl32")
        checks.append(check(abs(ridge - float(summary["ridge_kl32"])) < 1e-15, f"offset{offset}_ridge_recomputed", ridge))
        checks.append(check(abs(residual - float(summary["residual_kl32"])) < 1e-15, f"offset{offset}_residual_recomputed", residual))
        final_deltas[offset] = residual - ridge
        manifest = load(directory / "sample_manifest.json")
        current_train_val = set(manifest["train"]) | set(manifest["validation"])
        train_val = current_train_val if train_val is None else train_val
        checks.append(check(current_train_val == train_val, f"offset{offset}_same_train_validation", len(current_train_val)))
        final_hashes[offset] = {
            entry["sha256"] if isinstance(entry, dict) else entry
            for entry in manifest["final"]
        }
        checks.append(check(not (final_hashes[offset] & train_val), f"offset{offset}_disjoint_from_train_validation", 0))

    offsets = sorted(final_hashes)
    overlaps = {
        f"{a}-{b}": len(final_hashes[a] & final_hashes[b])
        for i, a in enumerate(offsets)
        for b in offsets[i + 1 :]
    }
    checks.append(check(all(value == 0 for value in overlaps.values()), "all_final_offsets_pairwise_disjoint", overlaps))

    fresh_pooled_delta = (final_deltas[56] + final_deltas[84]) / 2
    checks.append(check(fresh_pooled_delta < 0, "fresh_pooled_mean_improves", fresh_pooled_delta))
    checks.append(check(not (final_deltas[56] < 0 and final_deltas[84] < 0), "predeclared_both_offset_gate_fails", final_deltas))

    graph = ROOT / "results-graphs.png"
    checks.append(check(graph.is_file() and graph.stat().st_size > 100_000, "summary_graph_present", graph.stat().st_size))
    checks.append(check((ROOT / "RESULTS.md").is_file(), "human_report_present", "RESULTS.md"))
    checks.append(check((ROOT / "SHA256SUMS").is_file(), "integrity_manifest_present", "SHA256SUMS"))

    report = {
        "status": "pass",
        "checks_passed": len(checks),
        "requirements": {
            "complete_rank_lr_campaign": "pass",
            "validation_only_selection": "pass",
            "packaged_final_evaluation": "pass",
            "split_and_offset_disjointness": "pass",
            "fresh_acceptance_evidence": "pass",
            "residual_must_improve_both_fresh_offsets": "fail",
            "artifacts_and_graphs_saved": "pass",
        },
        "observed_outcome": {
            "best_validation_kl32": selected["validation_kl32"],
            "best_rank": selected["rank"],
            "best_step": selected["step"],
            "fresh_offset_deltas": {str(k): v for k, v in final_deltas.items() if k in (56, 84)},
            "fresh_pooled_delta": fresh_pooled_delta,
            "production_recommendation": "static ridge",
        },
        "checks": checks,
    }
    (ROOT / "verification-report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
