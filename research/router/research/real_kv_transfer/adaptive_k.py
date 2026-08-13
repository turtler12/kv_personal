"""Select a source-layer count independently for each target layer.

The selector consumes the per-sample, per-target-layer attention cosines written
by the fit stage.  It uses an early tuning partition to select k and reports the
result on a disjoint confirmation partition.  The smallest k within one standard
error of the best tuning mean is selected to avoid paying for unsupported extra
source layers.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, stdev
from typing import Any


def analyze_adaptive_k(
    selection_details: dict[str, Any], *, tune_samples: int | None = None
) -> dict[str, Any]:
    """Return per-target k choices with a disjoint confirmation evaluation."""

    candidates = sorted(selection_details["candidates"], key=lambda item: int(item["k"]))
    if not candidates:
        raise ValueError("selection details contain no candidates")
    ks = [int(candidate["k"]) for candidate in candidates]
    if len(ks) != len(set(ks)):
        raise ValueError("candidate k values must be unique")
    sample_count = len(candidates[0]["samples"])
    if sample_count < 2:
        raise ValueError("adaptive-k analysis requires at least two held-out samples")
    if any(len(candidate["samples"]) != sample_count for candidate in candidates):
        raise ValueError("all candidates must contain the same held-out samples")
    layer_count = len(candidates[0]["samples"][0]["per_layer_attention_output_cosine"])
    if layer_count == 0:
        raise ValueError("per-layer attention diagnostics are empty")
    _validate_alignment(candidates, layer_count)

    tune_count = tune_samples if tune_samples is not None else sample_count // 2
    if tune_count <= 0 or tune_count >= sample_count:
        raise ValueError("tune_samples must leave non-empty tuning and confirmation partitions")

    target_layers: list[dict[str, Any]] = []
    selected_ks: list[int] = []
    confirmation_regrets: list[float] = []
    for target_layer in range(layer_count):
        candidate_rows: list[dict[str, Any]] = []
        for candidate in candidates:
            values = [
                float(sample["per_layer_attention_output_cosine"][target_layer])
                for sample in candidate["samples"]
            ]
            tune_values = values[:tune_count]
            confirmation_values = values[tune_count:]
            candidate_rows.append(
                {
                    "k": int(candidate["k"]),
                    "tuning_mean_attention_cosine": fmean(tune_values),
                    "tuning_standard_error": _standard_error(tune_values),
                    "confirmation_mean_attention_cosine": fmean(confirmation_values),
                }
            )
        best_tuning = max(
            candidate_rows,
            key=lambda row: (row["tuning_mean_attention_cosine"], -row["k"]),
        )
        threshold = (
            best_tuning["tuning_mean_attention_cosine"] - best_tuning["tuning_standard_error"]
        )
        eligible = [
            row for row in candidate_rows if row["tuning_mean_attention_cosine"] >= threshold
        ]
        selected = min(eligible, key=lambda row: row["k"])
        best_confirmation = max(
            candidate_rows,
            key=lambda row: (row["confirmation_mean_attention_cosine"], -row["k"]),
        )
        regret = (
            best_confirmation["confirmation_mean_attention_cosine"]
            - selected["confirmation_mean_attention_cosine"]
        )
        selected_ks.append(int(selected["k"]))
        confirmation_regrets.append(float(regret))
        target_layers.append(
            {
                "target_layer": target_layer,
                "selected_k": int(selected["k"]),
                "tuning_best_k": int(best_tuning["k"]),
                "one_standard_error_threshold": float(threshold),
                "confirmation_best_k": int(best_confirmation["k"]),
                "confirmation_selected_cosine": float(
                    selected["confirmation_mean_attention_cosine"]
                ),
                "confirmation_oracle_cosine": float(
                    best_confirmation["confirmation_mean_attention_cosine"]
                ),
                "confirmation_regret": float(regret),
                "candidates": candidate_rows,
            }
        )

    frequencies = {str(k): selected_ks.count(k) for k in ks}
    return {
        "schema_version": "kv-transfer-adaptive-k-ablation/v1",
        "metric": "per-target-layer attention-output cosine",
        "selection_rule": (
            "On the tuning partition, choose the smallest k whose mean is within one "
            "standard error of the candidate with the highest mean."
        ),
        "candidate_ks": ks,
        "held_out_samples": sample_count,
        "tuning_samples": tune_count,
        "confirmation_samples": sample_count - tune_count,
        "selected_k_by_target_layer": selected_ks,
        "selected_k_frequency": frequencies,
        "mean_selected_k": fmean(selected_ks),
        "mean_confirmation_regret": fmean(confirmation_regrets),
        "max_confirmation_regret": max(confirmation_regrets),
        "target_layers": target_layers,
    }


def write_markdown_report(result: dict[str, Any], path: Path) -> None:
    """Write a compact human-readable layer-by-layer result table."""

    lines = [
        "# Held-out per-target adaptive-k ablation",
        "",
        f"- Candidate k: `{result['candidate_ks']}`",
        f"- Tuning samples: **{result['tuning_samples']}**",
        f"- Disjoint confirmation samples: **{result['confirmation_samples']}**",
        f"- Mean selected k: **{result['mean_selected_k']:.3f}**",
        f"- Selection frequency: `{result['selected_k_frequency']}`",
        f"- Mean confirmation regret: **{result['mean_confirmation_regret']:.6f}** cosine",
        "",
        "| Target layer | Selected k | Tune-best k | Confirm-best k | Confirm cosine | Regret |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["target_layers"]:
        lines.append(
            f"| {row['target_layer']} | {row['selected_k']} | {row['tuning_best_k']} | "
            f"{row['confirmation_best_k']} | {row['confirmation_selected_cosine']:.6f} | "
            f"{row['confirmation_regret']:.6f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _validate_alignment(candidates: list[dict[str, Any]], layer_count: int) -> None:
    reference = candidates[0]["samples"]
    reference_ids = [
        (sample.get("sample_index"), sample.get("exact_id"), sample.get("token_hash"))
        for sample in reference
    ]
    for candidate in candidates:
        ids = [
            (sample.get("sample_index"), sample.get("exact_id"), sample.get("token_hash"))
            for sample in candidate["samples"]
        ]
        if ids != reference_ids:
            raise ValueError("candidate held-out samples are not aligned")
        if any(
            len(sample["per_layer_attention_output_cosine"]) != layer_count
            for sample in candidate["samples"]
        ):
            raise ValueError("candidate layer counts are not aligned")


def _standard_error(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return stdev(values) / math.sqrt(len(values))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection_details", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--tune-samples", type=int)
    args = parser.parse_args()
    details = json.loads(args.selection_details.read_text(encoding="utf-8"))
    result = analyze_adaptive_k(details, tune_samples=args.tune_samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown is not None:
        write_markdown_report(result, args.markdown)


if __name__ == "__main__":
    main()
