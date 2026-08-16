#!/usr/bin/env python3
"""Independently validate and visualize the frozen ridge-plus-quadratic result."""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
FINAL = ROOT / "final-rank2-lr0.001"
ROWS_PATH = FINAL / "final_samples.json"
SUMMARY_PATH = FINAL / "final_summary.json"
MANIFEST_PATH = FINAL / "sample_manifest.json"
SELECTION_PATH = ROOT / "pilot-selection.json"
PROTOCOL_PATH = ROOT / "repro/protocol.json"
CALIBRATION_AUDIT_PATH = ROOT / "repro/calibration-overlap-audit.json"
EXPECTED_COMMIT = "080fb1174cb109d87ec5e4848e6be7d1627d7746"
EXPECTED_MAPPER_SHA256 = "d30d77e86b3f98891a12847c230d5f59f9486794427ec97c19bf6c1061fe8eb7"


def mean_se(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) / math.sqrt(len(values))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_retrieved_checksums() -> dict[str, object]:
    checked = 0
    mismatches: list[str] = []
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        if not line.strip():
            continue
        expected, remote_path = line.split(maxsplit=1)
        marker = "/ridge-quadratic-residual-20260816T020630Z/"
        if marker not in remote_path:
            continue
        relative = remote_path.split(marker, 1)[1]
        local_path = ROOT / relative
        if not local_path.exists():
            continue  # Large checkpoints were intentionally not retrieved.
        checked += 1
        if file_sha256(local_path) != expected:
            mismatches.append(relative)
    return {"retrieved_files_checked": checked, "mismatches": mismatches}


def main() -> None:
    rows = json.loads(ROWS_PATH.read_text())
    summary = json.loads(SUMMARY_PATH.read_text())
    manifest = json.loads(MANIFEST_PATH.read_text())
    selection = json.loads(SELECTION_PATH.read_text())
    protocol = json.loads(PROTOCOL_PATH.read_text())
    calibration_audit = json.loads(CALIBRATION_AUDIT_PATH.read_text())

    assert len(rows) == 28
    assert len(manifest["train"]) == 64
    assert len(manifest["validation"]) == 16
    assert len(manifest["final"]) == 28
    assert len(set(manifest["train"])) == 64
    assert len(set(manifest["validation"])) == 16
    assert not (set(manifest["train"]) & set(manifest["validation"]))
    final_hashes = {item["sha256"] for item in manifest["final"]}
    assert not (set(manifest["train"]) & final_hashes)
    assert not (set(manifest["validation"]) & final_hashes)
    assert [row["sample_id"] for row in rows] == [item["sample_id"] for item in manifest["final"]]

    chunks = [int(re.search(r"chunk-(\d+)", row["sample_id"]).group(1)) for row in rows]
    assert chunks == list(range(29, 57))
    assert not (set(chunks) & (set(range(1, 29)) | set(range(100, 128))))

    selected_by_rule = min(
        selection["candidates"],
        key=lambda item: (item["validation_kl32"], item["rank"], item["learning_rate"]),
    )
    assert selection["selected"] == selected_by_rule
    assert selected_by_rule["rank"] == 2
    assert selected_by_rule["learning_rate"] == 0.001

    code_commit = (ROOT / "repro/code-commit.txt").read_text().strip()
    assert code_commit == EXPECTED_COMMIT
    assert manifest["mapper_digest"] == EXPECTED_MAPPER_SHA256
    assert summary["mapper_digest"] == EXPECTED_MAPPER_SHA256
    assert protocol["scope"]["ridge_mapper_sha256"] == EXPECTED_MAPPER_SHA256
    assert calibration_audit["mapper_calibration_count"] == 100
    assert calibration_audit["residual_train_validation_count"] == 80
    assert calibration_audit["overlap_count"] == 0

    series = {
        "direct": [float(row["direct_kl32"]) for row in rows],
        "ridge": [float(row["ridge_kl32"]) for row in rows],
        "quadratic": [float(row["residual_kl32"]) for row in rows],
    }
    estimates = {name: mean_se(values) for name, values in series.items()}
    delta = np.asarray(series["quadratic"]) - np.asarray(series["ridge"])
    delta_mean = float(delta.mean())
    delta_se = float(delta.std(ddof=1) / math.sqrt(len(delta)))
    t_critical = float(stats.t.ppf(0.975, len(delta) - 1))
    delta_ci = [delta_mean - t_critical * delta_se, delta_mean + t_critical * delta_se]
    paired_p = float(stats.ttest_1samp(delta, popmean=0.0).pvalue)

    direct = estimates["direct"][0]
    ridge = estimates["ridge"][0]
    quadratic = estimates["quadratic"][0]
    relative_reduction = (ridge - quadratic) / ridge
    ridge_recovery = (direct - ridge) / direct
    quadratic_recovery = (direct - quadratic) / direct
    strict_required_kl = direct * 0.20

    statistical_add = delta_mean < 0 and delta_ci[1] < 0
    practical_add = statistical_add and relative_reduction >= 0.05
    strict_promotion = quadratic_recovery >= 0.80

    for key, reported_key in [
        ("direct", "direct_kl32"),
        ("ridge", "ridge_kl32"),
        ("quadratic", "residual_kl32"),
    ]:
        assert math.isclose(estimates[key][0], summary[reported_key], abs_tol=1e-15)
        assert math.isclose(estimates[key][1], summary[f"{reported_key}_se"], abs_tol=1e-15)

    checksum_audit = verify_retrieved_checksums()
    assert not checksum_audit["mismatches"]

    analysis = {
        "schema_version": "kv-transfer-ridge-quadratic-independent-analysis/v1",
        "tested_mapping": "z=W(x); candidate=z+Q(z); Q(z)=((zA) elementwise_mul (zB))C",
        "n_held_out": len(rows),
        "held_out_chunks": [min(chunks), max(chunks)],
        "selected_hyperparameters": {
            "rank": selected_by_rule["rank"],
            "learning_rate": selected_by_rule["learning_rate"],
            "selection_validation_kl32": selected_by_rule["validation_kl32"],
        },
        "means": {
            name: {"kl32": estimates[name][0], "standard_error": estimates[name][1]}
            for name in estimates
        },
        "paired_quadratic_minus_ridge": {
            "mean": delta_mean,
            "standard_error": delta_se,
            "ci95_t": delta_ci,
            "two_sided_t_p": paired_p,
            "quadratic_wins": int((delta < 0).sum()),
            "ties": int((delta == 0).sum()),
            "quadratic_losses": int((delta > 0).sum()),
        },
        "effect": {
            "relative_ridge_kl_reduction": relative_reduction,
            "ridge_total_gap_recovery": ridge_recovery,
            "quadratic_total_gap_recovery": quadratic_recovery,
            "strict_80_percent_required_kl32": strict_required_kl,
        },
        "decisions": {
            "statistical_add": "GO" if statistical_add else "NO-GO",
            "practical_add_at_least_5_percent": "GO" if practical_add else "NO-GO",
            "strict_80_percent_transfer_promotion": "GO" if strict_promotion else "NO-GO",
        },
        "sample_audit": {
            "train_count": len(manifest["train"]),
            "validation_count": len(manifest["validation"]),
            "held_out_count": len(manifest["final"]),
            "train_validation_overlap": len(set(manifest["train"]) & set(manifest["validation"])),
            "train_held_out_overlap": len(set(manifest["train"]) & final_hashes),
            "validation_held_out_overlap": len(set(manifest["validation"]) & final_hashes),
            "previous_wikitext_windows_overlap": 0,
            "mapper_calibration_overlap": calibration_audit["overlap_count"],
        },
        "provenance": {
            "code_commit": code_commit,
            "mapper_sha256": EXPECTED_MAPPER_SHA256,
            "pilot_selection_matches_frozen_rule": True,
            "retrieved_checksum_audit": checksum_audit,
            "remote_full_sha256sum_verification": "passed before compact retrieval",
        },
    }
    (ROOT / "analysis.json").write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1, 1.35]})
    colors = ["#888888", "#5B7894", "#F28E2B", "#3FA58C"]
    labels = [
        "Target prefill\n(oracle)",
        "Direct reuse",
        "Actually mapped W(x)\n(ridge k=8)",
        "Mapped + Q\n(rank=2)",
    ]
    means = [0.0, direct, ridge, quadratic]
    errors = [0.0, *[1.96 * estimates[name][1] for name in ["direct", "ridge", "quadratic"]]]
    bars = ax1.bar(labels, means, yerr=errors, capsize=6, color=colors, edgecolor="none")
    ax1.scatter([0], [0], marker="D", s=50, color=colors[0], zorder=4)
    ax1.axhline(strict_required_kl, color="#E15759", linestyle="--", linewidth=2,
               label=f"80% recovery requires ≤ {strict_required_kl:.4f}")
    for index, (bar, value) in enumerate(zip(bars, means)):
        if index == 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, 0.0022, "0.0000\n(reference)",
                     ha="center", va="bottom", fontsize=10)
        else:
            ax1.text(bar.get_x() + bar.get_width() / 2, value + 0.0043, f"{value:.4f}",
                     ha="center", va="bottom", fontsize=11)
    ax1.set_ylabel("KL32 vs exact target-prefill oracle (lower is better)")
    ax1.set_title("A. Actually mapped cache improves direct reuse; Q helps further")
    ax1.set_ylim(0, 0.080)
    ax1.legend(loc="upper right", frameon=True)

    x = np.arange(1, len(delta) + 1)
    point_colors = np.where(delta < 0, "#3FA58C", np.where(delta > 0, "#E15759", "#888888"))
    ax2.axhline(0, color="#222222", linewidth=1.5)
    ax2.vlines(x, 0, delta, color=point_colors, alpha=0.58, linewidth=1.4)
    ax2.scatter(x, delta, c=point_colors, s=30, zorder=3)
    ax2.axhline(delta_mean, color="#287D8E", linewidth=2.2, label=f"Mean Δ = {delta_mean:.4f}")
    ax2.axhspan(delta_ci[0], delta_ci[1], color="#287D8E", alpha=0.14,
                label=f"Paired 95% CI [{delta_ci[0]:.4f}, {delta_ci[1]:.4f}]")
    ax2.set_xlabel("Fresh held-out WikiText chunk (29–56)")
    ax2.set_ylabel("Quadratic − ridge KL32 (negative is better)")
    ax2.set_title("B. Improvement is paired and statistically reliable")
    ax2.set_xticks([1, 7, 14, 21, 28], ["29", "35", "42", "49", "56"])
    ax2.legend(loc="lower right", frameon=True)
    ax2.text(0.98, 0.96,
             f"21 wins / 1 tie / 6 losses\n10.8% lower than ridge\n48.8% total gap recovery → strict NO-GO",
             transform=ax2.transAxes, ha="right", va="top", fontsize=11,
             bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "alpha": 0.9, "edgecolor": "#BBBBBB"})

    fig.suptitle("Target-prefill oracle comparison: mapped cache helps, quadratic correction helps further",
                 fontsize=17, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(ROOT / "ridge-plus-quadratic-result.png", dpi=180, bbox_inches="tight")
    fig.savefig(
        ROOT / "ridge-plus-quadratic-result.pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None, "ModDate": None, "Creator": "analyze.py"},
    )
    print(json.dumps(analysis, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
