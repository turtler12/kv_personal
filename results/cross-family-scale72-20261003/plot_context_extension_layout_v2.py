"""Render context-extension figures only from independent canonical validation."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "remote-evidence"
CAMPAIGN = EVIDENCE / "context-extension-v1"
AUDIT = CAMPAIGN / "independent-context-extension-validation.json"
VALIDATOR = HERE / "validate_context_extension_v1.py"
VALIDATOR_SHA256: str | None = 'beb23eace4a3bf0730d9aeab1a8313e39240f9b6e9b13396e0daec97296c4084'
CANONICAL_AUDIT_SHA256: str | None = 'c67986965acd053dc6749fd98811393107a5a3ce10b50114d8726243265f5ed5'
CHECKPOINT = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
STEM = "context-extension-v1-layout-v2"
LENGTHS = (8192, 16384, 32768)
ARMS = ("native", "dense", "sparse")
LABELS = {"native": "Native Qwen", "dense": "Dense transfer", "sparse": "Sparse transfer"}
COLORS = {"native": "#1f4e79", "dense": "#d97706", "sparse": "#16803c"}
MARKERS = {"native": "s", "dense": "^", "sparse": "o"}
LINES = {"native": "--", "dense": ":", "sparse": "-"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load() -> tuple[dict[str, Any], str]:
    if (
        not isinstance(VALIDATOR_SHA256, str)
        or len(VALIDATOR_SHA256) != 64
        or not isinstance(CANONICAL_AUDIT_SHA256, str)
        or len(CANONICAL_AUDIT_SHA256) != 64
    ):
        raise ValueError("context-extension canonical validator/audit pins are unresolved")
    if sha(VALIDATOR) != VALIDATOR_SHA256 or sha(AUDIT) != CANONICAL_AUDIT_SHA256:
        raise ValueError("context-extension canonical validator or audit changed")
    canonical_hash = sha(AUDIT)
    audit = json.loads(AUDIT.read_bytes())
    gates = audit.get("quality_gates")
    if (
        audit.get("schema_version") != "independent-scale72-context-extension-validation/v1"
        or audit.get("validation_passed") is not True
        or audit.get("protocol_valid") is not True
        or audit.get("raw_rows") != 2880
        or audit.get("cases") != 192
        or audit.get("unique_base_ids") != 64
        or audit.get("checkpoint_sha256") != CHECKPOINT
        or audit.get("private_cases_read_locally") is not False
        or not isinstance(gates, dict)
        or len(gates) != 60
        or any(type(value) is not bool for value in gates.values())
        or audit.get("quality_acceptance_passed") is not all(gates.values())
        or audit.get("raw_rows_sha256") != sha(CAMPAIGN / "measured/rows.jsonl")
        or audit.get("summary_sha256") != sha(CAMPAIGN / "measured/summary.json")
        or audit.get("generation_audit_sha256")
        != sha(CAMPAIGN / "prepare/generation-audit.json")
        or audit.get("measured_done_sha256") != sha(CAMPAIGN / "measured/DONE.json")
    ):
        raise ValueError("context-extension canonical evidence differs")
    spec = importlib.util.spec_from_file_location("context_extension_plot_validator", VALIDATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import context-extension validator")
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    if validator.audit(EVIDENCE) != audit:
        raise ValueError("context-extension canonical validation does not reproduce")
    buckets = audit.get("metrics", {}).get("per_bucket", {})
    if set(buckets) != {str(length) for length in LENGTHS}:
        raise ValueError("context-extension figure length coverage differs")
    for bucket in buckets.values():
        prefix = bucket.get("actual_target_prefix_tokens")
        if (
            not isinstance(prefix, dict)
            or type(prefix.get("min")) is not int
            or type(prefix.get("max")) is not int
            or not 0 < prefix["min"] <= prefix["max"]
        ):
            raise ValueError("context-extension actual prefix range differs")
        for arm in ARMS:
            item = bucket.get("arms", {}).get(arm, {})
            if (
                type(item.get("correct")) is not int
                or not 0 <= item["correct"] <= 64
                or item.get("unique_case_count") != 64
                or item.get("timing_observation_count") != 192
                or item.get("accuracy") != item["correct"] / 64
                or not math.isfinite(item.get("median_total_first_logit_ms", math.nan))
                or item["median_total_first_logit_ms"] <= 0
            ):
                raise ValueError("context-extension figure quality/timing geometry differs")
        paired = bucket.get("paired", {}).get("sparse_vs_native", {})
        if (
            paired.get("pair_count") != 192
            or not math.isfinite(paired.get("median_percent_saved", math.nan))
        ):
            raise ValueError("context-extension paired timing differs")
    if sha(AUDIT) != canonical_hash or sha(VALIDATOR) != VALIDATOR_SHA256:
        raise ValueError("context-extension evidence changed during validation")
    return audit, canonical_hash


def data_bundle(audit: dict[str, Any], canonical_hash: str) -> dict[str, Any]:
    return {
        "schema_version": "scale72-context-extension-figure-data/v1",
        "canonical_validation_sha256": canonical_hash,
        "validator_sha256": VALIDATOR_SHA256,
        "checkpoint_sha256": CHECKPOINT,
        "total_token_budgets": list(LENGTHS),
        "trained_total_token_budgets": [8192],
        "extrapolated_total_token_budgets": [16384, 32768],
        "shared_measured_bases": 64,
        "cases": 192,
        "raw_rows": 2880,
        "quality_acceptance_passed": audit["quality_acceptance_passed"],
        "quality_gates": audit["quality_gates"],
        "metrics": audit["metrics"],
        "scope": audit["scope"],
        "measurement_policy": {
            "fresh_source_prefill": True,
            "cold_metadata": True,
            "latency_endpoint": "first answer logit",
            "model_loading_excluded": True,
            "full_answer_decode_excluded": True,
            "native_receiver_h100s": 3,
            "transfer_total_h100s": 4,
        },
    }


def figures(audit: dict[str, Any]) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 15,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
    })
    buckets = audit["metrics"]["per_bucket"]
    failed = sum(not value for value in audit["quality_gates"].values())
    status = "passed all 60 quality gates" if failed == 0 else f"failed {failed}/60 quality gates"
    prefix_ranges = ", ".join(
        f"{length // 1024}K {buckets[str(length)]['actual_target_prefix_tokens']['min']}–"
        f"{buckets[str(length)]['actual_target_prefix_tokens']['max']}"
        for length in LENGTHS
    )
    outputs: list[Path] = []
    for kind in ("quality", "latency"):
        figure, axis = plt.subplots(figsize=(9.4, 7.2))
        figure.subplots_adjust(left=.11, right=.97, top=.79, bottom=.36)
        axis.axvspan(11585, 46341, color="#f4f0e6", alpha=.55, zorder=0)
        axis.text(22500, .98, "untrained context extrapolation", transform=axis.get_xaxis_transform(),
                  ha="center", va="top", fontsize=9, color="#6b5f47")
        for arm in ARMS:
            values = [
                100 * buckets[str(length)]["arms"][arm]["accuracy"]
                if kind == "quality"
                else buckets[str(length)]["arms"][arm]["median_total_first_logit_ms"]
                for length in LENGTHS
            ]
            axis.plot(
                LENGTHS,
                values,
                marker=MARKERS[arm],
                linestyle=LINES[arm],
                markerfacecolor="white",
                markersize=7,
                linewidth=1.7,
                color=COLORS[arm],
                label=LABELS[arm],
            )
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#d9dee3", linewidth=.6)
        axis.set_axisbelow(True)
        axis.set_xscale("log", base=2)
        axis.set_xticks(LENGTHS, ["8K", "16K", "32K"])
        axis.set_xlim(7000, 38000)
        axis.set_xlabel("Nominal total token budget (target prefix + suffix + up to 8 generated tokens)")
        if kind == "quality":
            axis.set_ylabel("Exact-answer accuracy (%)")
            minimum = min(
                100 * buckets[str(length)]["arms"][arm]["accuracy"]
                for length in LENGTHS for arm in ARMS
            )
            axis.set_ylim(min(85, max(0, 5 * math.floor((minimum - 5) / 5))), 102)
            for length in LENGTHS:
                item = buckets[str(length)]["arms"]["sparse"]
                axis.annotate(
                    f"{item['correct']}/64",
                    (length, 100 * item["accuracy"]),
                    xytext=(0, -17),
                    textcoords="offset points",
                    ha="center",
                    fontsize=10,
                    color=COLORS["sparse"],
                )
            axis.legend(loc="lower left", frameon=False, ncol=2)
            subtitle = f"Frozen selected update 512; {status}"
        else:
            axis.set_ylabel("Median time to first answer logit (ms)")
            axis.set_ylim(bottom=0)
            axis.legend(loc="upper left", frameon=False)
            savings = [
                buckets[str(length)]["paired"]["sparse_vs_native"]["median_percent_saved"]
                for length in LENGTHS
            ]
            subtitle = "Paired median sparse-vs-native savings, 8K→32K: " + ", ".join(
                f"{value:.1f}%" for value in savings)
        figure.suptitle(
            f"Llama 3.1 8B → Qwen2.5 72B: context-extension {kind}",
            x=.11,
            ha="left",
            y=.95,
        )
        figure.text(.11, .87, subtitle, fontsize=11)
        figure.text(
            .11,
            .055,
            "Synthetic eight-record recall: 64 fresh bases shared across 8K/16K/32K; one fixed question/base; 192 cases.\n"
            "The mapper was trained through 8K only; 16K and 32K are frozen-checkpoint extrapolations, not trained lengths.\n"
            f"Actual target-prefix token ranges (min–max): {prefix_ranges}.\n"
            "Total budgets include suffix and reserved decode positions; tokenization is independently verified.\n"
            "Fresh source prefill + translated-cache construction + cold metadata through first answer logit.\n"
            "Native: 3 H100s. Transfer: 4 H100s; identical receiver placement. Three paired repeats/case.\n"
            "Model loading and full-answer decoding excluded. Descriptive medians; no equal-GPU throughput claim.\n"
            f"Exact terminal EOS is retained in the new rows. No general-language claim; {status}.",
            fontsize=8.7,
        )
        for extension in ("png", "pdf"):
            path = HERE / f"{STEM}-{kind}.{extension}"
            with path.open("xb") as stream:
                figure.savefig(stream, format=extension, dpi=220, facecolor="white")
            outputs.append(path)
        plt.close(figure)
    return outputs


def main() -> None:
    manifest = HERE / f"{STEM}-figure-manifest.json"
    bundle = HERE / f"{STEM}-plot-data.json"
    expected = [
        HERE / f"{STEM}-{kind}.{extension}"
        for kind in ("quality", "latency") for extension in ("png", "pdf")
    ]
    if any(path.exists() for path in [manifest, bundle, *expected]):
        raise FileExistsError("preserve existing context-extension figures; choose a new version")
    audit, canonical_hash = load()
    outputs = figures(audit)
    with bundle.open("x") as stream:
        json.dump(data_bundle(audit, canonical_hash), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    if sha(AUDIT) != canonical_hash or sha(VALIDATOR) != VALIDATOR_SHA256:
        raise ValueError("context-extension validation changed during plotting")
    with manifest.open("x") as stream:
        json.dump({
            "canonical_validation_sha256": canonical_hash,
            "validator_sha256": VALIDATOR_SHA256,
            "plotter_sha256": sha(Path(__file__)),
            "files": {path.name: sha(path) for path in [*outputs, bundle]},
            "quality_acceptance_passed": audit["quality_acceptance_passed"],
            "quality_gate_count": 60,
            "checkpoint_sha256": CHECKPOINT,
            "scope": audit["scope"],
            "visual_review_pending": True,
        }, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
