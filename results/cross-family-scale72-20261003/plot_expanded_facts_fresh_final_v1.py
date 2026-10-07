"""Render immutable scientific figures only from reproducible fresh-final validation."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "remote-evidence"
CAMPAIGN = EVIDENCE / "expanded-facts-fresh-final-v1"
AUDIT = CAMPAIGN / "independent-final-validation.json"
VALIDATOR = HERE / "validate_expanded_facts_fresh_final_v1.py"
VALIDATOR_SHA256: str | None = 'be5ee0037018ee12b050e398e06d5055eaa6ebf1af190ae17e3cc716f6e5640e'
CHECKPOINT = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
STEM = "fresh-final-expanded-facts-v1"
LENGTHS = (1024, 2048, 4096, 8192)
ARMS = ("native", "dense", "sparse")
LABELS = {"native": "Native Qwen", "dense": "Dense transfer", "sparse": "Sparse transfer"}
COLORS = {"native": "#1f4e79", "dense": "#d97706", "sparse": "#16803c"}
MARKERS = {"native": "s", "dense": "^", "sparse": "o"}
LINES = {"native": "--", "dense": ":", "sparse": "-"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load() -> tuple[dict[str, Any], str]:
    if not isinstance(VALIDATOR_SHA256, str) or len(VALIDATOR_SHA256) != 64:
        raise ValueError("final validator must be frozen before rendering")
    if sha(VALIDATOR) != VALIDATOR_SHA256:
        raise ValueError("final validator source changed")
    canonical_bytes = AUDIT.read_bytes()
    canonical_hash = hashlib.sha256(canonical_bytes).hexdigest()
    audit = json.loads(canonical_bytes)
    gates = audit.get("quality_gates")
    if (audit.get("schema_version") != "independent-scale72-expanded-facts-fresh-final-validation/v1"
            or audit.get("validation_passed") is not True or audit.get("protocol_valid") is not True
            or audit.get("raw_rows") != 3840 or audit.get("cases") != 256
            or audit.get("unique_base_ids") != 64 or audit.get("checkpoint_sha256") != CHECKPOINT
            or audit.get("private_final_cases_read_locally") is not False
            or not isinstance(gates, dict) or len(gates) != 79
            or any(type(value) is not bool for value in gates.values())
            or audit.get("quality_acceptance_passed") is not all(gates.values())
            or audit.get("raw_rows_sha256") != sha(CAMPAIGN / "final/rows.jsonl")
            or audit.get("summary_sha256") != sha(CAMPAIGN / "final/summary.json")
            or audit.get("cpu_audit_sha256") != sha(CAMPAIGN / "audits-v1/final-cpu-audit.json")):
        raise ValueError("fresh-final canonical evidence differs")
    spec = importlib.util.spec_from_file_location("fresh_final_plot_validator", VALIDATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import final validator")
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    if validator.audit(EVIDENCE) != audit:
        raise ValueError("final canonical validation does not reproduce")
    buckets = audit.get("metrics", {}).get("per_bucket", {})
    if set(buckets) != {str(length) for length in LENGTHS}:
        raise ValueError("final figure length coverage differs")
    for bucket in buckets.values():
        for arm in ARMS:
            item = bucket["arms"][arm]
            if (type(item["correct"]) is not int or not 0 <= item["correct"] <= 64
                    or item["unique_case_count"] != 64 or item["timing_observation_count"] != 192
                    or item["accuracy"] != item["correct"] / 64
                    or not math.isfinite(item["median_total_first_logit_ms"])
                    or item["median_total_first_logit_ms"] <= 0):
                raise ValueError("final figure quality/timing geometry differs")
        paired = bucket["paired"]["sparse_vs_native"]
        if paired["pair_count"] != 192 or not math.isfinite(paired["median_percent_saved"]):
            raise ValueError("final figure paired timing differs")
    if sha(AUDIT) != canonical_hash or sha(VALIDATOR) != VALIDATOR_SHA256:
        raise ValueError("final canonical evidence changed during validation")
    return audit, canonical_hash


def figures(audit: dict[str, Any]) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.titlesize": 15,
                         "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    buckets = audit["metrics"]["per_bucket"]
    failed = sum(not value for value in audit["quality_gates"].values())
    status = "passed all 79 final gates" if failed == 0 else f"failed {failed}/79 final gates"
    outputs = []
    for kind in ("quality", "latency"):
        figure, axis = plt.subplots(figsize=(9.4, 7.2))
        figure.subplots_adjust(left=.11, right=.97, top=.79, bottom=.34)
        for arm in ARMS:
            values = [(100 * buckets[str(length)]["arms"][arm]["accuracy"] if kind == "quality"
                       else buckets[str(length)]["arms"][arm]["median_total_first_logit_ms"])
                      for length in LENGTHS]
            axis.plot(LENGTHS, values, marker=MARKERS[arm], linestyle=LINES[arm],
                      markerfacecolor="white", markersize=7, linewidth=1.7,
                      color=COLORS[arm], label=LABELS[arm])
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#d9dee3", linewidth=.6)
        axis.set_axisbelow(True)
        axis.set_xscale("log", base=2)
        axis.set_xticks(LENGTHS, ["1K", "2K", "4K", "8K"])
        axis.set_xlim(920, 9100)
        axis.set_xlabel("Nominal Qwen context length (tokens)")
        if kind == "quality":
            axis.set_ylabel("Exact-answer accuracy (%)")
            minimum = min(100 * buckets[str(length)]["arms"][arm]["accuracy"]
                          for length in LENGTHS for arm in ARMS)
            axis.set_ylim(min(85, max(0, 5 * math.floor((minimum - 5) / 5))), 102)
            axis.axhline(95, color="#737373", linestyle=":", linewidth=1, label="95% quality gate")
            for length in LENGTHS:
                item = buckets[str(length)]["arms"]["sparse"]
                axis.annotate(f"{item['correct']}/64", (length, 100 * item["accuracy"]),
                              xytext=(0, -17), textcoords="offset points", ha="center",
                              fontsize=10, color=COLORS["sparse"])
            axis.legend(loc="lower left", frameon=False, ncol=2)
            subtitle = f"Frozen selected update 512; {status}"
        else:
            axis.set_ylabel("Median time to first answer logit (ms)")
            axis.set_ylim(bottom=0)
            axis.legend(loc="upper left", frameon=False)
            savings = [buckets[str(length)]["paired"]["sparse_vs_native"]["median_percent_saved"]
                       for length in LENGTHS]
            subtitle = "Paired median savings, 1K→8K: " + ", ".join(f"{value:.1f}%" for value in savings)
        figure.suptitle(f"Llama 3.1 8B → Qwen2.5 72B: fresh-final {kind}", x=.11, ha="left", y=.95)
        figure.text(.11, .87, subtitle, fontsize=11)
        figure.text(.11, .07,
                    "Synthetic eight-record recall: 64 held-out bases, one question/base/length; 256 questions total.\n"
                    "Same selected checkpoint for quality and timing; no final selection or tuning. All 1K–8K lengths trained.\n"
                    "Fresh source prefill + translated-cache construction + cold metadata through first answer logit.\n"
                    "Native: 3 H100s. Transfer: 4 H100s; identical receiver placement. Three paired repeats/question.\n"
                    "Model loading and full-answer decoding excluded. Descriptive medians; no equal-GPU throughput claim.\n"
                    "Omitted terminal EOS IDs remain unobserved. No general-language or context-extrapolation claim.\n"
                    f"Training diversity, 4× compute and cadence are confounded; {status}.", fontsize=9)
        for extension in ("png", "pdf"):
            path = HERE / f"{STEM}-{kind}.{extension}"
            with path.open("xb") as stream:
                figure.savefig(stream, format=extension, dpi=220, facecolor="white")
            outputs.append(path)
        plt.close(figure)
    return outputs


def main() -> None:
    manifest = HERE / f"{STEM}-figure-manifest.json"
    expected = [HERE / f"{STEM}-{kind}.{extension}"
                for kind in ("quality", "latency") for extension in ("png", "pdf")]
    if any(path.exists() for path in [manifest, *expected]):
        raise FileExistsError("preserve existing final figures; choose a new output version")
    audit, canonical_hash = load()
    outputs = figures(audit)
    if sha(AUDIT) != canonical_hash or sha(VALIDATOR) != VALIDATOR_SHA256:
        raise ValueError("final validation changed during plotting")
    with manifest.open("x") as stream:
        json.dump({"canonical_validation_sha256": canonical_hash,
                   "validator_sha256": VALIDATOR_SHA256, "plotter_sha256": sha(Path(__file__)),
                   "files": {path.name: sha(path) for path in outputs},
                   "quality_acceptance_passed": audit["quality_acceptance_passed"],
                   "quality_gates": audit["quality_gates"], "checkpoint_sha256": CHECKPOINT,
                   "scope": audit["scope"], "visual_review_pending": True},
                  stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
