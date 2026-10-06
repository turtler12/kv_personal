"""Plot completed, independently validated development evidence; never overwrite."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "remote-evidence"
CAMPAIGN = EVIDENCE / "neighbor-margin-evaluation-v1"
AUDIT = CAMPAIGN / "independent-development-validation.json"
VALIDATOR = HERE / "validate_neighbor_margin_development_v3.py"
LENGTHS = (1024, 2048, 4096, 8192)
ARMS = ("native", "dense", "sparse")
LABELS = {"native": "Native Qwen", "dense": "Dense transfer", "sparse": "Sparse transfer"}
COLORS = {"native": "#1f4e79", "dense": "#d97706", "sparse": "#16803c"}
MARKERS = {"native": "s", "dense": "^", "sparse": "o"}
LINESTYLES = {"native": "--", "dense": ":", "sparse": "-"}
STEM = "development-neighbor-margin-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def load() -> tuple[dict[str, Any], dict[str, Any]]:
    if not AUDIT.is_file():
        raise ValueError("a completed strict independent development audit is required")
    audit = read(AUDIT)
    if (audit.get("schema_version")
            != "independent-scale72-length-adaptation-development-validation/v1"
            or audit.get("campaign") != CAMPAIGN.name
            or audit.get("protocol_valid") is not True
            or audit.get("raw_rows") != 3840 or audit.get("cases") != 256
            or audit.get("validator_sha256") != sha(VALIDATOR)
            or audit.get("checkpoint_quality_and_timing_identical") is not True
            or audit.get("causal_length_claim") is not False):
        raise ValueError("a completed strict development audit is required")
    accepted = audit.get("scientific_acceptance_passed")
    if type(accepted) is not bool or audit.get("driver_accepted") is not accepted:
        raise ValueError("scientific acceptance binding differs")
    verdict = "ACCEPTED.json" if accepted else "REJECTED.json"
    paths = {
        "selection_sha256": CAMPAIGN / "development/selection.json",
        "paired_cases_sha256": CAMPAIGN / "development/paired-cases.json",
        "paired_rows_sha256": CAMPAIGN / "development/paired-rows.jsonl",
        "paired_summary_sha256": CAMPAIGN / "development/paired-summary.json",
        "verdict_sha256": CAMPAIGN / "development" / verdict,
        "provenance_sha256": CAMPAIGN / "provenance.json",
        "candidate_train_done_sha256": EVIDENCE / "neighbor-margin-v1/train/DONE.json",
    }
    if audit.get("verdict") != verdict or any(audit.get(key) != sha(path)
                                             for key, path in paths.items()):
        raise ValueError("completed development artifacts changed after validation")
    selection = read(paths["selection_sha256"])
    if (selection.get("step") not in (0, 32, 64, 96, 128)
            or selection.get("checkpoint_sha256") != audit.get("selected_checkpoint_sha256")):
        raise ValueError("selected checkpoint differs")
    expected_products = {f"selection-step-{step:05d}{suffix}"
                         for step in (0, 32, 64, 96, 128)
                         for suffix in (".jsonl", ".summary.json")}
    products = audit.get("selection_artifact_sha256", {})
    if (set(products) != expected_products
            or any(sha(CAMPAIGN / "development" / name) != digest
                   for name, digest in products.items())):
        raise ValueError("checkpoint selection products changed after validation")
    gates = audit.get("acceptance_gates", {})
    if not gates or all(gates.values()) is not accepted:
        raise ValueError("development gate verdict differs")
    spec = importlib.util.spec_from_file_location("length_plot_verified_audit", VALIDATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import the bound independent validator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.audit(EVIDENCE) != audit:
        raise ValueError("independent audit does not reproduce from the evidence")
    return audit, selection


def style(axis: Any) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#d9dee3", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.set_xscale("log", base=2)
    axis.set_xticks(LENGTHS, ["1K", "2K", "4K", "8K"])
    axis.set_xlim(920, 9100)
    axis.set_xlabel("Nominal Qwen context length (tokens)")


def save(figure: Any, kind: str) -> None:
    figure.savefig(HERE / f"{STEM}-{kind}.png", dpi=220, facecolor="white")
    figure.savefig(HERE / f"{STEM}-{kind}.pdf", facecolor="white")
    plt.close(figure)


def figures(audit: dict[str, Any], selection: dict[str, Any]) -> None:
    buckets = audit["metrics"]["per_bucket"]
    accepted = audit["scientific_acceptance_passed"]
    status = "passed development gates" if accepted else "failed development gates"
    exposure = (
        "Synthetic recall; selected parent checkpoint received no neighbor-margin update."
        if selection["step"] == 0
        else "Synthetic recall; candidate used 1K–8K contexts with neighbor-margin training."
    )
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 15,
                         "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    figure, axis = plt.subplots(figsize=(8.8, 6.0))
    figure.subplots_adjust(left=.11, right=.97, top=.79, bottom=.25)
    for arm in ARMS:
        values = [100 * buckets[str(length)]["arms"][arm]["accuracy"] for length in LENGTHS]
        axis.plot(LENGTHS, values, marker=MARKERS[arm], markersize=7, linewidth=1.7,
                  linestyle=LINESTYLES[arm], markerfacecolor="white",
                  color=COLORS[arm], label=LABELS[arm])
    for length in LENGTHS:
        item = buckets[str(length)]["arms"]["sparse"]
        axis.annotate(f"{item['correct']}/{item['unique_case_count']}",
                      (length, 100 * item["accuracy"]), xytext=(0, -17),
                      textcoords="offset points", ha="center", fontsize=10,
                      color=COLORS["sparse"])
    axis.axhline(95, color="#737373", linestyle=":", linewidth=1, label="95% quality gate")
    axis.set_ylabel("Exact-answer accuracy (%)")
    axis.set_ylim(85, 102)
    axis.set_yticks([85, 90, 95, 100])
    style(axis)
    axis.legend(loc="lower left", frameon=False, ncol=2)
    figure.suptitle("Llama 3.1 8B → Qwen2.5 72B: neighbor-margin development recall", x=.11, ha="left", y=.95)
    figure.text(.11, .87, f"Selected adaptation update {selection['step']}; {status}", fontsize=11)
    figure.text(.11, .10, "64 questions per length: 8 shared fact sets × 8 questions.\n"
                f"{exposure}\n"
                "Dependent questions share eight fact sets per length; this is not a fresh-final result.\n"
                "Saved answer IDs and termination traces checked; omitted terminal EOS IDs cannot be verified.", fontsize=9)
    save(figure, "quality")

    figure, axis = plt.subplots(figsize=(8.8, 6.0))
    figure.subplots_adjust(left=.11, right=.97, top=.79, bottom=.25)
    for arm in ARMS:
        values = [buckets[str(length)]["arms"][arm]["median_total_first_logit_ms"]
                  for length in LENGTHS]
        axis.plot(LENGTHS, values, marker=MARKERS[arm], markersize=7, linewidth=1.7,
                  linestyle=LINESTYLES[arm], markerfacecolor="white",
                  color=COLORS[arm], label=LABELS[arm])
    axis.set_ylabel("Median time to first answer logit (ms)")
    axis.set_ylim(bottom=0)
    style(axis)
    axis.legend(loc="upper left", frameon=False)
    figure.suptitle("Llama 3.1 8B → Qwen2.5 72B: neighbor-margin development latency", x=.11, ha="left", y=.95)
    savings = [buckets[str(length)]["paired"]["sparse_vs_native"]["median_percent_saved"]
               for length in LENGTHS]
    figure.text(.11, .87, "Paired median savings, 1K→8K: "
                + ", ".join(f"{value:.1f}%" for value in savings), fontsize=11)
    figure.text(.11, .10, "Includes fresh Llama prefill, translated-cache construction, and cold metadata; 3 paired repeats per question.\n"
                "Native: 3 H100s. Transfer: 4 H100s. Same selected checkpoint as quality.\n"
                f"First-logit endpoint excludes full-answer decoding; {status}.", fontsize=9)
    save(figure, "latency")


def main() -> None:
    outputs = [HERE / f"{STEM}-{kind}.{extension}"
               for kind in ("quality", "latency") for extension in ("png", "pdf")]
    if any(path.exists() for path in outputs):
        raise FileExistsError("preserve prior figures; choose a new output version")
    audit, selection = load()
    figures(audit, selection)
    receipt = {"audit_sha256": sha(AUDIT), "plotter_sha256": sha(Path(__file__)),
               "files": {path.name: sha(path) for path in outputs},
               "scientific_acceptance_passed": audit["scientific_acceptance_passed"],
               "visual_review_pending": True}
    with (HERE / f"{STEM}-figure-manifest.json").open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
