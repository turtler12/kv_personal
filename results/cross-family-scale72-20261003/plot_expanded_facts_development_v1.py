"""Plot completed, independently validated development evidence; never overwrite."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "remote-evidence"
CAMPAIGN = EVIDENCE / "expanded-facts-evaluation-v1"
AUDIT = CAMPAIGN / "independent-development-validation.json"
VALIDATOR = HERE / "validate_expanded_facts_development_v1.py"
VALIDATOR_SHA256: str | None = "7d083e0865b4da9fad9e306d3cc2d216a9ceb4e1b73ebae425e6c689730b85f4"
LENGTHS = (1024, 2048, 4096, 8192)
ARMS = ("native", "dense", "sparse")
LABELS = {"native": "Native Qwen", "dense": "Dense transfer", "sparse": "Sparse transfer"}
COLORS = {"native": "#1f4e79", "dense": "#d97706", "sparse": "#16803c"}
MARKERS = {"native": "s", "dense": "^", "sparse": "o"}
LINESTYLES = {"native": "--", "dense": ":", "sparse": "-"}
STEM = "development-expanded-facts-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def load() -> tuple[dict[str, Any], dict[str, Any]]:
    if not AUDIT.is_file():
        raise ValueError("a completed strict independent development audit is required")
    if VALIDATOR_SHA256 is None:
        raise ValueError("the completed expanded-facts validator pin is unresolved")
    if not VALIDATOR.is_file() or sha(VALIDATOR) != VALIDATOR_SHA256:
        raise ValueError("the frozen expanded-facts independent validator changed")
    audit_sha256 = sha(AUDIT)
    audit = read(AUDIT)
    if (audit.get("schema_version")
            != "independent-scale72-length-adaptation-development-validation/v1"
            or audit.get("campaign") != CAMPAIGN.name
            or audit.get("protocol_valid") is not True
            or audit.get("raw_rows") != 3840 or audit.get("cases") != 256
            or audit.get("validator_sha256") != sha(VALIDATOR)
            or audit.get("checkpoint_quality_and_timing_identical") is not True
            or audit.get("adaptive_candidate") is not True
            or audit.get("causal_length_claim") is not False
            or audit.get("causal_diversity_claim") is not False
            or audit.get("matched_compute_control") is not False):
        raise ValueError("a completed strict development audit is required")
    accepted = audit.get("scientific_acceptance_passed")
    if type(accepted) is not bool or audit.get("driver_accepted") is not accepted:
        raise ValueError("scientific acceptance binding differs")
    verdict = "ACCEPTED.json" if accepted else "REJECTED.json"
    paths = {
        "selection_sha256": CAMPAIGN / "development/selection.json",
        "paired_cases_sha256": EVIDENCE / "campaign-v13/development/paired-cases.json",
        "paired_rows_sha256": CAMPAIGN / "development/paired-rows.jsonl",
        "paired_summary_sha256": CAMPAIGN / "development/paired-summary.json",
        "verdict_sha256": CAMPAIGN / "development" / verdict,
        "provenance_sha256": CAMPAIGN / "provenance.json",
        "candidate_train_done_sha256": EVIDENCE / "expanded-facts-v1/train/DONE.json",
    }
    if audit.get("verdict") != verdict or any(audit.get(key) != sha(path)
                                             for key, path in paths.items()):
        raise ValueError("completed development artifacts changed after validation")
    selection = read(paths["selection_sha256"])
    if (selection.get("step") not in (0, 128, 256, 384, 512)
            or type(selection.get("step")) is not int
            or selection.get("step") != audit.get("selected_adaptation_step")
            or audit.get("selected_checkpoint_received_adaptation") is not (selection["step"] > 0)
            or selection.get("checkpoint_sha256") != audit.get("selected_checkpoint_sha256")):
        raise ValueError("selected checkpoint differs")
    expected_products = {f"selection-step-{step:05d}{suffix}"
                         for step in (0, 128, 256, 384, 512)
                         for suffix in (".jsonl", ".summary.json")}
    products = audit.get("selection_artifact_sha256", {})
    if (not isinstance(products, dict) or set(products) != expected_products
            or any(sha(CAMPAIGN / "development" / name) != digest
                   for name, digest in products.items())):
        raise ValueError("checkpoint selection products changed after validation")
    gates = audit.get("acceptance_gates", {})
    if (not isinstance(gates, dict) or len(gates) != 79
            or any(type(value) is not bool for value in gates.values())
            or all(gates.values()) is not accepted):
        raise ValueError("development gate verdict differs")
    spec = importlib.util.spec_from_file_location("length_plot_verified_audit", VALIDATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import the bound independent validator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.audit(EVIDENCE) != audit:
        raise ValueError("independent audit does not reproduce from the evidence")
    if sha(AUDIT) != audit_sha256 or sha(VALIDATOR) != VALIDATOR_SHA256:
        raise ValueError("canonical audit or validator changed during verification")
    validate_metrics(audit)
    return audit, selection


def validate_metrics(audit: dict[str, Any]) -> None:
    buckets = audit.get("metrics", {}).get("per_bucket", {})
    if not isinstance(buckets, dict) or set(buckets) != {str(length) for length in LENGTHS}:
        raise ValueError("validated plot length coverage differs")
    for length in LENGTHS:
        bucket = buckets[str(length)]
        for arm in ARMS:
            item = bucket.get("arms", {}).get(arm, {})
            accuracy, latency = item.get("accuracy"), item.get("median_total_first_logit_ms")
            if (type(item.get("correct")) is not int or not 0 <= item["correct"] <= 64
                    or item.get("unique_case_count") != 64 or item.get("timing_observation_count") != 192
                    or isinstance(accuracy, bool) or not isinstance(accuracy, (int, float))
                    or not math.isfinite(accuracy) or accuracy != item["correct"] / 64
                    or isinstance(latency, bool) or not isinstance(latency, (int, float))
                    or not math.isfinite(latency) or latency <= 0):
                raise ValueError("validated plot quality/timing geometry differs")
        paired = bucket.get("paired", {}).get("sparse_vs_native", {})
        savings = paired.get("median_percent_saved")
        if (paired.get("pair_count") != 192 or isinstance(savings, bool)
                or not isinstance(savings, (int, float)) or not math.isfinite(savings)):
            raise ValueError("validated paired timing geometry differs")


def exposure_caption(audit: dict[str, Any], selection: dict[str, Any]) -> str:
    if selection["step"] == 0:
        return "Selected inherited checkpoint received no expanded-facts updates."
    lengths = audit["selected_adaptation_lengths"]
    return "Selected checkpoint received expanded-facts updates spanning " + ", ".join(
        f"{length // 1024}K" for length in lengths
    ) + "."


def style(axis: Any) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#d9dee3", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.set_xscale("log", base=2)
    axis.set_xticks(LENGTHS, ["1K", "2K", "4K", "8K"])
    axis.set_xlim(920, 9100)
    axis.set_xlabel("Nominal Qwen context length (tokens)")


def save(figure: Any, kind: str) -> None:
    for extension in ("png", "pdf"):
        with (HERE / f"{STEM}-{kind}.{extension}").open("xb") as stream:
            figure.savefig(stream, format=extension, dpi=220, facecolor="white")


def figures(audit: dict[str, Any], selection: dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    buckets = audit["metrics"]["per_bucket"]
    accepted = audit["scientific_acceptance_passed"]
    failed_gates = [name for name, passed in audit["acceptance_gates"].items() if not passed]
    status = "passed all 79 development gates" if accepted else f"failed {len(failed_gates)}/79 development gates"
    exposure = exposure_caption(audit, selection)
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 15,
                         "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    figure, axis = plt.subplots(figsize=(9.4, 7.2))
    figure.subplots_adjust(left=.11, right=.97, top=.79, bottom=.39)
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
    minimum = min(100 * buckets[str(length)]["arms"][arm]["accuracy"]
                  for length in LENGTHS for arm in ARMS)
    lower = min(85, max(0, 5 * math.floor((minimum - 5) / 5)))
    axis.set_ylim(lower, 102)
    axis.set_yticks(list(range(lower, 101, 5 if lower >= 70 else 10)))
    style(axis)
    axis.legend(loc="lower left", frameon=False, ncol=2)
    figure.suptitle("Llama 3.1 8B → Qwen2.5 72B: expanded-facts development recall",
                    x=.11, ha="left", y=.95)
    figure.text(.11, .87, f"Selected adaptation update {selection['step']}; {status}", fontsize=11)
    figure.text(.11, .06, "Same strongest non-gold record-color hinge; 512 training bases = 128 retained + 384 added.\n"
                "512 updates, four contexts/update; 4× training compute and changed checkpoint cadence are confounded.\n"
                "Adaptive synthetic eight-record recall: 8 shared fact sets × 8 dependent questions = 64/length.\n"
                f"{exposure}\n"
                "All 1K–8K lengths trained; no matched-compute control or causal diversity/length claim.\n"
                "Development selection data; final data remain unused. No general-language claim.\n"
                "Saved answer IDs/traces checked; omitted terminal EOS IDs remain unobserved.", fontsize=9)
    save(figure, "quality")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9.4, 7.2))
    figure.subplots_adjust(left=.11, right=.97, top=.79, bottom=.39)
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
    figure.suptitle("Llama 3.1 8B → Qwen2.5 72B: expanded-facts development latency",
                    x=.11, ha="left", y=.95)
    savings = [buckets[str(length)]["paired"]["sparse_vs_native"]["median_percent_saved"]
               for length in LENGTHS]
    figure.text(.11, .87, "Paired median savings, 1K→8K: "
                + ", ".join(f"{value:.1f}%" for value in savings), fontsize=11)
    figure.text(.11, .035, "Fresh Llama source prefill + cache construction + cold metadata through first answer logit.\n"
                "Native: 3 H100s. Transfer: 4 H100s. First-logit latency, not equal-GPU throughput.\n"
                "8 fact sets × 8 dependent questions = 64/length; 192 timings = 3 paired repeats/question.\n"
                "Same strongest non-gold record-color hinge; 512 bases (128 retained + 384 added), 512 updates.\n"
                "4× training compute and changed cadence are confounded; no matched-compute control.\n"
                f"{exposure}\n"
                "All 1K–8K lengths trained; endpoint excludes full-answer decoding. Development selection data.\n"
                "Omitted terminal EOS IDs remain unobserved. Final data remain unused.\n"
                f"{status.capitalize()}; no causal diversity/length or general-language claim.", fontsize=9)
    save(figure, "latency")
    plt.close(figure)


def main() -> None:
    outputs = [HERE / f"{STEM}-{kind}.{extension}"
               for kind in ("quality", "latency") for extension in ("png", "pdf")]
    manifest = HERE / f"{STEM}-figure-manifest.json"
    if any(path.exists() for path in [*outputs, manifest]):
        raise FileExistsError("preserve prior figures; choose a new output version")
    audit, selection = load()
    audit_sha256 = sha(AUDIT)
    figures(audit, selection)
    if sha(AUDIT) != audit_sha256 or sha(VALIDATOR) != VALIDATOR_SHA256:
        raise ValueError("canonical independent audit or validator changed during plotting")
    receipt = {"audit_sha256": audit_sha256, "validator_sha256": sha(VALIDATOR),
               "plotter_sha256": sha(Path(__file__)),
               "files": {path.name: sha(path) for path in outputs},
               "scientific_acceptance_passed": audit["scientific_acceptance_passed"],
               "acceptance_gates": audit["acceptance_gates"],
               "failed_gates": [name for name, passed in audit["acceptance_gates"].items() if not passed],
               "scope": audit["scope"], "selected_checkpoint_sha256": selection["checkpoint_sha256"],
               "augmentation_scope": audit["augmentation_scope"],
               "causal_diversity_claim": audit["causal_diversity_claim"],
               "matched_compute_control": audit["matched_compute_control"],
               "completed_predecessor_evidence_sha256": audit["completed_predecessor_evidence_sha256"],
               "terminal_eos_id_observation_limitation": audit["terminal_eos_id_observation_limitation"],
               "selector_provenance_observation_limitation": audit["selector_provenance_observation_limitation"],
               "visual_review_pending": True}
    with manifest.open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
