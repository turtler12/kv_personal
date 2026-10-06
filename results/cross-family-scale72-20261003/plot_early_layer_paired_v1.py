"""Render the independently validated early-layer diagnostic; never claim speed."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "remote-evidence/early-layer-paired-v1"
CHECKPOINT = "e765e262ef457144df08233bb3392078d1f0aaf87f2a568b7f940ccd3bac4425"
LENGTHS = (1024, 2048, 4096, 8192)
CONTEXTS = ("original", "swapped")
ARMS = ("native", "mapped", "early20", "early20_source_zero", "early20_only")
PREFIX = "diagnostic-early-layer-paired-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path: Path, value: dict) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main() -> None:
    audit_path = EVIDENCE / "independent-validation.json"
    rows_path = EVIDENCE / "rows.jsonl"
    audit = json.loads(audit_path.read_text())
    required = {"protocol_valid": True, "diagnostic_only": True,
                "serving_speed_claim": False, "final_data_used": False,
                "checkpoint_sha256": CHECKPOINT, "rows_sha256": sha(rows_path)}
    if any(type(audit.get(k)) is not type(v) or audit[k] != v for k, v in required.items()):
        raise ValueError("complete independent diagnostic validation is required")
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line]
    if len(rows) != 2816:
        raise ValueError("diagnostic row count differs")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["bucket"], row["context"], row["arm"])].append(row)
    for length in LENGTHS:
        for context in CONTEXTS:
            for arm in ARMS:
                values = groups[(length, context, arm)]
                count = sum(row["correct"] for row in values)
                bound = audit["recomputed_summary"]["groups"][f"{length}/{context}/{arm}"]
                if len(values) != 64 or bound["requests"] != 64 or bound["correct"] != count:
                    raise ValueError("displayed counts differ from independent audit")

    report_path = ROOT / "DIAGNOSTIC-early-layer-paired-v1-RESULTS.md"
    figure_paths = [ROOT / f"{PREFIX}-{kind}.{extension}"
                    for kind in ("quality", "source-dependence") for extension in ("png", "pdf")]
    manifest_path = ROOT / f"{PREFIX}-figure-manifest.json"
    if any(path.exists() for path in [report_path, manifest_path, *figure_paths]):
        raise FileExistsError("preserve existing diagnostic report or figures")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    styles = {"native": ("Native", "#285b87", "s"),
              "mapped": ("Mapped", "#df8b13", "^"),
              "early20": ("Native first 20 + mapped last 60", "#16864b", "o"),
              "early20_source_zero": ("Same native first 20 + zero-source mapping", "#9347a0", "D"),
              "early20_only": ("Native first 20 + zero upper cache", "#707070", "x")}
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for column, context in enumerate(CONTEXTS):
        for row_index, selected in enumerate((ARMS[:3], ARMS[2:])):
            ax = axes[row_index, column]
            for arm in selected:
                label, color, marker = styles[arm]
                counts = [sum(row["correct"] for row in groups[(n, context, arm)]) for n in LENGTHS]
                ax.plot(range(4), [100 * n / 64 for n in counts], label=label,
                        color=color, marker=marker, linewidth=2)
            ax.set(xticks=range(4), xticklabels=("1K", "2K", "4K", "8K"), ylim=(-2, 103),
                   ylabel="Exact recall (%)", xlabel="Nominal context length")
            ax.set_title(f"{context.capitalize()} context — {'recall' if row_index == 0 else 'controls'}")
            ax.grid(axis="y", alpha=0.2)
            ax.legend(fontsize=8, loc="center left")
    fig.suptitle("Llama 3.1 8B → Qwen2.5 72B: fixed early-layer cache diagnostic", fontsize=15)
    fig.text(0.07, 0.025, "Selected step 96; native K/V in layers 0–19; mapped K/V in layers 20–79.\n"
             "Full native prefill is included: this is a quality diagnostic, with no serving-speed claim.\n"
             "Adaptive synthetic recall; 8 shared fact sets × 8 questions per length; all lengths trained; final unused.", fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    for extension in ("png", "pdf"):
        fig.savefig(ROOT / f"{PREFIX}-quality.{extension}", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7))
    swap_counts = {}
    for ax, changed in zip(axes, (True, False), strict=True):
        category = "changed" if changed else "unchanged"
        expected_count = 16 if changed else 48
        per_length = []
        for length in LENGTHS:
            values = [row for row in groups[(length, "source_only_swap", "native_original_mapped_swapped")]
                      if row["counterfactual_answer_changed"] is changed]
            if len(values) != expected_count:
                raise ValueError("source-only swap grouping differs")
            bound = audit["recomputed_summary"]["source_only_swap"][f"{length}/{category}"]
            counts = Counter(requests=len(values), original_correct=sum(row["original_correct"] for row in values),
                             swapped_correct=sum(row["swapped_correct"] for row in values),
                             neither_correct=sum(not row["original_correct"] and not row["swapped_correct"]
                                                 for row in values))
            if any(bound[key] != value for key, value in counts.items()):
                raise ValueError("source-only swap counts differ from independent audit")
            swap_counts[(length, category)] = counts
            per_length.append(counts)
        for index, (key, label, color) in enumerate((
                ("original_correct", "Matches native/original answer", "#285b87"),
                ("swapped_correct", "Matches source/swapped answer", "#df8b13"),
                ("neither_correct", "Matches neither answer", "#aa3b4a"))):
            positions = [n + (index - 1) * 0.26 for n in range(4)]
            ax.bar(positions, [100 * c[key] / c["requests"] for c in per_length],
                   width=0.24, label=label, color=color)
        ax.set(xticks=range(4), xticklabels=("1K", "2K", "4K", "8K"), ylim=(0, 105),
               ylabel="Answers matching label (%)", xlabel="Nominal context length")
        ax.set_title(f"{category.capitalize()} answers ({expected_count} questions/length)")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Which context does the hybrid follow when only Llama's source changes?", fontsize=14)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=3, fontsize=8)
    fig.text(0.07, 0.035, "Native original-context K/V stays in the first 20 layers; swapped-source mapping fills the last 60.\n"
             "Original and swapped labels coincide for unchanged cases. This diagnostic adds a native context path.\n"
             "Full native prefill; no latency claim, no final evaluation, no general-language claim.", fontsize=9)
    fig.tight_layout(rect=(0, 0.14, 1, 0.94))
    for extension in ("png", "pdf"):
        fig.savefig(ROOT / f"{PREFIX}-source-dependence.{extension}", dpi=170)
    plt.close(fig)

    counts = {arm: sum(row["correct"] for row in rows if row["arm"] == arm) for arm in ARMS}
    indexed = {(row["case"], row["context"], row["arm"]): row for row in rows}
    changes = {}
    for arm in ARMS[2:]:
        rescues = regressions = 0
        for length in LENGTHS:
            for context in CONTEXTS:
                cases = groups[(length, context, arm)]
                rescued = sum(not indexed[(row["case"], context, "mapped")]["correct"] and row["correct"]
                              for row in cases)
                regressed = sum(indexed[(row["case"], context, "mapped")]["correct"] and not row["correct"]
                                for row in cases)
                bound = audit["recomputed_summary"]["mapped_baseline_outcomes"][f"{length}/{context}/{arm}"]
                if (rescued, regressed) != (bound["rescues"], bound["regressions"]):
                    raise ValueError("displayed rescues/regressions differ from independent audit")
                rescues += rescued
                regressions += regressed
        changes[arm] = (rescues, regressions)
    lines = ["# Fixed early-layer paired-cache diagnostic", "",
             f"Across 512 original/swapped requests per arm: native **{counts['native']}/512**, "
             f"mapped **{counts['mapped']}/512**, and the fixed early-native hybrid **{counts['early20']}/512**.", "",
             f"With the native early context retained, zero-source mapping scores **{counts['early20_source_zero']}/512**; "
             f"literal zero upper target cache scores **{counts['early20_only']}/512**.", "",
             "This is a diagnostic using full native prefill. It establishes no serving-speed improvement or accepted "
             "pure-transfer candidate. It does not alter the original 79 gates, and the final set remains unused.", "",
             f"![Recall and controls]({ROOT / (PREFIX + '-quality.png')})", "",
             f"![Source dependence]({ROOT / (PREFIX + '-source-dependence.png')})", "",
             "## Per-length observations", ""]
    for length in LENGTHS:
        for context in CONTEXTS:
            values = [sum(row["correct"] for row in groups[(length, context, arm)]) for arm in ARMS]
            change = audit["recomputed_summary"]["mapped_baseline_outcomes"][f"{length}/{context}/early20"]
            lines.append(f"- {length // 1024}K {context}: native {values[0]}/64; mapped {values[1]}/64; "
                         f"early-native hybrid {values[2]}/64; zero-source hybrid {values[3]}/64; "
                         f"native-early-only {values[4]}/64. Hybrid rescues {change['rescues']} mapped errors "
                         f"and introduces {change['regressions']} regressions.")
    lines += ["", "## Source-only swap", ""]
    for length in LENGTHS:
        c = swap_counts[(length, "changed")]
        lines.append(f"- {length // 1024}K changed answers: {c['original_correct']}/16 match the retained native/original "
                     f"context; {c['swapped_correct']}/16 match the changed Llama source; "
                     f"{c['neither_correct']}/16 match neither.")
    lines += ["", "## Rescues and regressions against the mapped baseline", ""]
    for arm in ARMS[2:]:
        rescued, regressed = changes[arm]
        lines.append(f"- {styles[arm][0]}: {rescued} rescued errors and {regressed} newly wrong answers, "
                     "across the same 512 original/swapped requests.")
    lines += ["", "## Verification and limits", "",
              "Independent validation checked all 2,816 rows, 1,024 native/mapped reference anchors, exact outputs, "
              "actual terminal EOS IDs, cache geometry, tokenization, controls, placement and original-host provenance. "
              "The displayed counts are recomputed from hash-bound rows and compared with the independent audit.", "",
              "The intervention uses native paired K/V at target layers 0–19 and mapped K/V at layers 20–79, "
              "with fresh cache clones per request. It retains the selected hardest-record-color step-96 checkpoint, "
              "BF16 configuration and source GPU0 / target GPUs1–3 placement. No training or checkpoint selection occurs.", "",
              "Native early layers introduce a second context path. Recall under source-zero/native-early-only or "
              "preference for the retained native context during source-only swaps must be reported as native assistance, "
              "not improved transfer. A joint cache intervention does not uniquely identify a defective mapper layer.", "",
              "These are adaptive synthetic eight-record recall observations. Each length has eight shared fact sets "
              "with eight dependent questions; all 1K–8K lengths occur in training. No fresh-final, general-language, "
              "causal length-generalization or serving-speed conclusion follows. Plots show descriptive counts without "
              "confidence intervals. No partial-prefill runtime was implemented or timed.", "",
              f"Checkpoint SHA256: `{CHECKPOINT}`. Audit SHA256: `{sha(audit_path)}`.", "",
              f"[Independent audit]({audit_path}); [raw rows]({rows_path})."]
    with report_path.open("x") as stream:
        stream.write("\n".join(lines) + "\n")
    write_new(manifest_path, {"audit_sha256": sha(audit_path), "rows_sha256": sha(rows_path),
                             "plotter_sha256": sha(Path(__file__)), "checkpoint_sha256": CHECKPOINT,
                             "files": {path.name: sha(path) for path in [*figure_paths, report_path]},
                             "diagnostic_only": True, "serving_speed_claim": False,
                             "final_data_used": False, "visual_review_pending": True})
    print(json.dumps({"report": str(report_path), "manifest": str(manifest_path)}))


if __name__ == "__main__":
    main()
