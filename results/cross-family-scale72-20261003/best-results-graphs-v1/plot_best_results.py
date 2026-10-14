"""Two presentation figures from the frozen mapper's two independent test cohorts.

Read-only checks reproduce every plotted metric from completed output rows.
Original experiment evidence is never changed. Existing output is not overwritten.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/scale72-best-results-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHECKPOINT = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
STUDIES = [
    dict(key="original_final", directory="expanded-facts-fresh-final-v1",
         audit="independent-final-validation.json", rows="final/rows.jsonl",
         sha="95ed1757972c13601fe4544726913eb216619ad412a553c92d5b09138a243ca9",
         lengths=[1024, 2048, 4096, 8192], positions=[0, 1, 2, 3],
         geometry="Nominal target prefix length", accepted=True, row_count=3840),
    dict(key="fresh_extension", directory="context-extension-v1",
         audit="independent-context-extension-validation.json", rows="measured/rows.jsonl",
         sha="c67986965acd053dc6749fd98811393107a5a3ce10b50114d8726243265f5ed5",
         lengths=[8192, 16384, 32768], positions=[4.8, 5.8, 6.8],
         geometry="Total target budget: prefix + question + eight reserved decode tokens",
         accepted=False, row_count=2880),
]
COLORS = {"native": "#34455B", "sparse": "#09836F"}
TEXT, MUTED, GOLD = "#142A3D", "#526472", "#966115"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect():
    datasets = []
    for study in STUDIES:
        base = ROOT / "remote-evidence" / study["directory"]
        audit_path, rows_path = base / study["audit"], base / study["rows"]
        assert sha(audit_path) == study["sha"]
        audit = json.loads(audit_path.read_text())
        assert audit["protocol_valid"] and audit["validation_passed"]
        assert audit["quality_acceptance_passed"] is study["accepted"]
        assert audit["checkpoint_sha256"] == CHECKPOINT
        assert sha(rows_path) == audit["raw_rows_sha256"]
        rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
        assert len(rows) == study["row_count"]
        assert all(r["checkpoint_sha256"] == CHECKPOINT for r in rows)
        points = []
        for length in study["lengths"]:
            bucket = audit["metrics"]["per_bucket"][str(length)]
            by_arm, point = {}, {"length": length, "arms": {}}
            for arm in ("native", "sparse"):
                rr = [r for r in rows if r["bucket"] == length and r["arm"] == arm]
                by_arm[arm] = {(r["case"], r["repeat"]): r for r in rr}
                assert len(rr) == len(by_arm[arm]) == 192
                cases = {r["case"] for r in rr}
                assert len(cases) == 64
                for case in cases:
                    repeats = [r for r in rr if r["case"] == case]
                    assert {r["repeat"] for r in repeats} == {0, 1, 2}
                    assert len({r["correct"] for r in repeats}) == 1
                correct = sum(r["correct"] for r in rr if r["repeat"] == 0)
                ms = median(r["total_first_logit_ms"] for r in rr)
                reported = bucket["arms"][arm]
                assert correct == reported["correct"]
                assert correct / 64 == reported["accuracy"]
                assert math.isclose(ms, reported["median_total_first_logit_ms"], abs_tol=1e-10)
                point["arms"][arm] = dict(correct=correct, cases=64,
                    accuracy_percent=100 * correct / 64, median_first_logit_seconds=ms / 1000)
            assert by_arm["native"].keys() == by_arm["sparse"].keys()
            saving = median(100 * (1 - by_arm["sparse"][k]["total_first_logit_ms"] /
                                  by_arm["native"][k]["total_first_logit_ms"])
                            for k in by_arm["native"])
            assert math.isclose(saving, bucket["paired"]["sparse_vs_native"]["median_percent_saved"], abs_tol=1e-10)
            point["median_paired_reduction_percent"] = saving
            point["paired_reduction_95pct_case_bootstrap_ci"] = bucket["paired"]["sparse_vs_native"]["case_cluster_95pct_ci_percent_saved"]
            points.append(point)
        datasets.append(dict(study=study["key"], token_geometry=study["geometry"],
            quality_acceptance_passed=study["accepted"], canonical_audit=str(audit_path),
            canonical_audit_sha256=sha(audit_path), output_rows_sha256=sha(rows_path), points=points))
    return dict(checkpoint_sha256=CHECKPOINT, datasets=datasets,
        scope="Synthetic eight-record color recall, not general-language capability",
        sampling="64 different bases per study; shared across lengths within a study; three paired timing repeats",
        timing="Fresh source prefill and cold metadata/cache construction through first answer logit; excludes model loading and full-answer decoding",
        hardware="Transfer: four H100s; native: three H100s; same receiver placement",
        raw_metric_recomputation_passed=True)


def base_figure(kind):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
        "axes.labelcolor": TEXT, "text.color": TEXT, "xtick.color": MUTED,
        "ytick.color": MUTED, "pdf.fonttype": 42, "axes.linewidth": .8})
    fig = plt.figure(figsize=(13.2, 7.6), facecolor="white")
    ax = fig.add_axes([.075, .29, .88, .445])
    fig.text(.075, .953, "LLAMA 3.1 8B  →  QWEN2.5 72B", fontsize=11, color=MUTED, weight="bold")
    title = "Recall accuracy across context sizes" if kind == "quality" else "Less time to the first answer logit"
    subtitle = ("Best accepted 8K result: 95.3% recall vs. 100% native. Longer contexts lose accuracy."
                if kind == "quality" else
                "Best accepted 8K result: 2.18 s → 0.52 s, a 76.2% median paired latency reduction.")
    fig.text(.075, .897, title, fontsize=24, weight="bold")
    fig.text(.075, .854, subtitle, fontsize=12, color=MUTED)
    legend = [Line2D([0], [0], color=COLORS[a], lw=2.4, marker=m, markersize=7, label=l)
              for a,m,l in [("native", "s", "Native Qwen · 3 H100s"), ("sparse", "o", "Sparse KV transfer · 4 H100s")]]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.067, .827), ncol=2,
               frameon=False, fontsize=11, handlelength=2.4, columnspacing=2.2)
    ax.set_xlim(-.4, 7.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#B9C3CB")
    ax.grid(axis="y", color="#E4E8EC", linewidth=.7)
    ax.set_axisbelow(True)
    ax.set_xticks([0, 1, 2, 3, 4.8, 5.8, 6.8], ["1K", "2K", "4K", "8K", "8K", "16K", "32K"])
    ax.tick_params(axis="both", length=0, pad=8)
    ax.axvline(3.9, color="#BBC4CB", lw=1)
    ax.axvspan(5.3, 7.2, color="#FFF3DF", zorder=0)
    ax.text(1.5, 1.035, "ORIGINAL FINAL · 64 BASES", transform=ax.get_xaxis_transform(),
            ha="center", fontsize=10, color=MUTED, weight="bold")
    ax.text(5.8, 1.035, "FRESH EXTENSION · 64 NEW BASES", transform=ax.get_xaxis_transform(),
            ha="center", fontsize=10, color=MUTED, weight="bold")
    ax.text(1.5, -.125, "Nominal prefix length (tokens)", transform=ax.get_xaxis_transform(),
            ha="center", color=MUTED, fontsize=10)
    ax.text(5.8, -.125, "Total token budget*", transform=ax.get_xaxis_transform(),
            ha="center", color=MUTED, fontsize=10)
    fig.text(.075, .183, "Same frozen step-512 mapper in both tests; trained only through 8K.", fontsize=10, weight="bold")
    footer = (
        "Synthetic eight-record recall, not general-language capability. Each study reuses its 64 bases across lengths.\n"
        "The two 8K points are separate tests. *Extension budgets include the question and eight reserved decode tokens.\n"
        + ("Accuracy axis is zoomed (85–104%). The 95% line is the accuracy minimum; other acceptance gates also apply."
           if kind == "quality" else
           "Medians of 192 observations/length: fresh source prefill + cold metadata/cache work through first answer logit.\n"
           "Excludes model loading and full-answer decoding. Same receiver placement; no equal-GPU throughput claim.")
    )
    fig.text(.075, .145, footer, fontsize=9, color=MUTED, va="top", linespacing=1.5)
    return fig, ax


def render(data, kind):
    fig, ax = base_figure(kind)
    for spec, dataset in zip(STUDIES, data["datasets"]):
        extension = dataset["study"] == "fresh_extension"
        for arm, marker in [("native", "s"), ("sparse", "o")]:
            ys = [p["arms"][arm]["accuracy_percent" if kind == "quality" else "median_first_logit_seconds"]
                  for p in dataset["points"]]
            ax.plot(spec["positions"], ys, color=COLORS[arm], marker=marker,
                markerfacecolor="white" if extension else COLORS[arm], markeredgewidth=1.8,
                markersize=7, lw=2.4, linestyle=(0, (4, 3)) if extension else "-", zorder=3)
            if kind == "quality" and arm == "sparse":
                for x, y, point in zip(spec["positions"], ys, dataset["points"]):
                    ax.annotate(f"{y:.1f}%\n{point['arms'][arm]['correct']}/64", (x, y),
                        xytext=(0, -16), textcoords="offset points", ha="center", va="top",
                        fontsize=10, color=COLORS[arm], linespacing=1.4,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=.83, pad=1.5))
            elif kind == "latency":
                for i, (x, y) in enumerate(zip(spec["positions"], ys)):
                    # Small original values are given in the footer inset, so the
                    # linear, zero-based plot stays readable without label collisions.
                    if not extension and i < 3:
                        continue
                    ax.annotate(f"{y:.2f} s", (x, y), xytext=(0, 11 if arm == "native" else -17),
                        textcoords="offset points", ha="center", va="bottom" if arm == "native" else "top",
                        fontsize=11, color=COLORS[arm], weight="bold")
    if kind == "quality":
        ax.set_ylim(85, 104)
        ax.set_yticks([85, 90, 95, 100], ["85%", "90%", "95%", "100%"])
        ax.set_ylabel("Exact-answer accuracy", labelpad=13)
        ax.axhline(95, color=GOLD, lw=1.1, ls=(0, (2, 3)), zorder=1)
        ax.text(.03, 94.5, "95% accuracy minimum", fontsize=9, color=GOLD, va="top")
        for x in (1.5, 5.8):
            ax.text(x, 100.8, "Native: 64/64 at every length", ha="center", fontsize=10, color=COLORS["native"])
        ax.text(6.25, 87.0, "16K / 32K: below quality threshold", ha="center", fontsize=9.5, color=GOLD)
    else:
        ax.set_ylim(0, 13.2)
        ax.set_yticks([0, 3, 6, 9, 12], ["0", "3", "6", "9", "12"])
        ax.set_ylabel("Median first-logit latency (seconds)", labelpad=13)
        ax.text(.02, .81, "Original final, 1K → 2K → 4K", transform=ax.transAxes, fontsize=10, weight="bold")
        for y, arm, label in [(.72, "native", "Native"), (.63, "sparse", "Transfer")]:
            vv = [p["arms"][arm]["median_first_logit_seconds"] for p in data["datasets"][0]["points"][:3]]
            ax.text(.02, y, f"{label}:  " + "  →  ".join(f"{v:.2f} s" for v in vv),
                    transform=ax.transAxes, fontsize=10, color=COLORS[arm])
        ax.text(6.25, 7.8, "16K / 32K extrapolation\nQuality threshold failed", ha="center", fontsize=10,
                color=GOLD, linespacing=1.5, bbox=dict(facecolor="#FFF3DF", edgecolor="none", pad=4))
    paths = []
    for ext in ("png", "pdf"):
        path = HERE / f"best-results-{kind}.{ext}"
        with path.open("xb") as stream:
            fig.savefig(stream, format=ext, dpi=210, facecolor="white")
        paths.append(path)
    plt.close(fig)
    return paths


def main():
    outputs = [HERE / f"best-results-{k}.{e}" for k in ("quality", "latency") for e in ("png", "pdf")]
    outputs += [HERE / "plot-data.json", HERE / "manifest.json"]
    assert not any(p.exists() for p in outputs), "Choose a new output version; preserve previous artifacts"
    data = collect()
    files = []
    for kind in ("quality", "latency"):
        files += render(data, kind)
    (HERE / "plot-data.json").write_text(json.dumps(data, indent=2) + "\n")
    files += [HERE / "plot-data.json", Path(__file__)]
    (HERE / "manifest.json").write_text(json.dumps(dict(
        checkpoint_sha256=CHECKPOINT, raw_metric_recomputation_passed=True,
        files={p.name: sha(p) for p in files}, visual_review="See separate visual-review.json"), indent=2) + "\n")
    print(json.dumps({"validated": True, "output_files": [str(p) for p in files]}, indent=2))


if __name__ == "__main__":
    main()
