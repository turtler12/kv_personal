"""Plot matched benchmark quality and latency from existing result artifacts.

Run from any directory. Does not execute models or change source results.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LLAMA = ROOT / "results/llama-8b-to-70b-kv-transfer"
QASPER = ROOT / "results/onetriangle-qwen-generalization-20261004"
SOURCES: dict[str, dict[str, str]] = {}


def read(path: Path) -> dict:
    raw = path.read_bytes()
    SOURCES[str(path.relative_to(ROOT))] = {
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    return json.loads(raw)


def paired_rows(artifact: dict, expected: int) -> dict[str, list[dict]]:
    assert artifact.get("complete") is True
    groups: dict[str, list[dict]] = {}
    for row in artifact["rows"]:
        groups.setdefault(row["variant"], []).append(row)
    assert set(groups) == {"target_native", "saliency_repaired_kv"}
    ids = []
    for arm, rows in groups.items():
        assert len(rows) == expected
        case_ids = {row["case_id"] for row in rows}
        assert len(case_ids) == expected
        ids.append(case_ids)
        for row in rows:
            latency = row["ttft_ms"]
            assert math.isfinite(latency) and latency > 0
            # RULER measures an outer wall timer; the choice runners sum phases.
            # Allow only small measured orchestration overhead between phases.
            assert math.isclose(
                sum(row["phase_timings_ms"].values()), latency,
                rel_tol=0.005, abs_tol=1,
            ), (arm, row["case_id"], "phase sum differs materially from TTFT")
            if "generation_truncated" in row:
                assert row["generation_truncated"] is False
            if arm == "saliency_repaired_kv":
                assert row["cache_mode"] == "sparse_exact"
                if "mapper_sha256" in row:
                    assert row["mapper_sha256"] is None
                    assert row["full_mapped_cache_created"] is False
                else:
                    assert artifact["mapper"]["used"] is False
                assert any(key.startswith("source_full_") for key in row["phase_timings_ms"])
    assert ids[0] == ids[1]
    return groups


def selected_point(arm: str, rows: list[dict], score: float) -> dict:
    return {
        "arm": arm,
        "label": "Native 70B" if arm == "target_native" else "Selected context",
        "kind": "native" if arm == "target_native" else "selection",
        "quality": score,
        "n": len(rows),
        "median_ttft_seconds": statistics.median(row["ttft_ms"] for row in rows) / 1000,
        "mean_ttft_seconds": statistics.mean(row["ttft_ms"] for row in rows) / 1000,
    }


def load_panels() -> list[dict]:
    acceptance = read(LLAMA / "final/acceptance-v2.json")
    assert acceptance["passed"] is True
    helmet = read(LLAMA / "remote/helmet-longqa-full229-target.json")
    helmet_report = read(LLAMA / "remote/helmet-longqa-full229-report.json")
    helmet_rows = paired_rows(helmet, 229)
    official = helmet_report["official_10_token_greedy_audit"]
    panels = [{
        "id": "helmet", "title": "HELMET / InfiniteBench LongQA",
        "subtitle": "229 questions · 54.8–61.2K document tokens",
        "metric": "Answer accuracy (%)",
        "note": "Official 10-token greedy scoring · Llama 8B + 70B NF4",
        "points": [selected_point(arm, rows, 100 * official[key]["accuracy"])
                   for arm, key in [("target_native", "native"), ("saliency_repaired_kv", "candidate")]
                   for rows in [helmet_rows[arm]]],
    }]

    longbench = read(LLAMA / "remote/sparse-exact-longbench-v2-holdout-clean2-131k-final.json")
    longbench_rows = paired_rows(longbench, 60)
    points = []
    for arm, rows in longbench_rows.items():
        score = statistics.mean(row["correct"] for row in rows)
        assert math.isclose(score, longbench["report"]["variants"][arm]["accuracy"])
        points.append(selected_point(arm, rows, 100 * score))
    panels.append({
        "id": "longbench", "title": "LongBench v2 · 60-question holdout",
        "subtitle": "60 questions · 9.9–130.6K document tokens",
        "metric": "Answer accuracy (%)",
        "note": "Constrained A–D answers · Llama 8B + 70B NF4",
        "points": points,
    })

    qasper = read(QASPER / "qasper-report.json")
    points = []
    for arm, label, kind in [
        ("target_native", "Native 32B", "native"),
        ("mapped", "KV transfer", "mapping"),
        ("source_native", "Native 8B", "source"),
    ]:
        metrics = qasper["metrics"][arm]
        assert metrics["questions"] == 32 and metrics["truncated"] == 0
        points.append({
            "arm": arm, "label": label, "kind": kind, "n": 32,
            "quality": 100 * metrics["answer_f1"],
            "median_ttft_seconds": metrics["median_full_first_token_ms"] / 1000,
            "mean_ttft_seconds": None,
        })
    panels.append({
        "id": "qasper", "title": "QASPER · paper question answering",
        "subtitle": "32 questions · 1.2–9.0K document tokens",
        "metric": "Answer F1 (0–100)",
        "note": "Qwen3 8B → 32B · shared-GPU timing is descriptive",
        "points": points,
    })

    return panels


COLORS = {"native": "#343434", "selection": "#16817A", "mapping": "#8653A2", "source": "#718092"}
MARKERS = {"native": "s", "selection": "D", "mapping": "^", "source": "o"}


def make_plot(panels: list[dict]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 7.4))
    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.30, top=0.74, wspace=0.28)
    fig.suptitle("Benchmark quality vs first-token latency", x=0.055, y=0.96,
                 ha="left", fontsize=22, fontweight="bold")
    fig.text(0.055, 0.908, "Higher and farther left is better. Compare systems within each panel.",
             fontsize=12, color="#555555")
    fig.text(0.055, 0.861,
             "Selected context: source chooses text; target recomputes it.  |  KV transfer: learned cache mapping.",
             fontsize=11, color="#555555")

    for ax, panel, letter in zip(axes.flat, panels, "ABC", strict=True):
        ax.set_title(f"{letter}  {panel['title']}", loc="left", fontsize=13, fontweight="bold", pad=35)
        ax.text(0, 1.045, panel["subtitle"], transform=ax.transAxes, fontsize=10.5, color="#555555")
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        largest_x = max(point["median_ttft_seconds"] for point in panel["points"])
        ax.set_xlim(0, largest_x * 1.18)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xlabel("Median first-token latency (seconds)", labelpad=8)
        ax.set_ylabel(panel["metric"])
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.7, zorder=0)
        ax.tick_params(length=3, color="#999999")

        native = next(point for point in panel["points"] if point["kind"] == "native")
        candidate = next(point for point in panel["points"] if point["kind"] in {"selection", "mapping"})
        ax.annotate("", xy=(candidate["median_ttft_seconds"], candidate["quality"]),
                    xytext=(native["median_ttft_seconds"], native["quality"]),
                    arrowprops={"arrowstyle": "->", "color": "#B0B0B0", "lw": 1.3,
                                "shrinkA": 10, "shrinkB": 10}, zorder=1)
        for point in panel["points"]:
            x, y, kind = point["median_ttft_seconds"], point["quality"], point["kind"]
            ax.scatter(x, y, s=95, marker=MARKERS[kind], color=COLORS[kind],
                       edgecolors="white", linewidths=0.8, zorder=3)
            if kind == "native":
                offset, ha = (-8, 13), "right"
            elif kind == "source":
                offset, ha = (-15, 16), "center"
            elif kind == "mapping":
                offset, ha = (12, -35), "left"
            else:
                offset, ha = (8, 13), "left"
            quality = f"{y:.1f}"
            latency = f"{x:.3f}" if x < 1 else f"{x:.2f}"
            ax.annotate(f"{point['label']}\n{quality} · {latency} s", (x, y), xytext=offset,
                        textcoords="offset points", ha=ha, va="bottom", fontsize=10.5,
                        color=COLORS[kind], linespacing=1.45)
        ax.text(0, -0.30, panel["note"], transform=ax.transAxes, fontsize=9.8, color="#555555")

    fig.text(0.055, 0.127,
             "Each point pairs quality with latency on the same benchmark cases. Latency is the median across cases, not the mean.",
             fontsize=10, color="#444444")
    fig.text(0.055, 0.096,
             "Source prefill and selection/mapping are included; model loading and transport are excluded. Choice tasks time answer logits.",
             fontsize=10, color="#444444")
    fig.text(0.055, 0.065,
             "Point estimates only. Llama QA selection arms also blend source-choice logits. Different model pairs and context lengths have separate axes.",
             fontsize=10, color="#444444")
    fig.text(0.055, 0.026,
             "Sources: local Llama HELMET/LongBench and QASPER result artifacts; exact paths and SHA-256 in plot-data.json · compiled 2026-10-06",
             fontsize=9, color="#666666")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(HERE / f"benchmark-quality-vs-latency.{suffix}", dpi=200, facecolor="white")
    plt.close(fig)


def main() -> None:
    panels = load_panels()
    output = {"latency_statistic": "median across matched benchmark cases",
              "panels": panels, "sources": SOURCES}
    (HERE / "plot-data.json").write_text(json.dumps(output, indent=2) + "\n")
    with (HERE / "plot-data.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["benchmark", "metric", "arm", "kind", "n", "quality", "median_ttft_seconds", "mean_ttft_seconds"])
        writer.writeheader()
        for panel in panels:
            for point in panel["points"]:
                writer.writerow({"benchmark": panel["title"], "metric": panel["metric"],
                                 **{key: point[key] for key in writer.fieldnames[2:]}})
    make_plot(panels)
    print(json.dumps({"panels": len(panels), "points": sum(len(p["points"]) for p in panels),
                      "figure": str(HERE / "benchmark-quality-vs-latency.png")}, indent=2))


if __name__ == "__main__":
    main()
