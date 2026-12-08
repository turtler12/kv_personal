"""Render measured Inkling latency with auditable, additive request phases."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PHASES = ["selection_ms", "donor_and_opening_ms", "mapping_and_staging_ms", "receiver_ms", "other_client_ms"]
COLORS = ["#d8ad6b", "#c8c3ba", "#56866b", "#202321", "#99a6b1"]
LABELS = ["Select evidence", "Mini + native opening", "KV map + staging", "Small to first token", "Other client work"]


def read_json(path):
    return json.loads(path.read_text())


def phases(record):
    if record["arm"] == "native-fallback":
        return dict(zip(PHASES, [0, 0, 0, record["client_ttft_ms"], 0], strict=False))
    selection = record["full_original_lexical_preprocessing_ms"]
    if "concurrent_work" in record:
        donor = record["concurrent_work"]["joined_wall_ms"]
    else:
        donor = record["native_head_capture_ms"] + record["bounded_donor_capture_and_qkv_proof_ms"]
    values = [selection, donor, record["mapping_wall_ms"], record["receiver_suffix_to_first_token_ms"]]
    residual = record["client_ttft_ms"] - sum(values)
    if residual < -0.01:
        raise ValueError("phase clocks overlap or exceed the recorded client total")
    return dict(zip(PHASES, [*values, max(0, residual)], strict=False))


def collect(results):
    raw = read_json(results / "latency-figure/raw-sweep-records.json")
    records = raw["records"]
    rows = []
    for length in sorted({r["context_tokens"] for r in records}):
        group = [r for r in records if r["context_tokens"] == length]
        native = {r["uid"]: r for r in group if r["arm"] == "native-small"}
        candidates = [r for r in group if r["arm"] != "native-small"]
        if len(native) != 3 or len(candidates) != 3:
            raise ValueError("each raw length must have all three matched requests")
        for r in candidates:
            n = native[r["uid"]]
            if r["original_input_ids_sha256"] != n["original_input_ids_sha256"]:
                raise ValueError("unmatched original inputs")
            rows.append(
                dict(
                    panel="earlier_raw_sweep",
                    context_tokens=length,
                    actual_prompt_tokens=r["prompt_tokens"],
                    uid=r["uid"],
                    route=r["arm"],
                    candidate_ms=r["client_ttft_ms"],
                    native_ms=n["client_ttft_ms"],
                    **phases(r),
                    source=r["source_path"],
                    source_sha256=r["source_sha256"],
                    native_source=n["source_path"],
                    native_source_sha256=n["source_sha256"],
                )
            )
    for length in (128, 256):
        path = results / f"anchor-ruler/{length}k/paired.jsonl"
        for line in path.read_bytes().splitlines():
            r = json.loads(line)
            t = r["timing"]
            assert t["policy"]["name"] == "linked-rare-phrase-3072-v2"
            assert t["original_router"]["route"] == "transfer"
            assert r["original_input_ids_sha256"] == t["original_input_ids_sha256"]
            rows.append(
                dict(
                    panel="confirmation_candidate_ruler",
                    context_tokens=length * 1024,
                    actual_prompt_tokens=t["prompt_tokens"],
                    uid=r["uid"],
                    route="transfer",
                    candidate_ms=r["mapped_client_ttft_ms"],
                    native_ms=r["stock_client_ttft_ms"],
                    **phases(t),
                    source=str(path.relative_to(results)),
                    source_sha256=hashlib.sha256(line).hexdigest(),
                    native_source="same joined paired row",
                    native_source_sha256=hashlib.sha256(line).hexdigest(),
                )
            )
    return rows, raw["overnight_status"]


def aggregate(rows, panel, length, statistic):
    subset = [r for r in rows if r["panel"] == panel and r["context_tokens"] == length]
    assert len(subset) == 3
    if statistic == "mean":
        values = {k: mean(r[k] for r in subset) for k in [*PHASES, "candidate_ms", "native_ms"]}
    else:
        middle = sorted(subset, key=lambda r: r["candidate_ms"])[1]
        values = {k: middle[k] for k in [*PHASES, "candidate_ms"]}
        values["native_ms"] = median(r["native_ms"] for r in subset)
    assert abs(sum(values[k] for k in PHASES) - values["candidate_ms"]) < 1e-6
    return values


def label(seconds):
    return f"{seconds:.2f}s" if seconds < 1 else f"{seconds:.1f}s"


def bars(ax, x, values, log=False):
    bottom = 0.0
    for phase, color in zip(PHASES, COLORS, strict=False):
        height = values[phase] / 1000
        ax.bar(x, height, bottom=bottom, width=0.47, color=color, edgecolor="white", linewidth=0.55, zorder=3)
        bottom += height
    native = values["native_ms"] / 1000
    ax.hlines(native, x - 0.32, x + 0.32, color="#131715", linewidth=3, zorder=5)
    ax.annotate(
        label(bottom),
        (x, bottom),
        xytext=(0, 7),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=12,
        weight="bold",
        color="#345f49",
    )
    if log and native < bottom * 1.4:
        ax.annotate(
            label(native),
            (x + 0.32, native),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=10,
            color="#171b18",
            weight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.5),
        )
    else:
        ax.annotate(
            label(native),
            (x, native),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            color="#171b18",
            weight="bold",
        )


def draw(rows, output):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b9bab7",
            "xtick.color": "#4c514d",
            "ytick.color": "#6a706b",
            "axes.labelcolor": "#4c514d",
            "savefig.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(14, 11.4), gridspec_kw={"height_ratios": [1, 1.15]})
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.15, top=0.75, hspace=0.55)
    fig.text(0.075, 0.963, "Prefill path latency by context length", fontsize=23, weight="bold", color="#202923")
    fig.text(
        0.075,
        0.928,
        "Inkling 2 Mini → Small  ·  measured time to first token  ·  one eight-H100 host",
        fontsize=12,
        color="#626a64",
    )
    handles = [Patch(facecolor=c, label=l) for c, l in zip(COLORS, LABELS, strict=False)]
    handles.append(Line2D([0], [0], color="#131715", linewidth=3, label="Native Small TTFT"))
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.068, 0.901),
        ncol=3,
        frameon=False,
        columnspacing=2.8,
        handlelength=2,
        fontsize=11,
    )
    for ax in axes:
        ax.grid(axis="y", color="#e9eae6", linewidth=0.9, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, pad=9)
        ax.set_ylabel("Time to first token")
    ax = axes[0]
    ax.set_title("Current quality candidate · repeated-phrase selector", loc="left", fontsize=14, pad=34, weight="bold")
    ax.text(
        0,
        1.04,
        "Mean of 3 distinct RULER prompts per length; compiled standalone native control",
        transform=ax.transAxes,
        fontsize=10.5,
        color="#666e67",
    )
    for x, length in enumerate((131072, 262144)):
        value = aggregate(rows, "confirmation_candidate_ruler", length, "mean")
        bars(ax, x, value)
        speed = value["native_ms"] / value["candidate_ms"]
        ax.text(
            x,
            0.94,
            f"{speed:.2f}×",
            transform=ax.get_xaxis_transform(),
            ha="center",
            fontsize=12,
            weight="bold",
            color="#345f49",
        )
    ax.axvspan(1.55, 3.45, color="#f5f6f2", zorder=0)
    ax.text(
        2.5,
        6.6,
        "Scheduled overnight\n512K and 1,048,575 input tokens",
        ha="center",
        fontsize=12,
        color="#73796f",
        linespacing=1.6,
    )
    ax.set_xlim(-0.6, 3.45)
    ax.set_ylim(0, 15.3)
    ax.set_xticks(range(4), ["128K", "256K", "512K", "1M − 1"])
    ax.set_yticks([0, 5, 10, 15], ["0", "5s", "10s", "15s"])
    ax = axes[1]
    ax.set_title("Earlier raw-text sweep · bounded lexical selector", loc="left", fontsize=14, pad=34, weight="bold")
    ax.text(
        0,
        1.045,
        "Median of 3 prompts per length; co-resident native control · logarithmic time axis",
        transform=ax.transAxes,
        fontsize=10.5,
        color="#666e67",
    )
    lengths = (1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
    for x, length in enumerate(lengths):
        bars(ax, x, aggregate(rows, "earlier_raw_sweep", length, "median"), log=True)
    ax.set_yscale("log")
    ax.set_ylim(0.035, 65)
    ax.set_xlim(-0.6, 7.6)
    ax.set_yticks([0.05, 0.1, 0.5, 1, 5, 10, 50], ["50ms", "100ms", "500ms", "1s", "5s", "10s", "50s"])
    ax.minorticks_off()
    ax.set_xticks(range(8), ["1K\nnative route", "4K", "8K", "16K", "32K", "64K", "128K", "256K"])
    ax.set_xlabel("Original input tokens  ·  K = 1,024", labelpad=12)
    fig.text(
        0.075,
        0.048,
        "Stages include capture, copies and client overhead. Parallel Mini/opening work is counted once. Engine startup is excluded.",
        fontsize=9.5,
        color="#626a64",
    )
    fig.text(
        0.075,
        0.027,
        "Raw-sweep stacks show the median-total request; native marks show the native median. The two panels use different selectors and controls.",
        fontsize=9.5,
        color="#626a64",
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("/Users/medha/Desktop/yc/inkling-results/2026-12-08"))
    parser.add_argument("--output", type=Path, default=Path("docs/inkling/figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, overnight = collect(args.results)
    with (args.output / "latency-by-context.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    draw(rows, args.output / "latency-by-context.png")
    (args.output / "latency-by-context-provenance.json").write_text(
        json.dumps(
            dict(
                requests=len(rows),
                overnight_status=overnight,
                upper_statistic="mean paired request time; phase means are additive",
                lower_statistic="median total; stack phases from median-total request; independently native median",
                phase_scope="selection includes dispatch; map includes staging copies; receiver includes native evidence and first token",
                raw_quality_scope="earlier lexical policy; no raw-input answer-quality score",
                input_csv_sha256=hashlib.sha256((args.output / "latency-by-context.csv").read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Validated {len(rows)} paired records; all phase sums reproduce TTFT")


if __name__ == "__main__":
    main()
