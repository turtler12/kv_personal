"""Plot the median cold full-state transfer and native TTFT at each measured length."""

import argparse
import json
import math
import tarfile
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PHASES = [
    ("Small opening", "#b8afa4", ("receiver_clock_handshake", "native_opening_capture")),
    ("Mini prefill + export", "#c7c1b5", ("mini_capture_and_embedding_export",)),
    ("Load source state", "#9cc6da", ("source_and_opening_load",)),
    ("KV map + device copies", "#598970", ("full_state_mapping_and_device_copies",)),
    ("Write target state", "#d39953", ("target_serialization_and_hashing",)),
    ("Small load + tail + first token", "#344856", ("receiver_load_suffix_and_first_token",)),
]


def plot(archive, output):
    by_length = {}
    with tarfile.open(archive) as records:
        for file in records.getmembers():
            if not file.isfile() or not file.name.startswith("measurements/") or not file.name.endswith(".json"):
                continue
            row = json.load(records.extractfile(file))
            if "arm" not in row:
                continue
            if row["status"] != "ok":
                raise ValueError(f"unsuccessful request: {row['uid']}")
            by_length.setdefault(row["prompt_tokens"], {}).setdefault(row["arm"], []).append(row)
    lengths = sorted(by_length)
    if not lengths:
        raise ValueError("no timing records in archive")
    fig, ax = plt.subplots(figsize=(11, 6), facecolor="white")
    fig.subplots_adjust(left=0.08, right=0.96, bottom=0.16, top=0.76)
    for i, length in enumerate(lengths):
        arms = by_length[length]
        mapped, native = arms["mapped"], arms["native-small"]
        if len(mapped) != 3 or {r["uid"] for r in mapped} != {r["uid"] for r in native} or len(native) != 3:
            raise ValueError("expected three matched prompts per length")
        row = sorted(mapped, key=lambda r: r["client_ttft_ms"])[1]
        pos, total = i - 0.10, 0.0
        for label, color, keys in PHASES:
            seconds = sum(row["phases_ms"][k] for k in keys) / 1000
            ax.bar(pos, seconds, bottom=total, width=0.34, color=color, label=label if i == 0 else None)
            total += seconds
        if not math.isclose(total, row["client_ttft_ms"] / 1000, abs_tol=0.005):
            raise ValueError("phases do not sum to measured TTFT")
        ax.text(pos, total + 0.35, f"{total:.2f} s", ha="center", weight="bold")
        baseline = median(r["client_ttft_ms"] for r in native) / 1000
        ax.plot([i + 0.13, i + 0.43], [baseline] * 2, color="#17191c", lw=3, label="Native Small" if i == 0 else None)
        ax.text(i + 0.28, baseline + 0.4, f"{baseline:.2f} s", ha="center", color="#17191c")
    ax.set_xticks(range(len(lengths)), [f"{n // 1024}K" for n in lengths])
    ax.set_xlabel("Prompt length in tokens")
    ax.set_ylabel("Time to first token (seconds)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e7e5df")
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Inkling Mini → Small   |   Cold prefill with a fixed 64-token tail", x=0.075, ha="left", weight="bold"
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.068, 0.92), ncol=3, frameon=False, fontsize=9)
    fig.text(
        0.078,
        0.025,
        "Three paired prompts per length on eight H100s. Each stack is the measured transfer request at the median TTFT. Lines show native medians.",
        fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.archive, args.output)
