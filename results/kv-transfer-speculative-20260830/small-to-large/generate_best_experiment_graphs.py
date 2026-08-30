#!/usr/bin/env python3
"""Render three complementary views of the best small-to-large experiment."""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

plt.rcParams["svg.hashsalt"] = "kv-transfer-best-experiment-v1"

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "direct-wikitext-8k-4prompt-repair256-k1.json"

ARM_ORDER = [
    "native_draft_greedy",
    "native_target_greedy",
    "cached_speculative_greedy",
    "mapped_cache_approximate_speculative",
    "hybrid_exact_revalidation",
]
ARM_LABELS = {
    "native_draft_greedy": "Native 8B",
    "native_target_greedy": "Native 32B",
    "cached_speculative_greedy": "Ordinary exact spec",
    "mapped_cache_approximate_speculative": "Mapped verifier",
    "hybrid_exact_revalidation": "Mapped + exact revalidation",
}
COLORS = {
    "native_draft_greedy": "#45D6A8",
    "native_target_greedy": "#F2C14E",
    "cached_speculative_greedy": "#56A8FF",
    "mapped_cache_approximate_speculative": "#FF5D8F",
    "hybrid_exact_revalidation": "#A982FF",
}
PROMPTS = ["WikiText A", "WikiText B", "WikiText C", "WikiText D"]


def median(rows: list[dict], key: str) -> float:
    return float(statistics.median(float(row[key]) for row in rows))


def load() -> tuple[dict, list[dict], dict[tuple[int, str], list[dict]]]:
    payload = json.loads(INPUT.read_text())
    rows = payload["results"]
    grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["prompt_index"]), row["arm"])].append(row)
    assert payload["status"] == "complete"
    assert len(rows) == 40
    assert all(len(grouped[(prompt, arm)]) == 2 for prompt in range(4) for arm in ARM_ORDER)
    return payload, rows, grouped


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(
        ROOT / f"{stem}.svg",
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        metadata={"Date": None},
    )
    fig.savefig(ROOT / f"{stem}.png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def latency_fingerprint(grouped: dict[tuple[int, str], list[dict]]) -> None:
    """Dark neon dual-panel line chart of every latency output."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.5), facecolor="#07111F")
    fig.subplots_adjust(top=0.76, bottom=0.18, left=0.08, right=0.97, wspace=0.18)
    x = np.arange(4)
    for ax, key, title in zip(
        axes,
        ("ttft_ms", "total_latency_ms"),
        ("Time to first token", "End-to-end latency"),
        strict=True,
    ):
        ax.set_facecolor("#0B1829")
        for arm in ARM_ORDER:
            values = [median(grouped[(i, arm)], key) for i in range(4)]
            width = 3.8 if arm == "mapped_cache_approximate_speculative" else 2.1
            size = 90 if arm == "mapped_cache_approximate_speculative" else 48
            ax.plot(x, values, color=COLORS[arm], linewidth=width, alpha=0.96, zorder=3)
            ax.scatter(x, values, color=COLORS[arm], s=size, edgecolor="#07111F", linewidth=1.4, zorder=4)
            if arm == "mapped_cache_approximate_speculative":
                for xi, value in zip(x, values, strict=True):
                    ax.annotate(
                        f"{value:.0f} ms",
                        (xi, value),
                        xytext=(0, 11),
                        textcoords="offset points",
                        ha="center",
                        color="#FFD4E1",
                        fontsize=9,
                        fontweight="bold",
                    )
        ax.set_title(title, color="white", fontsize=17, fontweight="bold", pad=14)
        ax.set_xticks(x, PROMPTS, color="#D7E4F5", fontsize=11)
        ax.tick_params(axis="y", colors="#B5C7DE")
        ax.grid(axis="y", color="#29415E", alpha=0.55, linewidth=0.8)
        ax.spines[:].set_visible(False)
        ax.set_ylabel("Milliseconds, lower is better", color="#B5C7DE", fontsize=11)
        ax.set_ylim(bottom=0)
    handles = [
        Line2D([0], [0], color=COLORS[arm], marker="o", linewidth=3, label=ARM_LABELS[arm])
        for arm in ARM_ORDER
    ]
    legend = fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=10)
    for text in legend.get_texts():
        text.set_color("#D7E4F5")
    fig.text(0.5, 0.94, "THE LATENCY FINGERPRINT", ha="center", color="#FF5D8F", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.885, "Every arm across every held-out 8K prompt", ha="center", color="white", fontsize=24, fontweight="bold")
    fig.text(
        0.5,
        0.825,
        "The mapped verifier consistently halves TTFT, but verification and rejection costs erase the total-latency gain.",
        ha="center",
        color="#B5C7DE",
        fontsize=11,
    )
    save(fig, "best_experiment_1_latency_fingerprint")


def efficiency_constellation(grouped: dict[tuple[int, str], list[dict]]) -> None:
    """Editorial bubble chart combining TTFT, TPS, and total latency."""
    fig, ax = plt.subplots(figsize=(15, 9), facecolor="#F5F0E8")
    ax.set_facecolor("#F5F0E8")
    markers = ["o", "s", "^", "D"]
    all_total = [median(grouped[(i, arm)], "total_latency_ms") for arm in ARM_ORDER for i in range(4)]
    max_total = max(all_total)
    for arm in ARM_ORDER:
        for prompt in range(4):
            rs = grouped[(prompt, arm)]
            ttft = median(rs, "ttft_ms")
            tps = median(rs, "committed_tokens_per_second")
            total = median(rs, "total_latency_ms")
            size = 170 + 950 * (total / max_total)
            ax.scatter(
                ttft,
                tps,
                s=size,
                marker=markers[prompt],
                facecolor=COLORS[arm],
                edgecolor="#1C2733",
                linewidth=1.2,
                alpha=0.82,
                zorder=3,
            )
        cx = statistics.mean(median(grouped[(i, arm)], "ttft_ms") for i in range(4))
        cy = statistics.mean(median(grouped[(i, arm)], "committed_tokens_per_second") for i in range(4))
        offset = {
            "native_draft_greedy": (15, 0.7),
            "native_target_greedy": (20, 0.4),
            "cached_speculative_greedy": (12, 0.4),
            "mapped_cache_approximate_speculative": (25, 1.0),
            "hybrid_exact_revalidation": (20, -0.8),
        }[arm]
        ax.annotate(
            ARM_LABELS[arm],
            (cx, cy),
            xytext=offset,
            textcoords="offset points",
            color="#1C2733",
            fontsize=10,
            fontweight="bold",
        )
    ax.annotate(
        "BETTER",
        xy=(0.08, 0.91),
        xytext=(0.23, 0.76),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", color="#147D64", lw=2.2),
        color="#147D64",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("TTFT in milliseconds  ← lower", fontsize=12, color="#263442")
    ax.set_ylabel("Committed tokens per second  → higher", fontsize=12, color="#263442")
    ax.grid(color="#D6CEC1", linewidth=0.8, alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#7E7468")
    ax.tick_params(colors="#514A43")
    prompt_handles = [
        Line2D([0], [0], marker=markers[i], linestyle="none", markerfacecolor="#838D97", markeredgecolor="#1C2733", markersize=10, label=PROMPTS[i])
        for i in range(4)
    ]
    size_handles = [
        plt.scatter([], [], s=size, color="#C7BFB2", edgecolor="#1C2733", label=label)
        for size, label in [(300, "~1.5 s total"), (700, "~3.5 s total"), (1150, "~6 s total")]
    ]
    first = ax.legend(handles=prompt_handles, title="Prompt", loc="upper right", frameon=False, fontsize=9)
    ax.add_artist(first)
    ax.legend(handles=size_handles, title="Bubble area = total latency", loc="center right", frameon=False, fontsize=9)
    fig.text(0.075, 0.95, "EFFICIENCY CONSTELLATION", fontsize=12, color="#C44569", fontweight="bold")
    fig.text(0.075, 0.895, "Three performance outputs in one view", fontsize=25, color="#1C2733", fontweight="bold")
    fig.text(
        0.075,
        0.847,
        "Position is TTFT vs TPS. Bubble area is end-to-end latency. The mapped verifier moves left, but not up.",
        fontsize=11,
        color="#5D5852",
    )
    fig.subplots_adjust(top=0.79, left=0.09, right=0.96, bottom=0.11)
    save(fig, "best_experiment_2_efficiency_constellation")


def common_prefix(a: list[int], b: list[int]) -> int:
    for i, (left, right) in enumerate(zip(a, b, strict=False)):
        if left != right:
            return i
    return min(len(a), len(b))


def fidelity_ledger(grouped: dict[tuple[int, str], list[dict]]) -> None:
    """Terminal-style exactness ledger plus token-level output barcode."""
    fig = plt.figure(figsize=(16, 9), facecolor="#111315")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.38, top=0.77, bottom=0.10, left=0.10, right=0.96)
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    exact = np.zeros((len(ARM_ORDER), 4))
    acceptance = np.full((len(ARM_ORDER), 4), np.nan)
    for ai, arm in enumerate(ARM_ORDER):
        for prompt in range(4):
            rs = grouped[(prompt, arm)]
            exact[ai, prompt] = sum(bool(row["output_equal_native"]) for row in rs) / len(rs)
            proposed = sum(int(row.get("draft_proposed", 0)) for row in rs)
            if proposed:
                acceptance[ai, prompt] = sum(int(row.get("draft_accepted", 0)) for row in rs) / proposed
    cmap = LinearSegmentedColormap.from_list("fidelity", ["#4A1725", "#AF3B5A", "#1D8A6A"])
    ax.imshow(exact, vmin=0, vmax=1, cmap=cmap, aspect="auto")
    for ai, arm in enumerate(ARM_ORDER):
        for prompt in range(4):
            exact_count = round(exact[ai, prompt] * 2)
            text = f"exact {exact_count}/2"
            if not math.isnan(acceptance[ai, prompt]):
                text += f"\naccept {acceptance[ai, prompt]:.0%}"
            ax.text(prompt, ai, text, ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    ax.set_xticks(range(4), PROMPTS, color="#DDE5EC", fontsize=11)
    ax.set_yticks(range(len(ARM_ORDER)), [ARM_LABELS[a] for a in ARM_ORDER], color="#DDE5EC", fontsize=10)
    ax.tick_params(length=0)
    ax.set_title("Run-level fidelity ledger", loc="left", color="white", fontsize=16, fontweight="bold", pad=13)
    for spine in ax.spines.values():
        spine.set_color("#39434C")
    # Token-level barcode for all eight mapped outputs.
    barcode = []
    labels = []
    prefixes = []
    for prompt in range(4):
        natives = grouped[(prompt, "native_target_greedy")]
        mapped = grouped[(prompt, "mapped_cache_approximate_speculative")]
        for rep, (native, candidate) in enumerate(zip(natives, mapped, strict=True), start=1):
            matches = [int(a == b) for a, b in zip(candidate["token_ids"], native["token_ids"], strict=True)]
            barcode.append(matches)
            labels.append(f"{PROMPTS[prompt]} / run {rep}")
            prefixes.append(common_prefix(candidate["token_ids"], native["token_ids"]))
    barcode_array = np.asarray(barcode)
    token_cmap = LinearSegmentedColormap.from_list("tokens", ["#E6485E", "#5EE6A8"])
    ax2.imshow(barcode_array, vmin=0, vmax=1, cmap=token_cmap, aspect="auto", interpolation="nearest")
    ax2.set_yticks(range(8), [f"{label}   prefix={prefix}" for label, prefix in zip(labels, prefixes, strict=True)], color="#DDE5EC", fontsize=9)
    ax2.set_xticks([0, 3, 7, 15, 23, 31], ["1", "4", "8", "16", "24", "32"], color="#DDE5EC")
    ax2.tick_params(length=0)
    ax2.set_xlabel("Generated token position", color="#AEB8C1", fontsize=10)
    ax2.set_title("Mapped output vs native 32B token barcode   green = match, red = mismatch", loc="left", color="white", fontsize=14, fontweight="bold", pad=12)
    for spine in ax2.spines.values():
        spine.set_color("#39434C")
    fig.text(0.10, 0.95, "FIDELITY LEDGER", color="#5EE6A8", fontsize=12, fontweight="bold")
    fig.text(0.10, 0.895, "Fast first token, different model behavior", color="white", fontsize=25, fontweight="bold")
    fig.text(
        0.10,
        0.84,
        "The exact arms stay green. The mapped verifier is 0/8 exact and diverges within 0 to 2 tokens despite 75.8% draft agreement.",
        color="#AEB8C1",
        fontsize=11,
    )
    save(fig, "best_experiment_3_fidelity_ledger")


def gallery() -> None:
    cards = [
        ("01", "Latency fingerprint", "Every arm and prompt, split into TTFT and total latency.", "best_experiment_1_latency_fingerprint.svg"),
        ("02", "Efficiency constellation", "TTFT, committed TPS, and total latency in one performance map.", "best_experiment_2_efficiency_constellation.svg"),
        ("03", "Fidelity ledger", "Exactness, acceptance, and all 32 token decisions for every mapped run.", "best_experiment_3_fidelity_ledger.svg"),
    ]
    body = "\n".join(
        f'<section><div class="num">{num}</div><div><h2>{title}</h2><p>{desc}</p></div><img src="{src}" alt="{title}"></section>'
        for num, title, desc, src in cards
    )
    (ROOT / "best_experiment_graph_gallery.html").write_text(
        f"""<!doctype html><html><head><meta charset="utf-8"><title>Best mapped-verifier experiment</title>
<style>body{{margin:0;background:#080d14;color:#edf3f8;font-family:Inter,system-ui,sans-serif}}main{{max-width:1500px;margin:auto;padding:56px 34px}}h1{{font-size:46px;margin:0}}header p{{color:#aebdca;font-size:18px;max-width:900px}}section{{margin-top:58px;border-top:1px solid #283746;padding-top:28px;display:grid;grid-template-columns:72px 1fr;gap:0 18px}}.num{{font-size:42px;color:#ff5d8f;font-weight:800}}h2{{font-size:28px;margin:4px 0}}section p{{color:#aebdca;margin-top:7px}}img{{grid-column:1/3;width:100%;margin-top:22px;border-radius:13px;box-shadow:0 22px 60px #0009}}</style></head><body><main><header><h1>Best small-to-large KV experiment</h1><p>Qwen3-8B prompt prefill, direct KV expansion into Qwen3-32B, 256-token target repair, proposal width 1. Four held-out 8K WikiText prompts, two measured repetitions.</p></header>{body}</main></body></html>"""
    )
    for num, title, desc, src in cards:
        standalone = ROOT / f"best_experiment_{num}_standalone.html"
        standalone.write_text(
            f"""<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>
<style>html,body{{margin:0;min-height:100%;background:#080d14;color:#edf3f8;font-family:Inter,system-ui,sans-serif}}main{{max-width:1600px;margin:auto;padding:36px}}a{{color:#ff87aa}}h1{{margin:6px 0;font-size:36px}}p{{color:#aebdca;font-size:17px}}img{{display:block;width:100%;margin-top:24px;border-radius:13px;box-shadow:0 22px 60px #0009}}</style></head><body><main><a href="best_experiment_graph_gallery.html">← All three graphs</a><h1>{num}. {title}</h1><p>{desc}</p><img src="{src}" alt="{title}"></main></body></html>"""
        )


def main() -> None:
    _, _, grouped = load()
    latency_fingerprint(grouped)
    efficiency_constellation(grouped)
    fidelity_ledger(grouped)
    gallery()
    print(json.dumps({"status": "complete", "graphs": 3, "source": str(INPUT)}))


if __name__ == "__main__":
    main()
