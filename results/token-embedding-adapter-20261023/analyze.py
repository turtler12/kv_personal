#!/usr/bin/env python3
"""Reproduce the token-embedding adapter pilot summary and figure."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"


def load(name: str):
    return json.loads((RAW / name).read_text())


def score(arm: str, bench: str) -> float:
    row = load(f"eval-{arm}-{bench}-n150.json")["rows"][0]
    key = next(k for k in row if k.startswith("A->B"))
    return float(row[key])


def paired() -> dict:
    deltas: list[int] = []
    by_bench = {}
    for bench in ("quality_d50q10_abcd", "contractnli_d50q10_abcd"):
        rows = []
        for arm in ("baseline", "embedding"):
            data = load(f"cache-{arm}-{bench}.json")
            rows.append({v["components"]["exact_id"]: int(v["value"]["correct"]) for v in data.values()})
        ids = sorted(set(rows[0]) & set(rows[1]))
        diff = [rows[1][i] - rows[0][i] for i in ids]
        deltas.extend(diff)
        by_bench[bench] = {
            "n": len(ids),
            "baseline": sum(rows[0][i] for i in ids) / len(ids),
            "embedding": sum(rows[1][i] for i in ids) / len(ids),
            "delta": sum(diff) / len(diff),
            "wins": diff.count(1),
            "losses": diff.count(-1),
            "ties": diff.count(0),
        }
    rng = random.Random(0)
    n = len(deltas)
    boots = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(10_000))
    return {
        "by_benchmark": by_bench,
        "pooled": {
            "n": n,
            "delta": sum(deltas) / n,
            "ci95": [boots[249], boots[9749]],
            "probability_positive": sum(v > 0 for v in boots) / len(boots),
            "wins": deltas.count(1),
            "losses": deltas.count(-1),
            "ties": deltas.count(0),
        },
    }


def fit_stats(arm: str) -> dict:
    text = (RAW / f"fit-{arm}.log").read_text()
    params = int(re.search(r"trainable params ([\d,]+)", text).group(1).replace(",", ""))
    base = float(re.search(r"base \(step -1\) heldout KL=([0-9.]+)", text).group(1))
    curve = [(int(s), float(v)) for s, v in re.findall(r"step (\d+)/\d+ .*?best heldout KL=([0-9.]+)", text)]
    peak = max(float(v) for v in re.findall(r"gpu_peak alloc=([0-9.]+)GiB", text))
    return {"trainable_params": params, "base_heldout_kl": base, "curve": curve,
            "best_heldout_kl": min(v for _, v in curve), "gpu_peak_gib": peak,
            "wall_seconds": int((RAW / f"fit-{arm}-seconds.txt").read_text())}


def ttft(arm: str) -> dict:
    row = load(f"ttft-{arm}-32k.json")["lengths"]["32768"]["anchor"]["128"]
    return {"p50_ms": row["transfer_ms_p50"], "all_ms": row["transfer_ms_all"],
            "prefill_plus_map_p50_ms": row["prefill_plus_map_ms_p50"]}


def main() -> None:
    quality = {
        arm: {
            "quality": score(arm, "quality_d50q10"),
            "contractnli": score(arm, "contractnli_d50q10"),
        }
        for arm in ("baseline", "embedding")
    }
    for values in quality.values():
        values["pooled"] = (values["quality"] + values["contractnli"]) / 2
    fits = {arm: fit_stats(arm) for arm in ("baseline", "embedding")}
    timing = {arm: ttft(arm) for arm in ("baseline", "embedding")}
    summary = {"quality": quality, "paired": paired(), "fit": fits, "ttft_32k_m128": timing}
    summary["ttft_32k_m128"]["relative_overhead"] = (
        timing["embedding"]["p50_ms"] / timing["baseline"]["p50_ms"] - 1
    )
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    labels = ["QuALITY", "ContractNLI", "Pooled"]
    x = np.arange(3)
    width = 0.34
    base = [quality["baseline"][k] for k in ("quality", "contractnli", "pooled")]
    emb = [quality["embedding"][k] for k in ("quality", "contractnli", "pooled")]
    axes[0].bar(x - width / 2, base, width, label="Cache-only", color="#64748B")
    axes[0].bar(x + width / 2, emb, width, label="+ token embeddings", color="#2563EB")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0.35, 0.55)
    axes[0].set_ylabel("Accuracy, n=150")
    axes[0].set_title("Quality: effectively tied")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=.3)

    for arm, color, label, marker, linestyle in (
        ("baseline", "#64748B", "Cache-only", "s", "--"),
        ("embedding", "#2563EB", "+ token embeddings", "o", "-"),
    ):
        c = fits[arm]["curve"]
        axes[1].plot([0] + [s for s, _ in c], [fits[arm]["base_heldout_kl"]] + [v for _, v in c],
                     marker=marker, linestyle=linestyle, linewidth=2, color=color, label=label)
    axes[1].set_xlabel("Training step")
    axes[1].set_ylabel("Best held-out KL")
    axes[1].set_title("No held-out KL gain")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=.3)

    vals = [timing["baseline"]["p50_ms"], timing["embedding"]["p50_ms"]]
    axes[2].bar([0, 1], vals, color=["#64748B", "#2563EB"])
    axes[2].set_xticks([0, 1], ["Cache-only", "+ embeddings"])
    axes[2].set_ylabel("32K TTFT, ms")
    axes[2].set_title(f"TTFT +{summary['ttft_32k_m128']['relative_overhead'] * 100:.1f}%")
    axes[2].grid(axis="y", alpha=.3)
    fig.suptitle("Qwen2.5 3B→72B token-embedding adapter pilot", fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(ROOT / "token-embedding-pilot.png", dpi=180, bbox_inches="tight")
    fig.savefig(ROOT / "token-embedding-pilot.svg", bbox_inches="tight")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
