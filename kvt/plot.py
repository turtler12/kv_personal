"""Heatmap of accuracy over (prefill x decode) models, per benchmark, read from cache.

Diagonal (prefill==decode) = native accuracy (A->A / B->B); off-diagonal = A->B transfer.
Missing (prefill, decode) runs are left blank. Greens colormap (higher = greener), with
the numeric accuracy drawn in each filled cell. One figure per benchmark; the axes ticks
are exactly the model set passed in.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import cache as cache_mod


def _mean_correct(rows: list[dict[str, Any]]) -> float | None:
    vals = [r["value"].get("correct") for r in rows]
    vals = [float(v) for v in vals if isinstance(v, bool)]
    return float(np.mean(vals)) if vals else None


def native_accuracy(model: str, benchmark: str) -> float | None:
    return _mean_correct(list(cache_mod.native_cache(model, benchmark).data.values()))


def transfer_accuracy(prefill: str, decode: str, benchmark: str, *, arm: str = "A->B") -> float | None:
    rows = [
        r for r in cache_mod.transfer_cache(prefill, decode, benchmark).data.values()
        if r.get("components", {}).get("arm") == arm
    ]
    return _mean_correct(rows)


def accuracy_matrix(models: Sequence[str], benchmark: str) -> np.ndarray:
    n = len(models)
    matrix = np.full((n, n), np.nan)
    for i, prefill in enumerate(models):
        for j, decode in enumerate(models):
            acc = native_accuracy(prefill, benchmark) if prefill == decode else \
                transfer_accuracy(prefill, decode, benchmark)
            if acc is not None:
                matrix[i, j] = acc
    return matrix


def plot_heatmap(benchmark: str, models: Sequence[str], out_path: str | Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(models)
    matrix = accuracy_matrix(models, benchmark)
    masked = np.ma.masked_invalid(matrix)
    finite = masked.compressed()
    vmin = float(finite.min()) if finite.size else 0.0
    vmax = float(finite.max()) if finite.size else 1.0
    if vmin == vmax:
        vmin, vmax = max(0.0, vmin - 0.01), min(1.0, vmax + 0.01)

    cmap = plt.cm.Greens.copy()
    cmap.set_bad("white")
    size = 1.5 * len(models) + 2.5
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(masked, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
    ax.set_xticks(range(len(models)), labels=models)
    ax.set_yticks(range(len(models)), labels=models)
    ax.set_xlabel("decode model")
    ax.set_ylabel("prefill model")
    ax.set_title(f"{benchmark}: accuracy (prefill → decode)")
    for i in range(len(models)):
        for j in range(len(models)):
            v = matrix[i, j]
            if np.isfinite(v):
                frac = (v - vmin) / (vmax - vmin) if vmax > vmin else 0.5
                ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                        color="white" if frac > 0.6 else "black", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="accuracy")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_benchmarks(
    benchmarks: Sequence[str], models: Sequence[str], out_dir: str | Path
) -> list[str]:
    tag = "_".join(models)
    paths = []
    for benchmark in benchmarks:
        path = Path(out_dir) / f"heatmap-{benchmark}-{tag}.png"
        plot_heatmap(benchmark, models, path)
        paths.append(str(path))
    return paths
