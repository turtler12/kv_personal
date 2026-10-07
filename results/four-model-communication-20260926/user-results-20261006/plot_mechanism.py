"""Render the frozen Qwen3-to-Granite cache translation mechanism."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
CAMPAIGN = ROOT / "results" / "four-model-communication-20260926"

SOURCES = {
    "protocol": {
        "path": CAMPAIGN
        / "qwen-granite-direct-map-quality-v1/evaluation-v1/protocol-gh200-v1.json",
        "lines": [70, 76],
        "supports": "36x2048 source, 40x2048 target, rank 256, residual rank 64",
    },
    "adapter": {
        "path": CAMPAIGN / "qwen-granite-generalization-v1/upload-v1/mesh_adapter.py",
        "lines": [55, 110, 196, 239],
        "supports": "selected-layer plus layer-0 features, normalization, encoder, FiLM alignment, decoder, residual",
    },
    "alignment": {
        "path": CAMPAIGN / "qwen-granite-generalization-v1/upload-v1/mesh_rendering.py",
        "lines": [736, 829],
        "supports": "row-stochastic sparse token alignment and eight geometry features",
    },
    "cache_conversion": {
        "path": CAMPAIGN
        / "qwen-granite-generalization-v1/upload-v1/mesh_architectures.py",
        "lines": [151, 184, 187, 230],
        "supports": "source de-RoPE, K/V packing, target RoPE, DynamicCache construction",
    },
    "suffix_execution": {
        "path": CAMPAIGN
        / "qwen-granite-generalization-v1/upload-v1/transfer_runtime.py",
        "lines": [162, 218],
        "supports": "native prefix cache and suffix-only continuation with exactly 64 scored logits",
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_citations() -> None:
    rows: dict[str, Any] = {
        "schema": "qwen-granite-cache-translation-mechanism-citations/v1",
        "figure_scope": "Current Qwen3-4B-Instruct-2507 to Granite-3.3-8B-Instruct deployment only",
        "quality_claimed": False,
        "tinyllama_architecture_reused": False,
        "sources": {},
    }
    for label, source in SOURCES.items():
        path = source["path"]
        rows["sources"][label] = {
            "path": str(path),
            "sha256": sha256(path),
            "lines": source["lines"],
            "supports": source["supports"],
        }
    (OUT / "mechanism-source-citations.json").write_text(
        json.dumps(rows, indent=2, sort_keys=True) + "\n"
    )


def box(
    ax: Any,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    body: str,
    color: str,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.016,rounding_size=0.018",
        linewidth=1.5,
        edgecolor=color,
        facecolor="white",
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.018,
        y + height - 0.035,
        title,
        fontsize=11.2,
        fontweight="bold",
        color=color,
        ha="left",
        va="top",
    )
    ax.text(
        x + 0.018,
        y + height - 0.082,
        body,
        fontsize=8.6,
        color="#263238",
        ha="left",
        va="top",
        linespacing=1.32,
    )


def arrow(ax: Any, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.7,
            color="#546e7a",
            connectionstyle="arc3,rad=0",
        )
    )


def render() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    fig, ax = plt.subplots(figsize=(16, 10), constrained_layout=True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.04,
        0.955,
        "How the current Qwen3 cache is translated for Granite",
        fontsize=23,
        fontweight="bold",
        color="#102a43",
        va="top",
    )
    ax.text(
        0.04,
        0.905,
        "A trained 40-block translator approximates Granite prefix state; Granite then runs only the suffix.",
        fontsize=12.3,
        color="#486581",
        va="top",
    )

    positions = [
        (0.04, 0.64),
        (0.355, 0.64),
        (0.67, 0.64),
        (0.67, 0.405),
        (0.355, 0.405),
        (0.04, 0.405),
    ]
    width, height = 0.285, 0.185
    colors = ["#1565c0", "#0277bd", "#00838f", "#6a1b9a", "#ad5b00", "#2e7d32"]
    contents = [
        (
            "1  Qwen3 prefix cache",
            "36 layers × T tokens\nK and V packed to width 2,048\nSource prefix is computed once.",
        ),
        (
            "2  Content coordinates",
            "Undo Qwen RoPE on keys; values pass through.\nOutput: [36, T, 2,048]",
        ),
        (
            "3  Select + encode",
            "Per Granite block: selected Qwen layer + layer 0.\n4,096 → normalized → latent 256",
        ),
        (
            "4  Align + decode",
            "Sparse source→target token edges; 8 geometry\n"
            "features drive FiLM. Decode: linear 256→2,048 +\n"
            "SiLU branch 256→64→2,048; rescale output.",
        ),
        (
            "5  Granite cache",
            "40 target blocks; split K | V.\nApply Granite RoPE to K and build DynamicCache.",
        ),
        (
            "6  Suffix only",
            "Granite receives translated past state.\n"
            "No source-prefix prefill. This evaluation scores\n"
            "64 continuation tokens.",
        ),
    ]
    for (x, y), color, (title, body) in zip(positions, colors, contents, strict=True):
        box(ax, x, y, width, height, title, body, color)
    for index in (0, 1, 3, 4):
        arrow(
            ax,
            (
                positions[index][0] + (width if index < 3 else 0),
                positions[index][1] + height / 2,
            ),
            (
                positions[index + 1][0] + (0 if index < 3 else width),
                positions[index + 1][1] + height / 2,
            ),
        )
    arrow(
        ax,
        (positions[2][0] + width / 2, positions[2][1] - 0.003),
        (positions[3][0] + width / 2, positions[3][1] + height + 0.003),
    )

    ax.text(
        0.04,
        0.355,
        "What is fixed and what is tested",
        fontsize=13.5,
        fontweight="bold",
        color="#102a43",
    )
    lower = [
        (
            0.04,
            "Receiver behavior",
            "Granite performs no forward pass over source-prefix text.\n"
            "Translated state is supplied as cache; only suffix\n"
            "tokens are forwarded.",
            "#2e7d32",
        ),
        (
            0.355,
            "Translator status",
            "The adapter is trained and approximate. This figure\ndescribes mechanism only; it does not claim the\ntranslated state matches native Granite well.",
            "#6a1b9a",
        ),
        (
            0.67,
            "Required controls",
            "Native-cache parity checks Granite against itself.\nSource-zero checks the physical zero path. Frozen\nmodel and suffix-trace proofs guard execution.",
            "#ad5b00",
        ),
    ]
    for x, title, body, color in lower:
        box(ax, x, 0.155, 0.285, 0.16, title, body, color)

    ax.text(
        0.04,
        0.105,
        "Architecture boundary",
        fontsize=11.5,
        fontweight="bold",
        color="#b71c1c",
    )
    ax.text(
        0.225,
        0.105,
        "This 36→40 layer, width-2,048, latent-256 adapter is the current Qwen3→Granite path.\n"
        "It is separate from older TinyLlama experiments; do not reuse this architecture diagram.",
        fontsize=9.6,
        color="#455a64",
        va="center",
    )
    ax.text(
        0.04,
        0.035,
        "Source: frozen campaign protocol and helper code. See mechanism-source-citations.json for exact hashes and lines.",
        fontsize=8.8,
        color="#78909c",
    )

    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"mechanism.{suffix}", dpi=220 if suffix == "png" else None)
    plt.close(fig)
    write_citations()


if __name__ == "__main__":
    render()
