#!/usr/bin/env python3
"""Render video-ready animations for the Qwen launch graphs."""

from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib import animation
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

import generate_qwen32b_projection_summary as summary_source
import generate_qwen8b_32btime as time_source

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "launch_1"
LINE_OUTPUT_NAME = "qwen8b_32btime_animated.mp4"
SUMMARY_OUTPUT_NAME = "qwen32b_projection_summary_animated.mp4"

BG = summary_source.BG
WHITE = summary_source.WHITE
MUTED = summary_source.MUTED
GRID = summary_source.GRID
CYAN = summary_source.CYAN
ORANGE = summary_source.ORANGE
GREEN = summary_source.GREEN
GRAY_TOP = summary_source.GRAY_TOP
GRAY_BOTTOM = summary_source.GRAY_BOTTOM


def cubic_bezier_ease(progress: float) -> float:
    """Match the website's cubic-bezier(0.4, 0, 0.2, 1) motion curve."""
    progress = float(np.clip(progress, 0.0, 1.0))
    if progress in (0.0, 1.0):
        return progress

    def bezier(t: float, p1: float, p2: float) -> float:
        inverse = 1.0 - t
        return 3 * inverse * inverse * t * p1 + 3 * inverse * t * t * p2 + t**3

    low, high = 0.0, 1.0
    for _ in range(24):
        middle = (low + high) / 2
        if bezier(middle, 0.4, 0.2) < progress:
            low = middle
        else:
            high = middle
    return bezier((low + high) / 2, 0.0, 1.0)


def phase(progress: float, start: float, end: float, *, ease: bool = True) -> float:
    """Return normalized progress within one animation phase."""
    if end <= start:
        raise ValueError("phase end must be greater than start")
    local = float(np.clip((progress - start) / (end - start), 0.0, 1.0))
    return cubic_bezier_ease(local) if ease else local


def progressive_series(
    x_values: np.ndarray, y_values: np.ndarray, progress: float
) -> tuple[np.ndarray, np.ndarray]:
    """Reveal a polyline continuously from its first point to its last."""
    if len(x_values) != len(y_values) or len(x_values) == 0:
        raise ValueError("x and y must be non-empty arrays with equal length")
    progress = float(np.clip(progress, 0.0, 1.0))
    if progress <= 0:
        return np.array([]), np.array([])
    if progress >= 1 or len(x_values) == 1:
        return x_values.copy(), y_values.copy()

    position = progress * (len(x_values) - 1)
    segment = min(int(math.floor(position)), len(x_values) - 2)
    remainder = position - segment
    visible_x = list(x_values[: segment + 1])
    visible_y = list(y_values[: segment + 1])
    visible_x.append(
        x_values[segment] + remainder * (x_values[segment + 1] - x_values[segment])
    )
    visible_y.append(
        y_values[segment] + remainder * (y_values[segment + 1] - y_values[segment])
    )
    return np.asarray(visible_x), np.asarray(visible_y)


def _validate_video_settings(
    output: Path, fps: int, duration: float, width: int, height: int
) -> None:
    if output.suffix.lower() != ".mp4":
        raise ValueError("animation output must use a .mp4 extension")
    if fps <= 0 or duration <= 0:
        raise ValueError("fps and duration must be positive")
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError("video width and height must be positive even integers")
    if not animation.writers.is_available("ffmpeg") or shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to render MP4 animations")


def _writer(fps: int, bitrate: int, title: str) -> animation.FFMpegWriter:
    return animation.FFMpegWriter(
        fps=fps,
        codec="libx264",
        bitrate=bitrate,
        metadata={
            "title": title,
            "artist": "TrustAI",
            "comment": "Video-ready graph animation generated from repository data",
        },
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )


def _set_annotation_alpha(annotation, alpha: float) -> None:
    annotation.set_alpha(alpha)
    if annotation.arrow_patch is not None:
        annotation.arrow_patch.set_alpha(alpha)


def _set_textbox_alpha(text, alpha: float) -> None:
    """Fade a text artist and its bbox together, hiding both at zero."""
    text.set_visible(alpha > 0)
    text.set_alpha(alpha)
    bbox = text.get_bbox_patch()
    if bbox is not None:
        bbox.set_alpha(0.96 * alpha)


def render_line_animation(
    output: Path,
    *,
    fps: int = 30,
    duration: float = 6.0,
    width: int = 1920,
    height: int = 1080,
    dpi: int = 120,
    bitrate: int = 5_000,
) -> Path:
    """Animate the Qwen prefix lines drawing from left to right."""
    _validate_video_settings(output, fps, duration, width, height)
    output.parent.mkdir(parents=True, exist_ok=True)

    x_values = np.arange(len(time_source.LABELS), dtype=float)
    saved_ms = time_source.TARGET[-1] - time_source.RIDGE_NN[-1]
    saved_percent = 100 * saved_ms / time_source.TARGET[-1]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 16,
            "axes.titlesize": 24,
            "axes.labelsize": 18,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 15,
        }
    )
    fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fafbfc")
    fig.subplots_adjust(left=0.085, right=0.88, bottom=0.13, top=0.88)

    series_specs = [
        (time_source.TARGET, "#3269a8", "o", time_source.TARGET_LABEL, 3),
        (time_source.DIRECT, "#7a7d80", "s", time_source.DIRECT_LABEL, 3),
        (time_source.RIDGE_NN, "#009e73", "D", time_source.TRUSTAI_LABEL, 4),
    ]
    lines = []
    for _, color, marker, label, zorder in series_specs:
        (line,) = ax.plot(
            [],
            [],
            color=color,
            marker=marker,
            ms=10,
            lw=3.8,
            label=label,
            zorder=zorder,
        )
        lines.append(line)

    arrow_x = x_values[-1]
    midpoint = (time_source.TARGET[-1] + time_source.RIDGE_NN[-1]) / 2
    savings_arrow = ax.annotate(
        "",
        xy=(arrow_x, time_source.TARGET[-1]),
        xytext=(arrow_x, time_source.RIDGE_NN[-1]),
        arrowprops={
            "arrowstyle": "<->",
            "color": "#c23b33",
            "lw": 2.8,
            "shrinkA": 2,
            "shrinkB": 2,
        },
        zorder=2,
    )
    savings_text = ax.text(
        arrow_x - 0.08,
        midpoint,
        f"{saved_percent:.1f}% saved",
        ha="right",
        va="center",
        color="#c23b33",
        fontsize=16,
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.28",
            "fc": "white",
            "ec": "#c23b33",
            "alpha": 0.96,
        },
        zorder=6,
    )
    _set_annotation_alpha(savings_arrow, 0.0)
    _set_textbox_alpha(savings_text, 0.0)

    ax.set_title(
        "Inference for Qwen 32B, prefilled from Qwen-8B",
        pad=18,
        fontweight="bold",
    )
    ax.set_xlabel("Prefix tokens", labelpad=12)
    ax.set_ylabel("TTFT (p50 ms)", labelpad=12)
    cost_axis = ax.secondary_yaxis(
        "right",
        functions=(
            time_source.milliseconds_to_cost_per_1k,
            time_source.cost_per_1k_to_milliseconds,
        ),
    )
    cost_axis.set_ylabel(
        "H100 cost at $3.50/hr ($/1K requests)",
        color="#8a5a13",
        fontsize=15,
        labelpad=14,
    )
    cost_ticks = time_source.milliseconds_to_cost_per_1k(np.arange(0, 3001, 500))
    cost_axis.set_yticks(cost_ticks)
    cost_axis.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:.2f}"))
    cost_axis.tick_params(axis="y", colors="#8a5a13", labelsize=14, width=1.3, length=6)
    cost_axis.spines["right"].set_color("#8a5a13")
    ax.set_xticks(x_values, time_source.LABELS)
    ax.set_ylim(0, 3100)
    ax.set_xlim(-0.25, 5.25)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(500))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.grid(True, color="#aeb4bc", alpha=0.30, linewidth=1.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_color("#374151")
    ax.spines["bottom"].set_color("#374151")
    ax.tick_params(axis="both", width=1.3, length=6, color="#4b5563")
    ax.legend(
        loc="upper left",
        ncol=1,
        frameon=True,
        fancybox=True,
        framealpha=0.96,
        edgecolor="#d1d5db",
        handlelength=2.5,
        columnspacing=1.8,
    )

    def update(progress: float) -> None:
        windows = ((0.08, 0.48), (0.13, 0.53), (0.18, 0.58))
        for line, spec, window in zip(lines, series_specs, windows, strict=True):
            line_progress = phase(progress, *window)
            visible_x, visible_y = progressive_series(x_values, spec[0], line_progress)
            line.set_data(visible_x, visible_y)
        caption_alpha = phase(progress, 0.62, 0.75)
        _set_annotation_alpha(savings_arrow, caption_alpha)
        _set_textbox_alpha(savings_text, caption_alpha)

    frame_count = max(2, int(round(fps * duration)))
    writer = _writer(fps, bitrate, "Qwen 8B to 32B TTFT line animation")
    with writer.saving(fig, str(output), dpi=dpi):
        for frame in range(frame_count):
            update(frame / (frame_count - 1))
            writer.grab_frame(facecolor="white")
    plt.close(fig)
    return output


def _configure_summary_panel(ax, max_value: float) -> None:
    ax.set_facecolor(BG)
    ax.set_xlim(-0.65, 1.65)
    ax.set_ylim(0, max_value)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.spines["bottom"].set_linewidth(1.3)


def _gradient_bar(
    ax,
    x: float,
    height: float,
    width: float,
    bottom_color: str,
    top_color: str,
) -> tuple[FancyBboxPatch, object]:
    visible_height = max(height, 1e-6)
    patch = FancyBboxPatch(
        (x - width / 2, 0),
        width,
        visible_height,
        boxstyle="round,pad=0,rounding_size=0.12",
        linewidth=0,
        facecolor="none",
        transform=ax.transData,
        zorder=3,
    )
    ax.add_patch(patch)
    gradient = np.linspace(0, 1, 256).reshape(256, 1)
    cmap = LinearSegmentedColormap.from_list(
        "animated_bar_gradient", [bottom_color, top_color]
    )
    image = ax.imshow(
        gradient,
        extent=(x - width / 2, x + width / 2, 0, visible_height),
        origin="lower",
        aspect="auto",
        cmap=cmap,
        interpolation="bicubic",
        zorder=2,
    )
    image.set_clip_path(patch)
    return patch, image


def _set_bar_height(
    bar: tuple[FancyBboxPatch, object], x: float, width: float, height: float
) -> None:
    patch, image = bar
    visible_height = max(height, 1e-6)
    patch.set_height(visible_height)
    image.set_extent((x - width / 2, x + width / 2, 0, visible_height))


def _summary_text(
    ax, x: float, y: float, label: str, *, color: str, size: float, transform=None
):
    return ax.text(
        x,
        y,
        label,
        transform=transform,
        color=color,
        fontsize=size,
        fontweight="bold",
        ha="center" if transform is None else "left",
        va="bottom",
        clip_on=False,
        zorder=5,
    )


def render_summary_animation(
    output: Path,
    *,
    fps: int = 30,
    duration: float = 6.0,
    width: int = 1920,
    height: int = 1080,
    dpi: int = 120,
    bitrate: int = 5_000,
) -> Path:
    """Animate TrustAI bars growing, then reveal their captions."""
    _validate_video_settings(output, fps, duration, width, height)
    output.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor(BG)
    fig.subplots_adjust(left=0.045, right=0.97, bottom=0.15, top=0.66, wspace=0.30)

    panel_specs = [
        {
            "max": 3300.0,
            "trust": summary_source.TRUSTAI_TTFT_MS,
            "target": summary_source.TARGET_TTFT_MS,
            "headline": f"{summary_source.TIME_SAVED_PCT:.1f}% less",
            "subtitle": "time to first token",
            "value": f"{summary_source.TRUSTAI_TTFT_MS:,.0f} ms",
            "target_value": f"{summary_source.TARGET_TTFT_MS:,.1f} ms",
            "offset": 110.0,
            "color": CYAN,
            "bottom": "#087fb3",
        },
        {
            "max": 3200.0,
            "trust": summary_source.TRUSTAI_COST_PER_MILLION,
            "target": summary_source.TARGET_COST_PER_MILLION,
            "headline": f"${summary_source.COST_SAVED_PER_MILLION:.0f} less",
            "subtitle": "per 1M requests",
            "value": f"${summary_source.TRUSTAI_COST_PER_MILLION:,.0f}",
            "target_value": f"${summary_source.TARGET_COST_PER_MILLION:,.0f}",
            "offset": 105.0,
            "color": ORANGE,
            "bottom": "#e96711",
        },
        {
            "max": 116.0,
            "trust": summary_source.TRUSTAI_QUALITY_PCT,
            "target": summary_source.TARGET_QUALITY_PCT,
            "headline": f"{summary_source.TRUSTAI_QUALITY_PCT:.1f}%",
            "subtitle": "quality maintained",
            "value": f"{summary_source.TRUSTAI_QUALITY_PCT:.1f}%",
            "target_value": "100%",
            "offset": 4.0,
            "color": GREEN,
            "bottom": "#29964f",
        },
    ]

    trust_bars = []
    trust_values = []
    headline_groups = []
    bar_width = 0.46
    for ax, spec in zip(axes, panel_specs, strict=True):
        _configure_summary_panel(ax, spec["max"])
        trust_bar = _gradient_bar(ax, 0, 0, bar_width, spec["bottom"], spec["color"])
        _gradient_bar(ax, 1, spec["target"], bar_width, GRAY_BOTTOM, GRAY_TOP)
        trust_bars.append(trust_bar)

        trust_value = _summary_text(
            ax,
            0,
            spec["trust"] + spec["offset"],
            spec["value"],
            color=WHITE,
            size=22,
        )
        trust_value.set_alpha(0.0)
        trust_values.append(trust_value)
        _summary_text(
            ax,
            1,
            spec["target"] + spec["offset"],
            spec["target_value"],
            color=WHITE,
            size=22,
        )

        headline = _summary_text(
            ax,
            0.0,
            1.20,
            spec["headline"],
            color=spec["color"],
            size=44,
            transform=ax.transAxes,
        )
        subtitle = _summary_text(
            ax,
            0.0,
            1.08,
            spec["subtitle"],
            color=WHITE,
            size=30,
            transform=ax.transAxes,
        )
        headline.set_alpha(0.0)
        subtitle.set_alpha(0.0)
        headline_groups.append((headline, subtitle))

        ax.text(
            0,
            -0.055,
            "TrustAI",
            transform=ax.get_xaxis_transform(),
            color=spec["color"],
            fontsize=21,
            fontweight="bold",
            ha="center",
            va="top",
            clip_on=False,
        )
        ax.text(
            1,
            -0.055,
            "Open Source\nInference",
            transform=ax.get_xaxis_transform(),
            color=MUTED,
            fontsize=14,
            fontweight="bold",
            ha="center",
            va="top",
            clip_on=False,
        )

    fig.text(
        0.5,
        0.93,
        "Inference on Qwen 32B Model",
        color=WHITE,
        fontsize=28,
        fontfamily="Avenir Next",
        fontweight="medium",
        ha="center",
        va="center",
    )
    fig.text(
        0.5,
        0.055,
        "16K prefix · cold end-to-end p50 · active H100 cost at $3.50/hr · quality = held-out top-1 agreement",
        color="#8b8c91",
        fontsize=12,
        ha="center",
        va="center",
    )

    def update(progress: float) -> None:
        bar_progress = phase(progress, 0.08, 0.50)
        for bar, spec in zip(trust_bars, panel_specs, strict=True):
            _set_bar_height(bar, 0, bar_width, spec["trust"] * bar_progress)
        value_alpha = phase(progress, 0.50, 0.61)
        for value in trust_values:
            value.set_alpha(value_alpha)
        for index, group in enumerate(headline_groups):
            caption_alpha = phase(progress, 0.58 + index * 0.06, 0.70 + index * 0.06)
            for text in group:
                text.set_alpha(caption_alpha)

    frame_count = max(2, int(round(fps * duration)))
    writer = _writer(fps, bitrate, "Inference on Qwen 32B Model summary animation")
    with writer.saving(fig, str(output), dpi=dpi):
        for frame in range(frame_count):
            update(frame / (frame_count - 1))
            writer.grab_frame(facecolor=BG)
    plt.close(fig)
    return output


def render_all(
    output_dir: Path,
    *,
    fps: int = 30,
    line_duration: float = 6.0,
    summary_duration: float = 6.0,
    width: int = 1920,
    height: int = 1080,
    dpi: int = 120,
    bitrate: int = 5_000,
) -> tuple[Path, Path]:
    """Render both requested animations."""
    line_output = output_dir / LINE_OUTPUT_NAME
    summary_output = output_dir / SUMMARY_OUTPUT_NAME
    render_line_animation(
        line_output,
        fps=fps,
        duration=line_duration,
        width=width,
        height=height,
        dpi=dpi,
        bitrate=bitrate,
    )
    render_summary_animation(
        summary_output,
        fps=fps,
        duration=summary_duration,
        width=width,
        height=height,
        dpi=dpi,
        bitrate=bitrate,
    )
    return line_output, summary_output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--animation",
        choices=("all", "lines", "summary"),
        default="all",
        help="animation to render",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--line-duration", type=float, default=6.0)
    parser.add_argument("--summary-duration", type=float, default=6.0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--dpi", type=int, default=120)
    parser.add_argument("--bitrate", type=int, default=5_000)
    args = parser.parse_args()

    outputs: list[Path] = []
    if args.animation in ("all", "lines"):
        outputs.append(
            render_line_animation(
                args.output_dir / LINE_OUTPUT_NAME,
                fps=args.fps,
                duration=args.line_duration,
                width=args.width,
                height=args.height,
                dpi=args.dpi,
                bitrate=args.bitrate,
            )
        )
    if args.animation in ("all", "summary"):
        outputs.append(
            render_summary_animation(
                args.output_dir / SUMMARY_OUTPUT_NAME,
                fps=args.fps,
                duration=args.summary_duration,
                width=args.width,
                height=args.height,
                dpi=args.dpi,
                bitrate=args.bitrate,
            )
        )
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
