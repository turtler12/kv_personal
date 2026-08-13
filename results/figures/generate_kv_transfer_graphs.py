#!/usr/bin/env python3
"""Generate KV-transfer figures from an immutable run directory."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "mapped": "#0284C7",
    "direct": "#DC2626",
    "oracle": "#475569",
    "grid": "#CBD5E1",
    "text": "#0F172A",
    "muted": "#64748B",
    "selected": "#FACC15",
}


def load_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def numeric(value: Any) -> float | None:
    try:
        if value is None or isinstance(value, bool):
            return None
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if np.isfinite(parsed) else None


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    for row in rows:
        keys.extend(k for k in row if k not in keys)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})


def save_plot(
    fig: plt.Figure,
    out_dir: Path,
    name: str,
    rows: list[dict[str, Any]],
    source_artifacts: list[Path],
    manifest: dict[str, Any],
) -> None:
    base = out_dir / name
    write_csv(base.with_suffix(".csv"), rows)
    base.with_suffix(".json").write_text(
        json.dumps({"rows": rows}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    fig.savefig(base.with_suffix(".png"), dpi=180, facecolor="white", bbox_inches="tight")
    fig.savefig(
        base.with_suffix(".svg"),
        facecolor="white",
        bbox_inches="tight",
        metadata={"Date": None, "Creator": "TrustRouter KV transfer graph generator"},
    )
    plt.close(fig)
    manifest["plots"].append(
        {
            "name": name,
            "png": str(base.with_suffix(".png")),
            "svg": str(base.with_suffix(".svg")),
            "csv": str(base.with_suffix(".csv")),
            "json": str(base.with_suffix(".json")),
            "source_artifacts": [str(p) for p in source_artifacts],
        }
    )


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "svg.fonttype": "none",
            "axes.edgecolor": COLORS["grid"],
            "axes.labelcolor": COLORS["text"],
            "xtick.color": COLORS["muted"],
            "ytick.color": COLORS["muted"],
            "text.color": COLORS["text"],
        }
    )


def skip(manifest: dict[str, Any], name: str, reason: str, sources: list[Path]) -> None:
    manifest["skipped_plots"].append(
        {"name": name, "reason": reason, "source_artifacts": [str(p) for p in sources]}
    )


def local_artifact(run: Path, artifact_path: Any) -> Path | None:
    if not artifact_path:
        return None
    candidate = Path(str(artifact_path))
    if candidate.exists():
        return candidate
    fit_name = candidate.name
    local = run / "fit" / fit_name
    return local if local.exists() else None


def selected_pairs(run: Path) -> tuple[set[tuple[int, int]], list[Path]]:
    selection_path = run / "fit" / "selection.json"
    selection = load_json(selection_path)
    sources = [selection_path]
    diag_path = None
    selected_k = None
    if isinstance(selection, dict):
        diag_path = local_artifact(run, selection.get("selected_layer_diagnostics_path"))
        selected_k = selection.get("selected_k")
    if diag_path is None and selected_k is not None:
        diag_path = run / "fit" / f"layer_diagnostics-k{selected_k}.json"
    pairs: set[tuple[int, int]] = set()
    if diag_path and diag_path.exists():
        sources.append(diag_path)
        diag = load_json(diag_path)
        for target in diag.get("target_layers", []) if isinstance(diag, dict) else []:
            for cand in (
                target.get("ranked_source_candidates", []) if isinstance(target, dict) else []
            ):
                if cand.get("selected"):
                    pairs.add((int(cand["source_layer"]), int(cand["target_layer"])))
    if isinstance(selection, dict):
        for cand in selection.get("candidates", []):
            for pair in (
                cand.get("layers", cand.get("selected_layers", []))
                if isinstance(cand, dict)
                else []
            ):
                if isinstance(pair, dict) and {"source_layer", "target_layer"} <= pair.keys():
                    pairs.add((int(pair["source_layer"]), int(pair["target_layer"])))
    return pairs, sources


def plot_layer_r2(run: Path, out: Path, manifest: dict[str, Any]) -> None:
    path = run / "fit" / "layer_scores.json"
    rows = load_json(path)
    if not isinstance(rows, list) or not rows:
        return skip(manifest, "layer_r2_heatmap", "fit/layer_scores.json missing or empty", [path])
    srcs = sorted({int(r["source_layer"]) for r in rows if "source_layer" in r})
    tgts = sorted({int(r["target_layer"]) for r in rows if "target_layer" in r})
    mat = np.full((len(tgts), len(srcs)), np.nan)
    for row in rows:
        value = numeric(row.get("mean_r2"))
        if value is not None:
            mat[tgts.index(int(row["target_layer"])), srcs.index(int(row["source_layer"]))] = value
    pairs, pair_sources = selected_pairs(run)
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(mat, aspect="auto", cmap="viridis")
    fig.colorbar(image, ax=ax, label="mean R²")
    ax.set(title="Layer mapping R² heatmap", xlabel="Source layer", ylabel="Target layer")
    ax.set_xticks(range(len(srcs)), srcs)
    ax.set_yticks(range(len(tgts)), tgts)
    for source_layer, target_layer in pairs:
        if source_layer in srcs and target_layer in tgts:
            ax.scatter(
                srcs.index(source_layer),
                tgts.index(target_layer),
                facecolors="none",
                edgecolors=COLORS["selected"],
                linewidths=1.5,
                s=70,
                label="selected" if "selected" not in ax.get_legend_handles_labels()[1] else None,
            )
    if pairs:
        ax.legend(loc="upper right")
    save_plot(fig, out, "layer_r2_heatmap", rows, [path, *pair_sources], manifest)


def maybe_ci(row: dict[str, Any], base: str) -> tuple[float | None, float | None]:
    lo = numeric(row.get(f"{base}_ci95_low", row.get(f"{base}_lower_ci95")))
    hi = numeric(row.get(f"{base}_ci95_high", row.get(f"{base}_upper_ci95")))
    return lo, hi


def plot_k_sweep(run: Path, out: Path, manifest: dict[str, Any]) -> None:
    path = run / "fit" / "selection_details.json"
    data = load_json(path)
    candidates = data.get("candidates") if isinstance(data, dict) else None
    if not candidates:
        return skip(
            manifest, "k_sweep_metrics", "fit/selection_details.json has no candidates", [path]
        )
    rows = [
        {
            "k": c.get("k"),
            "mean_selection_nll": c.get("mean_selection_nll"),
            "mean_attention_output_cosine": c.get("mean_attention_output_cosine"),
            "mean_mapping_ms": c.get("mean_mapping_ms"),
        }
        for c in candidates
    ]
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = [r["k"] for r in rows]
    for metric, color in [
        ("mean_selection_nll", "#7C3AED"),
        ("mean_attention_output_cosine", COLORS["mapped"]),
        ("mean_mapping_ms", "#F97316"),
    ]:
        ys = [numeric(r.get(metric)) for r in rows]
        ax.plot(xs, ys, marker="o", label=metric.replace("mean_", ""), color=color)
    ax.set(title="k-sweep selection metrics", xlabel="k", ylabel="metric value")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    save_plot(fig, out, "k_sweep_metrics", rows, [path], manifest)


def hist_plot(
    out: Path,
    manifest: dict[str, Any],
    name: str,
    rows: list[dict[str, Any]],
    metrics: list[str],
    title: str,
    sources: list[Path],
) -> None:
    if not rows:
        return skip(manifest, name, "no per-sample rows", sources)
    fig, axes = plt.subplots(len(metrics), 1, figsize=(7, 2.6 * len(metrics)), squeeze=False)
    for ax, metric in zip(axes[:, 0], metrics, strict=True):
        direct = [numeric(r.get(f"direct_{metric}")) for r in rows]
        mapped = [numeric(r.get(f"mapped_{metric}")) for r in rows]
        direct = [v for v in direct if v is not None]
        mapped = [v for v in mapped if v is not None]
        raw = [numeric(r.get(metric)) for r in rows]
        raw = [v for v in raw if v is not None]
        if direct or mapped:
            values = direct + mapped
            bins = min(24, max(5, len(values) // 3))
            if direct:
                ax.hist(direct, bins=bins, alpha=0.55, color=COLORS["direct"], label="direct")
            if mapped:
                ax.hist(mapped, bins=bins, alpha=0.55, color=COLORS["mapped"], label="mapped")
            ax.legend()
        elif raw:
            ax.hist(raw, bins=min(24, max(5, len(raw) // 3)), color=COLORS["mapped"], alpha=0.85)
        ax.set_title(metric)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(title)
    save_plot(fig, out, name, rows, sources, manifest)


def plot_selection_distributions(run: Path, out: Path, manifest: dict[str, Any]) -> None:
    path = run / "fit" / "selection_details.json"
    data = load_json(path)
    rows = []
    for candidate in data.get("candidates", []) if isinstance(data, dict) else []:
        for sample in candidate.get("samples", []) if isinstance(candidate, dict) else []:
            rows.append(
                {
                    "k": candidate.get("k"),
                    "sample_index": sample.get("sample_index"),
                    "next_token_nll": sample.get("next_token_nll"),
                    "attention_output_cosine": sample.get("attention_output_cosine"),
                    "mapping_ms": sample.get("mapping_ms"),
                    "prefix_tokens": sample.get("prefix_tokens"),
                }
            )
    hist_plot(
        out,
        manifest,
        "selection_sample_distributions",
        rows,
        ["next_token_nll", "attention_output_cosine", "mapping_ms"],
        "Selection per-sample distributions",
        [path],
    )


def plot_eval_layer(run: Path, out: Path, manifest: dict[str, Any]) -> None:
    path = run / "evaluation" / "similarity_diagnostics.json"
    data = load_json(path)
    rows = data.get("per_layer_attention_output_cosine") if isinstance(data, dict) else None
    if not rows:
        return skip(
            manifest,
            "evaluation_per_layer_cosine",
            "similarity diagnostics per-layer rows unavailable",
            [path],
        )
    fig, ax = plt.subplots(figsize=(8, 4))
    x = [r.get("target_layer") for r in rows]
    ax.plot(
        x,
        [r.get("initial_direct_attention_output_cosine") for r in rows],
        label="direct",
        color=COLORS["direct"],
    )
    ax.plot(
        x,
        [r.get("final_mapped_attention_output_cosine") for r in rows],
        label="mapped",
        color=COLORS["mapped"],
    )
    ax.legend()
    ax.set(
        title="Evaluation per-layer cosine", xlabel="Target layer", ylabel="attention output cosine"
    )
    ax.grid(axis="y", alpha=0.25)
    save_plot(fig, out, "evaluation_per_layer_cosine", rows, [path], manifest)


def plot_eval_samples(run: Path, out: Path, manifest: dict[str, Any]) -> None:
    path = run / "evaluation" / "similarity_diagnostics.json"
    data = load_json(path)
    rows = []
    for sample in data.get("per_sample", []) if isinstance(data, dict) else []:
        row = {"sample_index": sample.get("sample_index")}
        for key, outkey in [
            ("next_token_kl_from_oracle", "kl"),
            ("next_token_top1_agreement", "top1"),
            ("next_token_top5_overlap", "top5"),
            ("attention_output_cosine", "cosine"),
        ]:
            value = sample.get(key, {}) if isinstance(sample, dict) else {}
            row[f"direct_{outkey}"] = value.get("initial_direct")
            row[f"mapped_{outkey}"] = value.get("final_mapped")
        rows.append(row)
    hist_plot(
        out,
        manifest,
        "evaluation_sample_distributions",
        rows,
        ["kl", "top1", "top5", "cosine"],
        "Direct vs mapped per-sample evaluation distributions",
        [path],
    )


def retention_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task, value in (data.get("mapped_task_retentions") or {}).items():
        if isinstance(value, dict):
            rows.append(
                {
                    "variant": "mapped_retention_raw",
                    "task": value.get("task", task),
                    "accuracy": value.get("raw_retention"),
                    "candidate_score": value.get("candidate_score"),
                    "oracle_score": value.get("oracle_score"),
                    "chance_floor": value.get("chance_floor"),
                }
            )
            rows.append(
                {
                    "variant": "mapped_retention_floor_normalized",
                    "task": value.get("task", task),
                    "accuracy": value.get("floor_normalized_retention"),
                    "candidate_score": value.get("candidate_score"),
                    "oracle_score": value.get("oracle_score"),
                    "chance_floor": value.get("chance_floor"),
                }
            )
        elif numeric(value) is not None:
            rows.append({"variant": "mapped_retention_raw", "task": task, "accuracy": value})
    if numeric(data.get("mean_raw_task_retention")) is not None:
        rows.append(
            {
                "variant": "mapped_retention_raw",
                "task": "mean",
                "accuracy": data["mean_raw_task_retention"],
            }
        )
    if numeric(data.get("mean_floor_normalized_task_retention")) is not None:
        rows.append(
            {
                "variant": "mapped_retention_floor_normalized",
                "task": "mean",
                "accuracy": data["mean_floor_normalized_task_retention"],
            }
        )
    return rows


def plot_task_accuracy(run: Path, out: Path, manifest: dict[str, Any]) -> None:
    path = run / "evaluation.json"
    data = load_json(path)
    if not isinstance(data, dict):
        return skip(manifest, "task_accuracy_retention", "evaluation.json unavailable", [path])
    rows = []
    for variant in ["oracle", "direct", "mapped", "reinjection"]:
        task_scores = (
            data.get(variant, {}).get("task_scores", {})
            if isinstance(data.get(variant), dict)
            else {}
        )
        for task, accuracy in task_scores.items():
            rows.append({"variant": variant, "task": task, "accuracy": accuracy})
    rows.extend(retention_rows(data))
    if not rows:
        return skip(manifest, "task_accuracy_retention", "no task score fields", [path])
    labels = [f"{r['variant']}\n{r['task']}" for r in rows]
    fig, ax = plt.subplots(figsize=(max(7, len(rows) * 0.7), 4))
    colors = [COLORS["direct"] if r["variant"] == "direct" else COLORS["mapped"] for r in rows]
    ax.bar(range(len(rows)), [numeric(r.get("accuracy")) or 0 for r in rows], color=colors)
    ax.set_xticks(range(len(rows)), labels, rotation=45, ha="right")
    ax.set_ylabel("accuracy / retention")
    ax.set_title("Task accuracy and retention")
    ax.grid(axis="y", alpha=0.25)
    save_plot(fig, out, "task_accuracy_retention", rows, [path], manifest)


def plot_rollout_latency(run: Path, out: Path, manifest: dict[str, Any]) -> None:
    path = run / "evaluation.json"
    data = load_json(path)
    rows = []
    if isinstance(data, dict):
        for variant in ["direct", "mapped", "oracle", "reinjection"]:
            rc = (
                data.get(variant, {}).get("rollout_collapse", {})
                if isinstance(data.get(variant), dict)
                else {}
            )
            if rc:
                rows.append(
                    {"variant": variant, **{k: v for k, v in rc.items() if numeric(v) is not None}}
                )
    if not rows:
        skip(manifest, "rollout_fidelity", "rollout_collapse unavailable", [path])
    else:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(
            [r["variant"] for r in rows], [r.get("collapse_rate", 0) for r in rows], color="#F97316"
        )
        ax.set_ylim(0, 1.05)
        ax.set_title("Rollout fidelity: collapse rate")
        ax.set_ylabel("collapse rate")
        save_plot(fig, out, "rollout_fidelity", rows, [path], manifest)

    latency_path = run / "latency.json"
    latency = load_json(latency_path)
    latency_rows: list[dict[str, Any]] = []
    cells = latency if isinstance(latency, list) else []
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        prefix = cell.get("prefix_length")
        for phase in ["mapper", "boundary", "transfer", "baseline_prefill"]:
            summary = (
                cell.get(phase, {}).get("summary", {}) if isinstance(cell.get(phase), dict) else {}
            )
            samples = (
                cell.get(phase, {}).get("samples", []) if isinstance(cell.get(phase), dict) else []
            )
            row = {"prefix_length": prefix, "phase": phase, "sample_count": len(samples)}
            row.update({k: v for k, v in summary.items() if numeric(v) is not None})
            if len(row) > 3:
                latency_rows.append(row)
    if not latency_rows:
        return skip(
            manifest, "latency_phase_speedup", "latency artifact unavailable", [latency_path]
        )
    metric = next(
        (k for k in ["mean_ms", "median_ms", "p50_ms", "mean"] if k in latency_rows[0]), None
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    for phase in sorted({r["phase"] for r in latency_rows}):
        phase_rows = sorted(
            [r for r in latency_rows if r["phase"] == phase],
            key=lambda r: r.get("prefix_length") or 0,
        )
        xs = [r.get("prefix_length") for r in phase_rows]
        ys = [r.get(metric, 0) if metric else 0 for r in phase_rows]
        yerr = None
        if metric:
            lows_highs = [maybe_ci(r, metric) for r in phase_rows]
            if any(lo is not None and hi is not None for lo, hi in lows_highs):
                yerr = [
                    [
                        max(0, (y or 0) - (lo or y or 0))
                        for y, (lo, _hi) in zip(ys, lows_highs, strict=True)
                    ],
                    [
                        max(0, (hi or y or 0) - (y or 0))
                        for y, (_lo, hi) in zip(ys, lows_highs, strict=True)
                    ],
                ]
        ax.errorbar(xs, ys, yerr=yerr, marker="o", capsize=3, label=phase)
    ax.set_title("Latency by prefix length")
    ax.set_xlabel("prefix length")
    ax.set_ylabel(metric or "value")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    save_plot(fig, out, "latency_phase_speedup", latency_rows, [latency_path], manifest)


def generate(run_dir: Path, output_dir: Path) -> dict[str, Any]:
    style()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_dir": str(run_dir),
        "output_dir": str(output_dir),
        "plots": [],
        "skipped_plots": [],
    }
    for fn in [
        plot_layer_r2,
        plot_k_sweep,
        plot_selection_distributions,
        plot_eval_layer,
        plot_eval_samples,
        plot_task_accuracy,
        plot_rollout_latency,
    ]:
        fn(run_dir, output_dir, manifest)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    manifest = generate(args.run_dir.resolve(), args.output_dir.resolve())
    print(
        json.dumps(
            {
                "plots": len(manifest["plots"]),
                "skipped": len(manifest["skipped_plots"]),
                "manifest": str(args.output_dir.resolve() / "manifest.json"),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
