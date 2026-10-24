"""Join Q25 quality and performance artifacts into stable web data and figures."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA = "q25-transfer-report-v1"
ARM_ORDER = ("native-3b", "native-7b", "transfer-3b-72b", "native-72b")
ARM_LABELS = {
    "native-3b": "3B native", "native-7b": "7B native",
    "transfer-3b-72b": "3B→72B transfer", "native-72b": "72B native",
}
COLORS = {"native-3b": "#9AA0A6", "native-7b": "#4C78A8", "transfer-3b-72b": "#E45756", "native-72b": "#202124"}
TASK_GROUPS = (
    ("short context · discrete answer", ("hellaswag", "piqa", "arc_challenge", "zebralogic"), "#EAF4E4"),
    ("long context · discrete answer", ("quality", "contractnli", "bamboo_paperqa", "longhealth", "longbench_v2"), "#EAF4E4"),
    ("long context · generated answer", ("mrcr", "ruler", "locomo"), "#F8E5E3"),
)
FIGURES = (
    "ttft_quality_frontier", "latency_quality_tradeoff", "phase_breakdown",
    "context_ttft", "benchmark_profile", "native_model_size_quality",
    "memory_context_scaling", "decode_throughput", "ttft_speedup",
    "context_quality_f1",
)


def _json(path: Path | None) -> Any:
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _finite(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _quality_from_csv(path: Path) -> dict[str, Any]:
    aggregates, deltas = [], []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("record_type") == "score":
                aggregates.append({
                    "task": row["task"], "arm": row["arm"], "n": int(row["n"]),
                    "mean_score": float(row["mean_score"]),
                    "ci95_low": _finite(row.get("ci95_low")), "ci95_high": _finite(row.get("ci95_high")),
                })
            elif row.get("record_type") == "delta":
                deltas.append({
                    "task": row["task"], "contrast": row["contrast"], "baseline_arm": row["baseline_arm"],
                    "transfer_arm": row["transfer_arm"], "n_pairs": int(row["n_pairs"]),
                    "delta": float(row["delta"]), "ci95_low": float(row["ci95_low"]), "ci95_high": float(row["ci95_high"]),
                })
    return {"schema_version": "q25-full-analysis-csv-v1", "aggregates": aggregates, "deltas": deltas, "scored_rows": []}


def load_quality(path: Path) -> dict[str, Any]:
    payload = _quality_from_csv(path) if path.suffix.lower() == ".csv" else _json(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("aggregates"), list):
        raise ValueError("quality input must contain aggregates")
    return payload


def _mean_score_intervals(quality: Mapping[str, Any]) -> dict[tuple[str, str], tuple[float, float]]:
    """Return normal-approximation 95% CIs when row-level scores permit estimation."""
    scores: dict[tuple[str, str], list[float]] = {}
    for row in quality.get("scored_rows", []):
        score = _finite(row.get("score")) if isinstance(row, Mapping) else None
        if score is not None:
            key = (str(row.get("task", "unknown")), str(row.get("arm", "unknown")))
            scores.setdefault(key, []).append(score)
    intervals = {}
    for key, values in scores.items():
        if len(values) < 2:
            continue
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
        margin = 1.96 * math.sqrt(variance / len(values))
        intervals[key] = (mean - margin, mean + margin)
    return intervals


def _status(reason: str | None) -> str:
    text = (reason or "").lower()
    return "oom" if any(token in text for token in ("oom", "out of memory", "memory limit")) else "missing"


def build_web_data(quality: Mapping[str, Any], performance: Any,
                   context: Mapping[str, Any] | None = None,
                   hidden: Mapping[str, Any] | None = None) -> dict[str, Any]:
    perf_rows = performance.get("rows", performance.get("summary", [])) if isinstance(performance, dict) else performance
    if not isinstance(perf_rows, list):
        raise ValueError("performance summary must be a list or contain rows/summary")

    quality_rows = []
    score_intervals = _mean_score_intervals(quality)
    for row in quality.get("aggregates", []):
        score = _finite(row.get("mean_score"))
        key = (str(row.get("task", "unknown")), str(row.get("arm", "unknown")))
        derived = score_intervals.get(key)
        quality_rows.append({"task": str(row.get("task", "unknown")), "arm": str(row.get("arm", "unknown")),
                             "n": int(row.get("n", 0)), "mean_score": score,
                             "ci95_low": derived[0] if derived else _finite(row.get("ci95_low")),
                             "ci95_high": derived[1] if derived else _finite(row.get("ci95_high")),
                             "negative": score is not None and score < 0})
    deltas = []
    for row in quality.get("deltas", []):
        delta = _finite(row.get("delta"))
        deltas.append({**{k: row.get(k) for k in ("task", "contrast", "baseline_arm", "transfer_arm", "n_pairs", "ci95_low", "ci95_high")},
                       "delta": delta, "negative": delta is not None and delta < 0})

    performance_rows = []
    for row in perf_rows:
        base = {"arm": str(row.get("arm", "unknown")), "context_length": int(row.get("context_length", 0))}
        if row.get("status") != "ok":
            reason = str(row.get("reason", "not measured"))
            performance_rows.append({**base, "status": _status(reason), "reason": reason, "metrics": None,
                                     "peak_gpu_memory_bytes": None})
            continue
        metrics = {}
        for name, values in sorted(row.get("metrics", {}).items()):
            metrics[name] = {stat: _finite(value) for stat, value in sorted(values.items())}
        performance_rows.append({**base, "status": "ok", "reason": None, "repetitions": int(row.get("repetitions", 0)),
                                 "metrics": metrics, "peak_gpu_memory_bytes": row.get("peak_gpu_memory_bytes")})

    contexts = sorted({row["context_length"] for row in performance_rows})
    arms = sorted(set(ARM_ORDER) | {row["arm"] for row in quality_rows + performance_rows}, key=lambda x: (ARM_ORDER.index(x) if x in ARM_ORDER else 99, x))
    observed = {(row["arm"], row["context_length"]) for row in performance_rows}
    missing = [{"arm": arm, "context_length": length, "status": "missing", "reason": "no performance row"}
               for arm in arms for length in contexts if (arm, length) not in observed]

    overall = {row["arm"]: row["mean_score"] for row in quality_rows if row["task"] == "__overall__"}
    joined = []
    for row in performance_rows:
        joined.append({"arm": row["arm"], "context_length": row["context_length"], "status": row["status"],
                       "quality": overall.get(row["arm"]),
                       "cold_e2e_ttft_ms_p50": _metric(row, "cold_e2e_ttft_ms"),
                       "sunk_source_ttft_ms_p50": _metric(row, "sunk_source_ttft_ms"),
                       "total_latency_ms_p50": _metric(row, "total_latency_ms")})

    result = {
        "schema_version": SCHEMA,
        "definitions": {
            "cold_e2e_ttft_ms": "source prefill + mapping/transfer + native sink refresh + target first token",
            "sunk_source_ttft_ms": "mapping/transfer + native sink refresh + target first token; source prefill is treated as already paid",
            "missing_policy": "null means unobserved; skipped points retain their reason and are classified as missing or oom",
            "negative_policy": "negative quality scores and deltas are retained and explicitly flagged",
        },
        "arms": [{"id": arm, "label": ARM_LABELS.get(arm, arm)} for arm in arms],
        "quality": sorted(quality_rows, key=lambda r: (r["task"], arms.index(r["arm"]) if r["arm"] in arms else 99)),
        "quality_deltas": sorted(deltas, key=lambda r: (str(r.get("task")), str(r.get("baseline_arm")))),
        "performance": sorted(performance_rows, key=lambda r: (r["context_length"], arms.index(r["arm"]) if r["arm"] in arms else 99)),
        "missing_points": sorted(missing, key=lambda r: (r["context_length"], arms.index(r["arm"]))),
        "joined_frontier": sorted(joined, key=lambda r: (r["context_length"], arms.index(r["arm"]))),
        "context_quality": context,
        "hidden_diagnostics": hidden,
        "provenance": {"quality_schema": quality.get("schema_version"),
                       "context_schema": context.get("schema_version") if context else None,
                       "hidden_schema": hidden.get("schema_version") if hidden else None},
    }
    result["observations"] = _observations(result)
    return result


def _metric(row: Mapping[str, Any], name: str, stat: str = "p50") -> float | None:
    metrics = row.get("metrics")
    return _finite(metrics.get(name, {}).get(stat)) if isinstance(metrics, dict) else None


def _observations(data: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize only comparisons supported by the supplied report inputs."""
    overall = {r["arm"]: r["mean_score"] for r in data["quality"]
               if r["task"] == "__overall__" and r["mean_score"] is not None}
    transfer_score = overall.get("transfer-3b-72b")
    benchmark_quality = []
    if transfer_score is not None:
        for arm in ARM_ORDER:
            if arm == "transfer-3b-72b" or arm not in overall:
                continue
            delta = transfer_score - overall[arm]
            benchmark_quality.append({"baseline_arm": arm, "transfer_score": transfer_score,
                                      "baseline_score": overall[arm], "delta": delta,
                                      "outcome": "win" if delta > 0 else "loss" if delta < 0 else "tie"})

    task_results = []
    for row in data["quality_deltas"]:
        delta = row.get("delta")
        if delta is None or row.get("transfer_arm") != "transfer-3b-72b":
            continue
        low = _finite(row.get("ci95_low"))
        high = _finite(row.get("ci95_high"))
        if low is not None and high is not None:
            outcome = "win" if low > 0 else "loss" if high < 0 else "inconclusive"
        else:
            outcome = "win" if delta > 0 else "loss" if delta < 0 else "tie"
        task_results.append({"task": row.get("task"), "baseline_arm": row.get("baseline_arm"),
                             "delta": delta, "outcome": outcome,
                             "ci95_low": low, "ci95_high": high,
                             "n_pairs": row.get("n_pairs")})

    ok = {(r["arm"], r["context_length"]): r for r in data["performance"] if r["status"] == "ok"}
    crossovers, throughput = [], []
    for native in ("native-3b", "native-7b", "native-72b"):
        comparable = sorted(length for arm, length in ok if arm == native and ("transfer-3b-72b", length) in ok)
        for metric in ("cold_e2e_ttft_ms", "sunk_source_ttft_ms"):
            points = []
            for length in comparable:
                transfer_value, native_value = _metric(ok[("transfer-3b-72b", length)], metric), _metric(ok[(native, length)], metric)
                if transfer_value is not None and native_value is not None and transfer_value > 0:
                    points.append({"context_length": length, "speedup": native_value / transfer_value})
            if points:
                winners = [p for p in points if p["speedup"] >= 1.0]
                crossovers.append({"baseline_arm": native, "metric": metric, "points": points,
                                   "first_transfer_not_slower_context": winners[0]["context_length"] if winners else None})
        for length in comparable:
            transfer_tps, native_tps = _metric(ok[("transfer-3b-72b", length)], "decode_tps"), _metric(ok[(native, length)], "decode_tps")
            if transfer_tps is not None and native_tps is not None and native_tps != 0:
                throughput.append({"baseline_arm": native, "context_length": length,
                                   "transfer_tps": transfer_tps, "baseline_tps": native_tps,
                                   "ratio": transfer_tps / native_tps,
                                   "relative_difference": (transfer_tps - native_tps) / native_tps})

    ooms = [{"arm": r["arm"], "context_length": r["context_length"], "reason": r["reason"]}
            for r in data["performance"] if r["status"] == "oom"]
    return {"benchmark_wide_quality": benchmark_quality, "task_specific": task_results,
            "latency_crossover": crossovers, "throughput_similarity": throughput, "ooms": ooms}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white"})
    return plt


def _save(fig: Any, root: Path, name: str) -> None:
    for suffix in ("png", "pdf"):
        fig.savefig(root / f"{name}.{suffix}", dpi=220, bbox_inches="tight", facecolor="white")


def _note_missing(ax: Any, data: Mapping[str, Any]) -> None:
    unavailable = [r for r in data["performance"] if r["status"] != "ok"] + data["missing_points"]
    if unavailable:
        counts: dict[str, int] = {}
        for row in unavailable:
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        ax.text(.99, .01, "Unavailable: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())),
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#666")


def render_figures(data: Mapping[str, Any], output_dir: Path) -> list[str]:
    plt = _setup_plot()
    output_dir.mkdir(parents=True, exist_ok=True)
    perf = [r for r in data["performance"] if r["status"] == "ok"]
    overall = {r["arm"]: r["mean_score"] for r in data["quality"] if r["task"] == "__overall__"}
    made: list[str] = []

    def finish(fig: Any, name: str) -> None:
        _save(fig, output_dir, name); plt.close(fig); made.append(name)

    for name, latency, title in (("ttft_quality_frontier", "cold_e2e_ttft_ms", "Cold end-to-end TTFT vs quality"),
                                 ("latency_quality_tradeoff", "total_latency_ms", "End-to-end latency vs quality")):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for arm in ARM_ORDER:
            points = [(r["context_length"], _metric(r, latency), overall.get(arm)) for r in perf if r["arm"] == arm]
            points = [p for p in points if p[1] is not None and p[2] is not None]
            if points:
                ax.plot([p[1] for p in points], [p[2] for p in points], marker="o", color=COLORS[arm], label=ARM_LABELS[arm])
                for context_length, x, y in points: ax.annotate(f"{context_length//1024}K", (x, y), fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.set(xlabel=latency.replace("_", " ") + " (p50)", ylabel="Overall benchmark score", title=title); ax.grid(alpha=.25); ax.legend(frameon=False)
        _note_missing(ax, data); finish(fig, name)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    transfer = [r for r in perf if r["arm"] == "transfer-3b-72b"]
    x = list(range(len(transfer))); bottoms = [0.0] * len(transfer)
    for metric, label, color in (("source_prefill_ms", "source prefill (cold only)", "#72B7B2"),
                                 ("mapping_ms", "mapping/transfer", "#F2CF5B"),
                                 ("native_sink_ms", "native sink refresh", "#B279A2"),
                                 ("target_first_token_ms", "native anchor + first token", "#E45756")):
        values = [_metric(r, metric) or 0.0 for r in transfer]
        ax.bar(x, values, bottom=bottoms, label=label, color=color); bottoms = [a + b for a, b in zip(bottoms, values)]
    ax.set_xticks(x, [f"{r['context_length']//1024}K" for r in transfer]); ax.set(ylabel="p50 milliseconds", xlabel="Context", title="Transfer TTFT phase breakdown (cold)"); ax.legend(frameon=False); ax.grid(axis="y", alpha=.25)
    ax.text(.01, .01, "Sunk-source TTFT excludes the source-prefill segment.", transform=ax.transAxes, fontsize=8); _note_missing(ax, data); finish(fig, "phase_breakdown")

    fig, ax = plt.subplots(figsize=(7, 4.4))
    for arm in ARM_ORDER:
        rows = [r for r in perf if r["arm"] == arm]
        for metric, style, label in (("cold_e2e_ttft_ms", "-", "cold"), ("sunk_source_ttft_ms", "--", "sunk-source")):
            xy = [(r["context_length"], _metric(r, metric)) for r in rows if _metric(r, metric) is not None]
            if xy: ax.plot([a for a, _ in xy], [b for _, b in xy], style, marker="o", color=COLORS[arm], label=f"{ARM_LABELS[arm]} {label}")
    ax.set(xscale="log", yscale="log", xlabel="Context tokens", ylabel="p50 TTFT (ms)", title="Context scaling: cold and sunk-source TTFT"); ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=7, ncol=2); _note_missing(ax, data); finish(fig, "context_ttft")

    observed_tasks = {r["task"] for r in data["quality"] if r["task"] != "__overall__"}
    grouped_tasks = [task for _, group, _ in TASK_GROUPS for task in group if task in observed_tasks]
    tasks = grouped_tasks + sorted(observed_tasks - set(grouped_tasks))
    fig, ax = plt.subplots(figsize=(max(8.8, .72 * len(tasks) + 2.0), 5.1))
    width = .19
    x = list(range(len(tasks)))
    quality_index = {(r["task"], r["arm"]): r for r in data["quality"]}
    profile_styles = {
        "native-3b": {"color": "white", "edgecolor": "#666666", "linewidth": .9},
        "native-7b": {"color": "#4C78A8", "edgecolor": "#4C78A8", "linewidth": .7},
        "transfer-3b-72b": {"color": "#59A14F", "edgecolor": "#3F7F38", "linewidth": .7},
        "native-72b": {"color": "#202124", "edgecolor": "#202124", "linewidth": .7},
    }
    for group_name, group_tasks, facecolor in TASK_GROUPS:
        positions = [tasks.index(task) for task in group_tasks if task in tasks]
        if positions:
            ax.axvspan(min(positions) - .5, max(positions) + .5, color=facecolor, zorder=0)
            center = (min(positions) + max(positions)) / 2
            ax.text(center, 1.025, group_name, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, fontweight="bold")
    group_ends = []
    for _, group_tasks, _ in TASK_GROUPS[:-1]:
        positions = [tasks.index(task) for task in group_tasks if task in tasks]
        if positions:
            group_ends.append(max(positions) + .5)
    for separator in group_ends:
        ax.axvline(separator, color="#777777", lw=.8, ls="--", alpha=.8, zorder=1)
    for arm_index, arm in enumerate(ARM_ORDER):
        centers, values, lower_errors, upper_errors = [], [], [], []
        for task_index, task in enumerate(tasks):
            row = quality_index.get((task, arm))
            if row is None or row["mean_score"] is None:
                continue
            mean = row["mean_score"]
            low, high = _finite(row.get("ci95_low")), _finite(row.get("ci95_high"))
            centers.append(task_index + (arm_index - 1.5) * width)
            values.append(mean)
            lower_errors.append(max(0.0, mean - low) if low is not None else 0.0)
            upper_errors.append(max(0.0, high - mean) if high is not None else 0.0)
        if values:
            ax.bar(centers, values, width=width, label=ARM_LABELS[arm], zorder=2, **profile_styles[arm])
            if any(lower_errors) or any(upper_errors):
                ax.errorbar(centers, values, yerr=[lower_errors, upper_errors], fmt="none", ecolor="#444444", elinewidth=.8, capsize=2, zorder=3)
    task_ns = {task: max((r["n"] for r in data["quality"] if r["task"] == task), default=0) for task in tasks}
    labels = [f"{task.replace('_', ' ')}\nn={task_ns[task]}" for task in tasks]
    ax.axhline(0, color="#555", lw=.8, zorder=1)
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.set(ylabel="Mean benchmark score")
    ax.grid(axis="y", alpha=.25, zorder=.5)
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.16))
    fig.suptitle("Qwen2.5 3B→72B KV-cache transfer: quality by benchmark", y=.98, fontsize=13)
    fig.subplots_adjust(top=.70, bottom=.25)
    finish(fig, "benchmark_profile")

    fig, ax = plt.subplots(figsize=(5.8, 4.1)); native = [(3, overall.get("native-3b")), (7, overall.get("native-7b")), (72, overall.get("native-72b"))]; native = [(x, y) for x, y in native if y is not None]
    if native: ax.plot([x for x, _ in native], [y for _, y in native], marker="o", color="#202124")
    ax.axhline(0, color="#777", lw=.8); ax.set(xscale="log", xlabel="Native model size (billions of parameters)", ylabel="Overall score", title="Native model-size quality"); ax.grid(alpha=.25); finish(fig, "native_model_size_quality")

    fig, ax = plt.subplots(figsize=(7, 4.3))
    for arm in ARM_ORDER:
        xy = [(r["context_length"], r["peak_gpu_memory_bytes"] / (1024 ** 3)) for r in perf if r["arm"] == arm and isinstance(r.get("peak_gpu_memory_bytes"), (int, float))]
        if xy: ax.plot([a for a, _ in xy], [b for _, b in xy], marker="o", color=COLORS[arm], label=ARM_LABELS[arm])
    ax.set(xscale="log", xlabel="Context tokens", ylabel="Peak allocated GPU memory (GiB)", title="Memory and context scaling"); ax.grid(alpha=.25); ax.legend(frameon=False); _note_missing(ax, data); finish(fig, "memory_context_scaling")

    fig, ax = plt.subplots(figsize=(7, 4.3))
    for arm in ARM_ORDER:
        xy = [(r["context_length"], _metric(r, "decode_tps")) for r in perf if r["arm"] == arm and _metric(r, "decode_tps") is not None]
        if xy: ax.plot([a for a, _ in xy], [b for _, b in xy], marker="o", color=COLORS[arm], label=ARM_LABELS[arm])
    ax.set(xscale="log", xlabel="Context tokens", ylabel="Decode tokens / second (p50)", title="Decode throughput"); ax.grid(alpha=.25); ax.legend(frameon=False); _note_missing(ax, data); finish(fig, "decode_throughput")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=True, constrained_layout=True)
    perf_index = {(r["arm"], r["context_length"]): r for r in perf}
    for ax, metric, title in zip(axes, ("cold_e2e_ttft_ms", "sunk_source_ttft_ms"),
                                 ("Cold TTFT speedup", "Sunk-source TTFT speedup")):
        for native in ("native-3b", "native-7b", "native-72b"):
            xy = []
            for (arm, length), transfer_row in sorted(perf_index.items(), key=lambda item: item[0][1]):
                native_row = perf_index.get((native, length))
                if arm != "transfer-3b-72b" or native_row is None:
                    continue
                transfer_value, native_value = _metric(transfer_row, metric), _metric(native_row, metric)
                if transfer_value is not None and native_value is not None and transfer_value > 0:
                    xy.append((length, native_value / transfer_value))
            if xy:
                ax.plot([x for x, _ in xy], [y for _, y in xy], marker="o", color=COLORS[native], label=f"vs {ARM_LABELS[native]}")
        ax.axhline(1, color="#555", lw=.9, ls=":")
        ax.set(xscale="log", xlabel="Context tokens", title=title); ax.grid(alpha=.25)
        ax.text(.01, .02, ">1× favors transfer", transform=ax.transAxes, fontsize=8, color="#555")
    axes[0].set_ylabel("Native TTFT / transfer TTFT")
    axes[1].legend(frameon=False)
    _note_missing(axes[1], data); finish(fig, "ttft_speedup")

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    context = data.get("context_quality") or {}
    cells = context.get("cells", []) if isinstance(context, dict) else []
    classes = sorted({str(r.get("benchmark_class", "unknown")) for r in cells})
    for arm in ARM_ORDER:
        for klass in classes:
            xy = sorted((int(r["context_length"]), _finite(r.get("f1"))) for r in cells
                        if r.get("arm") == arm and str(r.get("benchmark_class", "unknown")) == klass)
            xy = [(x, y) for x, y in xy if y is not None]
            if xy:
                label = ARM_LABELS[arm] if len(classes) == 1 else f"{ARM_LABELS[arm]} ({klass})"
                ax.plot([x for x, _ in xy], [y for _, y in xy], marker="o", color=COLORS[arm], label=label)
    if cells:
        lengths = sorted({int(r["context_length"]) for r in cells})
        present = {(str(r.get("arm")), int(r["context_length"])) for r in cells}
        perf_status = {(r["arm"], r["context_length"]): r["status"] for r in data["performance"]}
        unavailable = [(arm, length, perf_status.get((arm, length), "missing"))
                       for arm in ARM_ORDER for length in lengths if (arm, length) not in present]
        for arm, length, status in unavailable:
            ax.scatter([length], [-.035], marker="x" if status == "oom" else "|", color=COLORS[arm], clip_on=False)
            ax.annotate(f"{ARM_LABELS[arm]} {status.upper()}", (length, -.035), rotation=45, fontsize=6,
                        xytext=(2, -2), textcoords="offset points", va="top")
    else:
        ax.text(.5, .5, "Context-quality input unavailable", transform=ax.transAxes, ha="center", va="center")
    ax.set(xscale="log", ylim=(-.08, 1.05), xlabel="Context tokens", ylabel="Controlled F1",
           title="Controlled context quality across available arms")
    ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=7, ncol=2) if cells else None
    finish(fig, "context_quality_f1")

    if data.get("hidden_diagnostics"):
        hidden = data["hidden_diagnostics"]; fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), constrained_layout=True)
        layers = sorted({r["layer"] for r in hidden.get("layer_tokens", [])})
        if layers: axes[0, 0].plot(layers, [sum(r["hidden_cosine"] for r in hidden["layer_tokens"] if r["layer"] == layer) / len([r for r in hidden["layer_tokens"] if r["layer"] == layer]) for layer in layers], marker="o")
        axes[0, 0].set(title="Hidden agreement", xlabel="Layer", ylabel="Cosine")
        for kind in ("key", "value"):
            rows = hidden.get("kv", []); xy = [(layer, [r["cosine"] for r in rows if r.get("layer") == layer and r.get("kind") == kind]) for layer in layers]; xy = [(x, sum(v)/len(v)) for x, v in xy if v]
            if xy: axes[0, 1].plot([x for x, _ in xy], [y for _, y in xy], marker="o", label=kind)
        axes[0, 1].set(title="KV agreement", xlabel="Layer", ylabel="Cosine"); axes[0, 1].legend(frameon=False)
        conditioned = hidden.get("error_conditioned", {})
        labels = [k for k in ("correct", "error") if k in conditioned]; axes[1, 0].bar(labels, [conditioned[k].get("hidden_cosine") or 0 for k in labels]); axes[1, 0].set(title="Error-conditioned hidden cosine")
        trends = hidden.get("context_trends", []); axes[1, 1].plot([r["max_context"] for r in trends], [r.get("hidden_cosine") for r in trends], marker="o"); axes[1, 1].set(title="Context trend", xlabel="Context tokens", ylabel="Hidden cosine")
        for ax in axes.flat: ax.grid(alpha=.25)
        finish(fig, "hidden_diagnostics")
    return made


def generate(quality_path: Path, performance_path: Path, output_dir: Path,
             context_path: Path | None = None, hidden_path: Path | None = None) -> dict[str, Any]:
    data = build_web_data(load_quality(quality_path), _json(performance_path), _json(context_path), _json(hidden_path))
    output_dir.mkdir(parents=True, exist_ok=True)
    data["figures"] = render_figures(data, output_dir)
    write_json(output_dir / "web-data.json", data)
    return data


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quality", type=Path, required=True, help="q25-full analysis JSON or CSV")
    p.add_argument("--performance", type=Path, required=True, help="timing harness summary JSON")
    p.add_argument("--context-quality", type=Path)
    p.add_argument("--hidden-states", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    generate(args.quality, args.performance, args.output_dir, args.context_quality, args.hidden_states)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
