from __future__ import annotations

"""Deterministic report and plot generator for Minitron 4B -> Llama 3.1 8B campaigns.

The generator is intentionally strict about required campaign artifacts. It writes
only derived report files under the chosen output directory and never invents
missing quality or timing measurements.
"""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable


METHODS = ("direct", "ridge", "learned", "native")
QUALITY_METHODS = ("direct", "ridge", "learned", "native")
REQUIRED_RELATIVE = (
    "screen-selection.json",
    "validation-selection.json",
    "confirmation-selection.json",
    "final/learned/final_summary.json",
    "final/ridge-comparator/final_summary.json",
)


class MissingArtifactError(FileNotFoundError):
    """Raised when a required campaign artifact is absent."""


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise MissingArtifactError(f"required artifact is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def require(root: Path, rel: str) -> Path:
    path = root / rel
    if not path.is_file():
        raise MissingArtifactError(f"required artifact is missing: {path}")
    return path


def find_one(root: Path, patterns: Iterable[str], label: str) -> Path:
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(root.glob(pattern))
    matches = sorted({path for path in matches if path.is_file()})
    if not matches:
        raise MissingArtifactError(
            f"required {label} artifact is missing; searched {', '.join(patterns)} under {root}"
        )
    if len(matches) > 1:
        names = ", ".join(str(path.relative_to(root)) for path in matches)
        raise ValueError(f"expected exactly one {label} artifact, found {len(matches)}: {names}")
    return matches[0]


def maybe_number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def first_number(mapping: dict[str, Any], keys: Iterable[str]) -> float | None:
    for key in keys:
        value = maybe_number(mapping.get(key))
        if value is not None:
            return value
    return None


def summary_quality(summary: dict[str, Any], method: str) -> dict[str, Any]:
    prefixes = ("final", "test", "validation", method)
    kl = first_number(summary, [f"{p}_kl32" for p in prefixes] + ["kl32", "mean_kl32"])
    se = first_number(
        summary,
        [f"{p}_kl32_se" for p in prefixes]
        + ["kl32_se", "mean_kl32_se", "final_kl32_stderr"],
    )
    top1 = first_number(summary, [f"{p}_top1" for p in prefixes] + ["top1", "mean_top1"])
    n = first_number(summary, ["n", "sample_count", "num_samples", "final_sample_count"])
    return {"method": method, "kl32": kl, "kl32_se": se, "top1": top1, "n": int(n) if n is not None else None}


def load_sample_rows(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    for key in ("samples", "rows", "final_samples"):
        value = payload.get(key) if isinstance(payload, dict) else None
        if isinstance(value, list):
            return [row for row in value if isinstance(row, dict)]
    raise ValueError(f"could not find sample rows in {path}")


def paired_metrics(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    deltas: list[float] = []
    wins = losses = ties = comparable = 0
    for row in rows:
        learned = first_number(row, ["kl32", f"{method}_kl32", "learned_kl32", "residual_kl32"])
        base = first_number(row, ["base_kl32", "ridge_kl32", "direct_kl32", "native_kl32"])
        if learned is None or base is None:
            continue
        comparable += 1
        delta = learned - base
        deltas.append(delta)
        if delta < 0:
            wins += 1
        elif delta > 0:
            losses += 1
        else:
            ties += 1
    if not deltas:
        return {"paired_sample_count": 0, "mean_delta_kl32": None, "delta_kl32_se": None, "wins": None, "losses": None, "ties": None}
    se = statistics.stdev(deltas) / math.sqrt(len(deltas)) if len(deltas) > 1 else 0.0
    return {"paired_sample_count": comparable, "mean_delta_kl32": statistics.fmean(deltas), "delta_kl32_se": se, "wins": wins, "losses": losses, "ties": ties}


def timing_ms(summary: dict[str, Any]) -> float | None:
    return first_number(summary, ("p50_ms", "median_ms", "mean_ms", "duration_ms"))


def ttft_rows(ttft: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cell in ttft.get("cells", []):
        prefix = int(cell["prefix_length"])
        timings = cell.get("timings", {})
        direct = timing_ms(timings.get("direct_online", {}))
        ridge_online = timing_ms(timings.get("ridge_online", {}))
        ridge_mapping = timing_ms(timings.get("ridge_mapping", {})) or 0.0
        learned_online = timing_ms(timings.get("learned_online", {}))
        learned_mapping = timing_ms(timings.get("learned_mapping", {})) or 0.0
        native = timing_ms(timings.get("native_prefill", {}))
        values = {
            "direct": direct,
            "ridge": None if ridge_online is None else ridge_online + ridge_mapping,
            "learned": None if learned_online is None else learned_online + learned_mapping,
            "native": native,
        }
        for method, ms in values.items():
            if ms is None:
                continue
            rows.append({"prefix_length": prefix, "method": method, "ttft_p50_ms": ms})
    if not rows:
        raise ValueError("TTFT artifact contains no usable timing cells")
    return sorted(rows, key=lambda row: (row["prefix_length"], row["method"]))


def worker_cost_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("**/worker-result.json")):
        payload = read_json(path)
        row: dict[str, Any] = {"path": str(path.relative_to(root)), "exit_status": payload.get("exit_status")}
        row["started_at_utc"] = payload.get("started_at_utc")
        row["finished_at_utc"] = payload.get("finished_at_utc")
        rows.append(row)
    if not rows:
        raise MissingArtifactError(f"required worker-result timing JSONs are missing under {root}")
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_outputs(out: Path, quality_rows: list[dict[str, Any]], timing_rows: list[dict[str, Any]], cost_rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 160})
    out.mkdir(parents=True, exist_ok=True)

    def save(fig: Any, name: str) -> None:
        fig.tight_layout()
        fig.savefig(out / f"{name}.png")
        fig.savefig(out / f"{name}.svg")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(quality_rows))
    ax.bar(list(x), [row["kl32"] for row in quality_rows], yerr=[row.get("kl32_se") or 0 for row in quality_rows], capsize=3)
    ax.set_xticks(list(x), [row["method"] for row in quality_rows])
    ax.set_ylabel("KL32 lower is better")
    ax2 = ax.twinx()
    ax2.plot(list(x), [row["top1"] for row in quality_rows], color="black", marker="o")
    ax2.set_ylabel("top1 higher is better")
    ax.set_title("Quality, native reference included")
    save(fig, "quality")

    fig, ax = plt.subplots(figsize=(7, 4))
    for method in METHODS:
        cells = [row for row in timing_rows if row["method"] == method]
        if cells:
            ax.plot([row["prefix_length"] for row in cells], [row["ttft_p50_ms"] for row in cells], marker="o", label=method)
    ax.set_xlabel("prefix length tokens")
    ax.set_ylabel("TTFT p50 ms")
    ax.legend()
    ax.set_title("TTFT vs prefix length")
    save(fig, "ttft_vs_prefix")

    q_by_method = {row["method"]: row for row in quality_rows}
    t256 = {row["method"]: row["ttft_p50_ms"] for row in timing_rows if row["prefix_length"] == 256}
    fig, ax = plt.subplots(figsize=(6, 4))
    for method in METHODS:
        if method in q_by_method and method in t256:
            ax.scatter([t256[method]], [q_by_method[method]["kl32"]], label=method)
            ax.annotate(method, (t256[method], q_by_method[method]["kl32"]))
    ax.set_xlabel("TTFT p50 at 256 tokens, ms")
    ax.set_ylabel("KL32 lower is better")
    ax.set_title("Quality vs TTFT tradeoff")
    save(fig, "quality_vs_ttft_256")

    fig, ax = plt.subplots(figsize=(7, 4))
    phase_counts: dict[str, int] = {}
    for row in cost_rows:
        phase = row["path"].split("/", 1)[0]
        phase_counts[phase] = phase_counts.get(phase, 0) + 1
    phases = sorted(phase_counts)
    ax.bar(phases, [phase_counts[p] for p in phases])
    ax.set_ylabel("worker-result files")
    ax.set_title("Training and selection cost proxy")
    save(fig, "training_selection_cost")


def build_report(root: Path, output_dir: Path) -> dict[str, Any]:
    for rel in REQUIRED_RELATIVE:
        require(root, rel)
    screen = read_json(root / "screen-selection.json")
    validation = read_json(root / "validation-selection.json")
    confirmation = read_json(root / "confirmation-selection.json")
    learned_summary = read_json(root / "final/learned/final_summary.json")
    ridge_summary = read_json(root / "final/ridge-comparator/final_summary.json")
    learned_samples = load_sample_rows(find_one(root, ("final/learned/final_samples.json", "final/learned/*samples*.json"), "learned final sample rows"))
    ridge_samples = load_sample_rows(find_one(root, ("final/ridge-comparator/final_samples.json", "final/ridge-comparator/*samples*.json"), "ridge final sample rows"))
    ttft_path = find_one(root, ("**/*ttft*.json", "**/*TTFT*.json"), "TTFT four-way JSON")
    ttft = read_json(ttft_path)
    timing_rows = ttft_rows(ttft)
    cost_rows = worker_cost_rows(root)

    quality_rows = [
        {**summary_quality(learned_summary, "learned"), **paired_metrics(learned_samples, "learned")},
        {**summary_quality(ridge_summary, "ridge"), **paired_metrics(ridge_samples, "ridge")},
        summary_quality(ridge_summary, "direct"),
        {"method": "native", "kl32": 0.0, "kl32_se": 0.0, "top1": 1.0, "n": None},
    ]
    for row in quality_rows:
        if row["method"] != "native" and (row.get("kl32") is None or row.get("top1") is None):
            raise ValueError(f"missing required quality metrics for {row['method']}; refusing to fabricate")
    quality_rows = sorted(quality_rows, key=lambda row: QUALITY_METHODS.index(row["method"]))

    summary = {
        "schema_version": "minitron-llama-four-way-report/v1",
        "campaign_root": str(root),
        "inputs": {
            "screen_selection": "screen-selection.json",
            "validation_selection": "validation-selection.json",
            "confirmation_selection": "confirmation-selection.json",
            "learned_final_summary": "final/learned/final_summary.json",
            "ridge_final_summary": "final/ridge-comparator/final_summary.json",
            "ttft": str(ttft_path.relative_to(root)),
        },
        "selection": {
            "screen_selected_count": len(screen.get("selected", [])),
            "validation_selected": validation.get("selected"),
            "confirmation_selected": confirmation.get("selected"),
        },
        "quality": quality_rows,
        "ttft": timing_rows,
        "cost": {"worker_result_count": len(cost_rows), "worker_results": cost_rows},
        "caveats": [
            "Native quality is a reference row with KL32=0 and top1=1, not a measured final artifact.",
            "Ridge and learned paired metrics are computed only where per-sample comparable KL fields exist.",
            "TTFT ridge and learned totals include mapping plus online decode when both phases are present.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "summary.json", summary)
    write_csv(output_dir / "quality.csv", quality_rows, ["method", "kl32", "kl32_se", "top1", "n", "paired_sample_count", "mean_delta_kl32", "delta_kl32_se", "wins", "losses", "ties"])
    write_csv(output_dir / "ttft.csv", timing_rows, ["prefix_length", "method", "ttft_p50_ms"])
    write_csv(output_dir / "worker_cost.csv", cost_rows, ["path", "exit_status", "started_at_utc", "finished_at_utc"])
    plot_outputs(output_dir, quality_rows, timing_rows, cost_rows)
    write_markdown(output_dir / "REPORT.md", summary)
    return summary


def fmt(value: Any) -> str:
    if value is None:
        return "absent"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = ["# Minitron 4B -> Llama 3.1 8B four-way report", "", "## Quality", "", "| method | KL32 | SE | top1 | paired n | mean paired delta KL32 |", "|---|---:|---:|---:|---:|---:|"]
    for row in summary["quality"]:
        lines.append(f"| {row['method']} | {fmt(row.get('kl32'))} | {fmt(row.get('kl32_se'))} | {fmt(row.get('top1'))} | {fmt(row.get('paired_sample_count'))} | {fmt(row.get('mean_delta_kl32'))} |")
    lines += ["", "## Timing", "", "See `ttft.csv` and `ttft_vs_prefix.{png,svg}`. The 256-token tradeoff is in `quality_vs_ttft_256.{png,svg}`.", "", "## Training and selection cost", "", f"Worker result JSONs consumed: {summary['cost']['worker_result_count']}.", "", "## Caveats", ""]
    lines += [f"- {caveat}" for caveat in summary["caveats"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="campaign root")
    parser.add_argument("--output-dir", type=Path, default=None, help="derived report output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    output_dir = args.output_dir or (root / "report")
    try:
        build_report(root, output_dir)
    except (MissingArtifactError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    print(output_dir)


if __name__ == "__main__":
    main()
