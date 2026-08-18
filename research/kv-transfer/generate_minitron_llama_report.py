"""Deterministic report and plot generator for Minitron 4B -> Llama 3.1 8B campaigns.

The generator is intentionally strict about required campaign artifacts. It writes
only derived report files under the chosen output directory and never invents
missing quality or timing measurements.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from datetime import datetime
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
        raise ValueError(
            f"expected exactly one {label} artifact, found {len(matches)}: {names}"
        )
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
    aliases = {
        "learned": ("residual", "learned", "final", "test", "validation"),
        "ridge": ("ridge", "final", "test", "validation"),
        "direct": ("direct", "base", "final", "test", "validation"),
    }
    prefixes = aliases.get(method, (method, "final", "test", "validation"))
    kl = first_number(summary, [f"{p}_kl32" for p in prefixes] + ["kl32", "mean_kl32"])
    se = first_number(
        summary,
        [f"{p}_kl32_se" for p in prefixes]
        + ["kl32_se", "mean_kl32_se", "final_kl32_stderr"],
    )
    top1 = first_number(summary, [f"{p}_top1" for p in prefixes] + ["top1", "mean_top1"])
    n = first_number(summary, ["n", "sample_count", "num_samples", "final_sample_count"])
    return {
        "method": method,
        "kl32": kl,
        "kl32_se": se,
        "top1": top1,
        "n": int(n) if n is not None else None,
    }


def load_sample_rows(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    for key in ("samples", "rows", "final_samples"):
        value = payload.get(key) if isinstance(payload, dict) else None
        if isinstance(value, list):
            return [row for row in value if isinstance(row, dict)]
    raise ValueError(f"could not find sample rows in {path}")


def _paired_delta(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"sample_count": 0, "mean_delta_kl32": None, "delta_kl32_se": None}
    se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return {
        "sample_count": len(values),
        "mean_delta_kl32": statistics.fmean(values),
        "delta_kl32_se": se,
    }


def learned_paired_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    direct_deltas: list[float] = []
    ridge_deltas: list[float] = []
    for row in rows:
        learned = first_number(row, ["residual_kl32", "learned_kl32", "kl32"])
        direct = first_number(row, ["direct_kl32"])
        ridge = first_number(row, ["ridge_kl32", "base_kl32"])
        if learned is not None and direct is not None:
            direct_deltas.append(learned - direct)
        if learned is not None and ridge is not None:
            ridge_deltas.append(learned - ridge)
    return {
        "paired_baselines": {
            "learned_minus_direct": _paired_delta(direct_deltas),
            "learned_minus_ridge": _paired_delta(ridge_deltas),
        }
    }


def ridge_paired_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    deltas: list[float] = []
    for row in rows:
        ridge = first_number(row, ["ridge_kl32", "kl32"])
        direct = first_number(row, ["direct_kl32", "base_kl32"])
        if ridge is not None and direct is not None:
            deltas.append(ridge - direct)
    return {"paired_baselines": {"ridge_minus_direct": _paired_delta(deltas)}}


def timing_ms(summary: dict[str, Any]) -> float | None:
    return first_number(summary, ("p50_ms", "median_ms", "mean_ms", "duration_ms"))


def ttft_rows(ttft: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cell in ttft.get("cells", []):
        prefix = int(cell["prefix_length"])
        timings = cell.get("timings", {})
        values = {
            "direct": timing_ms(timings.get("direct_online", {})),
            "ridge": timing_ms(timings.get("ridge_online", {})),
            "learned": timing_ms(timings.get("learned_online", {})),
            "native": timing_ms(timings.get("native_prefill", {})),
        }
        for method, ms in values.items():
            if ms is None:
                continue
            rows.append({"prefix_length": prefix, "method": method, "ttft_p50_ms": ms})
    if not rows:
        raise ValueError("TTFT artifact contains no usable timing cells")
    return sorted(rows, key=lambda row: (row["prefix_length"], row["method"]))


def parse_utc(value: Any, *, path: Path, field: str) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{path}: {field} must be an ISO UTC string")
    text = value.removesuffix("Z") + "+00:00" if value.endswith("Z") else value
    return datetime.fromisoformat(text)


def worker_phase(path: Path) -> str:
    return path.parts[0] if path.parts else "unknown"


def worker_cost_rows(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    phase_seconds: dict[str, float] = {}
    for path in sorted(root.glob("**/worker-result.json")):
        payload = read_json(path)
        rel = path.relative_to(root)
        started = parse_utc(payload.get("started_at_utc"), path=rel, field="started_at_utc")
        finished = parse_utc(payload.get("finished_at_utc"), path=rel, field="finished_at_utc")
        duration = None
        if started is not None and finished is not None:
            duration = (finished - started).total_seconds()
            if duration < 0:
                raise ValueError(f"{rel}: finished_at_utc precedes started_at_utc")
        phase = worker_phase(rel)
        row: dict[str, Any] = {
            "phase": phase,
            "path": str(rel),
            "exit_status": payload.get("exit_status"),
            "started_at_utc": payload.get("started_at_utc"),
            "finished_at_utc": payload.get("finished_at_utc"),
            "duration_seconds": duration,
        }
        rows.append(row)
        if duration is not None:
            phase_seconds[phase] = phase_seconds.get(phase, 0.0) + duration
    if not rows:
        raise MissingArtifactError(f"required worker-result timing JSONs are missing under {root}")
    phase_rows = [
        {"phase": phase, "gpu_seconds": phase_seconds[phase]}
        for phase in sorted(phase_seconds)
    ]
    return rows, phase_rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_outputs(
    out: Path,
    quality_rows: list[dict[str, Any]],
    timing_rows: list[dict[str, Any]],
    cost_by_phase: list[dict[str, Any]],
) -> None:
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
    ax.bar(
        list(x),
        [row["kl32"] for row in quality_rows],
        yerr=[row.get("kl32_se") or 0 for row in quality_rows],
        capsize=3,
    )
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
            ax.plot(
                [row["prefix_length"] for row in cells],
                [row["ttft_p50_ms"] for row in cells],
                marker="o",
                label=method,
            )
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
    phases = [row["phase"] for row in cost_by_phase]
    ax.bar(phases, [row["gpu_seconds"] for row in cost_by_phase])
    ax.set_ylabel("summed GPU-seconds")
    ax.set_title("Training and selection cost by phase")
    save(fig, "training_selection_cost")


def build_report(root: Path, output_dir: Path) -> dict[str, Any]:
    for rel in REQUIRED_RELATIVE:
        require(root, rel)
    screen = read_json(root / "screen-selection.json")
    validation = read_json(root / "validation-selection.json")
    confirmation = read_json(root / "confirmation-selection.json")
    learned_summary = read_json(root / "final/learned/final_summary.json")
    ridge_summary = read_json(root / "final/ridge-comparator/final_summary.json")
    learned_samples = load_sample_rows(
        find_one(
            root,
            ("final/learned/final_samples.json", "final/learned/*samples*.json"),
            "learned final sample rows",
        )
    )
    ridge_samples = load_sample_rows(
        find_one(
            root,
            (
                "final/ridge-comparator/final_samples.json",
                "final/ridge-comparator/*samples*.json",
            ),
            "ridge final sample rows",
        )
    )
    ttft_path = find_one(root, ("**/*ttft*.json", "**/*TTFT*.json"), "TTFT four-way JSON")
    ttft = read_json(ttft_path)
    timing_rows = ttft_rows(ttft)
    cost_rows, cost_by_phase = worker_cost_rows(root)

    quality_rows = [
        {**summary_quality(ridge_summary, "direct")},
        {**summary_quality(ridge_summary, "ridge"), **ridge_paired_metrics(ridge_samples)},
        {**summary_quality(learned_summary, "learned"), **learned_paired_metrics(learned_samples)},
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
        "cost": {
            "worker_result_count": len(cost_rows),
            "gpu_seconds_by_phase": cost_by_phase,
            "total_gpu_seconds": sum(row["gpu_seconds"] for row in cost_by_phase),
            "worker_results": cost_rows,
        },
        "caveats": [
            "Native quality is a reference row with KL32=0 and top1=1, not a measured final artifact.",
            "Learned paired deltas are reported separately as learned-minus-direct and learned-minus-ridge.",
            "Ridge paired deltas are reported as ridge-minus-direct where paired per-sample fields exist.",
            "TTFT ridge_online and learned_online are treated as inclusive online timings and are not double-counted with mapping phases.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "summary.json", summary)
    write_csv(
        output_dir / "quality.csv",
        flatten_quality_rows(quality_rows),
        [
            "method",
            "kl32",
            "kl32_se",
            "top1",
            "n",
            "paired_metric",
            "paired_sample_count",
            "mean_delta_kl32",
            "delta_kl32_se",
        ],
    )
    write_csv(output_dir / "ttft.csv", timing_rows, ["prefix_length", "method", "ttft_p50_ms"])
    write_csv(
        output_dir / "worker_cost.csv",
        cost_rows,
        ["phase", "path", "exit_status", "started_at_utc", "finished_at_utc", "duration_seconds"],
    )
    write_csv(output_dir / "gpu_seconds_by_phase.csv", cost_by_phase, ["phase", "gpu_seconds"])
    plot_outputs(output_dir, quality_rows, timing_rows, cost_by_phase)
    write_markdown(output_dir / "REPORT.md", summary)
    return summary


def flatten_quality_rows(quality_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in quality_rows:
        paired = row.get("paired_baselines")
        if isinstance(paired, dict) and paired:
            for label, metrics in sorted(paired.items()):
                rows.append(
                    {
                        **row,
                        "paired_metric": label,
                        "paired_sample_count": metrics.get("sample_count"),
                        "mean_delta_kl32": metrics.get("mean_delta_kl32"),
                        "delta_kl32_se": metrics.get("delta_kl32_se"),
                    }
                )
        else:
            rows.append({**row, "paired_metric": None})
    return rows


def fmt(value: Any) -> str:
    if value is None:
        return "absent"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Minitron 4B -> Llama 3.1 8B four-way report",
        "",
        "## Quality",
        "",
        "| method | KL32 | SE | top1 | paired metric | paired n | mean paired delta KL32 |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for row in flatten_quality_rows(summary["quality"]):
        lines.append(
            f"| {row['method']} | {fmt(row.get('kl32'))} | {fmt(row.get('kl32_se'))} | "
            f"{fmt(row.get('top1'))} | {fmt(row.get('paired_metric'))} | "
            f"{fmt(row.get('paired_sample_count'))} | {fmt(row.get('mean_delta_kl32'))} |"
        )
    lines += [
        "",
        "## Timing",
        "",
        "See `ttft.csv` and `ttft_vs_prefix.{png,svg}`. The 256-token tradeoff is in `quality_vs_ttft_256.{png,svg}`.",
        "",
        "## Training and selection cost",
        "",
        f"Worker result JSONs consumed: {summary['cost']['worker_result_count']}.",
        f"Total GPU-seconds: {fmt(summary['cost']['total_gpu_seconds'])}.",
        "",
        "| phase | GPU-seconds |",
        "|---|---:|",
    ]
    for row in summary["cost"]["gpu_seconds_by_phase"]:
        lines.append(f"| {row['phase']} | {fmt(row['gpu_seconds'])} |")
    lines += ["", "## Caveats", ""]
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
