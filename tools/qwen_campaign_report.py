#!/usr/bin/env python3
"""Aggregate Qwen overnight run envelopes into one JSON and Markdown report."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

SCHEMA = "qwen-overnight-report/v1"
ARMS = ("A", "M0", "M1024", "B")
EXPECTED_BENCHMARKS = ("quality_d50q10", "contractnli_d50q10", "zebralogic", "deveval")
EXPECTED_TTFT = ((1024, "needle2s_1k"), (8192, "needle2s_8k"),
                 (16384, "needle2s_16k"), (32768, "needle2s_32k"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as handle:
        handle.write(text)
        tmp = Path(handle.name)
    tmp.replace(path)


def atomic_json(path: Path, payload: Any) -> None:
    atomic_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def bootstrap(values: list[float], statistic: Callable[[np.ndarray], float], *, seed: int = 0,
              n_boot: int = 2000) -> dict[str, Any] | None:
    clean = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if not len(clean):
        return None
    estimate = float(statistic(clean))
    if len(clean) == 1:
        return {"estimate": estimate, "ci95": [estimate, estimate], "n": 1}
    rng = np.random.default_rng(seed)
    draws = clean[rng.integers(0, len(clean), size=(n_boot, len(clean)))]
    stats = np.asarray([statistic(row) for row in draws], dtype=float)
    return {"estimate": estimate, "ci95": [float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))],
            "n": int(len(clean))}


def clustered_mean(values: list[float], clusters: list[str], *, seed: int = 0, n_boot: int = 2000) -> dict[str, Any]:
    by_cluster: dict[str, list[float]] = defaultdict(list)
    for value, cluster in zip(values, clusters, strict=True):
        by_cluster[str(cluster)].append(float(value))
    keys = sorted(by_cluster)
    estimate = float(np.mean(values)) if values else float("nan")
    if len(keys) <= 1:
        return {"estimate": estimate, "ci95": [estimate, estimate], "n": len(values), "clusters": len(keys)}
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        rows = [value for key in sampled for value in by_cluster[str(key)]]
        stats.append(float(np.mean(rows)))
    return {"estimate": estimate, "ci95": [float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))],
            "n": len(values), "clusters": len(keys)}


def load_runs(run_root: Path) -> list[dict[str, Any]]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((run_root / "runs").glob("*.json"))]


def clean_benchmark(name: str) -> str:
    for suffix in ("_abcd_bos", "_abcd", "_bos"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def mapped_key(row: dict[str, Any]) -> str | None:
    return next((key for key in row if key.startswith("A->B(ctx") and not key.endswith("_ci")), None)


def collect_quality(runs: list[dict[str, Any]]) -> dict[str, Any]:
    benches: dict[str, dict[str, Any]] = defaultdict(dict)
    for run in runs:
        payload = run.get("payload")
        if run.get("status") != "completed" or not isinstance(payload, dict) or payload.get("command") != "evaluate-benchmark":
            continue
        arm = run.get("arm")
        for row in payload.get("rows", []):
            bench = clean_benchmark(row["benchmark"])
            if arm == "M0":
                for label, key in (("A", "A->A"), ("B", "B->B")):
                    if key in row:
                        benches[bench][label] = {"metric": "accuracy", "estimate": row[key],
                                                "ci95": row.get(f"{key}_ci"), "n": row["n"]}
            key = mapped_key(row)
            if arm in ("M0", "M1024") and key:
                benches[bench][arm] = {"metric": "accuracy", "estimate": row[key],
                                       "ci95": row.get(f"{key}_ci"), "n": row["n"]}
    return dict(benches)


def read_reason_file(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    settings: dict[str, Any] = {}
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if "settings" in record and "id" not in record:
            settings = record["settings"]
        elif "id" in record:
            rows[record["id"]] = record
    return settings, rows


def reason_arm(settings: dict[str, Any]) -> str | None:
    if settings.get("native") == "full":
        model = settings.get("model", "")
        if model == "qwen35-9B":
            return "A"
        if model == "qwen38-27B":
            return "B"
    if str(settings.get("arm", "")).startswith("A->B@"):
        return "M1024" if int(settings.get("native_window", 0)) == 1024 else "M0"
    return None


def item_clusters(bench: str, ids: list[str]) -> dict[str, str]:
    try:
        from kvt import reason as reason_mod
        from kvt import reason_benches  # noqa: F401

        items = {item.id: item for item in reason_mod.REASON_BENCHES[bench].load()}
        out = {}
        for item_id in ids:
            item = items[item_id]
            out[item_id] = str(item.meta.get("group") or item.meta.get("doc_id") or item_id)
        return out
    except Exception:
        return {item_id: item_id for item_id in ids}


def collect_reason(run_root: Path) -> dict[str, Any]:
    from kvt.reason import merge_retry, outcome

    grouped: dict[tuple[str, str], dict[str, tuple[Path, dict[str, dict[str, Any]]]]] = defaultdict(dict)
    reason_root = run_root / "reason"
    for path in sorted(reason_root.glob("**/*.jsonl")):
        if path.name.endswith(".scores.jsonl"):
            continue
        settings, rows = read_reason_file(path)
        bench, arm = settings.get("bench"), reason_arm(settings)
        if not bench or not arm:
            continue
        kind = "retry" if "retry_of_max_new" in settings else "first"
        grouped[(bench, arm)][kind] = (path, rows)

    benches: dict[str, dict[str, Any]] = defaultdict(dict)
    for (bench, arm), parts in grouped.items():
        if "first" not in parts:
            continue
        first_path, first = parts["first"]
        retry_path, retry = parts.get("retry", (None, {}))
        rows = merge_retry(first, retry)
        ids = sorted(rows)
        clusters = item_clusters(bench, ids)
        if bench == "deveval":
            try:
                from kvt.gen_deveval import arm_scores

                rows = arm_scores(first_path, retry_path)
                ids = sorted(rows)
                values = [float(rows[item_id]["pass"]) for item_id in ids]
                metric = "pass@1"
                failures = dict(Counter(rows[item_id].get("kind", "unknown") for item_id in ids))
            except (FileNotFoundError, KeyError):
                benches[bench][arm] = {"status": "pending_scorer", "n": len(ids)}
                continue
        else:
            values = [float(rows[item_id].get("correct", outcome(rows[item_id]) == "correct")) for item_id in ids]
            metric = "accuracy"
            failures = dict(Counter(outcome(rows[item_id]) for item_id in ids))
        stat = clustered_mean(values, [clusters[item_id] for item_id in ids])
        benches[bench][arm] = {"metric": metric, **stat, "outcomes": failures,
                               "first_path": str(first_path), "retry_path": str(retry_path) if retry_path else None}
    return dict(benches)


def length_from_suite(suite: str) -> int | None:
    match = re.search(r"_(\d+)k(?:_|$)", suite)
    return None if match is None else int(match.group(1)) * 1024


def collect_timing(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        payload = run.get("payload")
        arm = run.get("arm")
        if run.get("status") != "completed" or arm not in ("M0", "M1024") or not isinstance(payload, dict):
            continue
        if payload.get("command") != "timing":
            continue
        for suite, data in payload.get("suites", {}).items():
            length = length_from_suite(suite)
            items = data.get("items", [])
            native_a = [item["native_A"] for item in items if item.get("native_A") is not None]
            native_b = [item["native_B"] for item in items if item.get("native_B") is not None]
            mapped = [item["A->B(ctx)"] for item in items if item.get("A->B(ctx)") is not None]
            ratios = [item["native_B"] / item["A->B(ctx)"] for item in items
                      if item.get("native_B") is not None and item.get("A->B(ctx)")]
            map_ms = [item["A->B(ctx)_parts"]["map"] for item in items
                      if item.get("A->B(ctx)_parts", {}).get("map") is not None]
            window_ms = ([0.0] * len(items) if arm == "M0" else [
                item["A->B(ctx)_parts"]["B_native_window"] for item in items
                if item.get("A->B(ctx)_parts", {}).get("B_native_window") is not None
            ])
            row = {
                "suite": suite,
                "prefix_tokens": length,
                "arm": arm,
                "native_A_median_ms": bootstrap(native_a, np.median),
                "native_B_median_ms": bootstrap(native_b, np.median),
                "mapped_median_ms": bootstrap(mapped, np.median),
                "mapped_p90_ms": bootstrap(mapped, lambda values: float(np.quantile(values, 0.9))),
                "speedup_vs_B": bootstrap(ratios, np.median),
                "map_median_ms": bootstrap(map_ms, np.median),
                "native_window_median_ms": bootstrap(window_ms, np.median),
            }
            rows.append(row)
    return sorted(rows, key=lambda row: (row["prefix_tokens"] or 0, row["arm"]))


def artifact_manifest(run_root: Path, mapper: Path, runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    paths = {mapper.resolve()}
    paths.update(path.resolve() for path in (run_root / "runs").glob("*.json"))
    for run in runs:
        for artifact in run.get("artifacts", []):
            path = Path(artifact["path"])
            if path.is_file():
                paths.add(path.resolve())
    return [{"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)} for path in sorted(paths)]


def build_report(run_root: Path, mapper: Path) -> dict[str, Any]:
    runs = load_runs(run_root)
    quality = collect_quality(runs)
    reason = collect_reason(run_root)
    benchmarks = dict(quality)
    for bench, arms in reason.items():
        benchmarks.setdefault(bench, {}).update(arms)
    for bench in EXPECTED_BENCHMARKS:
        arms = benchmarks.setdefault(bench, {})
        for arm in ARMS:
            arms.setdefault(arm, {"status": "pending"})
    timing = collect_timing(runs)
    timing_keys = {(row["prefix_tokens"], row["arm"]) for row in timing}
    for prefix_tokens, suite in EXPECTED_TTFT:
        for arm in ("M0", "M1024"):
            if (prefix_tokens, arm) not in timing_keys:
                timing.append({
                    "suite": suite,
                    "prefix_tokens": prefix_tokens,
                    "arm": arm,
                    "status": "pending",
                    "native_A_median_ms": None,
                    "native_B_median_ms": None,
                    "mapped_median_ms": None,
                    "mapped_p90_ms": None,
                    "speedup_vs_B": None,
                    "map_median_ms": None,
                    "native_window_median_ms": None,
                })
    timing.sort(key=lambda row: (row["prefix_tokens"], row["arm"]))
    return {
        "schema_version": SCHEMA,
        "campaign": "qwen35-9B-to-qwen38-27B-screen-v1",
        "models": {"source": "qwen35-9B", "target": "qwen38-27B"},
        "mapper": {"path": str(mapper.resolve()), "sha256": sha256_file(mapper)},
        "run_status": {run.get("job", "unknown"): run.get("status", "unknown") for run in runs},
        "benchmarks": benchmarks,
        "ttft": timing,
        "artifacts": artifact_manifest(run_root, mapper, runs),
    }


def ci_text(metric: dict[str, Any] | None, scale: float = 1.0) -> str:
    if not metric:
        return "pending"
    lo, hi = metric.get("ci95") or (None, None)
    estimate = metric.get("estimate")
    if estimate is None:
        return "pending"
    return f"{scale * estimate:.3f} [{scale * lo:.3f}, {scale * hi:.3f}]" if lo is not None else f"{scale * estimate:.3f}"


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# Qwen overnight screen report", "", f"Mapper SHA-256: `{report['mapper']['sha256']}`", "",
             "## Quality screens", "", "| Benchmark | A | M0 | M1024 | B |", "|---|---:|---:|---:|---:|"]
    for bench, arms in sorted(report["benchmarks"].items()):
        cells = []
        for arm in ARMS:
            value = arms.get(arm)
            cells.append("pending" if not value or value.get("status") else ci_text(value))
        lines.append(f"| {bench} | " + " | ".join(cells) + " |")
    lines += ["", "Values are estimates with 95% bootstrap confidence intervals. Reasoning and generation screens use cluster resampling when benchmark group metadata is available.", "",
              "## TTFT x-axis", "", "| Tokens | Arm | Median TTFT ms | P90 TTFT ms | Speedup vs B | Map ms | Native-window ms |",
              "|---:|---|---:|---:|---:|---:|---:|"]
    for row in report["ttft"]:
        lines.append("| {prefix_tokens} | {arm} | {median} | {p90} | {speedup} | {map_ms} | {window_ms} |".format(
            prefix_tokens=row["prefix_tokens"], arm=row["arm"], median=ci_text(row["mapped_median_ms"]),
            p90=ci_text(row["mapped_p90_ms"]), speedup=ci_text(row["speedup_vs_B"]),
            map_ms=ci_text(row["map_median_ms"]), window_ms=ci_text(row["native_window_median_ms"])))
    lines += ["", "## Run status", ""]
    lines.extend(f"- `{job}`: {status}" for job, status in sorted(report["run_status"].items()))
    lines += ["", "## Artifact digests", "", "| Path | Bytes | SHA-256 |", "|---|---:|---|"]
    lines.extend(f"| `{row['path']}` | {row['bytes']} | `{row['sha256']}` |" for row in report["artifacts"])
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_report(args.run_root.resolve(), args.mapper.expanduser().resolve())
    atomic_json(args.json_out, report)
    atomic_text(args.markdown_out, render_markdown(report))
    print(json.dumps({"json": str(args.json_out), "markdown": str(args.markdown_out),
                      "artifact_count": len(report["artifacts"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
