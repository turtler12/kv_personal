"""Plain ASCII table renderers for kvt reports (no dependencies)."""

from __future__ import annotations

from typing import Any


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _grid(headers: list[str], rows: list[list[Any]]) -> str:
    cells = [[_fmt(c) for c in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in cells:
        for i, c in enumerate(row):
            widths[i] = max(widths[i], len(c))
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    sep = "  ".join("-" * widths[i] for i in range(len(headers)))
    body = "\n".join("  ".join(c.ljust(widths[i]) for i, c in enumerate(row)) for row in cells)
    return f"{line}\n{sep}\n{body}"


def render_benchmark_table(report: dict) -> str:
    """report: {prefill, decode_names, examples, rows:[{decode,benchmark,A->A,A->B,A->B(direct)?,B->B,retention}]}"""
    rows = report["rows"]
    has_direct = any("A->B(direct)" in r for r in rows)
    headers = ["decode", "benchmark", "A->A", "A->B"]
    if has_direct:
        headers.append("A->B(direct)")
    headers += ["B->B", "retention", "n"]
    table_rows = []
    for r in rows:
        row = [r["decode"], r["benchmark"], r.get("A->A"), r.get("A->B")]
        if has_direct:
            row.append(r.get("A->B(direct)"))
        row += [r.get("B->B"), r.get("retention"), r.get("n")]
        table_rows.append(row)
    title = f"prefill={report['prefill']}  examples={report.get('examples')}"
    return f"{title}\n{_grid(headers, table_rows)}"


def render_lm_table(report: dict) -> str:
    """report: {prefill, decode, prompts, metrics:[{metric, A->B, B->B, ci}]}"""
    headers = ["metric", "A->B", "B->B", "95% CI (A->B)"]
    rows = []
    for m in report["metrics"]:
        ci = m.get("ci")
        ci_s = "-" if not ci else f"[{ci[0]:.4f}, {ci[1]:.4f}]"
        rows.append([m["metric"], m.get("A->B"), m.get("B->B"), ci_s])
    title = f"prefill={report['prefill']} -> decode={report['decode']}  prompts={report.get('prompts')}"
    return f"{title}\n{_grid(headers, rows)}"


def render_latency_table(report: dict) -> str:
    """report: {prefill, decode, cells:[{prefix_length, mapper_p50, boundary_p50, transfer_p50, transfer_p95, baseline_p50, speedup_p50, speedup_p95}]}"""
    headers = [
        "prefix", "mapper p50", "boundary p50", "transfer p50", "transfer p95",
        "baseline p50", "speedup p50", "speedup p95",
    ]
    rows = []
    for c in report["cells"]:
        rows.append([
            c["prefix_length"], c["mapper_p50"], c["boundary_p50"], c["transfer_p50"],
            c["transfer_p95"], c["baseline_p50"], c["speedup_p50"], c["speedup_p95"],
        ])
    title = f"prefill={report['prefill']} -> decode={report['decode']}  (ms)"
    return f"{title}\n{_grid(headers, rows)}"
