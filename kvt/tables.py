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


def _acc_pm(report_row: dict, arm: str) -> str:
    """Render 'acc ±half-CI' using the arm's bootstrap CI when present."""
    acc = report_row.get(arm)
    if acc is None:
        return "-"
    ci = report_row.get(f"{arm}_ci")
    if ci:
        return f"{acc:.3f} ±{(ci[1] - ci[0]) / 2:.3f}"
    return f"{acc:.3f}"


def render_benchmark_table(report: dict) -> str:
    """Rows carry per-arm accuracy + bootstrap CI ({arm}_ci=[lo,hi]); shown as acc ±half-CI."""
    rows = report["rows"]
    def present(arm: str) -> bool:
        return any(arm in r for r in rows)

    ctx_arms = sorted({k for r in rows for k in r if k.startswith("A->B(ctx") and not k.endswith("_ci")})
    full_arms = sorted({k for r in rows for k in r if k.startswith("A->B@") and not k.endswith("_ci")})
    arms = ["A->A"] + ctx_arms + [a for a in ("A->B", "A->B(direct)") if present(a)] + full_arms + ["B->B"]
    rets = ([("retention(ctx)", "retention_ctx")] if ctx_arms else []) + \
        ([("retention", "retention")] if present("A->B") or full_arms else [])
    headers = ["decode", "benchmark", *arms, *[label for label, _ in rets], "n"]
    table_rows = []
    for r in rows:
        row = [r["decode"], r["benchmark"], *[_acc_pm(r, a) for a in arms],
               *[r.get(field) for _, field in rets], r.get("n")]
        table_rows.append(row)
    title = f"prefill={report['prefill']}  examples={report.get('examples')}  (acc ± 95% bootstrap half-CI)"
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


def render_timing_table(report: dict) -> str:
    """End-to-end TTFT (ms, p50; medians over items) per suite: native A/B and A->B arms."""
    headers = ["suite", "med tokens", "native A", "native B", "A->B(full)", "A->B(ctx)",
               "speedup full", "speedup ctx"]
    rows = []
    for suite, block in report["suites"].items():
        s = block["summary"]
        rows.append([suite, s.get("median_tokens"), s.get("native_A"), s.get("native_B"),
                     s.get("A->B(full)"), s.get("A->B(ctx)"),
                     s.get("speedup_vs_B[A->B(full)]"), s.get("speedup_vs_B[A->B(ctx)]")])
        if suite == "lengths":
            for it in block["items"]:
                rows.append([f"  L={it['tokens']}", it["tokens"], it["native_A"], it["native_B"],
                             it["A->B(full)"], None,
                             (it["native_B"] / it["A->B(full)"]) if it["native_B"] and it["A->B(full)"] else None,
                             None])
    title = (f"TTFT p50 ms  {report['prefill']}->{report['decode']}  (mapper k={report.get('mapper_k')}, "
             f"incl. A prefill; {report.get('gpu')}; warmups={report['warmups']} reps={report['repetitions']})")
    return f"{title}\n{_grid(headers, rows)}"
