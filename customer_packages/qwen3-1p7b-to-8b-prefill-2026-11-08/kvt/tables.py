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

    meta = ("_ci", "_ttft_ms", "_speedup_vs_big")  # per-arm suffixes, not arms (latency: own table)
    ctx_arms = sorted({k for r in rows for k in r if k.startswith("A->B(ctx") and not k.endswith(meta)})
    full_arms = sorted({k for r in rows for k in r if k.startswith("A->B@") and not k.endswith(meta)})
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


def render_inline_latency_table(report: dict) -> str:
    """evaluate-benchmark's inline latency: median TTFT (ms) per arm over the scored prompts, and
    speedup vs always running the bigger model natively (ratio of summed TTFTs, paired prompts)."""
    rows = [r for r in report["rows"] if "latency_gpu" in r]
    arms = sorted({k[: -len("_ttft_ms")] for r in rows for k in r if k.endswith("_ttft_ms")},
                  key=lambda a: (a != "A->A", a == "B->B", a))
    sp_arms = [a for a in arms if any(f"{a}_speedup_vs_big" in r for r in rows)]
    headers = ["decode", "benchmark", *[f"{a} ms" for a in arms], *[f"{a} speedup" for a in sp_arms], "n"]
    fmt = lambda v, f: "-" if v is None else format(v, f)  # noqa: E731
    table_rows = [[r["decode"], r["benchmark"], *[fmt(r.get(f"{a}_ttft_ms"), ".1f") for a in arms],
                   *[fmt(r.get(f"{a}_speedup_vs_big"), ".2f") + ("x" if r.get(f"{a}_speedup_vs_big") else "")
                     for a in sp_arms], r.get("n")] for r in rows]
    title = (f"inline TTFT on {rows[0]['latency_gpu']} (median ms per prompt; speedup = bigger model's "
             f"native time / arm time, summed over the same prompts)")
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




def render_timing_table(report: dict) -> str:
    """End-to-end TTFT (ms, p50; medians over items) per suite: native A/B and A->B arms."""
    headers = ["suite", "med tokens", "native A", "native B", "A->B(full)", "A->B(ctx)",
               "speedup vs big (full)", "speedup vs big (ctx)"]
    rows = []
    for suite, block in report["suites"].items():
        s = block["summary"]
        rows.append([suite, s.get("median_tokens"), s.get("native_A"), s.get("native_B"),
                     s.get("A->B(full)"), s.get("A->B(ctx)"),
                     s.get("speedup_vs_big[A->B(full)]"), s.get("speedup_vs_big[A->B(ctx)]")])
    title = (f"TTFT p50 ms  {report['prefill']}->{report['decode']}  (mapper k={report.get('mapper_k')}, "
             f"incl. A prefill; speedup = native(bigger model) / transfer; {report.get('gpu')}; "
             f"warmups={report['warmups']} reps={report['repetitions']})")
    return f"{title}\n{_grid(headers, rows)}"
