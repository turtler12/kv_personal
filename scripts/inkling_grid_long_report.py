"""Collect immutable long/true in-place timing evidence without inferring quality.

Producer and per-rank receiver intervals overlap; they are diagnostics, never an
additive phase breakdown. Audit requests remain separate from measured latency.
"""

import argparse
import base64
import html
import json
from collections import defaultdict
from pathlib import Path

from scripts.inkling_window2_speed_report import aggregate, file_sha, read


def receiver_identity(row):
    ranks = row["proof"]["ranks"]
    if len(ranks) != 8 or sorted(r["rank"] for r in ranks) != list(range(8)):
        raise ValueError("incomplete receiver rank receipts")
    for field in ("nonce", "request_id", "weight_index_sha256", "prefix_sha256"):
        if len({r[field] for r in ranks}) != 1:
            raise ValueError(f"receiver ranks disagree on {field}")
    if any(r["nonce"] != row["proof"]["nonce"] for r in ranks):
        raise ValueError("receiver nonce differs from request")
    return ranks[0]["weight_index_sha256"]


def load(roots):
    sources, audits, errors, warmups = [], [], [], []
    groups = defaultdict(list)
    for root in roots:
        root = Path(root)
        ticket = root / "ticket.json"
        if not ticket.exists():
            # The completed earlier compact window holds the exact64/128K
            # native controls under its original, explicitly named ticket.
            ticket = root / "compact-ticket.json"
        host = read(ticket)["host"]
        sources.append(dict(path=str(ticket), sha256=file_sha(ticket), host=host))
        for name in ("failure.json", "archive-failure.json"):
            path = root / name
            if path.exists():
                errors.append(dict(path=str(path), sha256=file_sha(path), status=read(path)))
        release = root / "gpu-released.json"
        if release.exists():
            sources.append(dict(path=str(release), sha256=file_sha(release), release=read(release)))
        for path in sorted(root.glob("*-status.json")):
            status = read(path)
            if status.get("returncode", 0) or status.get("status") == "not_attempted_budget":
                errors.append(dict(path=str(path), sha256=file_sha(path), status=status))
        for path in sorted((root / "results").glob("*/summary.json")):
            summary = read(path)
            run = f"{root.name}/{path.parent.name}"
            sources.append(dict(path=str(path), sha256=file_sha(path), complete=summary.get("complete")))
            if summary.get("scope", "").startswith("native synchronous"):
                warmups.append(dict(run=run, warmup=summary.get("warmup"),
                                    scheduling=summary.get("native_chunk_tokens"), scope=summary["scope"]))
                for item in sorted(path.parent.glob("*.json")):
                    row = read(item)
                    if "call_seconds" not in row:
                        continue
                    if row["status"] != "ok":
                        errors.append(dict(run=run, row=row))
                        continue
                    key = (run, "native-full", row["prompt_tokens"], "native", None, None, host)
                    groups[key].append(dict(uid=row["uid"], status="ok", seconds=row["call_seconds"],
                                            prompt_sha256=row["input_ids_sha256"], phases_seconds={}, raw=row))
                continue
            for row in summary.get("rows", []):
                if "ttft_ms" not in row:
                    continue
                weight = receiver_identity(row)
                identity = dict(weight_index_sha256=weight, recipe=row.get("recipe"),
                                source=row.get("source"), projection=row.get("projection"), arm=row["arm"],
                                embedding_source=row.get("embedding_source", "captured"))
                if row.get("audit_only"):
                    checks = [r["audit"] for r in row["proof"]["ranks"]]
                    compared = sum(r["compared"] for r in checks)
                    equal = sum(r["equal"] for r in checks)
                    audits.append(dict(run=run, identity=identity, uid=row["uid"], compared=compared,
                                       equal=equal, exact=all(r["compared"] == r["equal"] == 288 for r in checks),
                                       raw=row))
                    continue
                if any(r.get("audit") is not None for r in row["proof"]["ranks"]):
                    raise ValueError("unlabelled audit cannot enter measured latency")
                # A fixed suffix and recipe define a distinct cell. Never merge
                # half/quarter document tails or numerical projection variants.
                key = (run, row["arm"], row["original_tokens"], json.dumps(identity, sort_keys=True),
                       row["native_suffix"], row["small_native_prefix"], host)
                ranks = row["proof"]["ranks"]
                groups[key].append(dict(
                    uid=row["uid"], status="ok", seconds=row["ttft_ms"] / 1000,
                    prompt_sha256=row["original_input_ids_sha256"], phases_seconds={}, identity=identity,
                    overlapping_diagnostics_seconds=dict(
                        producer=row["producer_ms"] / 1000,
                        max_rank_patch=max(r["patch_ms"] for r in ranks) / 1000,
                        max_rank_wait_and_setup=max(r["wait_and_setup_ms"] for r in ranks) / 1000),
                    raw=row))
    cells = [dict(run=k[0], arm=k[1], original_tokens=k[2], identity=k[3],
                  native_suffix=k[4], small_native_prefix=k[5], host=k[6], **aggregate(rows))
             for k, rows in groups.items()]
    for cell in cells:
        controls = [c for c in cells if c["arm"] == "native-full"
                    and c["host"] == cell["host"]
                    and c["original_tokens"] == cell["original_tokens"]
                    and c["prompt_hashes"] == cell["prompt_hashes"]]
        best = min(controls, key=lambda c: c["median_seconds"]) if controls else None
        cell["fastest_exact_prompt_native"] = best["run"] if best else None
        cell["speedup"] = best["median_seconds"] / cell["median_seconds"] if best else None
        cell["sample_note"] = "single measured request; no confidence interval" if cell["n"] == 1 else "measured trials"
    return dict(scope="measured client TTFT; no extrapolation, answer-quality inference or additive phase claim",
                cells=cells, audits=audits, errors=errors, warmups=warmups, sources=sources,
                notes=["Producer and receiver intervals overlap and must not be stacked or summed.",
                       "Native generation excludes HTTP; transfer includes HTTP and request feature preparation.",
                       "Model loading and distilled whole-vocabulary table preparation are amortized setup outside request timing.",
                       "State parity on short audit prompts does not establish long-context answer quality.",
                       "n=1 means one request, not necessarily first-use or cold-runtime latency."])


def label(cell):
    if cell["arm"] == "native-full":
        chunk = cell["rows"][0]["raw"].get("native_chunk_tokens", "unknown")
        return f"Native Small · chunk{chunk}"
    identity = cell["rows"][0]["identity"]
    name = "Fixed-grid native control" if cell["arm"] == "identity" else (
        "True Mini features · " + str(identity["projection"]) if identity["source"] == "mini6"
        else "Distilled vocabulary features")
    if identity["source"] == "mini6" and identity.get("embedding_source") == "native-table":
        name += " · exact static table"
    return f"{name} · {cell['arm']} · suffix{cell['native_suffix']}"


def render(data, output):
    """Publish measured points only; diagnostics remain an unstacked table."""
    if not data["cells"]:
        raise ValueError("no completed measurements to plot")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(13, 8))
    series = defaultdict(list)
    for cell in data["cells"]:
        series[(cell["host"], label(cell))].append(cell)
    palette = ["#bd813f", "#b56f9c", "#5c6cb0"]
    multiple_hosts = len({c["host"] for c in data["cells"]}) > 1
    for index, ((host, name), cells) in enumerate(series.items()):
        ordered = sorted(cells, key=lambda c: c["original_tokens"])
        first = ordered[0]
        color = ("#171717" if first["arm"] == "native-full" else
                 "#aaa69e" if first["arm"] == "identity" else
                 "#5f896d" if first["rows"][0]["identity"]["source"] != "mini6" else
                 "#17577d" if first["native_suffix"] == 1025 else palette[index % len(palette)])
        # Separate cells with the same length can have different prompt sets or
        # runtime histories. Do not silently pick a favorable duplicate.
        unique = len({c["original_tokens"] for c in ordered}) == len(ordered)
        ax.plot([c["original_tokens"] / 1024 for c in ordered], [c["median_seconds"] for c in ordered],
                color=color, linewidth=1.8, linestyle="-" if unique else "none", marker="o",
                label=f"{name} · {host}" if multiple_hosts else name)
        for c in ordered:
            ax.scatter(c["original_tokens"] / 1024, c["median_seconds"], edgecolors=color,
                       facecolors="white" if c["n"] == 1 else color, s=55, zorder=3)
    lengths = sorted({c["original_tokens"] for c in data["cells"]})
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    seconds = [2.0 ** i for i in range(-5, 15)]
    low, high = ax.get_ylim()
    ax.yaxis.set_major_locator(FixedLocator([s for s in seconds if low <= s <= high]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}s"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([n / 1024 for n in lengths], [f"{n / 1024:.0f}K" for n in lengths])
    ax.set(xlabel="Original input length (tokens; K=1024)", ylabel="Measured time to first token (seconds, log scale)",
           title="Full native and in-place transfer · identical original prompts for speed ratios")
    ax.grid(axis="y", color="#e5e3df")
    ax.legend(fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.16), frameon=False)
    fig.text(.01, .01, "Open points: n=1. Model startup excluded; each native warmup/scope listed separately. No quality inference.",
             fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .14, 1, 1))
    fig.savefig(output.with_suffix(".png"), dpi=170)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)
    rows = []
    for c in sorted(data["cells"], key=lambda c: (c["original_tokens"], c["run"], c["arm"])):
        representative = sorted(c["rows"], key=lambda r: r["seconds"])[(c["n"] - 1) // 2]
        diag = representative.get("overlapping_diagnostics_seconds", {})
        values = [label(c), c["original_tokens"], c["n"], f"{c['median_seconds']:.4f}",
                  "unpaired" if c["speedup"] is None else f"{c['speedup']:.2f}×",
                  *["—" if key not in diag else f"{diag[key]:.4f}" for key in
                    ("producer", "max_rank_patch", "max_rank_wait_and_setup")], c["run"]]
        rows.append("<tr>" + "".join("<td>" + html.escape(str(v)) + "</td>" for v in values) + "</tr>")
    image = base64.b64encode(output.with_suffix(".png").read_bytes()).decode()
    headings = ("Route", "Original tokens", "n", "TTFT s", "Native / route", "Producer s", "Max rank patch s",
                "Max rank wait/setup s", "Run")
    page = """<!doctype html><meta charset='utf-8'><title>Measured long-context transfer latency</title>
<style>body{font:15px system-ui;margin:28px;color:#232323}h1{font-size:25px}img{width:100%;max-width:1400px}
table{border-collapse:collapse;font-size:12px;width:100%}th,td{text-align:left;padding:8px;border-bottom:1px solid #ddd}
th{background:#f2f1ed}details{margin-top:20px}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>
<h1>Measured long-context transfer latency</h1><p>All points are actual completed requests. Speed ratios require the
same host and identical original prompt hashes. No extrapolation or answer-quality claim is made.</p>"""
    page += f"<img alt='Measured time to first token by original input length' src='data:image/png;base64,{image}'>"
    page += "<p>Model loading and distilled whole-vocabulary table preparation are amortized setup outside request timing.</p>"
    page += "<p><b>Diagnostic intervals overlap.</b> Producer, rank patch and waiting times must not be added or stacked. "
    page += "They come from the actual median-total request; the client TTFT is the measured end-to-end quantity.</p>"
    page += "<table><thead><tr>" + "".join(f"<th>{h}</th>" for h in headings) + "</tr></thead><tbody>"
    page += "".join(rows) + "</tbody></table>"
    for key in ("warmups", "audits", "errors", "sources"):
        page += f"<details><summary>{key.title()}</summary><pre>{html.escape(json.dumps(data[key], indent=2))}</pre></details>"
    output.with_suffix(".html").write_text(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure-base", type=Path)
    args = parser.parse_args()
    result = load(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    if args.figure_base:
        render(result, args.figure_base)


if __name__ == "__main__":
    main()
