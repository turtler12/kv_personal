"""Render actual compact-grid latency with matched original prompts and audit provenance."""

import argparse
import base64
import html
import json
from collections import defaultdict
from pathlib import Path

from scripts.inkling_window2_speed_report import aggregate, file_sha, read

LABELS = {
    "native-full": "Native Small · original context",
    "native-grid-direct": "Native Small · fixed 8/64 grid",
    "grid-native-cache": "Fixed grid · native cache round trip",
    "grid-true": "Fixed grid + true Mini features · affine V",
    "grid-query-true": "Fixed grid + true Mini features · query-trained K/V",
    "grid-distilled": "Fixed grid + distilled vocabulary features",
    "native-floor": "Native Small · fastest measured scheduling",
}
COLORS = dict(zip(LABELS, ["#444444", "#b6b1a7", "#9aabad", "#5e896d", "#bd813f", "#17587d", "#111111"], strict=True))
PHASES = {
    "input_preparation": "Token IDs + fixed grid",
    "receiver_clock": "Request setup",
    "allocation": "Buffer allocation",
    "parallel_compact_and_features": "Concurrent compact Small + features",
    "raw_features_to_cpu": "Feature copies",
    "true_projection_cpu": "Mini projection",
    "copy_pool_correct_handoff": "Pool + map + handoff",
    "receiver_to_first_token": "Receiver first token",
    "unattributed": "Other client overhead",
}


def load(root):
    groups = defaultdict(list)
    audits = []
    errors = []
    sources = []
    for path in sorted(root.glob("*-status.json")):
        status = read(path)
        if status.get("returncode", 0):
            errors.append(dict(run=path.name.removesuffix("-status.json"), launch_status=status,
                               path=str(path), sha256=file_sha(path)))
    for path in sorted((root / "results").glob("*/summary.json")):
        summary = read(path)
        run = path.parent.name
        sources.append(dict(path=str(path), sha256=file_sha(path)))
        if summary.get("scope", "").startswith("native synchronous"):
            for p in sorted(path.parent.glob("*.json")):
                r = read(p)
                if "call_seconds" not in r or r["status"] != "ok":
                    continue
                groups[(run, "native-floor", r["prompt_tokens"])].append(
                    dict(
                        uid=r["uid"],
                        status="ok",
                        seconds=r["call_seconds"],
                        prompt_sha256=r["input_ids_sha256"],
                        phases_seconds={},
                        raw=r,
                    )
                )
            continue
        for r in summary.get("records", []):
            if r["status"] != "ok":
                errors.append(dict(run=run, row=r))
                continue
            if "target_gate" in r or r.get("timing_claim") is False:
                audits.append(dict(run=run, row=r))
                continue
            if "client_ttft_ms" not in r:
                continue
            seconds = r["client_ttft_ms"] / 1000
            phases = {k: v / 1000 for k, v in r["phase_ms"].items()}
            if sum(phases.values()) > seconds + 0.002:
                raise ValueError("phase sum exceeds measured TTFT")
            phases["unattributed"] = max(0, seconds - sum(phases.values()))
            display_arm = "grid-query-true" if r["arm"] == "grid-true" and run.startswith("query-true-") else r["arm"]
            groups[(run, display_arm, r["prompt_tokens"])].append(
                dict(
                    uid=r["uid"],
                    status="ok",
                    seconds=seconds,
                    prompt_sha256=r["original_input_ids_sha256"],
                    phases_seconds=phases,
                    raw=r,
                    deployment=summary["deployment"],
                )
            )
    cells = [dict(run=k[0], arm=k[1], prompt_tokens=k[2], **aggregate(v)) for k, v in groups.items()]
    for cell in cells:
        matched = [v for v in cells if v["arm"] == "native-floor" and v["prompt_hashes"] == cell["prompt_hashes"]]
        cell["fastest_native_speedup"] = (
            min(v["median_seconds"] for v in matched) / cell["median_seconds"] if matched else None
        )
        cell["first_use_feasibility"] = cell["run"].endswith("-n1") or cell["n"] == 1
    return dict(
        scope="measured compact-grid client TTFT; no extrapolation or quality inference",
        cells=cells,
        audits=audits,
        errors=errors,
        sources=sources,
        source_proofs=[
            dict(path=str(p), sha256=file_sha(p), proof=read(p))
            for p in sorted((root / "results").glob("*/proof.json"))
        ],
        note="All original prompts are hash-paired. Native floor excludes HTTP; transfer includes HTTP and all copies. "
        "The 8/64 grid changes physical positions. Distilled features use zero live Mini transformer layers; "
        "whole-vocabulary setup is excluded and documented. First-use n1 is retained separately.",
    )


def render(data, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = [c for c in data["cells"] if not c["first_use_feasibility"]]
    if not data["cells"]:
        raise ValueError("no measured rows")
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [1, 1.1]})
    for arm, label in LABELS.items():
        values = sorted([c for c in cells if c["arm"] == arm], key=lambda c: c["prompt_tokens"])
        if arm in {"native-full", "native-grid-direct"} and any(c["run"].startswith("compact-") for c in values):
            values = [c for c in values if c["run"].startswith("compact-")]
        if not values:
            continue
        ax.plot(
            [c["prompt_tokens"] / 1024 for c in values],
            [c["median_seconds"] for c in values],
            label=label,
            color=COLORS[arm],
            marker="o",
            ls="--" if arm == "native-floor" else "-",
            linewidth=2,
        )
    sparse = [
        c
        for c in data["cells"]
        if c["first_use_feasibility"]
        and not any(r["arm"] == c["arm"] and r["prompt_tokens"] == c["prompt_tokens"] for r in cells)
    ]
    for i, cell in enumerate(sparse):
        ax.scatter(
            [cell["prompt_tokens"] / 1024],
            [cell["median_seconds"]],
            facecolors="white",
            edgecolors=COLORS[cell["arm"]],
            linewidths=2,
            s=65,
            label="Open markers: n=1 feasibility" if i == 0 else None,
        )
    ax.set(
        xlabel="Original input length (Ki tokens)",
        ylabel="Time to first token (seconds)",
        title="Measured latency · identical original prompts · fixed 1024-token document tail",
    )
    lengths = sorted({c["prompt_tokens"] / 1024 for c in data["cells"]})
    ax.set_xticks(lengths, [f"{n:g}" for n in lengths])
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e8e6e1")
    ax.legend(fontsize=9, ncol=2)
    phase_colors = ["#d8d3c8", "#bcb7ac", "#e3ddcf", "#9ecadd", "#7d9eae", "#b4caaf", "#5e896d", "#17587d", "#eeeeee"]
    phase_cells = sorted(
        [c for c in cells if c["arm"].startswith("grid-")],
        key=lambda c: (c["prompt_tokens"], list(LABELS).index(c["arm"])),
    )
    if not phase_cells:
        phase_cells = [c for c in data["cells"] if c["arm"].startswith("grid-")]
    for i, c in enumerate(phase_cells):
        left = 0
        for (key, label), color in zip(PHASES.items(), phase_colors, strict=True):
            v = c["representative_phases_seconds"].get(key, 0)
            bx.barh(i, v, left=left, color=color, label=label if i == 0 else None)
            left += v
        bx.text(left + 0.02, i, f"{c['representative_seconds']:.3f}s", va="center", fontsize=9)
    bx.set_yticks(range(len(phase_cells)), [f"{c['prompt_tokens'] // 1024}K · {LABELS[c['arm']]}" for c in phase_cells])
    bx.invert_yaxis()
    bx.set(
        xlabel="Seconds · phase split of actual median-total trial",
        title="Measured components, including CPU reference mapping and copies",
    )
    bx.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=3, fontsize=9)
    bx.grid(axis="x", color="#e8e6e1")
    bx.set_axisbelow(True)
    fig.tight_layout()
    for suffix in (".png", ".svg"):
        fig.savefig(output.with_suffix(suffix), bbox_inches="tight", dpi=160)
    plt.close(fig)
    output.with_suffix(".json").write_text(json.dumps(data, indent=2))
    rows = []
    for c in data["cells"]:
        speed = c["fastest_native_speedup"]
        rows.append(
            "<tr>"
            + "".join(
                "<td>" + html.escape(str(v)) + "</td>"
                for v in (
                    LABELS[c["arm"]],
                    c["prompt_tokens"],
                    c["n"],
                    f"{c['median_seconds']:.4f}",
                    f"{speed:.2f}×" if speed is not None else "unmatched",
                    "n=1 feasibility; separate from repeated curve" if c["first_use_feasibility"] else "measured",
                )
            )
            + "</tr>"
        )
    image = base64.b64encode(output.with_suffix(".png").read_bytes()).decode()
    proof = [
        dict(run=a["run"], uid=a["row"]["uid"], arm=a["row"]["arm"], gate=a["row"]["target_gate"])
        for a in data["audits"]
        if "target_gate" in a["row"]
    ]
    content = """<!doctype html><meta charset="utf-8"><title>Compact grid · measured speed</title>
<style>body{max-width:1360px;margin:36px auto;font:16px system-ui;color:#343735;background:#faf9f6;padding:0 24px}h1{font-size:29px}p{line-height:1.5}img{width:100%;background:white;border-radius:10px}table{border-collapse:collapse;width:100%;background:white}td,th{text-align:left;padding:10px;border-bottom:1px solid #e5e3dc}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eeede8;padding:16px}summary{cursor:pointer;margin:18px 0}</style>
<h1>Compact-grid transfer: measured latency</h1>"""
    content += (
        "<p>"
        + html.escape(data["note"])
        + "</p><p><b>This page makes no answer-quality claim.</b> Byte-parity evidence is listed below; answer scores belong to the separately recorded development benchmark.</p>"
    )
    content += '<img alt="Measured compact-grid latency and component times" src="data:image/png;base64,' + image + '">'
    content += (
        "<p>Graph path: <code>"
        + html.escape(str(output))
        + '</code> · <a href="'
        + output.with_suffix(".json").name
        + '">Raw measured records</a></p>'
    )
    content += (
        "<table><thead><tr><th>Route</th><th>Original tokens</th><th>n</th><th>Median seconds</th><th>Vs fastest matched native</th><th>Scope</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )
    content += (
        "<details><summary>Target-state parity and failures</summary><pre>"
        + html.escape(json.dumps(dict(parity=proof, errors=data["errors"]), indent=2))
        + "</pre></details>"
    )
    output.write_text(content)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    render(load(a.root), a.output)
