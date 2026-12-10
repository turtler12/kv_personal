"""Publish measured fixed-block TTFT with exact-prompt controls and independent byte audits."""

import argparse
import base64
import html
import json
from collections import defaultdict
from pathlib import Path

from scripts.inkling_window2_speed_report import aggregate, file_sha, read


def load(root, audit_root=None):
    ticket = read(root / "ticket.json")
    groups, sources, errors, audits, warmups = defaultdict(list), [], [], [], []
    for path in [root / "failure.json", root / "archive-failure.json", *sorted(root.glob("*-status.json"))]:
        if path.exists():
            status = read(path)
            if "error" in status or status.get("returncode", 0) or status.get("status") == "not_attempted_budget":
                errors.append(dict(path=str(path), sha256=file_sha(path), status=status))
    release = root / "gpu-released.json"
    if release.exists():
        sources.append(dict(path=str(release), sha256=file_sha(release), release=read(release)))
    for path in sorted((root / "results").glob("*/summary.json")):
        summary, run = read(path), path.parent.name
        source_sha = file_sha(path)
        sources.append(dict(path=str(path), sha256=source_sha, complete=summary.get("complete")))
        if summary.get("scope", "").startswith("native synchronous"):
            warmups.append(dict(run=run, warmup=summary.get("warmup"), scope=summary["scope"]))
            for item in sorted(path.parent.glob("*.json")):
                row = read(item)
                if "call_seconds" not in row:
                    continue
                if row["status"] != "ok":
                    errors.append(dict(run=run, row=row))
                    continue
                key = (run, "native-full", row["prompt_tokens"], None, None, False)
                groups[key].append(dict(uid=row["uid"], status="ok", seconds=row["call_seconds"],
                                        prompt_sha256=row["input_ids_sha256"], phases_seconds={}, raw=row))
            continue
        proof_path = audit_root / (run + ".json") if audit_root else None
        proof = read(proof_path) if proof_path and proof_path.exists() else None
        if proof and proof.get("source_summary_sha256") != source_sha:
            raise ValueError("independent audit is bound to another summary")
        if proof:
            audits.append(dict(run=run, path=str(proof_path), sha256=file_sha(proof_path), result=proof))
        for row in summary.get("rows", []):
            if row.get("status") not in {"ok", "gate_mismatch"} or "ttft_ms" not in row:
                errors.append(dict(run=run, row=row))
                continue
            if row["mode"] != "native-small":
                terminal = row["terminal"]
                if sorted(r["rank"] for r in terminal["load_receipts"]) != list(range(8)):
                    raise ValueError("receiver rank coverage differs")
                if terminal["injected_tokens"] != row["prefix"]:
                    raise ValueError("receiver prefix extent differs")
            matched = [r for r in (proof or {}).get("rows", [])
                       if r["uid"] == row["uid"] and r["mode"] == row["mode"]
                       and r["recipe_sha256"] == row["recipe_sha256"]]
            bitwise = bool(proof and proof.get("source_complete") and len(matched) == 1 and matched[0]["exact"])
            key = (run, row["mode"], row["original_tokens"], row["recipe_sha256"],
                   row["native_suffix"], bool(row.get("audit_only")))
            groups[key].append(dict(uid=row["uid"], status="ok", seconds=row["ttft_ms"] / 1000,
                                    prompt_sha256=row["original_input_ids_sha256"], phases_seconds={},
                                    recipe=summary["recipe"], strict_saved_target_equal=bitwise,
                                    diagnostics_seconds={k: row[k] / 1000 for k in
                                        ("allocation_ms", "native_blocks_ms", "mini_capture_ms", "mini_join_ms",
                                         "map_ms", "receiver_ms") if k in row}, raw=row))
    cells = [dict(run=k[0], mode=k[1], original_tokens=k[2], recipe_sha256=k[3], native_suffix=k[4],
                  canary=k[5], host=ticket["host"], **aggregate(rows)) for k, rows in groups.items()]
    for cell in cells:
        controls = [c for c in cells if c["mode"] in {"native-full", "native-small"}
                    and c["original_tokens"] == cell["original_tokens"]
                    and c["prompt_hashes"] == cell["prompt_hashes"]]
        best = min(controls, key=lambda c: c["median_seconds"]) if controls else None
        cell["native_control"] = best["run"] if best else None
        cell["speedup"] = best["median_seconds"] / cell["median_seconds"] if best else None
    return dict(cells=cells, sources=sources, audits=audits, errors=errors, warmups=warmups,
                ticket_sha256=file_sha(root / "ticket.json"), host=ticket["host"],
                notes=["Only actual completed request timings are shown; no answer-quality inference.",
                       "Short canary saved-state parity does not establish long-context answer quality.",
                       "Native blocks and Mini overlap: stage diagnostics must not be stacked or summed.",
                       "All-native independent blocks are not full-prefix native Small.",
                       "Model loading and mapper initialization are excluded; prompt caching is disabled.",
                       "Independent Small block positions are compressed; final cache positions are restored."])


def render(data, output):
    if not data["cells"]:
        raise ValueError("no completed measurements")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6.5))
    colors = {"native-full": "#181818", "native-small": "#79756e", "all-native": "#c6c1b8",
              "half": "#a0cadc", "quarter": "#165579"}
    series = defaultdict(list)
    for cell in data["cells"]:
        if not cell["canary"]:
            recipe = cell["rows"][0].get("recipe", {})
            chunk = cell["rows"][0]["raw"].get("native_chunk_tokens", recipe.get("small_chunk"))
            series[(cell["mode"], recipe.get("map_device"), recipe.get("native_batch"), chunk)].append(cell)
    for (mode, device, batch, chunk), cells in series.items():
        cells.sort(key=lambda c: c["original_tokens"])
        name = mode if device is None else f"{mode} · {device} · block batch{batch}"
        if chunk is not None:
            name += f" · Small chunk{chunk}"
        unique = len({c["original_tokens"] for c in cells}) == len(cells)
        ax.plot([c["original_tokens"] / 1024 for c in cells], [c["median_seconds"] for c in cells],
                marker="o", linestyle="-" if unique else "none", color=colors[mode], label=name)
    ax.set(xlabel="Original input tokens (K=1024)", ylabel="Measured time to first token (seconds)",
           title="Fixed native blocks + Mini-mapped gaps · measured request latency")
    ax.grid(axis="y", color="#e9e7e2")
    ax.spines[["top", "right"]].set_visible(False)
    if series:
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=170)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)
    image = base64.b64encode(output.with_suffix(".png").read_bytes()).decode()
    page = "<!doctype html><meta charset='utf-8'><title>Fixed-block latency</title><style>body{font:15px system-ui;margin:28px}img{width:100%;max-width:1300px}table{border-collapse:collapse;font-size:12px}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>"
    page += f"<h1>Measured fixed-block latency</h1><img alt='Measured latency by original context length' src='data:image/png;base64,{image}'>"
    page += "<p>Ratios use the fastest measured control with the exact same original prompt hashes on this host. Stage intervals overlap; do not add them. Canary requests appear separately below.</p>"
    fields = ("allocation_ms", "native_blocks_ms", "mini_capture_ms", "mini_join_ms", "map_ms", "receiver_ms")
    for canary in (False, True):
        page += f"<h2>{'Natural-length canary requests' if canary else 'Context sweep'}</h2><table><tr>"
        page += "".join(f"<th>{x}</th>" for x in ("Run / mode", "Tokens", "n", "TTFT s", "Native / route", "Saved bits equal", *fields)) + "</tr>"
        for c in sorted(data["cells"], key=lambda c: (c["original_tokens"], c["run"], c["mode"])):
            if c["canary"] != canary:
                continue
            representative = sorted(c["rows"], key=lambda r: r["seconds"])[(c["n"] - 1) // 2]
            diag = representative.get("diagnostics_seconds", {})
            values = [c["run"] + " / " + c["mode"], c["original_tokens"], c["n"], f"{c['median_seconds']:.4f}",
                      "unpaired" if c["speedup"] is None else f"{c['speedup']:.2f}×",
                      "yes" if representative.get("strict_saved_target_equal") else "not established",
                      *["—" if k not in diag else f"{diag[k] * 1000:.2f}" for k in fields]]
            page += "<tr>" + "".join("<td>" + html.escape(str(v)) + "</td>" for v in values) + "</tr>"
        page += "</table>"
    for key in ("notes", "audits", "errors", "warmups", "sources"):
        page += f"<details><summary>{key}</summary><pre>{html.escape(json.dumps(data[key], indent=2))}</pre></details>"
    output.with_suffix(".html").write_text(page)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--audit-root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--figure-base", type=Path)
    a = p.parse_args()
    result = load(a.root, a.audit_root)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2))
    if a.figure_base:
        render(result, a.figure_base)
