#!/usr/bin/env python3
"""Fetch and plot live Qwen3-30B ridge-residual campaign results.

Only comparable measurements share a panel. Validation bars use the same frozen
32-sample validation split. Untouched final results, when available, are shown
separately and are never compared numerically with validation bars.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "live-performance-data.json"
PNG_PATH = HERE / "live-performance.png"
SVG_PATH = HERE / "live-performance.svg"
GRAPH_DIR = HERE.parents[2] / "graphs"
GRAPH_MIRRORS = {
    PNG_PATH: GRAPH_DIR / "qwen3-30b-ridge-nn-live-performance.png",
    SVG_PATH: GRAPH_DIR / "qwen3-30b-ridge-nn-live-performance.svg",
}
RESULT_GRAPH_SCRIPT = GRAPH_DIR / "generate_result_graphs.py"
FINAL_ACCEPTANCE_SCRIPT = HERE / "analyze_final_acceptance.py"

DEFAULT_TRAINING_HOST = "ubuntu@192.222.52.220"
DEFAULT_FUNCTIONAL_HOST = "ubuntu@192.222.53.114"
DEFAULT_CAMPAIGN_ROOT = "/home/ubuntu/kv-runs/qwen3-30b-ridge-nn-improved-20260816T190100Z"
DEFAULT_QUEUED_FINAL_ROOT = (
    "/home/ubuntu/kv-runs/qwen3-30b-legacy-r8-alpha025-final-n28-20260816T222900Z"
)
DEFAULT_FUNCTIONAL_ROOT = (
    "/home/ubuntu/kv-runs/qwen3-30b-r8-alpha025-prompt-memory-20260817T002500Z"
)
RIDGE_VALIDATION_KL32 = 0.011771678924560547
GRID_TOTAL = 10
FUNCTIONAL_TOTAL = 200

TRAINING_PROBE = r'''
import json
import os
import pathlib
import sys
from datetime import datetime, timezone

campaign = pathlib.Path(sys.argv[1])
queued = pathlib.Path(sys.argv[2])


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def alive_from_pid(path):
    try:
        pid = int(path.read_text().strip())
        os.kill(pid, 0)
        return True
    except (FileNotFoundError, ValueError, ProcessLookupError, PermissionError, OSError):
        return False


def final_records(root):
    records = []
    seen = set()
    for path in sorted(root.rglob("final_summary.json")):
        payload = read_json(path)
        if payload is not None:
            samples = read_json(path.with_name("final_samples.json"))
            manifest = read_json(path.with_name("sample_manifest.json"))
            records.append(
                {
                    "path": str(path),
                    "summary": payload,
                    "samples": samples,
                    "sample_manifest": manifest,
                }
            )
            seen.add(path.parent)
    for path in sorted(root.rglob("progress.json")):
        payload = read_json(path)
        if not payload or path.parent in seen:
            continue
        summary = payload.get("summary")
        if isinstance(summary, dict) and any(
            key in summary for key in ("direct_kl32", "ridge_kl32", "residual_kl32")
        ):
            records.append({"path": str(path), "summary": summary})
    return records


grid = []
grid_root = campaign / "grid"
if grid_root.is_dir():
    for run in sorted(path for path in grid_root.iterdir() if path.is_dir()):
        progress = read_json(run / "progress.json") or {}
        validation = []
        try:
            for line in (run / "metrics.jsonl").read_text().splitlines():
                row = json.loads(line)
                if row.get("split") == "val":
                    validation.append(row)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            pass
        best = min(
            validation,
            key=lambda row: (float(row["kl32"]), int(row["step"])),
            default=None,
        )
        grid.append(
            {
                "name": run.name,
                "status": progress.get("status", "unknown"),
                "step": progress.get("step"),
                "total_steps": progress.get("total_steps", 120),
                "summary": progress.get("summary"),
                "best_validation": best,
            }
        )

scale_evals = []
scale_root = campaign / "scale-evals"
if scale_root.is_dir():
    for run in sorted(path for path in scale_root.iterdir() if path.is_dir()):
        scale_evals.append(
            {
                "name": run.name,
                "progress": read_json(run / "progress.json"),
                "selection_summary": read_json(run / "selection_summary.json"),
                "candidate_source": read_json(run / "candidate_source.json"),
            }
        )

log_tail = []
try:
    log_tail = (campaign / "campaign.log").read_text().splitlines()[-20:]
except OSError:
    pass

print(
    json.dumps(
        {
            "observed_at_utc": datetime.now(timezone.utc).isoformat(),
            "campaign": {
                "root": str(campaign),
                "alive": alive_from_pid(campaign / "pid"),
                "complete": (campaign / "COMPLETE").exists(),
                "failed": (campaign / "FAILED").exists(),
                "grid": grid,
                "scale_evals": scale_evals,
                "selection": read_json(campaign / "selection.json"),
                "selected_model": read_json(campaign / "best-model/checkpoint_metadata.json"),
                "protocol_hotfix": read_json(campaign / "protocol-hotfix.json"),
                "finals": final_records(campaign),
                "log_tail": log_tail,
            },
            "queued_final": {
                "root": str(queued),
                "alive": alive_from_pid(queued / "pid"),
                "complete": (queued / "COMPLETE").exists(),
                "failed": (queued / "FAILED").exists(),
                "finals": final_records(queued),
            },
        },
        sort_keys=True,
    )
)
'''

FUNCTIONAL_PROBE = r'''
import json
import os
import pathlib
import sys
from datetime import datetime, timezone

root = pathlib.Path(sys.argv[1])


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def alive_from_pid(path):
    try:
        pid = int(path.read_text().strip())
        os.kill(pid, 0)
        return True
    except (FileNotFoundError, ValueError, ProcessLookupError, PermissionError, OSError):
        return False

try:
    rows = sum(1 for line in (root / "functional-results.jsonl").open() if line.strip())
except OSError:
    rows = 0

print(
    json.dumps(
        {
            "observed_at_utc": datetime.now(timezone.utc).isoformat(),
            "root": str(root),
            "alive": alive_from_pid(root / "pid"),
            "rows": rows,
            "report": read_json(root / "functional-report.json"),
            "complete": (root / "COMPLETE").exists(),
            "failed": (root / "FAILED").exists(),
        },
        sort_keys=True,
    )
)
'''


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-host", default=DEFAULT_TRAINING_HOST)
    parser.add_argument("--functional-host", default=DEFAULT_FUNCTIONAL_HOST)
    parser.add_argument("--campaign-root", default=DEFAULT_CAMPAIGN_ROOT)
    parser.add_argument("--queued-final-root", default=DEFAULT_QUEUED_FINAL_ROOT)
    parser.add_argument("--functional-root", default=DEFAULT_FUNCTIONAL_ROOT)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval-seconds", type=int, default=300)
    parser.add_argument("--max-hours", type=float, default=48.0)
    parser.add_argument(
        "--render-existing",
        action="store_true",
        help="render the last saved data without contacting remote hosts",
    )
    return parser.parse_args()


def ssh_json(host: str, script: str, *arguments: str) -> dict[str, Any]:
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        host,
        "python3",
        "-",
        *arguments,
    ]
    completed = subprocess.run(
        command,
        input=script,
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"remote probe failed for {host}: {completed.stderr.strip() or completed.stdout.strip()}"
        )
    return json.loads(completed.stdout)


def collect(args: argparse.Namespace) -> dict[str, Any]:
    training = ssh_json(
        args.training_host,
        TRAINING_PROBE,
        args.campaign_root,
        args.queued_final_root,
    )
    functional = ssh_json(
        args.functional_host,
        FUNCTIONAL_PROBE,
        args.functional_root,
    )
    return {
        "schema_version": "qwen3-30b-ridge-nn-live-performance/v1",
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "metric": {
            "name": "oracle-forced rollout KL32",
            "direction": "lower_is_better",
            "validation_samples": 32,
            "ridge_validation_kl32": RIDGE_VALIDATION_KL32,
        },
        "training_host": training,
        "functional_host": functional,
    }


def readable_lr(name: str) -> str:
    if "-lr" not in name:
        return "?"
    return name.split("-lr", 1)[1].removesuffix("-no-kv")


def validation_candidates(payload: dict[str, Any]) -> list[dict[str, Any]]:
    campaign = payload["training_host"]["campaign"]
    scale_evals = campaign.get("scale_evals", [])
    candidates: list[dict[str, Any]] = []
    scale_evaluated_grid: set[str] = set()

    for row in scale_evals:
        summary = row.get("selection_summary")
        progress = row.get("progress") or {}
        if not summary or progress.get("status") != "complete":
            continue
        name = row["name"]
        if name.startswith("new-") and name.endswith("-raw"):
            scale_evaluated_grid.add(name[len("new-") : -len("-raw")])
        rank = int(summary["rank"])
        scale = float(summary["residual_scale"])
        step = int(summary["step"])
        prefix = "Legacy" if name.startswith("legacy-") else "New scaled"
        if name.endswith("-avg"):
            prefix = "Averaged"
        candidates.append(
            {
                "id": f"scale:{name}",
                "label": f"{prefix} r{rank} · α={scale:g} · step {step}",
                "kl32": float(summary["validation_kl32"]),
                "kind": "legacy" if name.startswith("legacy-") else "new_scaled",
                "source": "completed scale evaluation",
                "name": name,
                "rank": rank,
                "step": step,
                "scale": scale,
            }
        )

    for row in campaign.get("grid", []):
        if row.get("status") != "complete" or row["name"] in scale_evaluated_grid:
            continue
        best = row.get("best_validation")
        if not best:
            continue
        name = row["name"]
        rank_match = re.match(r"r(\d+)-", name)
        rank = int(rank_match.group(1)) if rank_match else int((row.get("summary") or {})["rank"])
        candidates.append(
            {
                "id": f"grid:{name}",
                "label": (
                    f"New r{rank} · lr={readable_lr(name)} · raw α=1 · step {int(best['step'])}"
                ),
                "kl32": float(best["kl32"]),
                "kind": "new_raw",
                "source": "best checkpoint on frozen validation split",
                "name": name,
                "rank": rank,
                "step": int(best["step"]),
                "scale": float(best.get("residual_scale", 1.0)),
            }
        )

    candidates.sort(key=lambda row: (row["kl32"], row["label"]))
    for row in candidates:
        row["reduction_vs_ridge_percent"] = 100.0 * (
            RIDGE_VALIDATION_KL32 - row["kl32"]
        ) / RIDGE_VALIDATION_KL32
    return candidates


def find_final_summaries(payload: dict[str, Any]) -> list[dict[str, Any]]:
    records = []
    for group, container in (
        ("Improved campaign", payload["training_host"]["campaign"]),
        ("Legacy α=0.25 final", payload["training_host"]["queued_final"]),
    ):
        for record in container.get("finals", []):
            summary = record.get("summary") or {}
            if any(key in summary for key in ("direct_kl32", "ridge_kl32", "residual_kl32")):
                records.append({"group": group, **record})
    return records


def status_text(payload: dict[str, Any]) -> tuple[str, int, int]:
    campaign = payload["training_host"]["campaign"]
    grid = campaign.get("grid", [])
    completed = sum(row.get("status") == "complete" for row in grid)
    active = next((row for row in grid if row.get("status") == "running"), None)
    functional = payload["functional_host"]
    queued = payload["training_host"]["queued_final"]

    if campaign.get("complete"):
        campaign_status = "COMPLETE"
    elif campaign.get("failed"):
        campaign_status = "FAILED"
    elif campaign.get("alive"):
        campaign_status = "RUNNING"
    else:
        campaign_status = "STOPPED"

    if queued.get("complete"):
        queued_status = "COMPLETE"
    elif queued.get("failed"):
        queued_status = "FAILED"
    elif campaign.get("complete") and queued.get("alive"):
        queued_status = "RUNNING"
    elif queued.get("alive"):
        queued_status = "QUEUED"
    else:
        queued_status = "STOPPED"

    if functional.get("report") is not None or functional.get("complete"):
        functional_status = "COMPLETE"
    elif functional.get("failed"):
        functional_status = "FAILED"
    elif functional.get("alive"):
        functional_status = "RUNNING"
    else:
        functional_status = "STOPPED"

    active_text = "none"
    if active:
        active_text = f"{active['name']} · step {active.get('step', '?')}/{active.get('total_steps', 120)}"

    lines = [
        f"Updated: {payload['updated_at_utc'].replace('+00:00', 'Z')}",
        "",
        f"Improved-NN campaign: {campaign_status}",
        f"Grid arms completed: {completed}/{GRID_TOTAL}",
        f"Active arm: {active_text}",
        f"Scale evaluations completed: {sum((row.get('progress') or {}).get('status') == 'complete' for row in campaign.get('scale_evals', []))}",
        "",
        f"Prompt-memory benchmark: {functional_status}",
        f"Functional rows: {functional.get('rows', 0)}/{FUNCTIONAL_TOTAL}",
        "",
        f"Legacy rank-8 α=0.25 n=28 final: {queued_status}",
    ]
    return "\n".join(lines), completed, int(functional.get("rows", 0))


def render(payload: dict[str, Any]) -> None:
    candidates = validation_candidates(payload)
    finals = find_final_summaries(payload)
    status, _, _ = status_text(payload)

    height = max(7.5, 4.2 + 0.48 * max(5, len(candidates)))
    fig = plt.figure(figsize=(15.5, height))
    grid = fig.add_gridspec(2, 2, width_ratios=(2.15, 1.0), height_ratios=(1.05, 1.0))
    ax = fig.add_subplot(grid[:, 0])
    status_ax = fig.add_subplot(grid[0, 1])
    final_ax = fig.add_subplot(grid[1, 1])

    colors = {
        "legacy": "#8b5cf6",
        "new_raw": "#60a5fa",
        "new_scaled": "#16a34a",
    }
    ordered = sorted(candidates, key=lambda row: row["reduction_vs_ridge_percent"])
    y = list(range(len(ordered)))
    values = [row["reduction_vs_ridge_percent"] for row in ordered]
    bar_colors = [colors[row["kind"]] for row in ordered]
    bars = ax.barh(y, values, color=bar_colors, edgecolor="white", linewidth=1.0)
    ax.axvline(0, color="#334155", linewidth=1.4)
    ax.set_yticks(y, [row["label"] for row in ordered], fontsize=9.5)
    ax.set_xlabel("KL32 reduction versus static ridge (%)  → better", fontsize=11)
    ax.set_title(
        "Frozen n=32 validation: relative performance of completed candidates",
        fontsize=15,
        fontweight="bold",
        pad=14,
    )
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    if values:
        span = max(1.0, max(abs(value) for value in values))
        ax.set_xlim(min(-0.8, min(values) - 0.16 * span), max(5.8, max(values) + 0.38 * span))
    for bar, row in zip(bars, ordered):
        value = row["reduction_vs_ridge_percent"]
        x = value + (0.08 if value >= 0 else -0.08)
        alignment = "left" if value >= 0 else "right"
        ax.text(
            x,
            bar.get_y() + bar.get_height() / 2,
            f"{value:+.2f}%  ·  KL={row['kl32']:.6f}",
            va="center",
            ha=alignment,
            fontsize=9,
            fontweight="bold" if row == min(candidates, key=lambda item: item["kl32"]) else "normal",
        )
    ax.text(
        0.01,
        -0.105,
        "All bars use the same frozen validation split. Scale and checkpoint selection occur on this split; this is not final-set evidence.",
        transform=ax.transAxes,
        fontsize=9,
        color="#475569",
    )

    status_ax.axis("off")
    status_ax.set_title("Live campaign status", loc="left", fontsize=14, fontweight="bold")
    status_ax.text(
        0.0,
        0.92,
        status,
        va="top",
        ha="left",
        fontsize=10.5,
        family="monospace",
        linespacing=1.35,
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    final_ax.set_title("Untouched final-set evidence", loc="left", fontsize=14, fontweight="bold")
    if not finals:
        final_ax.axis("off")
        final_ax.text(
            0.0,
            0.78,
            "No tuned-candidate final has completed yet.\n\nThe legacy rank-8 α=0.25 n=28 final is queued.\nThe improved campaign will also run two n=28 finals.\n\nValidation and final KL32 are kept in separate panels because their sample sets differ.",
            va="top",
            fontsize=10.5,
            linespacing=1.45,
            bbox={"boxstyle": "round,pad=0.6", "facecolor": "#fff7ed", "edgecolor": "#fdba74"},
        )
    else:
        rows = []
        for record in finals:
            summary = record["summary"]
            for key, label, color in (
                ("direct_kl32", "Direct", "#64748b"),
                ("ridge_kl32", "Ridge", "#334155"),
                ("residual_kl32", "Ridge + NN", "#16a34a"),
            ):
                if summary.get(key) is not None:
                    rows.append((f"{record['group']}\n{label}", float(summary[key]), color))
        if rows:
            labels, values_final, colors_final = zip(*rows)
            positions = list(range(len(rows)))
            final_ax.barh(positions, values_final, color=colors_final)
            final_ax.set_yticks(positions, labels, fontsize=8.5)
            final_ax.invert_yaxis()
            final_ax.set_xlabel("Final KL32 ↓")
            final_ax.grid(axis="x", alpha=0.25)
            for position, value in zip(positions, values_final):
                final_ax.text(value, position, f" {value:.6f}", va="center", fontsize=8.5)
        else:
            final_ax.axis("off")
            final_ax.text(0.0, 0.8, "Final artifacts exist but contain no recognized KL32 fields.")

    fig.suptitle(
        "Qwen3-30B Instruct → Thinking · Ridge + rollout-residual live performance",
        fontsize=19,
        fontweight="bold",
        y=0.995,
    )
    fig.subplots_adjust(top=0.93, left=0.24, right=0.97, bottom=0.11, wspace=0.28, hspace=0.30)

    for path, image_format in ((PNG_PATH, "png"), (SVG_PATH, "svg")):
        temporary = path.with_name(f".{path.name}.tmp")
        fig.savefig(temporary, format=image_format, dpi=180 if image_format == "png" else None)
        os.replace(temporary, path)
    plt.close(fig)

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    for source, destination in GRAPH_MIRRORS.items():
        temporary = destination.with_name(f".{destination.name}.tmp")
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)


def write_data(payload: dict[str, Any]) -> None:
    enriched = dict(payload)
    enriched["validation_candidates"] = validation_candidates(payload)
    enriched["final_records"] = find_final_summaries(payload)
    temporary = DATA_PATH.with_name(f".{DATA_PATH.name}.tmp")
    temporary.write_text(json.dumps(enriched, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, DATA_PATH)


def render_result_graphs() -> None:
    if not RESULT_GRAPH_SCRIPT.is_file():
        return
    subprocess.run(
        [sys.executable, str(RESULT_GRAPH_SCRIPT)],
        cwd=HERE.parents[2],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def analyze_final_acceptance() -> None:
    if not FINAL_ACCEPTANCE_SCRIPT.is_file():
        return
    subprocess.run(
        [sys.executable, str(FINAL_ACCEPTANCE_SCRIPT)],
        cwd=HERE.parents[2],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def is_terminal(payload: dict[str, Any]) -> bool:
    campaign = payload["training_host"]["campaign"]
    queued = payload["training_host"]["queued_final"]
    functional = payload["functional_host"]
    campaign_done = bool(campaign.get("complete") or campaign.get("failed"))
    queued_done = bool(queued.get("complete") or queued.get("failed"))
    functional_done = bool(
        functional.get("report") is not None
        or functional.get("complete")
        or functional.get("failed")
        or (not functional.get("alive") and functional.get("rows", 0) >= FUNCTIONAL_TOTAL)
    )
    return campaign_done and queued_done and functional_done


def update_once(args: argparse.Namespace) -> dict[str, Any]:
    payload = collect(args)
    write_data(payload)
    analyze_final_acceptance()
    render(payload)
    render_result_graphs()
    return payload


def main() -> int:
    args = parse_args()
    if args.interval_seconds <= 0:
        raise ValueError("--interval-seconds must be positive")
    if args.max_hours <= 0:
        raise ValueError("--max-hours must be positive")

    if args.render_existing:
        payload = json.loads(DATA_PATH.read_text())
        analyze_final_acceptance()
        render(payload)
        render_result_graphs()
        print(PNG_PATH)
        return 0

    start = time.monotonic()
    while True:
        try:
            payload = update_once(args)
            _, completed, functional_rows = status_text(payload)
            print(
                "JCODE_PROGRESS "
                + json.dumps(
                    {
                        "current": completed,
                        "total": GRID_TOTAL,
                        "unit": "grid arms",
                        "message": (
                            f"live graph refreshed; functional benchmark "
                            f"{functional_rows}/{FUNCTIONAL_TOTAL} rows"
                        ),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        except Exception as exc:  # keep a transient SSH failure from killing the monitor
            if not args.watch:
                raise
            print(f"live graph refresh failed: {exc}", flush=True)
            payload = None

        if not args.watch:
            print(PNG_PATH)
            return 0
        if payload is not None and is_terminal(payload):
            print("live graph monitor complete: all tracked workflows are terminal", flush=True)
            return 0
        if time.monotonic() - start >= args.max_hours * 3600:
            print("live graph monitor stopped at max-hours limit", flush=True)
            return 0
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
