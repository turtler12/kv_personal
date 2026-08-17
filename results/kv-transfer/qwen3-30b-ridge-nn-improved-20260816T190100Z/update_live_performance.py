#!/usr/bin/env python3
"""Fetch and plot live Qwen3-30B ridge-residual campaign results.

Only comparable measurements share a panel. Validation trajectories use the
same frozen 32-sample validation split. Untouched final results, when available,
are shown separately and are never compared numerically with validation curves.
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
        training_kv_mse = []
        try:
            for line in (run / "metrics.jsonl").read_text().splitlines():
                row = json.loads(line)
                if row.get("split") == "val":
                    validation.append(row)
                elif row.get("split") == "train" and row.get("kv_mse") is not None:
                    training_kv_mse.append(
                        {
                            "step": int(row["step"]),
                            "kv_mse": float(row["kv_mse"]),
                            "lr": row.get("lr"),
                        }
                    )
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
                "validation_history": validation,
                "training_kv_mse_history": training_kv_mse,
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
        grid_name = None
        if name.startswith("new-") and name.endswith("-raw"):
            grid_name = name[len("new-") : -len("-raw")]
            scale_evaluated_grid.add(grid_name)
        rank = int(summary["rank"])
        scale = float(summary["residual_scale"])
        step = int(summary["step"])
        prefix = "Legacy NN" if name.startswith("legacy-") else "Tuned scale-selected"
        if name.endswith("-avg"):
            prefix = "Tuned averaged"
        training_label = ""
        if grid_name:
            training_label = f" · lr={readable_lr(grid_name)}"
            if grid_name.endswith("-no-kv"):
                training_label += " · no KV warmup"
        candidates.append(
            {
                "id": f"scale:{name}",
                "label": f"{prefix} r{rank}{training_label} · α={scale:g} · step {step}",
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
                    f"Tuned raw · r{rank} · lr={readable_lr(name)} · step {int(best['step'])}"
                    + (" · no KV warmup" if name.endswith("-no-kv") else "")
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


def validation_trajectories(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Attach each displayed candidate to its comparable checkpoint history.

    Training histories were recorded at residual scale 1. Scale sweeps were run
    only for the validation-selected checkpoint, so a scale-selected candidate
    has a raw alpha=1 trajectory plus an exact selected-alpha marker. Legacy and
    averaged candidates have only their exact point on this n=32 split.
    """

    campaign = payload["training_host"]["campaign"]
    grid_by_name = {row["name"]: row for row in campaign.get("grid", [])}
    series = []
    for candidate in validation_candidates(payload):
        source_name = None
        if candidate["kind"] == "new_raw":
            source_name = candidate["name"]
        elif (
            candidate["kind"] == "new_scaled"
            and candidate["name"].startswith("new-")
            and candidate["name"].endswith("-raw")
        ):
            source_name = candidate["name"][len("new-") : -len("-raw")]

        history = (grid_by_name.get(source_name) or {}).get("validation_history", [])
        points = [
            {
                "step": int(row["step"]),
                "kl32": float(row["kl32"]),
                "reduction_vs_ridge_percent": 100.0
                * (RIDGE_VALIDATION_KL32 - float(row["kl32"]))
                / RIDGE_VALIDATION_KL32,
            }
            for row in sorted(history, key=lambda row: int(row["step"]))
        ]
        series.append(
            {
                **candidate,
                "source_grid_name": source_name,
                "trajectory_scale": 1.0 if points else None,
                "points": points,
            }
        )
    return series


def training_kv_mse_trajectories(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Return per-step KV-MSE warmup histories for each grid arm.

    KV-MSE was logged only while it was the training objective. Most arms used
    it for steps 1-12, then switched to rollout KL32. The no-KV-warmup ablation
    therefore has no points and is retained explicitly as unavailable.
    """

    series = []
    for row in payload["training_host"]["campaign"].get("grid", []):
        name = row["name"]
        rank_match = re.match(r"r(\d+)-", name)
        rank = int(rank_match.group(1)) if rank_match else int((row.get("summary") or {})["rank"])
        points = [
            {"step": int(point["step"]), "kv_mse": float(point["kv_mse"])}
            for point in sorted(
                row.get("training_kv_mse_history", []), key=lambda point: int(point["step"])
            )
            if point.get("kv_mse") is not None
        ]
        series.append(
            {
                "name": name,
                "label": (
                    f"r{rank} · lr={readable_lr(name)}"
                    + (" · no KV warmup" if name.endswith("-no-kv") else "")
                ),
                "rank": rank,
                "points": points,
            }
        )
    return series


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
    campaign = payload["training_host"]["campaign"]
    queued = payload["training_host"]["queued_final"]
    complete_finals = bool(campaign.get("complete") and queued.get("complete") and finals)

    if complete_finals:
        rows = []
        trajectories = None
        for record in finals:
            summary = record["summary"]
            ridge = summary.get("ridge_kl32")
            residual = summary.get("residual_kl32")
            if ridge is None or residual is None:
                continue
            path = str(record.get("path", ""))
            if "replication-offset28" in path:
                label = "Tuned NN · independent final set B · n=28"
            elif record["group"] == "Improved campaign":
                label = "Tuned NN · comparable final set A · n=28"
            else:
                label = "Legacy NN · comparable final set A · n=28"
            rows.append(
                {
                    "label": label,
                    "kl32": float(residual),
                    "reduction_vs_ridge_percent": 100.0 * (float(ridge) - float(residual)) / float(ridge),
                    "kind": "legacy" if record["group"].startswith("Legacy") else "new_scaled",
                }
            )
        title = "Qwen3-30B KV-cache transfer: untouched final results"
        subtitle = "Improvement over static ridge on each final set · higher is better"
        note = "Final set A supports a paired tuned-vs-legacy comparison. Set B independently tests tuned-NN generalization."
    else:
        rows = candidates
        trajectories = validation_trajectories(payload)
        title = "Qwen3-30B KV-cache transfer: training and validation trajectories"
        subtitle = (
            f"Training step vs improvement over static ridge (KL32={RIDGE_VALIDATION_KL32:.6f}) "
            "on the same frozen n=32 split"
        )
        note = (
            "Lines show raw α=1 checkpoint histories. Stars show exact scale-selected points; legacy models "
            "have point-only n=32 evaluations.\nKV-MSE exists only for steps 1–12 warmup; the no-KV arm "
            "has no KV-MSE. Untouched n=28 finals are pending."
        )

    if trajectories is not None:
        kv_mse_series = training_kv_mse_trajectories(payload)
        has_kv_mse = any(row["points"] for row in kv_mse_series)
        if has_kv_mse:
            fig, (ax, kv_ax) = plt.subplots(2, 1, figsize=(15.5, 11.5))
        else:
            fig, ax = plt.subplots(figsize=(15.5, 8.8))
            kv_ax = None
        rank_colors = {4: "#7c3aed", 8: "#2563eb", 12: "#16a34a", 16: "#ea580c"}
        line_styles = {"3e-5": ":", "1e-4": "-", "3e-4": "--"}
        best = min(trajectories, key=lambda row: row["kl32"], default=None)
        all_steps: set[int] = set()
        all_values = [0.0]
        for row in trajectories:
            color = rank_colors.get(int(row["rank"]), "#64748b")
            source_name = row.get("source_grid_name") or ""
            lr = readable_lr(source_name) if source_name else "?"
            linestyle = "-." if source_name.endswith("-no-kv") else line_styles.get(lr, "-")
            points = row["points"]
            label = row["label"]
            if points and row["kind"] == "new_scaled" and float(row["scale"]) != 1.0:
                label += " · line α=1"
            if points:
                steps = [point["step"] for point in points]
                values = [point["reduction_vs_ridge_percent"] for point in points]
                all_steps.update(steps)
                all_values.extend(values)
                ax.plot(
                    steps,
                    values,
                    color=color,
                    linestyle=linestyle,
                    marker="o",
                    linewidth=2.0,
                    markersize=5,
                    alpha=0.88,
                    label=label,
                )
            selected_step = int(row["step"])
            selected_value = float(row["reduction_vs_ridge_percent"])
            all_steps.add(selected_step)
            all_values.append(selected_value)
            marker = "*" if row["kind"] == "new_scaled" else ("X" if not points else "o")
            size = 190 if marker == "*" else (90 if marker == "X" else 65)
            point_label = label if not points else None
            ax.scatter(
                [selected_step],
                [selected_value],
                marker=marker,
                s=size,
                color="#16a34a" if marker == "*" else color,
                edgecolor="white",
                linewidth=1.0,
                zorder=5,
                label=point_label,
            )
            if row is best:
                ax.annotate(
                    f"BEST  {selected_value:+.2f}%\nα={row['scale']:g}, step {selected_step}",
                    (selected_step, selected_value),
                    xytext=(10, 10),
                    textcoords="offset points",
                    fontsize=9,
                    fontweight="bold",
                    color="#166534",
                )

        ax.axhline(0, color="#334155", linewidth=1.2, label="Static ridge baseline")
        ax.set_xlabel("Training step", fontsize=12, labelpad=8)
        ax.set_ylabel("Validation KL32 improvement over static ridge (%)  ↑", fontsize=12, labelpad=8)
        ax.set_xticks(sorted(all_steps))
        ax.set_xlim(min(all_steps, default=40) - 8, max(all_steps, default=120) + 8)
        ax.set_ylim(min(all_values) - 0.7, max(all_values) + 1.0)
        ax.grid(alpha=0.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title("A. Validation rollout quality", loc="left", fontsize=11, fontweight="bold")
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            fontsize=7.8,
            frameon=False,
            handlelength=3.0,
        )

        if kv_ax is not None:
            rank_markers = {8: "o", 12: "s", 16: "^"}
            for row in kv_mse_series:
                if not row["points"]:
                    continue
                name = row["name"]
                lr = readable_lr(name)
                linestyle = "-." if name.endswith("-no-kv") else line_styles.get(lr, "-")
                kv_ax.plot(
                    [point["step"] for point in row["points"]],
                    [point["kv_mse"] for point in row["points"]],
                    color=rank_colors.get(int(row["rank"]), "#64748b"),
                    linestyle=linestyle,
                    marker=rank_markers.get(int(row["rank"]), "o"),
                    markevery=2,
                    markersize=3.5,
                    linewidth=1.6,
                    alpha=0.72,
                    label=row["label"],
                )
            kv_steps = {
                point["step"] for row in kv_mse_series for point in row["points"]
            }
            kv_ax.set_xlabel("Training step", fontsize=12, labelpad=8)
            kv_ax.set_ylabel("Training KV-MSE  ↓", fontsize=12, labelpad=8)
            kv_ax.set_xticks(sorted(kv_steps))
            kv_ax.set_xlim(min(kv_steps) - 0.5, max(kv_steps) + 0.5)
            kv_ax.grid(alpha=0.22)
            kv_ax.set_axisbelow(True)
            kv_ax.spines[["top", "right"]].set_visible(False)
            kv_ax.set_title(
                "B. KV-MSE warmup loss (steps 1–12)",
                loc="left",
                fontsize=11,
                fontweight="bold",
            )
            kv_ax.legend(
                loc="center left",
                bbox_to_anchor=(1.01, 0.5),
                fontsize=7.8,
                frameon=False,
                handlelength=3.0,
            )
    else:
        ordered = sorted(rows, key=lambda row: row["reduction_vs_ridge_percent"], reverse=True)
        height = max(7.0, 3.1 + 0.52 * max(4, len(ordered)))
        fig, ax = plt.subplots(figsize=(14.5, height))
        colors = {"legacy": "#8b5cf6", "new_raw": "#60a5fa", "new_scaled": "#16a34a"}
        y = list(range(len(ordered)))
        values = [row["reduction_vs_ridge_percent"] for row in ordered]
        bars = ax.barh(
            y,
            values,
            color=[colors[row["kind"]] for row in ordered],
            edgecolor="#ffffff",
            linewidth=1.2,
            height=0.72,
        )
        ax.invert_yaxis()
        ax.axvline(0, color="#334155", linewidth=1.3)
        ax.set_yticks(y, [row["label"] for row in ordered], fontsize=10)
        ax.set_xlabel("Improvement over static ridge (%)  →", fontsize=12, labelpad=10)
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        if values:
            low = min(-0.4, min(values) - 0.5)
            high = max(8.0, max(values) + 1.1)
            ax.set_xlim(low, high)
        for index, (bar, row) in enumerate(zip(bars, ordered, strict=True)):
            value = row["reduction_vs_ridge_percent"]
            ax.text(
                value + (0.12 if value >= 0 else -0.12),
                bar.get_y() + bar.get_height() / 2,
                f"{value:+.2f}%" + ("  ★ BEST" if index == 0 else ""),
                va="center",
                ha="left" if value >= 0 else "right",
                fontsize=9.5,
                fontweight="bold" if index == 0 else "normal",
                color="#0f172a",
            )

    grid_done = sum(row.get("status") == "complete" for row in campaign.get("grid", []))
    scale_done = sum(
        (row.get("progress") or {}).get("status") == "complete"
        for row in campaign.get("scale_evals", [])
    )
    final_status = "FINAL RESULTS COMPLETE" if complete_finals else "FINAL TESTS PENDING"
    updated = datetime.fromisoformat(payload["updated_at_utc"].replace("Z", "+00:00")).strftime(
        "%Y-%m-%d %H:%M UTC"
    )
    fig.suptitle(title, fontsize=20, fontweight="bold", y=0.985)
    fig.text(0.5, 0.947, subtitle, ha="center", fontsize=11.5, color="#334155")
    fig.text(
        0.5,
        0.913,
        f"{final_status}   •   training arms {grid_done}/{GRID_TOTAL}   •   "
        f"scale evaluations {scale_done}   •   updated {updated}",
        ha="center",
        fontsize=10.5,
        fontweight="bold",
        color="#9a3412" if not complete_finals else "#166534",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fff7ed", "edgecolor": "#fed7aa"},
    )
    fig.text(0.5, 0.025, note, ha="center", fontsize=9.5, color="#475569")
    if trajectories is not None:
        if kv_ax is not None:
            fig.subplots_adjust(top=0.86, left=0.10, right=0.69, bottom=0.10, hspace=0.38)
        else:
            fig.subplots_adjust(top=0.86, left=0.10, right=0.69, bottom=0.12)
    else:
        fig.subplots_adjust(top=0.87, left=0.34, right=0.95, bottom=0.09)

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
    enriched["validation_trajectories"] = validation_trajectories(payload)
    enriched["training_kv_mse_trajectories"] = training_kv_mse_trajectories(payload)
    enriched["final_records"] = find_final_summaries(payload)
    temporary = DATA_PATH.with_name(f".{DATA_PATH.name}.tmp")
    temporary.write_text(json.dumps(enriched, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, DATA_PATH)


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
