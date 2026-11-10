#!/usr/bin/env python3
"""Official tau2 text-v1 campaign orchestration for Qwen3.5-4B -> Qwen3.8-27B.

This wrapper never replaces tau2's tasks, simulator, tools, orchestrator, or scoring.
It invokes the pinned public tau2 CLI and records immutable commands and outputs.
The mapped arm is enabled only when an exact KVT-backed OpenAI-compatible endpoint
advertises the required provenance. It is deliberately blocked otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/qwen38_tau2_2026-11-10"
TAU = ROOT / "third_party/tau2-bench"
TAU_REV = "989d3285ae669e49503324bdb9981bf14fccedeb"
DOMAINS = ("airline", "retail", "telecom")
USER_MODEL = "openai/gpt-5.5"
ARMS = {
    "source_native": "openai/qwen3.5-4b",
    "mapped_sup1k_s2_tok": "openai/qwen3.8-27b-kvt-mapped",
    "receiver_native": "openai/qwen3.8-27b",
}
FORMAT = "qwen38-tau2-text-v1-campaign-v1"
EXPECTED_MAPPED_PROVENANCE = {
    "pair": "qwen3.5-4b__qwen3.8-27b",
    "map": "sup1k_s2_tok",
    "source": "qwen3.5-4b",
    "receiver": "qwen3.8-27b",
    "generation_path": "kvt_exact_mapped_cache",
    "multi_turn_tools": True,
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(arm: str, domain: str | None, tasks: int | None, output: Path) -> list[str]:
    executable = ["uv", "run", "tau2"]
    if arm == "mapped_sup1k_s2_tok":
        executable = ["uv", "run", "python", str(ROOT / "campaigns/tau2_entrypoint.py")]
    args = [*executable, "run", "--benchmark", "text", "--language", "en",
            "--num-trials", "1", "--agent-llm", ARMS[arm], "--user-llm", USER_MODEL,
            "--seed", "300", "--max-concurrency", "3", "--workers", "1", "--save-to", str(output),
            "--auto-resume", "--json"]
    if arm == "mapped_sup1k_s2_tok":
        args += ["--agent", "exact_kvt_mapped_agent"]
    elif arm in ("source_native", "receiver_native"):
        variable = "TAU2_SOURCE_BASE_URL" if arm == "source_native" else "TAU2_RECEIVER_BASE_URL"
        if os.getenv(variable):
            route = {"api_base": os.environ[variable].rstrip("/") + "/v1", "api_key": "not-needed"}
            args += ["--agent-llm-args", json.dumps(route, sort_keys=True)]
    if domain is not None:
        args += ["--domain", domain]
    if tasks is not None:
        args += ["--num-tasks", str(tasks)]
    return args


def probe_json(
    base: str,
    path: str,
    *,
    timeout: float = 5.0,
    api_key: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        request = urllib.request.Request(base.rstrip("/") + path, headers=headers)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response), None
    except (OSError, ValueError, urllib.error.HTTPError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def availability() -> dict[str, dict[str, Any]]:
    source_url = os.getenv("TAU2_SOURCE_BASE_URL")
    mapped_url = os.getenv("TAU2_MAPPED_BASE_URL")
    receiver_url = os.getenv("TAU2_RECEIVER_BASE_URL")
    source_doc, source_error = probe_json(source_url, "/v1/models") if source_url else (None, "endpoint not configured")
    mapped_doc, mapped_error = (probe_json(mapped_url, "/v1/kvt/provenance",
                                           api_key=os.getenv("TAU2_MAPPED_API_KEY", "not-needed"))
                                if mapped_url else (None, "endpoint not configured"))
    receiver_doc, receiver_error = (probe_json(receiver_url, "/v1/models")
                                    if receiver_url else (None, "endpoint not configured"))
    mapped_mismatches = ({key: {"actual": mapped_doc.get(key), "expected": value}
                          for key, value in EXPECTED_MAPPED_PROVENANCE.items() if mapped_doc.get(key) != value}
                         if mapped_doc else {})
    source_ready = source_doc is not None
    mapped_ready = mapped_doc is not None and not mapped_mismatches
    receiver_ready = receiver_doc is not None
    return {
        "source_native": {"runnable": source_ready, "base_url_env": "TAU2_SOURCE_BASE_URL",
                          "probe": {"path": "/v1/models", "ok": source_ready, "error": source_error},
                          "blocker": None if source_ready else "No reachable Qwen3.5-4B native inference endpoint or trusted GPU pod."},
        "mapped_sup1k_s2_tok": {"runnable": mapped_ready,
            "base_url_env": "TAU2_MAPPED_BASE_URL", "required_provenance": EXPECTED_MAPPED_PROVENANCE,
            "probe": {"path": "/v1/kvt/provenance", "ok": mapped_doc is not None, "error": mapped_error,
                      "mismatches": mapped_mismatches},
            "blocker": None if mapped_ready else
            "No exact KVT multi-turn endpoint proving qwen3.5-4b -> qwen3.8-27b sup1k_s2_tok cache injection. Refusing an approximate adapter."},
        "receiver_native": {"runnable": receiver_ready, "base_url_env": "TAU2_RECEIVER_BASE_URL",
            "probe": {"path": "/v1/models", "ok": receiver_ready, "error": receiver_error},
            "blocker": None if receiver_ready else "No reachable Qwen3.8-27B native inference endpoint."},
    }


def create() -> dict[str, Any]:
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=TAU, text=True).strip()
    if rev != TAU_REV:
        raise SystemExit(f"tau2 revision mismatch: {rev} != {TAU_REV}")
    REPORT.mkdir(parents=True, exist_ok=True)
    for d in ("logs", "results", "manifests", "plots"):
        (REPORT / d).mkdir(exist_ok=True)
    avail = availability()
    jobs = []
    for arm in ARMS:
        for domain in DOMAINS:
            out = REPORT / "results" / "smoke" / arm / domain
            jobs.append({"id": f"smoke:{arm}:{domain}", "scope": "smoke", "arm": arm, "domain": domain,
                         "tasks": 2, "runnable": avail[arm]["runnable"], "blocker": avail[arm].get("blocker"),
                         "output": str(out), "argv": command(arm, domain, 2, out)})
        out = REPORT / "results" / "full" / arm
        jobs.append({"id": f"full:{arm}:en-frame", "scope": "full", "arm": arm, "domain": "all",
                     "tasks": 150, "runnable": avail[arm]["runnable"], "blocker": avail[arm].get("blocker"),
                     "output": str(out), "argv": command(arm, None, None, out)})
    manifest = {"format": FORMAT, "created_at": datetime.now(UTC).isoformat(), "tau2_revision": TAU_REV,
                "benchmark": "text-v1", "language": "en", "domains": list(DOMAINS), "num_trials": 1,
                "user_simulator": {"model": USER_MODEL, "seed": 300, "reasoning_effort": "low"}, "arms": ARMS, "availability": avail, "jobs": jobs}
    path = REPORT / "manifests/campaign.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (REPORT / "manifests/campaign.sha256").write_text(f"{sha(path)}  campaign.json\n")
    return manifest


def run(scope: str, dry_run: bool = False) -> int:
    manifest = json.loads((REPORT / "manifests/campaign.json").read_text())
    state_path = REPORT / "manifests/state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"completed": [], "blocked": []}
    done = set(state["completed"])
    for job in manifest["jobs"]:
        if job["scope"] != scope or job["id"] in done:
            continue
        log = REPORT / "logs" / f"{job['id'].replace(':', '-')}.log"
        if not job["runnable"] and not dry_run:
            state["blocked"] = sorted(set(state["blocked"]) | {job["id"]})
            log.write_text(f"BLOCKED: {job['blocker']}\n")
            state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
            continue
        argv = job["argv"] + (["--dry-run"] if dry_run else [])
        env = job_environment(job["arm"])
        print(shlex.join(argv), flush=True)
        if dry_run:
            result = subprocess.run(argv, cwd=TAU, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            log.write_text(result.stdout)
        else:
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a") as f:
                result = subprocess.run(argv, cwd=TAU, env=env, text=True, stdout=f, stderr=subprocess.STDOUT)
        if result.returncode:
            state["last_failure"] = {"job": job["id"], "returncode": result.returncode}
            state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
            return result.returncode
        if not dry_run:
            done.add(job["id"])
            state["completed"] = sorted(done)
        state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    return 0


def job_environment(arm: str) -> dict[str, str]:
    """A fresh process environment with no cross-arm OpenAI endpoint leakage."""
    env = os.environ.copy()
    env.pop("OPENAI_API_BASE", None)
    env.pop("OPENAI_BASE_URL", None)
    env.pop("TAU2_MAPPED_BASE_URL", None)
    env.pop("TAU2_MAPPED_API_KEY", None)
    if arm == "mapped_sup1k_s2_tok":
        if os.getenv("TAU2_MAPPED_BASE_URL"):
            env["TAU2_MAPPED_BASE_URL"] = os.environ["TAU2_MAPPED_BASE_URL"]
        if os.getenv("TAU2_MAPPED_API_KEY"):
            env["TAU2_MAPPED_API_KEY"] = os.environ["TAU2_MAPPED_API_KEY"]
        env["TAU2_REGISTER_EXACT_KVT_AGENT"] = "1"
        campaigns = str(ROOT / "campaigns")
        env["PYTHONPATH"] = campaigns + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def summarize() -> dict[str, Any]:
    rows = []
    details = []
    for path in sorted((REPORT / "results").glob("**/results.json")):
        try:
            doc = json.loads(path.read_text())
        except Exception:
            continue
        runs = doc if isinstance(doc, list) else doc.get("simulations", doc.get("results", []))
        if not isinstance(runs, list):
            continue
        rewards = [r.get("reward_info", {}).get("reward") for r in runs if isinstance(r, dict)]
        rewards = [float(x) for x in rewards if x is not None]
        relative = str(path.relative_to(REPORT))
        rows.append({"path": relative, "count": len(rewards),
                     "mean_reward": sum(rewards) / len(rewards) if rewards else None})
        details.append({
            "path": relative,
            "simulations": len(runs),
            "null_rewards": len(runs) - len(rewards),
            "infrastructure_errors": sum(
                r.get("termination_reason") == "infrastructure_error"
                for r in runs if isinstance(r, dict)
            ),
        })

    full = {}
    for row in rows:
        parts = row["path"].split("/")
        if len(parts) == 5 and parts[:2] == ["results", "full"]:
            arm = parts[2]
            domain = parts[3].removeprefix("en-")
            full.setdefault(arm, {})[domain] = row["mean_reward"]
    aggregates = {}
    for arm, domains in sorted(full.items()):
        values = [score for score in domains.values() if score is not None]
        aggregates[arm] = {
            "domains": domains,
            "macro_mean": sum(values) / len(values) if values else None,
            "tasks": sum(
                row["count"] for row in rows
                if row["path"].startswith(f"results/full/{arm}/")
            ),
        }

    smoke_aggregates = {}
    for row in rows:
        parts = row["path"].split("/")
        if len(parts) in {5, 6} and parts[1] in {"smoke", "improved_smoke"}:
            key = f"{parts[1]}/{parts[2]}"
            aggregate = smoke_aggregates.setdefault(key, {"tasks": 0, "reward_sum": 0.0})
            aggregate["tasks"] += row["count"]
            aggregate["reward_sum"] += (row["mean_reward"] or 0.0) * row["count"]
    for aggregate in smoke_aggregates.values():
        aggregate["mean_reward"] = (
            aggregate.pop("reward_sum") / aggregate["tasks"] if aggregate["tasks"] else None
        )

    full_validation = [
        detail for detail in details if detail["path"].startswith("results/full/")
    ]
    full_null_rewards = sum(detail["null_rewards"] for detail in full_validation)
    full_infrastructure_errors = sum(
        detail["infrastructure_errors"] for detail in full_validation
    )

    summary = {
        "format": FORMAT,
        "generated_at": datetime.now(UTC).isoformat(),
        "result_files": rows,
        "validation": details,
        "full_aggregates": aggregates,
        "smoke_aggregates": smoke_aggregates,
    }
    (REPORT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Official tau2 text-v1 campaign",
        "",
        f"Pinned tau2 revision: `{TAU_REV}`",
        "",
        "## Full benchmark",
        "",
        "| arm | tasks | airline | retail | telecom | macro mean |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, aggregate in aggregates.items():
        domains = aggregate["domains"]
        airline = domains.get("airline")
        retail = domains.get("retail")
        telecom = domains.get("telecom")
        formatted = ["n/a" if value is None else f"{value:.4f}" for value in (
            airline, retail, telecom, aggregate["macro_mean"]
        )]
        lines.append(
            f"| {arm} | {aggregate['tasks']} | {formatted[0]} | "
            f"{formatted[1]} | {formatted[2]} | {formatted[3]} |"
        )
    lines += [
        "",
        f"Full-run validation: {full_null_rewards} null rewards and "
        f"{full_infrastructure_errors} infrastructure-error terminations.",
        "",
        "## Mapped-cache improvement experiments",
        "",
        "| experiment | tasks | mean reward |",
        "|---|---:|---:|",
    ]
    for experiment, aggregate in sorted(smoke_aggregates.items()):
        if "mapped" not in experiment:
            continue
        mean = aggregate["mean_reward"]
        formatted_mean = "n/a" if mean is None else f"{mean:.4f}"
        lines.append(f"| {experiment} | {aggregate['tasks']} | {formatted_mean} |")
    lines += [
        "",
        "The exact mapped arm underperformed because tau2 requires stable multi-turn "
        "tool selection, while mapped generations frequently emitted wrapper tool names "
        "or repeated a valid tool without advancing the dialogue. Strict wrapper "
        "normalization recovered only unambiguous nested calls. Preserving the receiver's "
        "native tool-schema prefix changed behavior but reduced the matched smoke score, "
        "so it remains opt-in and was not used for a full rerun.",
        "",
        "## Result files",
        "",
        "| result | tasks | mean reward |",
        "|---|---:|---:|",
    ]
    for r in rows:
        mean = "n/a" if r["mean_reward"] is None else f"{r['mean_reward']:.4f}"
        lines.append(f"| {r['path']} | {r['count']} | {mean} |")
    if not rows:
        lines += ["", "No completed result files were found."]
    (REPORT / "REPORT.md").write_text("\n".join(lines) + "\n")
    _write_score_plot(aggregates)
    return summary


def _write_score_plot(aggregates: dict[str, Any]) -> None:
    """Write a dependency-free SVG of official full tau2 rewards."""
    labels = {
        "source_native": "Qwen3.5-4B native",
        "receiver_native": "Qwen3.8-27B native",
        "mapped_sup1k_s2_tok": "Exact mapped cache",
    }
    colors = {
        "source_native": "#f8f8f6",
        "receiver_native": "#087bb5",
        "mapped_sup1k_s2_tok": "#86b9d2",
    }
    arms = [arm for arm in labels if arm in aggregates]
    width, height = 900, 520
    left, top, chart_h = 90, 70, 350
    bar_w, gap = 150, 70
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<text x="90" y="35" font-family="sans-serif" font-size="24" font-weight="700">Official tau2 text-v1 (150 tasks per arm)</text>',
    ]
    for tick in range(6):
        value = tick / 5
        y = top + chart_h - value * chart_h
        svg += [
            f'<line x1="{left}" y1="{y:.1f}" x2="850" y2="{y:.1f}" stroke="#ddd"/>',
            f'<text x="75" y="{y + 5:.1f}" text-anchor="end" font-family="sans-serif" font-size="14">{value:.1f}</text>',
        ]
    for index, arm in enumerate(arms):
        value = aggregates[arm]["macro_mean"] or 0.0
        x = left + 70 + index * (bar_w + gap)
        y = top + chart_h - value * chart_h
        h = value * chart_h
        svg += [
            f'<rect x="{x}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" fill="{colors[arm]}" stroke="#222"/>',
            f'<text x="{x + bar_w / 2:.1f}" y="{y - 10:.1f}" text-anchor="middle" font-family="sans-serif" font-size="20" font-weight="700">{value:.3f}</text>',
            f'<text x="{x + bar_w / 2:.1f}" y="455" text-anchor="middle" font-family="sans-serif" font-size="16">{labels[arm]}</text>',
        ]
    svg.append("</svg>")
    plots = REPORT / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    (plots / "tau2-full-scores.svg").write_text("\n".join(svg) + "\n")


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("create")
    r = sub.add_parser("run")
    r.add_argument("--scope", choices=("smoke", "full"), required=True)
    r.add_argument("--dry-run", action="store_true")
    sub.add_parser("summarize")
    a = p.parse_args()
    if a.cmd == "create":
        create()
        return 0
    if a.cmd == "run":
        return run(a.scope, a.dry_run)
    summarize()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
