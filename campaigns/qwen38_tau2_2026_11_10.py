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
    "receiver_native": "openrouter/qwen/qwen3.8-27b",
}
FORMAT = "qwen38-tau2-text-v1-campaign-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(arm: str, domain: str | None, tasks: int | None, output: Path) -> list[str]:
    args = ["uv", "run", "tau2", "run", "--benchmark", "text", "--language", "en",
            "--num-trials", "1", "--agent-llm", ARMS[arm], "--user-llm", USER_MODEL,
            "--seed", "0", "--max-concurrency", "1", "--workers", "1", "--save-to", str(output),
            "--auto-resume", "--json"]
    if domain is not None:
        args += ["--domain", domain]
    if tasks is not None:
        args += ["--num-tasks", str(tasks)]
    return args


def availability() -> dict[str, dict[str, Any]]:
    source_url = os.getenv("TAU2_SOURCE_BASE_URL")
    mapped_url = os.getenv("TAU2_MAPPED_BASE_URL")
    mapped_proof = os.getenv("TAU2_MAPPED_PROVENANCE")
    expected = "qwen3.5-4b__qwen3.8-27b:sup1k_s2_tok:exact"
    return {
        "source_native": {"runnable": bool(source_url), "base_url_env": "TAU2_SOURCE_BASE_URL",
                          "blocker": None if source_url else "No reachable Qwen3.5-4B native inference endpoint or trusted GPU pod."},
        "mapped_sup1k_s2_tok": {"runnable": bool(mapped_url and mapped_proof == expected),
            "base_url_env": "TAU2_MAPPED_BASE_URL", "required_provenance": expected,
            "blocker": None if mapped_url and mapped_proof == expected else
            "No exact KVT multi-turn endpoint proving qwen3.5-4b -> qwen3.8-27b sup1k_s2_tok cache injection. Refusing an approximate adapter."},
        "receiver_native": {"runnable": bool(os.getenv("OPENROUTER_API_KEY")),
            "blocker": None if os.getenv("OPENROUTER_API_KEY") else "OPENROUTER_API_KEY is unavailable."},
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
                "user_simulator": {"model": USER_MODEL, "seed": 0}, "arms": ARMS, "availability": avail, "jobs": jobs}
    path = REPORT / "manifests/campaign.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (REPORT / "manifests/campaign.sha256").write_text(f"{sha(path)}  campaign.json\n")
    return manifest


def run(scope: str, dry_run: bool = False) -> int:
    manifest = json.loads((REPORT / "manifests/campaign.json").read_text())
    state_path = REPORT / "manifests/state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"completed": [], "blocked": []}
    done = set(state["completed"])
    env = os.environ.copy()
    env.setdefault("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
    for _key, var in (("source_native", "TAU2_SOURCE_BASE_URL"), ("mapped_sup1k_s2_tok", "TAU2_MAPPED_BASE_URL")):
        if os.getenv(var):
            env["OPENAI_API_BASE"] = os.environ[var]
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


def summarize() -> dict[str, Any]:
    rows = []
    for path in sorted((REPORT / "results").glob("**/*.json")):
        try:
            doc = json.loads(path.read_text())
        except Exception:
            continue
        runs = doc if isinstance(doc, list) else doc.get("simulations", doc.get("results", []))
        if not isinstance(runs, list):
            continue
        rewards = [r.get("reward_info", {}).get("reward") for r in runs if isinstance(r, dict)]
        rewards = [float(x) for x in rewards if x is not None]
        rows.append({"path": str(path.relative_to(REPORT)), "count": len(rewards),
                     "mean_reward": sum(rewards) / len(rewards) if rewards else None})
    summary = {"format": FORMAT, "generated_at": datetime.now(UTC).isoformat(), "result_files": rows}
    (REPORT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    lines = ["# Official tau2 text-v1 campaign", "", f"Pinned tau2 revision: `{TAU_REV}`", "",
             "| result | tasks | mean reward |", "|---|---:|---:|"]
    for r in rows:
        mean = "n/a" if r["mean_reward"] is None else f"{r['mean_reward']:.4f}"
        lines.append(f"| {r['path']} | {r['count']} | {mean} |")
    if not rows:
        lines += ["", "No completed result files were found."]
    (REPORT / "REPORT.md").write_text("\n".join(lines) + "\n")
    return summary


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
