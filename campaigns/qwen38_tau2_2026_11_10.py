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
