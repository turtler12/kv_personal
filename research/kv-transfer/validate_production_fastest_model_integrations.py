#!/usr/bin/env python3
"""Exercise production-plan acceptance across local and public HTTP boundaries."""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "PRODUCTION_FASTEST_MODEL_PLAN.md"
VALIDATOR = ROOT / "research/kv-transfer/validate_production_fastest_model_plan.py"
DEFAULT_OUTPUT = ROOT / "results/production-fastest-model-integration-validation.json"
INTEGRATION_VALIDATOR = Path(__file__).resolve()
HF_DEEPSEEK_API = (
    "https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4-Flash-0731"
)
HF_DEEPSEEK_CARD = "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731"
OPENROUTER_RANKINGS = "https://openrouter.ai/rankings"
OPENROUTER_MODEL = "https://openrouter.ai/deepseek/deepseek-v4-flash-0731"
ARTIFICIAL_ANALYSIS = "https://artificialanalysis.ai/methodology/performance-benchmarking"


def fetch(url: str, *, timeout: float) -> str:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "kv-cache-production-plan-validator/1.0"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"{url} returned HTTP {response.status}")
        return response.read().decode("utf-8")


def run(command: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def repository_checks() -> dict[str, bool]:
    tracked = run(
        [
            "git",
            "ls-files",
            "--error-unmatch",
            PLAN.name,
            str(VALIDATOR.relative_to(ROOT)),
            str(INTEGRATION_VALIDATOR.relative_to(ROOT)),
            str(DEFAULT_OUTPUT.relative_to(ROOT)),
        ],
        cwd=ROOT,
    )
    history = run(
        ["git", "log", "-1", "--format=%H", "--", PLAN.name],
        cwd=ROOT,
    )
    return {
        "repository_is_git_worktree": (ROOT / ".git").exists(),
        "plan_exists_at_repository_root": PLAN.is_file(),
        "plan_validators_and_evidence_are_tracked": tracked.returncode == 0,
        "plan_has_commit_history": history.returncode == 0
        and len(history.stdout.strip()) == 40,
    }


def cli_checks() -> dict[str, bool]:
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        output = temp / "result.json"
        accepted = run(
            [sys.executable, str(VALIDATOR), "--output", str(output)],
            cwd=temp,
        )
        accepted_stdout = json.loads(accepted.stdout) if accepted.stdout else {}
        accepted_file = json.loads(output.read_text()) if output.exists() else {}

        incomplete = temp / "incomplete.md"
        incomplete.write_text("# intentionally incomplete\n")
        rejected = run(
            [sys.executable, str(VALIDATOR), "--plan", str(incomplete)],
            cwd=temp,
        )
        rejected_stdout = json.loads(rejected.stdout) if rejected.stdout else {}

        help_result = run([sys.executable, str(VALIDATOR), "--help"], cwd=temp)

    return {
        "cli_succeeds_outside_repository": accepted.returncode == 0,
        "cli_default_plan_resolution_works": accepted_stdout.get(
            "planning_requirements_satisfied"
        )
        is True,
        "cli_writes_equivalent_json_output": accepted_stdout == accepted_file,
        "cli_rejects_incomplete_plan": rejected.returncode == 1
        and rejected_stdout.get("planning_requirements_satisfied") is False,
        "cli_rejection_identifies_all_checks": len(rejected_stdout.get("failed", []))
        == rejected_stdout.get("total")
        == 9,
        "cli_help_is_available": help_result.returncode == 0
        and "Validate explicit user-requirement coverage" in help_result.stdout,
    }


def external_checks(*, timeout: float) -> tuple[dict[str, bool], dict[str, Any]]:
    deepseek = json.loads(fetch(HF_DEEPSEEK_API, timeout=timeout))
    model_card = fetch(HF_DEEPSEEK_CARD, timeout=timeout)
    rankings = fetch(OPENROUTER_RANKINGS, timeout=timeout)
    provider_page = fetch(OPENROUTER_MODEL, timeout=timeout)
    methodology = fetch(ARTIFICIAL_ANALYSIS, timeout=timeout)

    tags = set(deepseek.get("tags", []))
    config = deepseek.get("config", {})
    rank_match = re.search(
        r'"position":(\d+),"name":"DeepSeek V4 Flash 0731"', rankings
    )
    token_volume_match = re.search(
        r'href="/deepseek/deepseek-v4-flash-0731"[^>]*>'
        r"DeepSeek V4 Flash 0731</a>.*?<div>([\d.]+[TBM]) tokens</div>",
        rankings,
        re.DOTALL,
    )
    weekly_rank = int(rank_match.group(1)) if rank_match else None
    weekly_tokens = token_volume_match.group(1) if token_volume_match else None
    wafer_parts = provider_page.split('aria-label="Open Wafer details"', 1)
    wafer_fragment = (
        wafer_parts[1].split("</tr>", 1)[0] if len(wafer_parts) == 2 else ""
    )
    wafer_text = html.unescape(re.sub(r"<[^>]+>", "", wafer_fragment))
    wafer_latency_match = re.search(
        r'tabular-nums">(\d+(?:\.\d+)?)<span[^>]*>s</span>', wafer_fragment
    )
    wafer_speed_match = re.search(
        r'tabular-nums">(\d+(?:\.\d+)?)<span[^>]*>\s*tps</span>',
        wafer_fragment,
    )
    wafer_uptime_match = re.search(r"(\d+(?:\.\d+)?)%", wafer_text)
    wafer_latency = (
        float(wafer_latency_match.group(1)) if wafer_latency_match else None
    )
    wafer_speed = float(wafer_speed_match.group(1)) if wafer_speed_match else None
    wafer_uptime = float(wafer_uptime_match.group(1)) if wafer_uptime_match else None
    checks = {
        "deepseek_public_model_identity": deepseek.get("id")
        == "deepseek-ai/DeepSeek-V4-Flash-0731",
        "deepseek_is_public_and_ungated": deepseek.get("private") is False
        and deepseek.get("gated") is False,
        "deepseek_mit_license": "license:mit" in tags,
        "deepseek_relevance_floor": int(deepseek.get("downloads", 0)) >= 4_000_000
        and int(deepseek.get("likes", 0)) >= 3_000,
        "deepseek_runtime_metadata": deepseek.get("library_name") == "transformers"
        and deepseek.get("pipeline_tag") == "text-generation"
        and config.get("model_type") == "deepseek_v4"
        and "endpoints_compatible" in tags
        and "fp8" in tags,
        "deepseek_native_speculation_is_documented": all(
            marker in model_card
            for marker in (
                "speculative decoding module attached",
                '"method":"dspark"',
                "--speculative-algorithm DSPARK",
            )
        ),
        "deepseek_official_engine_paths_are_live": all(
            marker in model_card
            for marker in ("How to Run with vLLM", "How to Run with SGLang")
        ),
        "openrouter_usage_rank_is_live": weekly_rank is not None
        and weekly_rank <= 10
        and weekly_tokens is not None,
        "openrouter_model_scale_and_context_are_live": all(
            marker in provider_page
            for marker in (
                "284B total",
                "13B active",
                "1,310,720 token context window",
            )
        ),
        "openrouter_provider_breadth_is_live": all(
            marker in provider_page for marker in ("29 providers", "99.76%")
        ),
        "wafer_public_target_is_live": all(
            value is not None for value in (wafer_latency, wafer_speed, wafer_uptime)
        )
        and "Wafer" in wafer_text
        and "$0.10" in wafer_text
        and "$0.25" in wafer_text,
        "production_app_usage_is_live": all(
            marker in provider_page for marker in ("Hermes Agent", "Cline", "pi")
        ),
        "aa_workload_contract_is_live": all(
            marker in methodology
            for marker in ("10k input token", "at least 1,500 answer tokens")
        ),
        "aa_measurement_contract_is_live": all(
            marker in methodology
            for marker in ("median (P50) over the past 72 hours", "o200k_base")
        ),
        "aa_integrity_contract_is_live": all(
            marker in methodology
            for marker in (
                "must be served on the same publicly available configuration",
                "must not",
                "dedicated, reserved, or non-public resources",
            )
        ),
    }
    observations = {
        "deepseek_v4_flash_0731": {
            "downloads": deepseek.get("downloads"),
            "likes": deepseek.get("likes"),
            "license": "mit" if "license:mit" in tags else None,
            "model_type": config.get("model_type"),
            "revision": deepseek.get("sha"),
        },
        "openrouter_snapshot": {
            "weekly_rank": weekly_rank,
            "weekly_tokens": weekly_tokens,
            "wafer_output_speed_tps": wafer_speed,
            "wafer_latency_seconds": wafer_latency,
            "wafer_uptime_percent": wafer_uptime,
        },
        "sources": [
            HF_DEEPSEEK_API,
            HF_DEEPSEEK_CARD,
            OPENROUTER_RANKINGS,
            OPENROUTER_MODEL,
            ARTIFICIAL_ANALYSIS,
        ],
    }
    return checks, observations


def validate_integrations(*, timeout: float) -> dict[str, Any]:
    external, observations = external_checks(timeout=timeout)
    groups = {
        "repository": repository_checks(),
        "validator_cli": cli_checks(),
        "external_public_interfaces": external,
    }
    failed = sorted(
        f"{group}.{name}"
        for group, checks in groups.items()
        for name, passed in checks.items()
        if not passed
    )
    passed = sum(bool(value) for checks in groups.values() for value in checks.values())
    total = sum(len(checks) for checks in groups.values())
    return {
        "schema_version": 1,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "groups": groups,
        "observations": observations,
        "passed": passed,
        "total": total,
        "failed": failed,
        "integration_acceptance_satisfied": not failed,
        "wafer_performance_verified": False,
        "wafer_performance_blocker": (
            "The public evidence and planning workflow are validated, but no supplied "
            "GPU deployment or public endpoint exists yet for E12/E13."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    result = validate_integrations(timeout=args.timeout)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered)
    print(rendered, end="")
    return 0 if result["integration_acceptance_satisfied"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
