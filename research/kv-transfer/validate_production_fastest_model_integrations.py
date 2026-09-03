#!/usr/bin/env python3
"""Exercise production-plan acceptance across local and public HTTP boundaries."""

from __future__ import annotations

import argparse
import json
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
HF_QWEN36 = "https://huggingface.co/api/models/Qwen/Qwen3.6-35B-A3B"
HF_QWEN38 = "https://huggingface.co/api/models/Qwen/Qwen3.8-27B"
WAFER = "https://www.wafer.ai/blog/qwen36-mi355x"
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
    qwen36 = json.loads(fetch(HF_QWEN36, timeout=timeout))
    qwen38 = json.loads(fetch(HF_QWEN38, timeout=timeout))
    wafer = fetch(WAFER, timeout=timeout)
    methodology = fetch(ARTIFICIAL_ANALYSIS, timeout=timeout)

    qwen36_tags = set(qwen36.get("tags", []))
    qwen38_tags = set(qwen38.get("tags", []))
    checks = {
        "qwen36_public_model_identity": qwen36.get("id")
        == "Qwen/Qwen3.6-35B-A3B",
        "qwen36_is_public_and_ungated": qwen36.get("private") is False
        and qwen36.get("gated") is False,
        "qwen36_apache_license": "license:apache-2.0" in qwen36_tags,
        "qwen36_relevance_floor": int(qwen36.get("downloads", 0)) >= 4_000_000,
        "qwen36_runtime_metadata": qwen36.get("library_name") == "transformers"
        and qwen36.get("pipeline_tag") == "image-text-to-text"
        and qwen36.get("config", {}).get("model_type") == "qwen3_5_moe",
        "qwen38_public_backup_identity": qwen38.get("id") == "Qwen/Qwen3.8-27B",
        "qwen38_apache_and_relevant": "license:apache-2.0" in qwen38_tags
        and int(qwen38.get("downloads", 0)) >= 5_000_000,
        "wafer_model_and_hardware_match": all(
            marker in wafer
            for marker in ("Qwen3.6-35B-A3B", "8×MI355X", "TP=4", "DP=2")
        ),
        "wafer_single_stream_target_is_live": all(
            marker in wafer for marker in ("430 tok/s", "337 ms", "ignore_eos")
        ),
        "wafer_aggregate_target_is_live": all(
            marker in wafer
            for marker in ("14,986", "1,904 / 3,636 ms", "100%")
        ),
        "wafer_optimization_baseline_is_live": all(
            marker in wafer
            for marker in ("FP8 weights + FP8 KV cache", "num-speculative-tokens 2")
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
        "qwen36": {
            "downloads": qwen36.get("downloads"),
            "license": "apache-2.0" if "license:apache-2.0" in qwen36_tags else None,
            "model_type": qwen36.get("config", {}).get("model_type"),
            "revision": qwen36.get("sha"),
        },
        "qwen38": {
            "downloads": qwen38.get("downloads"),
            "license": "apache-2.0" if "license:apache-2.0" in qwen38_tags else None,
            "model_type": qwen38.get("config", {}).get("model_type"),
            "revision": qwen38.get("sha"),
        },
        "sources": [HF_QWEN36, HF_QWEN38, WAFER, ARTIFICIAL_ANALYSIS],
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
            "GPU deployment or public endpoint exists yet for E11/E12."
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
