#!/usr/bin/env python3
"""Validate explicit user-requirement coverage in the production model plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PLAN = ROOT / "PRODUCTION_FASTEST_MODEL_PLAN.md"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--output", type=Path)
    return parser


def validate(plan: str) -> dict[str, Any]:
    checks = {
        "interpretations_are_explicit": all(
            value in plan
            for value in (
                "## 0. Interpretation and assumptions",
                "Wafer AI at `wafer.ai`",
                "does not mean pretrain a new foundation model",
                "GPU type and quantity are unresolved inputs",
            )
        ),
        "one_primary_model_is_selected": all(
            value in plan
            for value in (
                "**Primary model:** `Qwen/Qwen3.6-35B-A3B-FP8`",
                "Build the first production endpoint around **Qwen3.6-35B-A3B-FP8**",
            )
        ),
        "relevance_is_evidenced": all(
            value in plan
            for value in ("4.56 million downloads", "Apache-2.0", "262K native context")
        ),
        "wafer_contract_is_quantified": all(
            value in plan
            for value in (
                "430 tok/s",
                ">= 452 tok/s",
                "14,986 tok/s/node",
                ">= 15,735 tok/s/node",
                "methodology version 2.2.0",
            )
        ),
        "requested_technologies_are_planned": all(
            value in plan
            for value in (
                "Qwen3.6-native DFlash",
                "target-native speculative decoding",
                "exact prefix caching and state transfer",
                "prefill/decode disaggregation",
            )
        ),
        "production_requirements_are_planned": all(
            value in plan
            for value in (
                "OpenAI-compatible gateway",
                "tenant isolation",
                "Prometheus/OpenTelemetry",
                "automatic rollback",
                "billing counters",
            )
        ),
        "execution_is_specific": all(
            value in plan
            for value in (
                "## 6. Experiment matrix",
                "## 7. Quality and correctness gates",
                "## 9. Schedule after GPU access",
                "## 10. GPU request",
                "## 11. Stop and pivot rules",
            )
        ),
        "planning_only_boundary_is_explicit": all(
            value in plan
            for value in (
                "planning only, no GPU work authorized yet",
                "victory is GPU-blocked and unproven",
            )
        ),
        "requirements_are_traced": "## 14. Requirement traceability and present evidence state"
        in plan,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    return {
        "schema_version": 1,
        "artifact": "PRODUCTION_FASTEST_MODEL_PLAN.md",
        "checks": checks,
        "passed": len(checks) - len(failed),
        "total": len(checks),
        "failed": failed,
        "planning_requirements_satisfied": not failed,
        "wafer_performance_verified": False,
        "wafer_performance_blocker": (
            "GPU access and a public production endpoint have not yet been provided; "
            "the plan correctly defers the E11/E12 outcome checks."
        ),
    }


def main() -> int:
    args = build_parser().parse_args()
    result = validate(args.plan.read_text())
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")
    return 0 if result["planning_requirements_satisfied"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
