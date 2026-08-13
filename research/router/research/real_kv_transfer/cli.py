"""Command-line entry point for the real Qwen3 KV-cache transfer POC."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path

from .config import load_config
from .execution import run_evaluation, run_latency, run_report
from .pipeline import PipelineError, RealKvTransferPipeline, StageResult

DEFAULT_CONFIG = Path("configs/kv-transfer/qwen3-0p6b-to-1p7b.yaml")


def build_parser() -> argparse.ArgumentParser:
    """Build the staged fail-fast experiment CLI."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="immutable artifact directory for one run",
    )
    parser.add_argument(
        "--allow-24gb",
        action="store_true",
        help="allow the cost-constrained smoke/pilot hardware profile",
    )
    parser.add_argument("--json", action="store_true", help="emit compact JSON")
    parser.add_argument(
        "stage",
        choices=(
            "doctor",
            "stage0",
            "smoke",
            "controls",
            "capture",
            "fit",
            "evaluate",
            "latency",
            "report",
            "pilot",
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute one POC stage and return nonzero when a gate fails."""

    parser = build_parser()
    args = parser.parse_args(argv)
    run_dir = args.run_dir or _default_run_dir()
    try:
        pipeline = RealKvTransferPipeline(
            load_config(args.config),
            run_dir,
            enforce_acceptance_hardware=not args.allow_24gb,
        )
        result = _run_pilot(pipeline) if args.stage == "pilot" else _run_stage(pipeline, args.stage)
    except (FileNotFoundError, PipelineError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"KV-transfer POC error: {exc}\n")
    _print_result(result, compact=args.json)
    return 0 if result.passed else 1


def _run_stage(pipeline: RealKvTransferPipeline, stage: str) -> StageResult:
    stages: dict[str, Callable[[], StageResult]] = {
        "doctor": pipeline.doctor,
        "stage0": pipeline.stage0,
        "smoke": pipeline.smoke,
        "controls": pipeline.controls,
        "capture": pipeline.capture,
        "fit": pipeline.fit,
        "evaluate": lambda: run_evaluation(pipeline),
        "latency": lambda: run_latency(pipeline),
        "report": lambda: run_report(pipeline),
    }
    return stages[stage]()


def _run_pilot(pipeline: RealKvTransferPipeline) -> StageResult:
    for stage in (
        "doctor",
        "stage0",
        "smoke",
        "controls",
        "capture",
        "fit",
        "evaluate",
        "latency",
    ):
        result = _run_stage(pipeline, stage)
        if not result.passed:
            if stage == "evaluate":
                return run_report(pipeline)
            return result
        _print_result(result, compact=True)
    return run_report(pipeline)


def _default_run_dir() -> Path:
    root = Path(os.environ.get("TRUSTROUTER_KV_RUN_ROOT", "artifacts/kv-transfer"))
    return root / "manual-run"


def _print_result(result: StageResult, *, compact: bool) -> None:
    if compact:
        print(json.dumps(result.to_dict(), sort_keys=True))
    else:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))


def entrypoint() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    entrypoint()
