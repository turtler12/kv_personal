#!/usr/bin/env python3
"""Reproducible four-arm Qwen2.5 benchmark campaign.

The orchestration layer is deliberately model-agnostic.  A runner factory supplies
one callable per selected arm, while this module owns case identity, pairing,
resume, provenance, and atomic persistence.  Real factories should call kvt's
native/transfer primitives instead of reimplementing cache operations.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from kvt.registry import resolve
from research.router.research.real_kv_transfer.ruler_recall import (
    atomic_write_json,
    atomic_write_jsonl,
    import_ruler_rows,
    read_jsonl,
    validate_cases as validate_ruler_cases,
)

CASE_SCHEMA = "q25-full-case-v1"
RESULT_SCHEMA = "q25-full-result-v1"
DEFAULT_SWEEP = Path("sweeps/1018_g2n8_3b.json")
ARM_ORDER = ("native-3b", "native-7b", "transfer-3b-72b", "native-72b")


@dataclass(frozen=True)
class Arm:
    name: str
    kind: str
    model: str
    source_model: str | None = None
    sweep: str | None = None
    transfer_split: str | None = None
    native_window: int = 0
    native_sink: int = 0


ARMS = {
    "native-3b": Arm("native-3b", "native", "q25-3B"),
    "native-7b": Arm("native-7b", "native", "q25-7B"),
    "transfer-3b-72b": Arm(
        "transfer-3b-72b", "transfer", "q25-72B", source_model="q25-3B",
        sweep=str(DEFAULT_SWEEP), transfer_split="ctx", native_window=128, native_sink=1,
    ),
    "native-72b": Arm("native-72b", "native", "q25-72B"),
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def stable_sha256(value: Any) -> str:
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def canonical_case(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    """Normalize generic or imported-RULER input without consulting labels."""
    case_id = row.get("id") or row.get("exact_id") or row.get("case_id")
    if not isinstance(case_id, str) or not case_id:
        raise ValueError(f"case {index}: non-empty id or exact_id required")
    prefix = row.get("prefix", row.get("context", ""))
    probe = row.get("probe", row.get("tail", row.get("query", row.get("prompt", ""))))
    if not isinstance(prefix, str) or not isinstance(probe, str):
        raise ValueError(f"{case_id}: prefix/context and probe/tail/prompt must be strings")
    task = row.get("task", row.get("benchmark", "generic"))
    if not isinstance(task, str) or not task:
        raise ValueError(f"{case_id}: task must be a non-empty string")
    payload = {
        "schema_version": CASE_SCHEMA,
        "id": case_id,
        "task": task,
        "prefix": prefix,
        "probe": probe,
        "expected": row.get(
            "expected",
            row.get("expected_answer", row.get("answers", row.get("expected_answer_atoms"))),
        ),
        "source": dict(row),
    }
    payload["case_sha256"] = stable_sha256({k: payload[k] for k in ("id", "task", "prefix", "probe", "expected")})
    return payload


def load_cases(path: Path, smoke: int | None = None) -> list[dict[str, Any]]:
    raw = read_jsonl(path)
    cases = [canonical_case(row, i) for i, row in enumerate(raw, 1)]
    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("case ids must be unique")
    if smoke is not None:
        if smoke < 1:
            raise ValueError("smoke count must be positive")
        cases = cases[:smoke]
    if not cases:
        raise ValueError("no cases selected")
    return cases


def select_arms(names: Sequence[str]) -> list[Arm]:
    unknown = set(names) - set(ARMS)
    if unknown:
        raise ValueError(f"unknown arms: {', '.join(sorted(unknown))}")
    requested = set(names)
    return [ARMS[name] for name in ARM_ORDER if name in requested]


def provenance(repo: Path, cases_path: Path, sweep_path: Path) -> dict[str, Any]:
    repository_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ).stdout.strip()
    commit = os.environ.get("Q25_FULL_CODE_REVISION", repository_commit)
    if len(commit) != 40:
        raise ValueError("Q25_FULL_CODE_REVISION must be a full 40-character git commit")
    models = {}
    for name in ("q25-3B", "q25-7B", "q25-72B"):
        pin = resolve(name)
        models[name] = {"model_id": pin.model_id, "revision": pin.revision}
    return {
        "git_commit": commit,
        "repository_commit": repository_commit,
        "cases_path": str(cases_path),
        "cases_sha256": sha256_file(cases_path),
        "sweep_path": str(sweep_path),
        "sweep_sha256": sha256_file(sweep_path),
        "models": models,
        "arm_order": list(ARM_ORDER),
        "no_test_label_tuning": True,
    }


def _load_factory(spec: str) -> Callable[..., Mapping[str, Callable[[Mapping[str, Any]], Mapping[str, Any]]]]:
    module_name, sep, attr = spec.partition(":")
    if not sep:
        raise ValueError("runner factory must be module:function")
    factory = getattr(importlib.import_module(module_name), attr)
    if not callable(factory):
        raise TypeError(f"{spec} is not callable")
    return factory


def validate_existing(rows: Sequence[Mapping[str, Any]], cases: Sequence[Mapping[str, Any]], arms: Sequence[Arm]) -> None:
    expected_cases = {case["id"]: case["case_sha256"] for case in cases}
    selected = {arm.name for arm in arms}
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = (row.get("case_id"), row.get("arm"))
        if key in seen:
            raise ValueError(f"duplicate result pair {key}")
        seen.add(key)
        if key[0] not in expected_cases or key[1] not in selected:
            raise ValueError(f"resume output contains unselected pair {key}")
        if row.get("case_sha256") != expected_cases[key[0]]:
            raise ValueError(f"resume case changed: {key[0]}")


def run_campaign(
    cases: Sequence[Mapping[str, Any]], arms: Sequence[Arm], results_path: Path,
    runners: Mapping[str, Callable[[Mapping[str, Any]], Mapping[str, Any]]],
    campaign_provenance: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Run missing case/arm pairs, atomically rewriting after every completed item."""
    rows = read_jsonl(results_path) if results_path.exists() else []
    validate_existing(rows, cases, arms)
    done = {(row["case_id"], row["arm"]) for row in rows}
    for arm in arms:
        if arm.name not in runners:
            raise ValueError(f"factory did not provide runner for {arm.name}")
        for case in cases:
            key = (case["id"], arm.name)
            if key in done:
                continue
            output = dict(runners[arm.name](case))
            row = {
                "schema_version": RESULT_SCHEMA,
                "case_id": case["id"],
                "case_sha256": case["case_sha256"],
                "task": case["task"],
                "arm": arm.name,
                "arm_config": asdict(arm),
                "output": output,
                "provenance": dict(campaign_provenance),
            }
            rows.append(row)
            atomic_write_jsonl(results_path, rows)
            done.add(key)
    expected = [(case["id"], arm.name) for arm in arms for case in cases]
    observed = [(row["case_id"], row["arm"]) for row in rows]
    if observed != expected:
        raise ValueError("results are not in exact arm-major paired order")
    return rows


def import_ruler(inputs: Sequence[Path], tasks: Sequence[str], lengths: Sequence[int], output: Path) -> None:
    if not (len(inputs) == len(tasks) == len(lengths)):
        raise ValueError("--ruler-input, --ruler-task, and --ruler-length counts must match")
    official: list[dict[str, Any]] = []
    for path, task, length in zip(inputs, tasks, lengths, strict=True):
        official.extend(import_ruler_rows(read_jsonl(path, include_source_lines=True), task=task,
                                          context_length=length, source=str(path)))
    validate_ruler_cases(official)
    atomic_write_jsonl(output, [canonical_case(row, i) for i, row in enumerate(official, 1)])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--cases", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--factory", required=True, help="module:function returning arm-name -> case runner")
    run.add_argument("--arms", nargs="+", choices=ARM_ORDER, default=list(ARM_ORDER))
    run.add_argument("--smoke", nargs="?", type=int, const=2)
    run.add_argument("--sweep", type=Path, default=DEFAULT_SWEEP)
    imp = sub.add_parser("import-ruler")
    imp.add_argument("--ruler-input", action="append", type=Path, required=True)
    imp.add_argument("--ruler-task", action="append", required=True)
    imp.add_argument("--ruler-length", action="append", type=int, required=True)
    imp.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "import-ruler":
        import_ruler(args.ruler_input, args.ruler_task, args.ruler_length, args.output)
        return 0
    repo = Path(__file__).resolve().parents[2]
    cases = load_cases(args.cases, args.smoke)
    arms = select_arms(args.arms)
    prov = provenance(repo, args.cases, args.sweep)
    factory = _load_factory(args.factory)
    runners = factory(arms=arms, sweep_path=args.sweep, provenance=prov)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output.with_suffix(args.output.suffix + ".manifest.json"), {
        "schema_version": "q25-full-manifest-v1", "cases": [c["id"] for c in cases],
        "arms": [asdict(a) for a in arms], "provenance": prov,
    })
    run_campaign(cases, arms, args.output, runners, prov)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
