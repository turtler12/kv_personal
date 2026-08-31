#!/usr/bin/env python3
"""CPU-only control plane for the sealed Ultravox development fallback wave.

This module validates and snapshots the completed baseline selection, classifies
lane exits, and creates a combined development-only selection summary. It has no
code path for loading a dataset or running a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

BASELINE_SCHEMA = "ultravox-audio-overnight-selection/v1"
SEAL_SCHEMA = "ultravox-audio-development-fallback-baseline/v1"
OUTCOME_SCHEMA = "ultravox-audio-development-fallback-outcome/v1"
SUMMARY_SCHEMA = "ultravox-audio-development-fallback-selection/v1"
SELECTION_COUNT = 64
LARGE_BASELINE_CORRECT = 56
SMALL_BASELINE_CORRECT = 22
EXPECTED_BASELINE_NAMES = {
    "70b_to_8b": {
        "70b-8b-kl-anchor005-scale030",
        "70b-8b-kl-anchor020-scale015",
    },
    "8b_to_1b": {"8b-1b-residual-r8", "8b-1b-residual-r32"},
}
LANE_OUTPUT_NAMES = {
    "70b_to_8b": "70b-8b-task-aligned-full-train",
    "8b_to_1b": "8b-1b-r8-full-vocab-ce",
}


class NotReadyError(RuntimeError):
    """The baseline has not atomically published every required input yet."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_object(path: Path, *, not_ready: bool = False) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text())
    except FileNotFoundError as error:
        if not_ready:
            raise NotReadyError(f"required artifact is not ready: {path}") from error
        raise
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def resolved_under(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=True).relative_to(root.resolve(strict=True))
    except (FileNotFoundError, ValueError):
        return False
    return True


def validate_candidate_hashes(
    summary: dict[str, Any], *, run_root: Path
) -> dict[str, list[dict[str, Any]]]:
    validated: dict[str, list[dict[str, Any]]] = {}
    for pair, allowed_names in EXPECTED_BASELINE_NAMES.items():
        section = summary.get(pair)
        if not isinstance(section, dict):
            raise ValueError(f"baseline summary is missing {pair}")
        candidates = section.get("candidates")
        if not isinstance(candidates, list):
            raise ValueError(f"baseline {pair}.candidates must be a list")
        if int(section.get("complete_candidates", -1)) != len(candidates):
            raise ValueError(f"baseline {pair} candidate count is inconsistent")
        if int(section.get("expected_candidates", -1)) != 2:
            raise ValueError(f"baseline {pair} changed its frozen two-candidate contract")
        names: set[str] = set()
        checked: list[dict[str, Any]] = []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                raise ValueError(f"baseline {pair} candidate is not an object")
            name = candidate.get("name")
            if name not in allowed_names or name in names:
                raise ValueError(f"unexpected or duplicate baseline {pair} candidate: {name!r}")
            path = Path(str(candidate.get("path", "")))
            if path.parent.name != name or not resolved_under(path, run_root):
                raise ValueError(f"baseline candidate escaped its registered directory: {path}")
            expected_hash = candidate.get("sha256")
            actual_hash = sha256(path)
            if expected_hash != actual_hash:
                raise ValueError(f"baseline candidate hash mismatch: {path}")
            names.add(name)
            checked.append(
                {
                    "name": name,
                    "path": str(path.resolve()),
                    "sha256": actual_hash,
                }
            )
        if names != allowed_names:
            missing = ", ".join(sorted(allowed_names - names))
            raise NotReadyError(
                f"baseline {pair} has not published every frozen candidate: {missing}"
            )
        winner = section.get("winner")
        if winner is not None and winner not in candidates:
            raise ValueError(f"baseline {pair} winner is not an exact listed candidate")
        validated[pair] = checked
    return validated


def validate_baseline(
    *,
    run_root: Path,
    summary_path: Path,
    selected_mapper: Path,
    small_mapper: Path,
    teacher_dir: Path,
    data_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    summary = load_object(summary_path, not_ready=True)
    if summary.get("schema_version") != BASELINE_SCHEMA:
        raise ValueError("unexpected baseline selection-summary schema")
    if summary.get("selection_only") is not True:
        raise ValueError("baseline summary is not selection-only")
    if summary.get("prospective_final_opened") is not False:
        raise ValueError("baseline summary reports prospective data access")
    if Path(str(summary.get("run_root", ""))).resolve() != run_root.resolve():
        raise ValueError("baseline summary run_root does not match the frozen run")

    candidate_hashes = validate_candidate_hashes(summary, run_root=run_root)
    required_files = (
        selected_mapper,
        small_mapper,
        teacher_dir / "manifest.json",
        data_path,
    )
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise NotReadyError("required baseline inputs are not ready: " + ", ".join(missing))
    if "train0-319-eval320-383" not in small_mapper.stem:
        raise ValueError("small-pair mapper does not encode the frozen development split")

    mapper_hash = sha256(selected_mapper)
    small_mapper_hash = sha256(small_mapper)
    teacher_manifest_path = teacher_dir / "manifest.json"
    teacher_manifest = load_object(teacher_manifest_path)
    if teacher_manifest.get("indices") != [0, 383]:
        raise ValueError("teacher manifest must be bounded to development rows 0-383")
    teacher_hash = sha256(teacher_manifest_path)

    # Bind complete baseline candidates to the exact mapper and teacher inputs.
    for item in candidate_hashes["70b_to_8b"]:
        sample_manifest_path = Path(item["path"]).parent / "sample_manifest.json"
        sample_manifest = load_object(sample_manifest_path)
        if sample_manifest.get("mapper_sha256") != mapper_hash:
            raise ValueError(f"large candidate used a different selected mapper: {item['name']}")
        if sample_manifest.get("teacher_manifest_sha256") != teacher_hash:
            raise ValueError(f"large candidate used different teacher trajectories: {item['name']}")
        if sample_manifest.get("objective") != "teacher_kl":
            raise ValueError(f"large baseline objective changed: {item['name']}")
    for item in candidate_hashes["8b_to_1b"]:
        candidate_summary = load_object(Path(item["path"]))
        if candidate_summary.get("mapper_sha256") != small_mapper_hash:
            raise ValueError(f"small candidate used a different ridge mapper: {item['name']}")
        if candidate_summary.get("train_indices") != [0, 319]:
            raise ValueError(f"small candidate train split changed: {item['name']}")
        if candidate_summary.get("validation_indices") != [320, 383]:
            raise ValueError(f"small candidate validation split changed: {item['name']}")

    stalled_pairs = [pair for pair in EXPECTED_BASELINE_NAMES if summary[pair]["winner"] is None]
    decision = (
        "run_parallel_fallback"
        if set(stalled_pairs) == set(EXPECTED_BASELINE_NAMES)
        else "baseline_gate_not_jointly_stalled"
    )
    seal = {
        "schema_version": SEAL_SCHEMA,
        "sealed_at_utc": utc_now(),
        "selection_only": True,
        "prospective_final_opened": False,
        "baseline_run_root": str(run_root.resolve()),
        "baseline_summary": {
            "path": str(summary_path.resolve()),
            "sha256": sha256(summary_path),
        },
        "candidate_artifacts": candidate_hashes,
        "selected_nf4_mapper": {
            "path": str(selected_mapper.resolve()),
            "sha256": mapper_hash,
        },
        "small_pair_mapper": {
            "path": str(small_mapper.resolve()),
            "sha256": small_mapper_hash,
        },
        "teacher_manifest": {
            "path": str(teacher_manifest_path.resolve()),
            "sha256": teacher_hash,
        },
        "development_data": {
            "path": str(data_path.resolve()),
            "sha256": sha256(data_path),
        },
        "stalled_pairs": stalled_pairs,
        "decision": decision,
    }
    return summary, seal


def verify_baseline_seal(seal_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    sealed = load_object(seal_path)
    if sealed.get("schema_version") != SEAL_SCHEMA:
        raise ValueError("unexpected baseline seal schema")
    summary_record = sealed.get("baseline_summary")
    selected_record = sealed.get("selected_nf4_mapper")
    small_record = sealed.get("small_pair_mapper")
    teacher_record = sealed.get("teacher_manifest")
    data_record = sealed.get("development_data")
    records = (
        summary_record,
        selected_record,
        small_record,
        teacher_record,
        data_record,
    )
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("baseline seal omitted an input record")
    summary, current = validate_baseline(
        run_root=Path(str(sealed.get("baseline_run_root", ""))),
        summary_path=Path(str(summary_record["path"])),
        selected_mapper=Path(str(selected_record["path"])),
        small_mapper=Path(str(small_record["path"])),
        teacher_dir=Path(str(teacher_record["path"])).parent,
        data_path=Path(str(data_record["path"])),
    )
    stable_fields = (
        "baseline_run_root",
        "baseline_summary",
        "candidate_artifacts",
        "selected_nf4_mapper",
        "small_pair_mapper",
        "teacher_manifest",
        "development_data",
        "stalled_pairs",
        "decision",
    )
    if any(sealed.get(field) != current.get(field) for field in stable_fields):
        raise ValueError("baseline seal no longer matches exact development inputs")
    return summary, sealed


def artifact_records(output_dir: Path) -> list[dict[str, Any]]:
    records = []
    if output_dir.is_dir():
        for path in sorted(output_dir.rglob("*")):
            if path.is_file():
                records.append(
                    {
                        "path": str(path.resolve()),
                        "bytes": path.stat().st_size,
                        "sha256": sha256(path),
                    }
                )
    return records


def classify_outcome(*, lane: str, output_dir: Path, exit_code: int) -> dict[str, Any]:
    if lane not in LANE_OUTPUT_NAMES:
        raise ValueError(f"unknown lane: {lane}")
    complete_name = "validation.json" if lane == "70b_to_8b" else "summary.json"
    complete_path = output_dir / complete_name
    early_stop = output_dir / "early-stop.json"
    if exit_code == 0 and complete_path.is_file():
        state = "complete"
        bounded = True
        reason = None
    elif exit_code != 0 and early_stop.is_file():
        marker = load_object(early_stop)
        if marker.get("status") != "stopped" or not marker.get("stop_reason"):
            raise ValueError(f"malformed early-stop marker: {early_stop}")
        state = "bounded_early_stop"
        bounded = True
        reason = marker["stop_reason"]
    else:
        state = "failed"
        bounded = False
        reason = (
            "zero_exit_without_complete_artifact"
            if exit_code == 0
            else "nonzero_exit_without_bounded_early_stop"
        )
    return {
        "schema_version": OUTCOME_SCHEMA,
        "recorded_at_utc": utc_now(),
        "lane": lane,
        "state": state,
        "bounded_outcome": bounded,
        "exit_code": exit_code,
        "reason": reason,
        "development_rows_only": True,
        "prospective_final_opened": False,
        "output_dir": str(output_dir.resolve()),
        "artifacts": artifact_records(output_dir),
    }


def stable_large_rows(rows: object) -> bool:
    return (
        isinstance(rows, list)
        and len(rows) == SELECTION_COUNT
        and all(
            isinstance(row, dict)
            and row.get("residual_predicted") in {"A", "B", "C", "D"}
            and isinstance(row.get("residual_output"), str)
            and bool(row["residual_output"].strip())
            for row in rows
        )
    )


def large_fallback_candidate(output_dir: Path) -> dict[str, Any] | None:
    path = output_dir / "validation.json"
    if not path.is_file():
        return None
    payload = load_object(path)
    count = int(payload.get("count", 0))
    correct = int(payload.get("residual_correct", -1))
    residual_kl = payload.get("mean_residual_source_teacher_kl")
    ridge_kl = payload.get("mean_ridge_source_teacher_kl")
    stable = stable_large_rows(payload.get("rows"))
    beats = count == SELECTION_COUNT and correct > LARGE_BASELINE_CORRECT
    tie = (
        count == SELECTION_COUNT
        and correct == LARGE_BASELINE_CORRECT
        and isinstance(residual_kl, (int, float))
        and isinstance(ridge_kl, (int, float))
        and residual_kl < ridge_kl
    )
    return {
        "name": output_dir.name,
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "correct": correct,
        "accuracy": correct / count if count else None,
        "stable": stable,
        "mean_residual_source_teacher_kl": residual_kl,
        "mean_ridge_source_teacher_kl": ridge_kl,
        "promotable": stable and (beats or tie),
        "origin": "development_fallback",
    }


def small_fallback_candidate(output_dir: Path) -> dict[str, Any] | None:
    path = output_dir / "summary.json"
    if not path.is_file():
        return None
    payload = load_object(path)
    accuracy = float(payload.get("best_validation_actual_greedy_accuracy", -1.0))
    best_epoch = int(payload.get("best_epoch", -1))
    validation_path = output_dir / f"validation-epoch-{best_epoch:03d}.json"
    validation = load_object(validation_path)
    rows = validation.get("results")
    count = int(validation.get("count", 0))
    invalid_rate = float(validation.get("invalid_output_rate", 1.0))
    bounds = payload.get("promotion_bounds")
    objective = payload.get("objective")
    if not isinstance(bounds, dict) or not isinstance(objective, dict):
        raise ValueError("small fallback summary omitted objective or promotion bounds")
    if objective.get("name") != "full_vocab_ce":
        raise ValueError("small fallback did not use full_vocab_ce")
    if float(bounds.get("max_invalid_rate", -1.0)) != 0.0:
        raise ValueError("small fallback invalid-output bound changed")
    if float(bounds.get("min_accuracy_gain_from_ridge", -1.0)) != 1 / 64:
        raise ValueError("small fallback minimum gain bound changed")
    stable = (
        count == SELECTION_COUNT
        and isinstance(rows, list)
        and len(rows) == SELECTION_COUNT
        and invalid_rate <= float(bounds["max_invalid_rate"])
        and all(isinstance(row, dict) and not row.get("invalid_output") for row in rows)
    )
    correct = round(accuracy * count) if count else -1
    return {
        "name": output_dir.name,
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "best_epoch": best_epoch,
        "correct": correct,
        "accuracy": accuracy,
        "choice_cross_entropy": payload.get("best_validation_choice_cross_entropy"),
        "invalid_output_rate": invalid_rate,
        "stable": stable,
        "promotable": stable and correct > SMALL_BASELINE_CORRECT,
        "origin": "development_fallback",
    }


def choose_large(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    eligible = [item for item in candidates if item.get("promotable") is True]
    return max(
        eligible,
        key=lambda item: (
            int(item["correct"]),
            -float(item.get("mean_residual_source_teacher_kl") or float("inf")),
        ),
        default=None,
    )


def choose_small(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    eligible = [item for item in candidates if item.get("promotable") is True]
    return max(
        eligible,
        key=lambda item: (
            int(item["correct"]),
            -float(item.get("choice_cross_entropy") or float("inf")),
        ),
        default=None,
    )


def combined_summary(
    *,
    baseline_summary_path: Path,
    baseline_seal_path: Path,
    large_output: Path,
    small_output: Path,
    large_outcome_path: Path,
    small_outcome_path: Path,
) -> dict[str, Any]:
    baseline, seal = verify_baseline_seal(baseline_seal_path)
    if Path(seal["baseline_summary"]["path"]) != baseline_summary_path.resolve():
        raise ValueError("requested baseline summary differs from the sealed summary")
    run_root = Path(str(seal.get("baseline_run_root", "")))
    current_hashes = validate_candidate_hashes(baseline, run_root=run_root)
    if current_hashes != seal.get("candidate_artifacts"):
        raise ValueError("baseline candidate artifacts changed after the fallback seal")

    outcomes = {
        "70b_to_8b": load_object(large_outcome_path),
        "8b_to_1b": load_object(small_outcome_path),
    }
    for lane, outcome in outcomes.items():
        if outcome.get("schema_version") != OUTCOME_SCHEMA or outcome.get("lane") != lane:
            raise ValueError(f"invalid outcome record for {lane}")
        if outcome.get("prospective_final_opened") is not False:
            raise ValueError(f"outcome record reports prospective access for {lane}")

    large_candidates = [dict(item, origin="baseline") for item in baseline["70b_to_8b"]["candidates"]]
    small_candidates = [dict(item, origin="baseline") for item in baseline["8b_to_1b"]["candidates"]]
    large_fallback = large_fallback_candidate(large_output)
    small_fallback = small_fallback_candidate(small_output)
    if large_fallback is not None:
        large_candidates.append(large_fallback)
    if small_fallback is not None:
        small_candidates.append(small_fallback)

    bounded = all(outcome.get("bounded_outcome") is True for outcome in outcomes.values())
    return {
        "schema_version": SUMMARY_SCHEMA,
        "generated_at_utc": utc_now(),
        "selection_only": True,
        "development_rows": {"train": [0, 319], "validation": [320, 383]},
        "prospective_final_opened": False,
        "baseline_seal": {
            "path": str(baseline_seal_path.resolve()),
            "sha256": sha256(baseline_seal_path),
        },
        "70b_to_8b": {
            "baseline_correct": LARGE_BASELINE_CORRECT,
            "minimum_baseline_candidates": 2,
            "registered_candidate_capacity": "unbounded",
            "complete_candidates": len(large_candidates),
            "candidates": large_candidates,
            "winner": choose_large(large_candidates),
            "fallback_outcome": outcomes["70b_to_8b"],
        },
        "8b_to_1b": {
            "baseline_correct": SMALL_BASELINE_CORRECT,
            "minimum_baseline_candidates": 2,
            "registered_candidate_capacity": "unbounded",
            "complete_candidates": len(small_candidates),
            "candidates": small_candidates,
            "winner": choose_small(small_candidates),
            "fallback_outcome": outcomes["8b_to_1b"],
        },
        "fallback_wave_complete": bounded,
    }


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    subparsers = root.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-baseline")
    validate.add_argument("--run-root", type=Path, required=True)
    validate.add_argument("--summary", type=Path, required=True)
    validate.add_argument("--selected-mapper", type=Path, required=True)
    validate.add_argument("--small-mapper", type=Path, required=True)
    validate.add_argument("--teacher-dir", type=Path, required=True)
    validate.add_argument("--data-path", type=Path, required=True)
    validate.add_argument("--seal-output", type=Path, required=True)
    validate.add_argument("--decision-output", type=Path, required=True)

    classify = subparsers.add_parser("classify-outcome")
    classify.add_argument("--lane", choices=tuple(LANE_OUTPUT_NAMES), required=True)
    classify.add_argument("--output-dir", type=Path, required=True)
    classify.add_argument("--exit-code", type=int, required=True)
    classify.add_argument("--output", type=Path, required=True)

    verify = subparsers.add_parser("verify-seal")
    verify.add_argument("--seal", type=Path, required=True)

    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--baseline-summary", type=Path, required=True)
    summarize.add_argument("--baseline-seal", type=Path, required=True)
    summarize.add_argument("--large-output", type=Path, required=True)
    summarize.add_argument("--small-output", type=Path, required=True)
    summarize.add_argument("--large-outcome", type=Path, required=True)
    summarize.add_argument("--small-outcome", type=Path, required=True)
    summarize.add_argument("--output", type=Path, required=True)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "validate-baseline":
            _summary, seal = validate_baseline(
                run_root=args.run_root,
                summary_path=args.summary,
                selected_mapper=args.selected_mapper,
                small_mapper=args.small_mapper,
                teacher_dir=args.teacher_dir,
                data_path=args.data_path,
            )
            atomic_json(args.seal_output, seal)
            atomic_json(
                args.decision_output,
                {
                    "decision": seal["decision"],
                    "stalled_pairs": seal["stalled_pairs"],
                    "baseline_summary_sha256": seal["baseline_summary"]["sha256"],
                },
            )
            print(json.dumps(seal, sort_keys=True))
        elif args.command == "verify-seal":
            _summary, seal = verify_baseline_seal(args.seal)
            print(json.dumps(seal, sort_keys=True))
        elif args.command == "classify-outcome":
            outcome = classify_outcome(
                lane=args.lane, output_dir=args.output_dir, exit_code=args.exit_code
            )
            atomic_json(args.output, outcome)
            print(json.dumps(outcome, sort_keys=True))
            return 0 if outcome["bounded_outcome"] else 1
        else:
            result = combined_summary(
                baseline_summary_path=args.baseline_summary,
                baseline_seal_path=args.baseline_seal,
                large_output=args.large_output,
                small_output=args.small_output,
                large_outcome_path=args.large_outcome,
                small_outcome_path=args.small_outcome,
            )
            atomic_json(args.output, result)
            print(json.dumps(result, sort_keys=True))
            return 0 if result["fallback_wave_complete"] else 1
    except NotReadyError as error:
        print(str(error), file=os.sys.stderr)
        return 75
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(f"fallback control validation failed: {error}", file=os.sys.stderr)
        return 65
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
