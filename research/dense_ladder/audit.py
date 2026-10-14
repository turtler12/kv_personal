"""Strict scientific audit for completed dense-ladder evaluation JSONL files."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import re
from typing import Any


SCHEMA = "dense-ladder-audit.v1"
TASKS = ("arc_challenge", "mmlu_redux", "medqa", "openbookqa")
ROWS_PER_TASK = 32
WRONG_CACHE_SCORE_TOLERANCE = 1e-6
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, Mapping):
            raise ValueError(f"{path}:{line_number}: row must be an object")
        row = dict(value)
        row["__line__"] = line_number
        rows.append(row)
    return rows


def _merged(row: Mapping[str, Any]) -> dict[str, Any]:
    result = {key: value for key, value in row.items() if key != "__line__"}
    provenance = result.pop("provenance", None)
    if not isinstance(provenance, Mapping):
        return result
    for key, value in provenance.items():
        if key in result and result[key] != value:
            result[f"__conflict__{key}"] = (result[key], value)
        else:
            result.setdefault(key, value)
    return result


def _issue(
    issues: list[dict[str, Any]], code: str, path: Path, row: Mapping[str, Any] | None,
    detail: str,
) -> None:
    value: dict[str, Any] = {"code": code, "file": path.name, "detail": detail}
    if row is not None:
        value["line"] = row.get("__line__")
        value["id"] = row.get("id")
        value["mode"] = row.get("mode")
    issues.append(value)


def _file_identity(path: Path) -> tuple[str, str | None, str]:
    stem = path.name.removesuffix(".jsonl")
    if stem.endswith("-baselines"):
        target = stem.removesuffix("-baselines")
        return "baseline", None, target
    if "-to-" not in stem:
        return "unknown", None, stem
    source, target = stem.split("-to-", 1)
    return "edge", source, target


def _sample_rows(path: Path | None) -> dict[str, dict[str, Any]] | None:
    if path is None:
        return None
    rows = _read_jsonl(path)
    result = {str(row["id"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("sample evaluation JSONL contains duplicate IDs")
    return result


def audit_evaluation(
    evaluation_dir: str | Path,
    manifest_path: str | Path,
    planned_edges_path: str | Path,
    *,
    sample_path: str | Path | None = None,
    require_full: bool = False,
) -> dict[str, Any]:
    evaluation = Path(evaluation_dir)
    manifest_file = Path(manifest_path)
    planned_file = Path(planned_edges_path)
    manifest = _read_json(manifest_file)
    planned = _read_json(planned_file)
    if not isinstance(manifest, Mapping) or not isinstance(manifest.get("nodes"), Mapping):
        raise ValueError("campaign manifest requires a nodes object")
    if not isinstance(planned, Sequence) or isinstance(planned, (str, bytes)):
        raise ValueError("planned edges must be a JSON array")
    nodes = manifest["nodes"]
    expected_edges = {
        (str(edge["source_node"]), str(edge["target_node"])) for edge in planned
    }
    expected_baselines = set(nodes)
    sample = _sample_rows(Path(sample_path) if sample_path is not None else None)
    paths = sorted(
        path
        for path in evaluation.glob("*.jsonl")
        if not path.name.endswith(".pending.jsonl")
    )
    issues: list[dict[str, Any]] = []
    counters: Counter[str] = Counter()
    completed_edges: set[tuple[str, str]] = set()
    completed_baselines: set[str] = set()
    global_ids: set[str] | None = set(sample) if sample is not None else None
    checkpoint_by_training_pair: dict[tuple[str, str], str] = {}

    for path in paths:
        kind, file_source, file_target = _file_identity(path)
        rows = _read_jsonl(path)
        counters["files"] += 1
        counters["rows"] += len(rows)
        if kind == "unknown":
            _issue(issues, "unexpected-file", path, None, "filename is not an edge or baseline")
            continue
        if kind == "edge":
            assert file_source is not None
            completed_edges.add((file_source, file_target))
            if (file_source, file_target) not in expected_edges:
                _issue(issues, "unplanned-edge", path, None, f"{file_source}->{file_target}")
            expected_modes = {"mapped_unaware", "wrong_cache"}
        else:
            completed_baselines.add(file_target)
            if file_target not in expected_baselines:
                _issue(issues, "unexpected-baseline", path, None, file_target)
            expected_modes = {"native", "no_source"}

        ids_by_mode: dict[str, set[str]] = defaultdict(set)
        task_ids_by_mode: dict[tuple[str, str], set[str]] = defaultdict(set)
        wrong_pairs_by_task: dict[str, list[tuple[str, str]]] = defaultdict(list)
        mapped_scores_by_id: dict[str, Mapping[str, Any]] = {}
        wrong_replay_rows: list[Mapping[str, Any]] = []
        no_source_signatures: dict[str, set[str]] = defaultdict(set)
        file_metadata: dict[str, set[str]] = defaultdict(set)

        for row in rows:
            counters[f"mode:{row.get('mode')}"] += 1
            merged = _merged(row)
            for key in merged:
                if key.startswith("__conflict__"):
                    _issue(issues, "provenance-conflict", path, row, key.removeprefix("__conflict__"))
            identifier = str(row.get("id", ""))
            task = str(row.get("task", ""))
            mode = str(row.get("mode", ""))
            ids_by_mode[mode].add(identifier)
            task_ids_by_mode[(mode, task)].add(identifier)
            if task not in TASKS:
                _issue(issues, "unexpected-task", path, row, task)
            if mode not in expected_modes:
                _issue(issues, "unexpected-mode", path, row, mode)
            if row.get("valid") is not True:
                _issue(issues, "invalid-answer", path, row, "valid must be true")

            scores = row.get("candidate_logprobs")
            if not isinstance(scores, Mapping) or not scores:
                _issue(issues, "missing-scores", path, row, "candidate_logprobs must be non-empty")
                scores = {}
            finite_scores: dict[str, float] = {}
            for label, raw_score in scores.items():
                counters["candidate_scores"] += 1
                if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
                    _issue(issues, "non-numeric-score", path, row, str(label))
                elif not math.isfinite(float(raw_score)):
                    _issue(issues, "non-finite-score", path, row, f"{label}={raw_score!r}")
                else:
                    finite_scores[str(label)] = float(raw_score)
            if mode == "mapped_unaware" and isinstance(scores, Mapping):
                mapped_scores_by_id[identifier] = scores
            elif mode == "wrong_cache":
                wrong_replay_rows.append(row)
            prediction = str(row.get("prediction", ""))
            if finite_scores and len(finite_scores) == len(scores):
                labels = sorted(finite_scores)
                expected_prediction = max(labels, key=lambda label: finite_scores[label])
                if prediction != expected_prediction:
                    _issue(
                        issues, "prediction-not-argmax", path, row,
                        f"expected deterministic argmax {expected_prediction!r}",
                    )
            gold = str(row.get("gold", ""))
            expected_correct = prediction == gold
            if row.get("correct") is not expected_correct:
                _issue(
                    issues, "incorrect-correct-flag", path, row,
                    f"prediction={prediction!r}, gold={gold!r}",
                )

            candidate_ids = row.get("candidate_token_ids")
            if not isinstance(candidate_ids, Mapping) or set(candidate_ids) != set(scores):
                _issue(issues, "candidate-id-mismatch", path, row, "token IDs and score labels differ")
            if sample is not None:
                truth = sample.get(identifier)
                if truth is None:
                    _issue(issues, "id-not-in-sample", path, row, identifier)
                else:
                    if task != str(truth.get("task")):
                        _issue(issues, "sample-task-mismatch", path, row, task)
                    if gold != str(truth.get("gold_answer", "")).strip().upper():
                        _issue(issues, "sample-gold-mismatch", path, row, gold)

            actual_source = str(merged.get("source_node", ""))
            actual_target = str(row.get("target_node", ""))
            if actual_target != file_target:
                _issue(issues, "target-node-mismatch", path, row, actual_target)
            if kind == "edge" and actual_source != file_source:
                _issue(issues, "source-node-mismatch", path, row, actual_source)
            target_record = nodes.get(actual_target)
            source_record = nodes.get(actual_source)
            if not isinstance(target_record, Mapping):
                _issue(issues, "unknown-target-node", path, row, actual_target)
            elif merged.get("target_model_revision") != target_record.get("revision"):
                _issue(issues, "target-revision-mismatch", path, row, actual_target)
            if kind == "edge":
                if not isinstance(source_record, Mapping):
                    _issue(issues, "unknown-source-node", path, row, actual_source)
                elif merged.get("source_model_revision") != source_record.get("revision"):
                    _issue(issues, "source-revision-mismatch", path, row, actual_source)

            checkpoint = str(merged.get("checkpoint_sha", ""))
            train_pair = (
                str(merged.get("adapter_train_source", "")),
                str(merged.get("adapter_train_target", "")),
            )
            if not _SHA256.fullmatch(checkpoint):
                _issue(issues, "invalid-checkpoint-sha", path, row, checkpoint)
            previous_checkpoint = checkpoint_by_training_pair.setdefault(train_pair, checkpoint)
            if previous_checkpoint != checkpoint:
                _issue(issues, "checkpoint-sha-inconsistent", path, row, str(train_pair))
            for field in (
                "sample_manifest_sha", "prompt_protocol", "metric_protocol", "study_type",
                "phase1_steps", "phase2_steps", "source_model_revision",
                "target_model_revision", "checkpoint_sha", "adapter_train_source",
                "adapter_train_target",
            ):
                file_metadata[field].add(json.dumps(merged.get(field), sort_keys=True))

            source_id = row.get("source_id")
            wrong_source_id = row.get("wrong_source_id")
            if mode in {"native", "mapped_unaware"} and source_id != identifier:
                _issue(issues, "self-source-mismatch", path, row, repr(source_id))
            if mode == "no_source" and source_id is not None:
                _issue(issues, "no-source-has-source", path, row, repr(source_id))
            if mode == "wrong_cache":
                if wrong_source_id != source_id:
                    _issue(issues, "wrong-source-fields-disagree", path, row, repr(source_id))
                if not isinstance(wrong_source_id, str) or wrong_source_id == identifier:
                    _issue(issues, "wrong-source-self", path, row, repr(wrong_source_id))
                else:
                    wrong_pairs_by_task[task].append((identifier, wrong_source_id))
            if mode == "no_source":
                signature = json.dumps(
                    {
                        "prediction": prediction,
                        "scores": scores,
                        "candidate_token_ids": candidate_ids,
                    },
                    sort_keys=True,
                    allow_nan=False,
                ) if all(math.isfinite(float(value)) for value in scores.values()
                         if isinstance(value, (int, float)) and not isinstance(value, bool)) else "invalid"
                no_source_signatures[task].add(signature)

        if set(ids_by_mode) != expected_modes:
            _issue(issues, "arm-set-mismatch", path, None, repr(sorted(ids_by_mode)))
        mode_id_sets = list(ids_by_mode.values())
        if mode_id_sets and any(ids != mode_id_sets[0] for ids in mode_id_sets[1:]):
            _issue(issues, "arm-id-set-mismatch", path, None, "arms do not contain identical IDs")
        file_ids = set().union(*mode_id_sets) if mode_id_sets else set()
        if global_ids is None:
            global_ids = file_ids
        elif file_ids != global_ids:
            _issue(issues, "global-id-set-mismatch", path, None, "file differs from shared sample IDs")
        for mode in expected_modes:
            for task in TASKS:
                count = len(task_ids_by_mode[(mode, task)])
                if count != ROWS_PER_TASK:
                    _issue(
                        issues, "task-coverage-mismatch", path, None,
                        f"{mode}/{task}: expected {ROWS_PER_TASK}, got {count}",
                    )
        for field, values in file_metadata.items():
            if len(values) != 1:
                _issue(issues, "file-metadata-inconsistent", path, None, field)
        for task, signatures in no_source_signatures.items():
            if len(signatures) != 1:
                _issue(issues, "no-source-not-identical", path, None, task)
        if kind == "edge":
            task_by_id = {
                identifier: task
                for (_, task), identifiers in task_ids_by_mode.items()
                for identifier in identifiers
            }
            for task in TASKS:
                pairs = wrong_pairs_by_task[task]
                destinations = [destination for _, destination in pairs]
                if len(set(destinations)) != len(destinations):
                    _issue(issues, "wrong-source-not-derangement", path, None, task)
                for _, destination in pairs:
                    if destination not in file_ids:
                        _issue(issues, "wrong-source-missing", path, None, destination)
                    elif task_by_id.get(destination) != task:
                        _issue(issues, "wrong-source-cross-task", path, None, destination)
            for wrong_row in wrong_replay_rows:
                donor_id = wrong_row.get("wrong_source_id")
                donor_scores = mapped_scores_by_id.get(str(donor_id))
                wrong_scores = wrong_row.get("candidate_logprobs")
                if donor_scores is None:
                    _issue(
                        issues, "wrong-cache-replay-source-missing", path, wrong_row,
                        f"no mapped_unaware row for donor {donor_id!r}",
                    )
                    continue
                if not isinstance(wrong_scores, Mapping) or set(wrong_scores) != set(donor_scores):
                    _issue(
                        issues, "wrong-cache-replay-label-mismatch", path, wrong_row,
                        "wrong-cache and donor candidate labels differ",
                    )
                    continue
                replay_valid = True
                for label in sorted(donor_scores):
                    donor_score = donor_scores[label]
                    wrong_score = wrong_scores[label]
                    if (
                        isinstance(donor_score, bool)
                        or isinstance(wrong_score, bool)
                        or not isinstance(donor_score, (int, float))
                        or not isinstance(wrong_score, (int, float))
                        or not math.isfinite(float(donor_score))
                        or not math.isfinite(float(wrong_score))
                        or abs(float(donor_score) - float(wrong_score))
                        > WRONG_CACHE_SCORE_TOLERANCE
                    ):
                        replay_valid = False
                        _issue(
                            issues, "wrong-cache-replay-score-mismatch", path, wrong_row,
                            (
                                f"donor={donor_id!r}, label={label!r}, "
                                f"wrong={wrong_score!r}, mapped={donor_score!r}, "
                                f"tolerance={WRONG_CACHE_SCORE_TOLERANCE}"
                            ),
                        )
                if replay_valid:
                    counters["wrong_cache_replays_checked"] += 1

    missing_edges = sorted(expected_edges - completed_edges)
    missing_baselines = sorted(expected_baselines - completed_baselines)
    unexpected_edges = sorted(completed_edges - expected_edges)
    complete = not missing_edges and not missing_baselines and not unexpected_edges
    if require_full and not complete:
        issues.append(
            {
                "code": "incomplete-final-coverage",
                "file": None,
                "detail": (
                    f"edges {len(completed_edges & expected_edges)}/{len(expected_edges)}, "
                    f"baselines {len(completed_baselines & expected_baselines)}/{len(expected_baselines)}"
                ),
            }
        )
    return {
        "schema": SCHEMA,
        "passed": not issues,
        "require_full": require_full,
        "complete": complete,
        "coverage": {
            "edges_completed": len(completed_edges & expected_edges),
            "edges_expected": len(expected_edges),
            "baselines_completed": len(completed_baselines & expected_baselines),
            "baselines_expected": len(expected_baselines),
            "missing_edges": [f"{source}->{target}" for source, target in missing_edges],
            "missing_baselines": missing_baselines,
            "unexpected_edges": [f"{source}->{target}" for source, target in unexpected_edges],
        },
        "counters": dict(sorted(counters.items())),
        "issues": issues,
        "inputs": {
            "evaluation_dir": str(evaluation),
            "manifest": str(manifest_file),
            "planned_edges": str(planned_file),
            "sample": str(sample_path) if sample_path is not None else None,
            "pending_files_excluded": sorted(
                path.name for path in evaluation.glob("*.pending.jsonl")
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--planned-edges", type=Path)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-full", action="store_true")
    args = parser.parse_args()
    evidence = args.evaluation.parent / "evidence"
    report = audit_evaluation(
        args.evaluation,
        args.manifest or evidence / "manifest.json",
        args.planned_edges or evidence / "planned-edges.json",
        sample_path=args.sample,
        require_full=args.require_full,
    )
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(args.output)
    print(text, end="")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
