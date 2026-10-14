from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dense_ladder.audit import audit_evaluation


TASKS = ("arc_challenge", "mmlu_redux", "medqa", "openbookqa")
SOURCE_REVISION = "a" * 40
TARGET_REVISION = "b" * 40
CHECKPOINT = "c" * 64


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _row(identifier: str, task: str, mode: str, *, target: str = "H1.7") -> dict[str, Any]:
    wrong = mode == "wrong_cache"
    return {
        "schema_version": "dense-ladder-eval.v1",
        "id": identifier,
        "task": task,
        "target_node": target,
        "mode": mode,
        "regime": mode if mode in {"native", "no_source", "wrong_cache"} else "trained_pair",
        "gold": "A",
        "prediction": "A",
        "correct": True,
        "valid": True,
        "candidate_logprobs": {"A": -1.0, "B": -2.0},
        "candidate_token_ids": {"A": [1], "B": [2]},
        "source_id": None if mode == "no_source" else identifier,
        "wrong_source_id": identifier if wrong else None,
        "provenance": {
            "source_node": "H0.6" if mode not in {"native", "no_source"} else target,
            "source_model_revision": SOURCE_REVISION,
            "target_model_revision": TARGET_REVISION,
            "adapter_train_source": "H0.6",
            "adapter_train_target": "H1.7",
            "checkpoint_sha": CHECKPOINT,
            "sample_manifest_sha": "d" * 64,
            "prompt_protocol": "prompt-v1",
            "metric_protocol": "metric-v1",
            "study_type": "pilot",
            "phase1_steps": 256,
            "phase2_steps": 32,
        },
    }


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    manifest = tmp_path / "manifest.json"
    planned = tmp_path / "planned.json"
    sample = tmp_path / "sample.jsonl"
    _write_json(
        manifest,
        {
            "nodes": {
                "H0.6": {"revision": SOURCE_REVISION},
                "H1.7": {"revision": TARGET_REVISION},
            }
        },
    )
    _write_json(
        planned,
        [{"source_node": "H0.6", "target_node": "H1.7", "regime": "trained_pair"}],
    )
    sample_rows: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] = []
    edge_rows: list[dict[str, Any]] = []
    for task in TASKS:
        identifiers = [f"{task}:{index:02d}" for index in range(32)]
        for index, identifier in enumerate(identifiers):
            sample_rows.append({"id": identifier, "task": task, "gold_answer": "A"})
            baseline_rows.extend(
                [_row(identifier, task, "native"), _row(identifier, task, "no_source")]
            )
            mapped = _row(identifier, task, "mapped_unaware")
            wrong = _row(identifier, task, "wrong_cache")
            wrong_id = identifiers[(index + 1) % len(identifiers)]
            wrong["source_id"] = wrong_id
            wrong["wrong_source_id"] = wrong_id
            edge_rows.extend([mapped, wrong])
    _write_jsonl(sample, sample_rows)
    _write_jsonl(evaluation / "H1.7-baselines.jsonl", baseline_rows)
    _write_jsonl(evaluation / "H0.6-to-H1.7.jsonl", edge_rows)
    _write_jsonl(evaluation / "ignored.pending.jsonl", [{"not": "complete"}])
    return evaluation, manifest, planned, sample


def test_clean_partial_audit_reports_coverage_and_excludes_pending(tmp_path: Path) -> None:
    evaluation, manifest, planned, sample = _fixture(tmp_path)
    report = audit_evaluation(evaluation, manifest, planned, sample_path=sample)
    assert report["passed"] is True
    assert report["complete"] is False
    assert report["coverage"] == {
        "edges_completed": 1,
        "edges_expected": 1,
        "baselines_completed": 1,
        "baselines_expected": 2,
        "missing_edges": [],
        "missing_baselines": ["H0.6"],
        "unexpected_edges": [],
    }
    assert report["counters"]["rows"] == 512
    assert report["counters"]["wrong_cache_replays_checked"] == 128
    assert report["inputs"]["pending_files_excluded"] == ["ignored.pending.jsonl"]


def test_require_full_turns_partial_coverage_into_failure(tmp_path: Path) -> None:
    evaluation, manifest, planned, sample = _fixture(tmp_path)
    report = audit_evaluation(
        evaluation, manifest, planned, sample_path=sample, require_full=True
    )
    assert report["passed"] is False
    assert {issue["code"] for issue in report["issues"]} == {
        "incomplete-final-coverage"
    }


def test_audit_rejects_nonfinite_tie_flag_wrong_source_and_revision(
    tmp_path: Path,
) -> None:
    evaluation, manifest, planned, sample = _fixture(tmp_path)
    path = evaluation / "H0.6-to-H1.7.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["candidate_logprobs"]["A"] = float("nan")
    rows[1]["candidate_logprobs"] = {"A": -1.0, "B": -1.0}
    rows[1]["prediction"] = "B"
    rows[1]["correct"] = True
    rows[1]["source_id"] = rows[1]["id"]
    rows[1]["wrong_source_id"] = rows[1]["id"]
    rows[2]["provenance"]["target_model_revision"] = "wrong"
    _write_jsonl(path, rows)
    report = audit_evaluation(evaluation, manifest, planned, sample_path=sample)
    codes = {issue["code"] for issue in report["issues"]}
    assert {
        "non-finite-score",
        "prediction-not-argmax",
        "incorrect-correct-flag",
        "wrong-source-self",
        "target-revision-mismatch",
        "file-metadata-inconsistent",
    } <= codes
    assert report["passed"] is False


def test_no_source_must_be_identical_within_task(tmp_path: Path) -> None:
    evaluation, manifest, planned, sample = _fixture(tmp_path)
    path = evaluation / "H1.7-baselines.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    no_source = next(row for row in rows if row["mode"] == "no_source")
    no_source["candidate_logprobs"] = {"A": -0.5, "B": -2.0}
    _write_jsonl(path, rows)
    report = audit_evaluation(evaluation, manifest, planned, sample_path=sample)
    assert "no-source-not-identical" in {issue["code"] for issue in report["issues"]}


def test_wrong_cache_scores_must_replay_donor_mapped_scores(tmp_path: Path) -> None:
    evaluation, manifest, planned, sample = _fixture(tmp_path)
    path = evaluation / "H0.6-to-H1.7.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    wrong = next(row for row in rows if row["mode"] == "wrong_cache")
    wrong["candidate_logprobs"]["A"] += 0.01
    _write_jsonl(path, rows)
    report = audit_evaluation(evaluation, manifest, planned, sample_path=sample)
    mismatches = [
        issue for issue in report["issues"]
        if issue["code"] == "wrong-cache-replay-score-mismatch"
    ]
    assert len(mismatches) == 1
    assert "tolerance=1e-06" in mismatches[0]["detail"]
    assert report["counters"]["wrong_cache_replays_checked"] == 127
