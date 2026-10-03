from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
CANDIDATE = STUDY / "candidate-v5"
RUN = CANDIDATE / "retrieved-v1/gh200/run-v1"
PROTOCOL = CANDIDATE / "protocol-gh200-v1.json"
PROTOCOL_SHA = "adf0484f353ac58df81514fdb5795be4687ec49765ae906397f1a61ce42b554b"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cmp = _load(HERE / "compare_receiver_v2.py", "supervised_receiver_postprocess_v2")
frozen = _load(
    CANDIDATE / "upload-v1/compare_receiver.py", "frozen_supervised_receiver_comparator"
)


def _first_training_evidence():
    payload = json.loads((CANDIDATE / "upload-v1/cases-v1.json").read_text())
    row = json.loads(
        (RUN / "recipient/training/supervised_reduced_rank/updates.jsonl")
        .read_text()
        .splitlines()[0]
    )
    cases = {case["id"]: case for case in payload["cases"]}
    rendered = cases[row["case_id"]]["render_checks"]["phi3"]
    return row, rendered


def test_actual_completed_run_replays_with_unchanged_gates() -> None:
    with pytest.raises(frozen.ReceiverComparisonError, match="TRAIN arithmetic"):
        frozen.compare(RUN, PROTOCOL, PROTOCOL_SHA)

    result = cmp.compare(RUN, PROTOCOL, PROTOCOL_SHA)
    decision = result["decision"]
    assert decision["classification"] == (
        "SUPERVISED_INITIALIZATION_RECEIVER_RELATIVE_IMPROVEMENT_NOT_SUPPORTED"
    )
    assert decision["buckets"]["approximately-256"]["mean_kl_gain"] == pytest.approx(
        -0.02079728478565812
    )
    assert decision["buckets"]["approximately-512"]["mean_kl_gain"] == pytest.approx(
        0.01416811440140009
    )
    assert all(result[key] is False for key in cmp.FLAGS)


def test_actual_proofs_bind_flat_targets_and_nested_proof_digest() -> None:
    row, rendered = _first_training_evidence()
    teacher = row["teacher_full_prefix_proof"]
    mapped = row["mapped_suffix_only_proof"]
    assert cmp._valid_training_proof(teacher, rendered, execution_kind="native_full")
    assert cmp._valid_training_proof(mapped, rendered, execution_kind="cached_suffix")
    assert teacher["target_ids_sha256"] != rendered["target_ids"]["sha256"]

    bad = copy.deepcopy(teacher)
    bad["target_ids"][0] += 1
    assert not cmp._valid_training_proof(bad, rendered, execution_kind="native_full")
    bad = copy.deepcopy(mapped)
    bad["target_ids_sha256"] = "0" * 64
    assert not cmp._valid_training_proof(bad, rendered, execution_kind="cached_suffix")


def test_relocated_measurement_binding_requires_exact_content() -> None:
    recipient = json.loads((RUN / "recipient/result.json").read_text())
    expected = {}
    for label in cmp.CANDIDATES:
        local = RUN / f"recipient/evaluation/{label}/measurements.jsonl"
        expected[label] = {
            "rows": 64,
            "checkpoint": recipient["results"][label]["checkpoint"],
            "measurements": cmp.binding(local),
            **cmp.FLAGS,
        }
    assert cmp._terminal_evaluation_matches(recipient["results"], expected)
    assert (
        recipient["results"][cmp.REFERENCE]["measurements"]["path"]
        != expected[cmp.REFERENCE]["measurements"]["path"]
    )

    hostile = copy.deepcopy(recipient["results"])
    hostile[cmp.REFERENCE]["measurements"]["sha256"] = "f" * 64
    assert not cmp._terminal_evaluation_matches(hostile, expected)

