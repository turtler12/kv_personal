"""The postprocessor cannot classify stale or unaccepted evaluation evidence."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "coverage_evaluator_test", Path(__file__).with_name("evaluate_extension.py")
)
assert SPEC and SPEC.loader
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)
ORIGINAL_COMPARATOR = Path(__file__).with_name("compare_extension.py")


def put(path: Path, value: object) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return subject.binding(path)


def fixture_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, extended_kl: float = 0.2) -> Path:
    root = tmp_path / "evaluation-v1"
    run = root / "retrieved-evaluation-v1/run-v1"
    run.mkdir(parents=True)
    monkeypatch.setattr(subject, "STUDY", tmp_path)
    monkeypatch.setattr(subject, "ROOT", root)
    monkeypatch.setattr(subject, "COMPARATOR", ORIGINAL_COMPARATOR)
    postprocessor = root / "evaluate_extension.py"
    postprocessor.write_bytes(Path(__file__).with_name("evaluate_extension.py").read_bytes())
    monkeypatch.setattr(subject, "POSTPROCESSOR", postprocessor)
    flags = subject.FLAGS
    cases = [
        {
            "id": f"case-{index}",
            "article_sha256": hashlib.sha256(str(index).encode()).hexdigest(),
            "prefix_bucket": "approximately-256" if index < 32 else "approximately-512",
        }
        for index in range(64)
    ]
    data = put(
        tmp_path / "data-v1/cases-v1.json",
        {"validation_cases": cases, "validation_ids": [case["id"] for case in cases]},
    )
    comparator = subject.binding(ORIGINAL_COMPARATOR)
    config = put(root / "protocol-gh200-v1.json", {"data": data, "comparator": comparator,
                 "postprocessor": subject.binding(postprocessor)})
    measurements = {}
    for label in subject.LABELS:
        values = []
        for case in cases:
            kl = 0.5 if label == "current_endpoint" else extended_kl
            values.append(
                {
                    "case_id": case["id"],
                    "article_sha256": case["article_sha256"],
                    "bucket": case["prefix_bucket"],
                    "parity": {"passed": True},
                    "arms": {
                        "mapped_correct_source": {"kl": kl, "nll_delta": 0.1},
                        **{
                            arm: {"kl": 0.9, "nll_delta": 0.3}
                            for arm in (
                                "physical_source_zero",
                                "within_bucket_wrong_source",
                                "seeded_untrained",
                            )
                        },
                    },
                    **flags,
                }
            )
        path = run / f"evaluation/{label}-measurements.jsonl"
        path.parent.mkdir(exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in values))
        measurements[label] = subject.binding(path)
    result = put(
        run / "result.json",
        {
            "schema": "qwen-granite-coverage-extension-evaluation-result/v1",
            "config_sha256": config["sha256"],
            "evaluation_rows": 128,
            "training_performed": False,
            "dev_evaluation_performed": True,
            "evaluations": {
                label: {"measurements": item} for label, item in measurements.items()
            },
            **flags,
        },
    )
    physical = put(
        root / "evaluation-physical-closure-v1.json",
        {
            "schema": "qwen-granite-coverage-extension-evaluation-physical-closure/v1",
            "verdict": "PASS_COVERAGE_EXTENSION_EVALUATION_PHYSICAL_CLOSURE",
            "config": config,
            "result": result,
            "prehash_metadata_validated": True,
            "new_native_reference_files_rehashed": 64,
            "source_files_statted": 64,
            "checkpoint_files_statted": 3,
            "historical_source_files_rehashed": 0,
            "historical_checkpoint_files_rehashed": 0,
            "strict_zero_cleanup": True,
            "files": {
                f"run-v1/evaluation/{label}-measurements.jsonl": item
                for label, item in measurements.items()
            },
            **flags,
        },
    )
    put(
        root / "evaluation-independent-acceptance-v1.json",
        {
            "schema": "qwen-granite-coverage-extension-evaluation-independent-acceptance/v1",
            "verdict": "ACCEPT_VALID_COVERAGE_EXTENSION_EVALUATION_PHASE",
            "approved": True,
            "config_sha256": config["sha256"],
            "result": result,
            "physical_closure": physical,
            **flags,
        },
    )
    return root


def test_accepted_gain_uses_current_as_baseline_and_does_not_qualify(tmp_path, monkeypatch):
    fixture_tree(tmp_path, monkeypatch)
    result = subject.evaluate()
    assert result["classification"] == "QWEN_GRANITE_COVERAGE_EXTENSION_SUPPORTED"
    assert result["baseline"] == "current_endpoint"
    assert result["candidate"] == "extended_endpoint"
    assert all(result[key] is False for key in subject.FLAGS)


@pytest.mark.parametrize("target", ["acceptance", "result", "physical", "measurement", "data"])
def test_changed_or_missing_accepted_bytes_are_rejected(tmp_path, monkeypatch, target):
    root = fixture_tree(tmp_path, monkeypatch)
    paths = {
        "acceptance": root / "evaluation-independent-acceptance-v1.json",
        "result": root / "retrieved-evaluation-v1/run-v1/result.json",
        "physical": root / "evaluation-physical-closure-v1.json",
        "measurement": root / "retrieved-evaluation-v1/run-v1/evaluation/extended_endpoint-measurements.jsonl",
        "data": tmp_path / "data-v1/cases-v1.json",
    }
    if target == "acceptance":
        paths[target].unlink()
    else:
        with paths[target].open("a") as stream:
            stream.write("\n")
    with pytest.raises(ValueError):
        subject.evaluate()


def test_initialized_start_label_or_failed_native_parity_has_no_verdict(tmp_path, monkeypatch):
    root = fixture_tree(tmp_path, monkeypatch)
    result_path = root / "retrieved-evaluation-v1/run-v1/result.json"
    result = json.loads(result_path.read_text())
    result["evaluations"]["initialized_start"] = result["evaluations"].pop("current_endpoint")
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="independently accepted"):
        subject.evaluate()


@pytest.mark.parametrize("mode", ["mutated", "symlink"])
def test_postprocessor_must_match_frozen_regular_bytes_before_outcomes(tmp_path, monkeypatch, mode):
    root = fixture_tree(tmp_path, monkeypatch)
    path = root / "evaluate_extension.py"
    if mode == "mutated":
        with path.open("a") as stream:
            stream.write("\n# changed after review\n")
    else:
        target = root / "unbound.py"
        path.rename(target)
        path.symlink_to(target)
    # An absent result proves rejection precedes outcome ingestion.
    (root / "retrieved-evaluation-v1/run-v1/result.json").unlink()
    with pytest.raises(ValueError, match="postprocessor|regular nonsymlink"):
        subject.evaluate()
