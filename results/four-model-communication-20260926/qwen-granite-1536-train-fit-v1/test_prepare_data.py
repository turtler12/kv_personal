from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
MODULE_PATH = ROOT / "prepare_data.py"
SPEC = importlib.util.spec_from_file_location("qwen_train_fit_prepare", MODULE_PATH)
assert SPEC and SPEC.loader
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)

COVERAGE = REPO / "results/four-model-communication-20260926/qwen-granite-coverage-960-v1"
DATA = COVERAGE / "data-v1/cases-v1.json"
SOURCE_MANIFEST = (
    COVERAGE
    / "capture-v1/retrieved-capture-v1/run-v1/source/combined-manifest.json"
)
PHYSICAL = COVERAGE / "capture-v1/capture-physical-closure-v1.json"
ACCEPTANCE = COVERAGE / "capture-v1/capture-independent-acceptance-v1.json"
INPUTS = ROOT / "prospective-inputs-v1.json"
PLAN_REVIEW = ROOT / "prospective-plan-review-v1.json"
FLAGS = subject.FLAGS


@pytest.fixture(scope="module")
def actual() -> dict[str, object]:
    return {
        "data": json.loads(DATA.read_text()),
        "manifest": json.loads(SOURCE_MANIFEST.read_text()),
        "physical": json.loads(PHYSICAL.read_text()),
        "acceptance": json.loads(ACCEPTANCE.read_text()),
    }


def binding(path: Path) -> dict[str, object]:
    return subject._read_regular(path, parse_json=False)[1]


def write_review(path: Path) -> None:
    value = {
        "schema": "qwen-granite-1536-train-fit-data-preparer-review/v1",
        "verdict": "APPROVE_TRAIN_ONLY_DATA_PREPARER",
        "approved": True,
        "preparer": binding(MODULE_PATH),
        "tests": binding(Path(__file__)),
        "plan": binding(ROOT / "PLAN.md"),
        "prospective_inputs": binding(INPUTS),
        "prospective_plan_review": binding(PLAN_REVIEW),
        **FLAGS,
    }
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")))


def test_selects_exact_outcome_blind_eight_by_eight(actual: dict[str, object]) -> None:
    data = actual["data"]
    assert isinstance(data, dict)
    selection = subject.select_cases(
        {
            "schema": data["schema"],
            "training_ids": data["training_ids"],
            "training_cases": data["training_cases"],
            "training_order": data["training_order"],
            "training_order_sha256": data["training_order_sha256"],
        }
    )
    assert selection["case_count"] == 64
    assert len(selection["cases"]) == 64
    assert selection["dev_or_validation_rows_accessed"] is False
    assert selection["loss_or_metric_outcomes_read"] is False
    counts: dict[tuple[str, str], int] = {}
    for row in selection["records"]:
        key = (row["prefix_bucket"], row["granite_prefix_quantile_stratum"])
        counts[key] = counts.get(key, 0) + 1
        assert 1 <= row["original_training_step"] <= 960
        assert row["case_id"] != row["wrong_source_case_id"]
        assert row["article_sha256"] != row["wrong_source_article_sha256"]
    assert set(counts.values()) == {8}
    assert len(counts) == 8
    assert selection == subject.select_cases(data)


def test_selection_rejects_dev_or_coherently_reordered_train(actual: dict[str, object]) -> None:
    data = copy.deepcopy(actual["data"])
    assert isinstance(data, dict)
    data["training_cases"][0]["study_split"] = "candidate_validation"
    with pytest.raises(subject.PrepareError, match="TRAIN case contract"):
        subject.select_cases(data)

    data = copy.deepcopy(actual["data"])
    assert isinstance(data, dict) and isinstance(data["training_order"], list)
    data["training_order"][0]["case_id"] = data["training_order"][1]["case_id"]
    with pytest.raises(subject.PrepareError, match="order digest"):
        subject.select_cases(data)

    data = copy.deepcopy(actual["data"])
    assert isinstance(data, dict)
    data["training_cases"][1]["article_sha256"] = data["training_cases"][0]["article_sha256"]
    with pytest.raises(subject.PrepareError, match="article identities are not unique"):
        subject.select_cases(data)


def test_operative_manifest_is_exact_accepted_stat_only_subset(
    actual: dict[str, object],
) -> None:
    data = actual["data"]
    manifest = actual["manifest"]
    physical = copy.deepcopy(actual["physical"])
    acceptance = copy.deepcopy(actual["acceptance"])
    assert isinstance(data, dict) and isinstance(manifest, dict)
    assert isinstance(physical, dict) and isinstance(acceptance, dict)
    selection = subject.select_cases(data)
    physical["_binding"] = binding(PHYSICAL)
    acceptance["_binding"] = binding(ACCEPTANCE)
    operative = subject.build_operative_manifest(
        selection, manifest, physical, acceptance, binding(SOURCE_MANIFEST)
    )
    assert operative["cases"] == operative["training_cases"] == 64
    assert operative["dev_cases"] == 0
    assert operative["source_tensor_values_read"] is False
    assert operative["historical_source_files_rehashed"] == 0
    assert [row["case_id"] for row in operative["records"]] == selection["selected_ids"]
    assert all(row["study_split"] == "training" for row in operative["records"])

    broken = copy.deepcopy(physical)
    selected = operative["records"][0]["file"]
    broken["new_tensor_bindings"] = [
        row for row in broken["new_tensor_bindings"]
        if (row["bytes"], row["sha256"]) != (selected["bytes"], selected["sha256"])
    ]
    broken["new_tensor_files_rehashed"] = len(broken["new_tensor_bindings"])
    with pytest.raises(subject.PrepareError, match="physical closure"):
        subject.build_operative_manifest(
            selection, manifest, broken, acceptance, binding(SOURCE_MANIFEST)
        )


def test_actual_metadata_prepare_publishes_only_three_metadata_files(
    tmp_path: Path,
) -> None:
    review = tmp_path / "data-preparer-review-v1.json"
    write_review(review)
    output = tmp_path / "data-freeze-v1"
    selection, operative, dependencies = subject.prepare(
        prospective_inputs=INPUTS,
        prospective_review=PLAN_REVIEW,
        preparer_review=review,
        tests=Path(__file__),
        source_manifest=SOURCE_MANIFEST,
        output=output,
    )
    assert sorted(path.name for path in output.iterdir()) == [
        "dependency-bindings-v1.json",
        "operative-source-manifest-v1.json",
        "selection-v1.json",
    ]
    assert selection["case_count"] == operative["cases"] == 64
    assert dependencies["selection_performed_before_any_outcome_or_tensor_value_read"] is True
    assert dependencies["dev_rows_read_for_selection"] is False
    assert dependencies["source_tensor_values_read"] is False
    assert all(value is False for value in (dependencies[key] for key in FLAGS))
    with pytest.raises(subject.PrepareError, match="output exists"):
        subject.prepare(
            prospective_inputs=INPUTS,
            prospective_review=PLAN_REVIEW,
            preparer_review=review,
            tests=Path(__file__),
            source_manifest=SOURCE_MANIFEST,
            output=output,
        )


def test_review_and_bound_source_manifest_are_mandatory(tmp_path: Path) -> None:
    review = tmp_path / "review.json"
    write_review(review)
    value = json.loads(review.read_text())
    value["approved"] = False
    review.write_text(json.dumps(value))
    with pytest.raises(subject.PrepareError, match="not approved"):
        subject.prepare(
            prospective_inputs=INPUTS,
            prospective_review=PLAN_REVIEW,
            preparer_review=review,
            tests=Path(__file__),
            source_manifest=SOURCE_MANIFEST,
            output=tmp_path / "out",
        )

    review = tmp_path / "review-good.json"
    write_review(review)
    fake_manifest = tmp_path / "manifest.json"
    fake_manifest.write_text(SOURCE_MANIFEST.read_text().replace("torch.float32", "torch.float16", 1))
    with pytest.raises(subject.PrepareError, match="accepted capture crosslink"):
        subject.prepare(
            prospective_inputs=INPUTS,
            prospective_review=PLAN_REVIEW,
            preparer_review=review,
            tests=Path(__file__),
            source_manifest=fake_manifest,
            output=tmp_path / "out2",
        )


@pytest.mark.parametrize(
    "argument",
    ("prospective_inputs", "prospective_review", "preparer_review", "tests", "source_manifest"),
)
def test_every_direct_input_rejects_symlinks(tmp_path: Path, argument: str) -> None:
    review = tmp_path / "review.json"
    write_review(review)
    values = {
        "prospective_inputs": INPUTS,
        "prospective_review": PLAN_REVIEW,
        "preparer_review": review,
        "tests": Path(__file__),
        "source_manifest": SOURCE_MANIFEST,
    }
    link = tmp_path / f"{argument}.link"
    link.symlink_to(values[argument])
    values[argument] = link
    with pytest.raises(subject.PrepareError, match="not a regular input"):
        subject.prepare(**values, output=tmp_path / "out")


def test_evidence_binding_rejects_symlink(tmp_path: Path) -> None:
    link = tmp_path / "evidence.link"
    link.symlink_to(DATA)
    record = binding(DATA)
    record["path"] = str(link)
    with pytest.raises(subject.PrepareError, match="not a regular input"):
        subject._resolve_binding(record)


def test_publication_lock_is_exclusive(tmp_path: Path) -> None:
    review = tmp_path / "review.json"
    write_review(review)
    output = tmp_path / "data-freeze-v1"
    (tmp_path / ".data-freeze-v1.publish.lock").write_text("other producer")
    with pytest.raises(subject.PrepareError, match="publication already in progress"):
        subject.prepare(
            prospective_inputs=INPUTS,
            prospective_review=PLAN_REVIEW,
            preparer_review=review,
            tests=Path(__file__),
            source_manifest=SOURCE_MANIFEST,
            output=output,
        )
    assert not output.exists()
