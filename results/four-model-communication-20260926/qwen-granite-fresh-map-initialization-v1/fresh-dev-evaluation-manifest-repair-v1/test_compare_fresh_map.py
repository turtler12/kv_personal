from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = load("direct_map_comparison_test", HERE / "compare_fresh_map.py")
fixtures = load(
    "direct_map_comparison_synthetic_fixtures",
    CAMPAIGN
    / "qwen-granite-matched-fresh-coverage-v1/evaluation-v1/test_compare_matched_fresh.py",
)


def measured():
    previous, dev, train = fixtures.measured()
    records = []
    for index, case in enumerate(dev):
        memory = {
            "storage": "cpu_memory",
            "case_id": case["id"],
            "bytes": 12584704,
            "content_sha256": f"{index:064x}",
        }
        for values in previous.values():
            values[index]["arms"]["native_cached"]["evidence"][
                "frozen_native_reference"
            ] = memory.copy()
        records.append(
            {
                "case_id": case["id"],
                "article_sha256": case["article_sha256"],
                "target_ids_sha256": case["render_checks"]["granite"]["target_ids"][
                    "sha256"
                ],
                "shape": [1, 64, 49159],
                "dtype": "torch.float32",
                "resident_bytes": 12584704,
                "in_memory_content_sha256": memory["content_sha256"],
                "memory_reference": memory,
            }
        )
    native = {
        "schema": "qwen-granite-fresh-map-initialization-fresh-dev-native-reference-manifest/v1",
        "cases": 64,
        "records": records,
        "resident_cpu_tensor_bytes": 805421056,
        "resident_cpu_tensor_bytes_maximum": 1 << 30,
        "tensor_files": 0,
        "persisted_tensor_bytes": 0,
        "tensor_file_hashes": 0,
        **fixtures.subject.FLAGS,
    }
    return (
        {
            current: previous[old]
            for current, old in zip(
                subject.CANDIDATES, fixtures.subject.CANDIDATES, strict=True
            )
        },
        dev,
        train,
        native,
    )


def test_exact_historical_gates_replay_with_new_candidate_labels():
    rows, dev, train, native = measured()
    before = deepcopy((rows, dev, train))
    result = subject.summarize(rows, dev, train, native)
    old_rows, old_dev, old_train = fixtures.measured()
    old = fixtures.subject.summarize(old_rows, old_dev, old_train)
    assert (
        result["classification"]
        == "FRESH_INITIALIZATION_DIRECT_MAP_RELATIVE_EVIDENCE_SUPPORTED"
    )
    assert result["relative_gates"] == old["relative_gates"]
    for bucket, observed in result["buckets"].items():
        for key in (
            "relative_gates",
            "all_relative_gates_passed",
            "paired_kl_gains",
            "paired_nll_degradations",
        ):
            assert observed[key] == old["buckets"][bucket][key]
    assert result["shared_starting_updates"] == 0
    assert result["baseline_cumulative_updates"] == 960
    assert result["candidate_cumulative_updates"] == 960
    assert result["added_optimizer_steps_each"] == 960
    assert result["evaluation_rows"] == 128
    assert result["added_trainable_parameters"] == 0
    assert result["architecture_changed"] is False
    assert result["mapping_control"] == "normalized_depth"
    assert result["mapping_candidate"] == "direct_primary_monotone"
    assert result["historical_control_endpoint_reused"] is False
    assert result["historical_control_retrained"] is False
    assert result["new_training_arms"] == 2
    assert result["warm_start_used_baseline_mapping"] is False
    assert result["globally_optimal_layer_correspondence_demonstrated"] is False
    assert result["normalized_prefix_cache_mse_weight_control"] == 0.0
    assert result["normalized_prefix_cache_mse_weight_treatment"] == 0.0
    assert result["intervention_includes_independent_encoding_and_alignment"] is False
    assert not any(result[key] for key in fixtures.subject.FLAGS)
    assert result["mechanism_identified"] is False
    assert result["speedup_demonstrated"] is False
    assert result["intervention_includes_training_composition_and_order"] is False
    assert before == (rows, dev, train)


def test_one_failed_bucket_cannot_be_overridden_by_other_bucket():
    rows, dev, train, native = measured()
    for row in rows[subject.CANDIDATES[1]][32:]:
        row["arms"]["mapped_correct_source"]["kl"] = 0.85
    assert (
        subject.summarize(rows, dev, train, native)["classification"]
        == "FRESH_INITIALIZATION_DIRECT_MAP_NOT_SUPPORTED"
    )


@pytest.mark.parametrize(
    "tamper", ["order", "native", "zero", "nan", "overlap", "flags"]
)
def test_invalid_paired_or_control_evidence_cannot_be_summarized(tamper):
    rows, dev, train, native = measured()
    row = rows[subject.CANDIDATES[1]][0]
    if tamper == "order":
        rows[subject.CANDIDATES[1]].reverse()
    elif tamper == "native":
        row["arms"]["native_cached"]["evidence"]["frozen_native_reference"][
            "sha256"
        ] = "f" * 64
    elif tamper == "zero":
        row["arms"]["physical_source_zero"]["evidence"]["suffix_proof"][
            "target_ids"
        ] = [0] * 64
    elif tamper == "nan":
        row["arms"]["mapped_correct_source"]["kl"] = float("nan")
    elif tamper == "overlap":
        train[0]["article_sha256"] = dev[0]["article_sha256"]
    else:
        row["quality_certified"] = True
    with pytest.raises(ValueError):
        subject.summarize(rows, dev, train, native)


def test_changed_reference_fails_before_any_outcome_processing(tmp_path, monkeypatch):
    reference = tmp_path / "reference.py"
    reference.write_text("raise RuntimeError('must not execute')\n")
    monkeypatch.setattr(subject, "REFERENCE_PATH", reference)
    with pytest.raises(subject.ComparisonError, match="reference changed"):
        subject.summarize({}, [], [], {})


@pytest.mark.parametrize("tamper", ["file", "case", "digest", "persisted", "shape"])
def test_native_memory_bank_cannot_be_replaced(tamper):
    rows, dev, train, native = measured()
    ref = rows[subject.CANDIDATES[1]][0]["arms"]["native_cached"]["evidence"][
        "frozen_native_reference"
    ]
    if tamper == "file":
        ref.clear()
        ref.update(path="/fake.pt", bytes=12584704, sha256="a" * 64)
    elif tamper == "case":
        ref["case_id"] = dev[1]["id"]
    elif tamper == "digest":
        ref["content_sha256"] = "f" * 64
    elif tamper == "persisted":
        native["tensor_files"] = 1
    else:
        native["records"][0]["shape"] = [1, 64, 123]
    with pytest.raises(ValueError):
        subject.summarize(rows, dev, train, native)
