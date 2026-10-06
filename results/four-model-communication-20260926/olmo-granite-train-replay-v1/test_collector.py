from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parent


def load_collector():
    spec = importlib.util.spec_from_file_location(
        "train_replay_collector_tested", ROOT / "collector.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def fixture():
    flags = {
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
    }
    case = {
        "id": "case-1",
        "article_sha256": "a" * 64,
        "prefix_bucket": "approximately-256",
    }
    selection = {
        "case_id": "case-1",
        "article_sha256": "a" * 64,
        "prefix_bucket": "approximately-256",
        "order_quartile": 1,
        "position_within_quartile": 16,
        "quartile_offset": 0,
        "bucket_order_position": 16,
        "original_step": 33,
        "wrong_source_case_id": "case-2",
        "wrong_source_article_sha256": "b" * 64,
    }
    encounter = {
        "original_step": 33,
        "kl_native_to_mapped": 1.25,
        "ce": 2.0,
        "target_ids_sha256": "c" * 64,
        "mapped_input_ids_sha256": "d" * 64,
        "teacher_input_ids_sha256": "e" * 64,
        "comparison_is_descriptive_only": True,
    }

    def evidence(name: str):
        value = {
            "source_case_id": "case-1",
            "suffix_proof": {"execution_kind": "cached_suffix", "scored_tokens": 64},
            "suffix_trace": [
                {"cache_present": True, "prefix_tokens_forwarded": 0}
            ],
        }
        if name == "native_cached":
            value.update(
                {
                    "prefix_proof": {"input_tokens": 10, "resulting_cache_tokens": 10},
                    "prefix_trace": [
                        {
                            "purpose": "native_prefix",
                            "cache_present": False,
                            "used_native_prefix": True,
                        }
                    ],
                    "frozen_native_reference": {
                        "path": "/native.pt",
                        "bytes": 1,
                        "sha256": "f" * 64,
                    },
                }
            )
        elif name == "physical_source_zero":
            value["control_proof"] = {"nonzero_values": 0}
        elif name == "within_bucket_wrong_source":
            value["source_case_id"] = "case-2"
        return value

    row = {
        "schema": "olmo-granite-train-replay-measurement/v1",
        "case_id": "case-1",
        "article_sha256": "a" * 64,
        "bucket": "approximately-256",
        "parity": {"passed": True, "kl": 0.0, "nll_delta": 0.0, "argmax_matches": 64},
        "arms": {
            name: {"kl": 0.25, "nll_delta": 0.0, "evidence": evidence(name)}
            for name in (
                "native_cached",
                "mapped_correct_source",
                "physical_source_zero",
                "within_bucket_wrong_source",
                "seeded_untrained",
            )
        },
        "scope": "training_replay",
        "selection": selection,
        "original_encounter": encounter,
        "comparison_is_descriptive_only": True,
        **flags,
    }
    return row, case, selection, encounter


def test_measurement_contract_accepts_train_replay_row() -> None:
    collector = load_collector()
    row, case, selection, encounter = fixture()
    collector.validate_measurement_row(row, case, "case-2", selection, encounter)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("scope", "validation", "identity"),
        ("comparison_is_descriptive_only", False, "identity"),
        ("selection", {"case_id": "case-1"}, "identity"),
        ("original_encounter", {"original_step": 33}, "identity"),
    ],
)
def test_measurement_contract_rejects_rebound_scope_and_provenance(
    field: str, value: object, message: str
) -> None:
    collector = load_collector()
    row, case, selection, encounter = fixture()
    changed = copy.deepcopy(row)
    changed[field] = value
    with pytest.raises(ValueError, match=message):
        collector.validate_measurement_row(
            changed, case, "case-2", selection, encounter
        )


def test_remote_contract_validates_metadata_before_hashing_new_tensors() -> None:
    collector = load_collector()
    source = collector.REMOTE_CHECK
    assert source.index("prehash-metadata-validated") < source.index(
        "for row in refs['records']:\n observed=bind"
    )
    assert "new_native_reference_files_rehashed':64" in source
    assert "historical_source_files_rehashed':0" in source
    assert "historical_checkpoint_files_rehashed':0" in source
    assert "source_files_statted':64" in source
    assert "checkpoint_files_statted':3" in source
    assert "contains_tensors':False" in source


def test_remote_contract_is_train_only_and_binds_encounters() -> None:
    collector = load_collector()
    source = collector.REMOTE_CHECK
    assert "olmo-granite-train-replay-original-encounter/v1" in source
    assert "olmo-granite-train-replay-measurement/v1" in source
    assert "row.get('scope')!='training_replay'" in source
    assert "TRAIN_REPLAY_COMPLETE_UNQUALIFIED" in source
    assert "dev_evaluation_performed'] is not False" in source
    assert "comparison_is_descriptive_only" in source
    assert "evaluation/" not in source
