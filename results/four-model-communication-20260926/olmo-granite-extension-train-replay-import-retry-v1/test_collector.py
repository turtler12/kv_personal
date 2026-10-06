from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import types

import pytest


ROOT = Path(__file__).resolve().parent


def load_collector():
    if not (ROOT / "operate.py").exists():
        operate = types.ModuleType("operate")
        setattr(operate, "ROOT", ROOT)
        sys.modules["operate"] = operate
    spec = importlib.util.spec_from_file_location(
        "extension_train_replay_collector_tested", ROOT / "collector.py"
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
            "suffix_trace": [{"cache_present": True, "prefix_tokens_forwarded": 0}],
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
        "parity": {
            "passed": True,
            "kl": 0.0,
            "nll_delta": 0.0,
            "argmax_matches": 64,
        },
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


def test_measurement_contract_accepts_extended_endpoint_train_replay() -> None:
    collector = load_collector()
    row, case, selection, encounter = fixture()
    collector.validate_measurement_row(row, case, "case-2", selection, encounter)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (("parity", "passed", False), "parity"),
        (("scope", None, "validation"), "identity"),
        (("arms", "physical_source_zero", None), "physical zero"),
        (("arms", "within_bucket_wrong_source", "case-1"), "wrong source"),
    ],
)
def test_measurement_contract_rejects_invalid_execution(
    mutation: tuple[str, str | None, object], message: str
) -> None:
    collector = load_collector()
    row, case, selection, encounter = fixture()
    changed = copy.deepcopy(row)
    outer, inner, value = mutation
    if outer == "scope":
        changed[outer] = value
    elif outer == "parity":
        changed[outer][inner] = value
    elif inner == "physical_source_zero":
        del changed[outer][inner]["evidence"]["control_proof"]
    else:
        changed[outer][inner]["evidence"]["source_case_id"] = value
    with pytest.raises(ValueError, match=message):
        collector.validate_measurement_row(
            changed, case, "case-2", selection, encounter
        )


def test_remote_contract_inventories_zero_new_tensors_before_stats() -> None:
    source = load_collector().REMOTE_CHECK
    inventory_at = source.index("for path in parent.rglob('*.pt')")
    metadata_at = source.index("prehash-metadata-validated")
    source_stats_at = source.index("source_stats=[]")
    assert inventory_at < metadata_at < source_stats_at
    assert "if physical:raise RuntimeError('new tensor file present')" in source
    assert "'new_tensor_files':0" in source
    assert "'historical_tensor_files_rehashed':0" in source
    assert "'source_files_statted':64" in source
    assert "'native_reference_files_statted':64" in source
    assert "'checkpoint_files_statted':2" in source
    assert "'contains_tensors':False" in source


def test_remote_contract_never_hashes_historical_tensor_paths() -> None:
    source = load_collector().REMOTE_CHECK
    stat_phase = source[source.index("source_stats=[]") : source.index("receipt={")]
    assert "sha(" not in stat_phase
    assert "bind(" not in stat_phase
    assert "observed=stat(" in stat_phase
    assert "tensor_hashes':0" in stat_phase


def test_remote_contract_binds_lifecycle_controls_and_one_candidate() -> None:
    source = load_collector().REMOTE_CHECK
    compile(source, "<extension-train-replay-remote-check>", "exec")
    assert "PASS_EXTENSION_TRAIN_REPLAY_PHYSICAL_CLOSURE" in source
    assert "EXTENSION_TRAIN_REPLAY_COMPLETE_UNQUALIFIED" in source
    assert "*[f'replay-extended_endpoint-{i}' for i in range(1,65)]" in source
    assert "set(row.get('arms',{}))!={'native_cached','mapped_correct_source','physical_source_zero','within_bucket_wrong_source','seeded_untrained'}" in source
    assert "dev_evaluation_performed'] is not False" in source
    assert "set(result['evaluations'])!={'extended_endpoint'}" in source
    assert "candidate_before!=extended_metadata['adapter_manifest']" in source
    assert "same_manifest_after_cpu_to_cuda" in source
    assert "read(run/'model-before.json')!=inputs['accepted_model_manifest']" in source
    assert "owners!={PROTECTED}" in source
    assert "fcntl.LOCK_EX|fcntl.LOCK_NB" in source


def test_local_collection_is_once_only_and_metadata_only() -> None:
    source = (ROOT / "collector.py").read_text()
    assert 'destination = ROOT / "retrieved-replay-v1"' in source
    assert 'receipt_path = ROOT / "replay-physical-closure-v1.json"' in source
    assert 'error_path = ROOT / "replay-collector-error-v1.json"' in source
    assert "destination.exists() or receipt_path.exists() or error_path.exists()" in source
    assert "path.write_bytes" not in source
    assert 'with path.open("xb") as stream' in source
