"""Focused prehash and resource-contract checks for the evaluation retry."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "coverage_collector_test", Path(__file__).with_name("collect_evaluation.py")
)
assert SPEC and SPEC.loader
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


def dev_data() -> dict:
    cases = []
    for index in range(64):
        bucket = "approximately-256" if index < 32 else "approximately-512"
        cases.append(
            {
                "id": f"case-{index}",
                "article_sha256": f"article-{index}",
                "prefix_bucket": bucket,
            }
        )
    donors = {
        case["id"]: cases[(index // 32) * 32 + (index + 1) % 32]["id"]
        for index, case in enumerate(cases)
    }
    evidence = [
        {
            "case_id": case["id"],
            "donor_case_id": donors[case["id"]],
            "method": "cyclic_next_within_bucket",
            "prefix_bucket": case["prefix_bucket"],
            "case_article_sha256": case["article_sha256"],
            "donor_article_sha256": cases[
                next(i for i, value in enumerate(cases) if value["id"] == donors[case["id"]])
            ]["article_sha256"],
        }
        for case in cases
    ]
    return {
        "validation_cases": cases,
        "validation_ids": [case["id"] for case in cases],
        "wrong_source_ids": donors,
        "wrong_source_evidence": evidence,
    }


def test_exact_dev_order_and_frozen_donors_are_required():
    data = dev_data()
    cases, donors = subject.validate_dev_contract(data)
    assert len(cases) == len(donors) == 64
    data["validation_ids"].reverse()
    with pytest.raises(ValueError, match="DEV order"):
        subject.validate_dev_contract(data)


def test_wrong_source_must_remain_within_bucket():
    data = dev_data()
    data["wrong_source_ids"]["case-0"] = "case-32"
    data["wrong_source_evidence"][0]["donor_case_id"] = "case-32"
    data["wrong_source_evidence"][0]["donor_article_sha256"] = "article-32"
    with pytest.raises(ValueError, match="wrong-source"):
        subject.validate_dev_contract(data)


def test_actual_frozen_dev_contract_is_accepted() -> None:
    data_path = Path(__file__).resolve().parents[1] / "data-v1/cases-v1.json"
    data = json.loads(data_path.read_bytes())
    cases, donors = subject.validate_dev_contract(data)
    assert len(cases) == len(donors) == 64
    assert {case["prefix_bucket"] for case in cases} == {
        "approximately-256",
        "approximately-512",
    }


def test_remote_checker_binds_actual_coverage_960_data_approval() -> None:
    study = Path(__file__).resolve().parents[1]
    readiness = json.loads((study / "data-v1/data-readiness-v1.json").read_bytes())
    approval = json.loads((study / "prospective-plan-review-v1.json").read_bytes())
    assert readiness["schema"] == "qwen-granite-coverage-960-data-readiness/v1"
    assert readiness["verdict"] == "PASS_FROZEN_QWEN_GRANITE_COVERAGE_960_DATA"
    assert approval["schema"] == "qwen-granite-coverage-960-prospective-plan-review/v1"
    assert approval["verdict"] == "APPROVE_FIXED_COVERAGE_960_PLAN"
    assert "PASS_FROZEN_QWEN_GRANITE_COVERAGE_960_DATA" in subject.REMOTE_CHECK
    assert "APPROVE_FIXED_COVERAGE_960_PLAN" in subject.REMOTE_CHECK
    assert "PASS_FROZEN_QWEN_GRANITE_COVERAGE_EXTENSION_DATA" not in subject.REMOTE_CHECK
    assert "APPROVE_FIXED_COVERAGE_EXTENSION_PLAN_AND_DATA" not in subject.REMOTE_CHECK


def measurement(case: dict, donor_id: str) -> dict:
    def evidence(source_id: str) -> dict:
        return {
            "source_case_id": source_id,
            "suffix_proof": {"execution_kind": "cached_suffix", "scored_tokens": 64},
            "suffix_trace": [{"cache_present": True, "prefix_tokens_forwarded": 0}],
        }

    arms = {}
    for name, source_id in (
        ("native_cached", case["id"]),
        ("mapped_correct_source", case["id"]),
        ("physical_source_zero", case["id"]),
        ("within_bucket_wrong_source", donor_id),
        ("seeded_untrained", case["id"]),
    ):
        row = evidence(source_id)
        if name == "native_cached":
            row["frozen_native_reference"] = {"path": "/native.pt", "bytes": 1, "sha256": "a"}
            row["prefix_trace"] = [
                {
                    "purpose": "native_prefix",
                    "cache_present": False,
                    "used_native_prefix": True,
                }
            ]
        if name in {"mapped_correct_source", "seeded_untrained"}:
            row["control_proof"] = {
                "control": "correct_source",
                "source_case_id": case["id"],
                "recipient_case_id": case["id"],
            }
        if name == "physical_source_zero":
            row["control_proof"] = {
                "control": "physical_pre_adapter_source_zero",
                "source_case_id": case["id"],
                "recipient_case_id": case["id"],
                "nonzero_values": 0,
                "applied_before_adapter": True,
            }
        if name == "within_bucket_wrong_source":
            row["control_proof"] = {
                "control": "mismatched_shuffled_source",
                "wrong_source_case_id": donor_id,
                "recipient_case_id": case["id"],
            }
        arms[name] = {"kl": 0.1, "nll_delta": 0.0, "evidence": row}
    return {
        "case_id": case["id"],
        "article_sha256": case["article_sha256"],
        "bucket": case["prefix_bucket"],
        "parity": {"passed": True, "kl": 0.0, "nll_delta": 0.0, "argmax_matches": 64},
        "arms": arms,
        **subject.FLAGS,
    }


def test_all_native_parity_and_physical_source_zero_are_required():
    data = dev_data()
    case = data["validation_cases"][0]
    donor = data["wrong_source_ids"][case["id"]]
    row = measurement(case, donor)
    subject.validate_measurement_row(row, case, donor)
    row["parity"]["argmax_matches"] = 63
    with pytest.raises(ValueError, match="parity"):
        subject.validate_measurement_row(row, case, donor)
    row = measurement(case, donor)
    row["arms"]["physical_source_zero"]["evidence"]["control_proof"]["nonzero_values"] = 1
    with pytest.raises(ValueError, match="source-zero"):
        subject.validate_measurement_row(row, case, donor)


def test_exact_64_native_inventory_rejects_extra_before_hash(tmp_path):
    attempt = tmp_path / "attempt-v1"
    native = attempt / "run-v1/native"
    native.mkdir(parents=True)
    declared = []
    for index in range(64):
        path = native / f"{index:02d}.pt"
        path.write_bytes(b"not-hashed-by-this-helper")
        declared.append(path)
    subject.validate_native_inventory(attempt, declared)
    (attempt / "run-v1/extra.pt").write_bytes(b"extra")
    with pytest.raises(ValueError, match="exactly 64"):
        subject.validate_native_inventory(attempt, declared)


def test_remote_checker_has_stat_only_historical_contract():
    text = subject.REMOTE_CHECK
    assert "historical_source_files_rehashed':0" in text
    assert "historical_checkpoint_files_rehashed':0" in text
    assert "prehash-metadata-validated" in text
    assert "set(observed)!=set(declared)" in text
    assert "set(result.get('evaluations',{}))!=set(LABELS)" in text
    assert "endpoint_frozen.get('evaluation_observed') is not False" in text
    assert "training_result.get('dev_source_values_loaded') is not False" in text
    assert "source_files_statted':64" in text
    assert "checkpoint_files_statted':3" in text
    assert "new_native_reference_files_rehashed':64" in text
    assert "native_path=pathlib.Path(row['file']['path']);before=stat(native_path)" in text
    assert "before!=after or observed_binding!=row['file']" in text
    assert "admission_processes!=CUDA['external_owner_baseline']" in text
    assert "owners!=set(CUDA['external_owner_baseline'])" in text
    assert "installed.get('evaluate_extension.py')" in text
    assert "pathlib.Path(config['postprocessor']['path']).name!='evaluate_extension.py'" in text
    assert "'alias':'qwen3'" in text
    assert "'alias':'granite'" in text
    assert "protected_pid" not in text
    assert "[960,576,960,1536,960]" in text
    assert "phase.validate_config(config,config_path,config_sha)" in text
    assert "prior_training_physical_closure" in text
    assert "prior_evaluation_acceptance" in text
    assert "prior_evaluation_physical_closure" in text
    assert "QWEN_GRANITE_COVERAGE_EXTENSION_SUPPORTED" in text
    compile(text, "REMOTE_CHECK", "exec")


def _identity(path: Path) -> dict[str, int | str]:
    observed = path.stat()
    return {
        "path": str(path),
        "bytes": observed.st_size,
        "device": observed.st_dev,
        "inode": observed.st_ino,
        "mtime_ns": observed.st_mtime_ns,
    }


def test_native_stat_closure_rejects_same_size_replacement(tmp_path: Path) -> None:
    path = tmp_path / "native.pt"
    path.write_bytes(b"first")
    before = _identity(path)
    declared = {
        "path": str(path),
        "bytes": 5,
        "sha256": subject.sha256(path),
    }
    path.unlink()
    path.write_bytes(b"other")
    after = _identity(path)
    observed = {
        "path": str(path),
        "bytes": 5,
        "sha256": subject.sha256(path),
    }
    with pytest.raises(ValueError, match="native tensor identity changed"):
        subject.validate_native_stat_closure(before, after, declared, observed)


def test_historical_stat_closure_never_uses_content_hash() -> None:
    accepted = {
        "path": "/accepted/endpoint.pt",
        "bytes": 7,
        "device": 1,
        "inode": 2,
        "mtime_ns": 3,
    }
    assert subject.validate_historical_stat_closure(
        accepted, accepted, accepted
    ) == accepted
    with pytest.raises(ValueError, match="historical tensor identity changed"):
        subject.validate_historical_stat_closure(
            accepted, {**accepted, "inode": 4}, accepted
        )


def test_resource_contract_requires_empty_admission_and_exact_child_owner():
    text = subject.REMOTE_CHECK
    assert "CUDA={'device':'cuda:0'" in text
    assert "'external_owner_baseline':[]" in text
    assert "protected_pid" not in text
    assert "admission_owners or admission_processes!=CUDA['external_owner_baseline']" in text
    assert "admission.get('own_bytes')!=0" in text
    assert "{item['pid'] for item in processes}!={launch['pid']}" in text
    assert "len(processes)!=1" in text
    compile(text, "REMOTE_CHECK", "exec")


def test_primary_evaluation_has_no_retry_failure_dependency():
    text = subject.REMOTE_CHECK
    assert "original_failure_closure" not in text
    assert "PASS_COVERAGE_960_EVALUATION_PHYSICAL_CLOSURE" in text
    assert "current_endpoint_00576_checkpoint" in text
    assert "extended_endpoint_01536_checkpoint" in text



def test_token_proof_replay_rejects_hostile_digest_or_reference() -> None:
    prefix = [10, 11]
    targets = list(range(20, 84))
    suffix_inputs = [19, *targets[:-1]]
    case = {
        "id": "case-0",
        "article_sha256": "article-0",
        "prefix_bucket": "approximately-256",
        "render_checks": {"granite": {
            "prefix_ids": {"count": len(prefix), "sha256": subject.canonical(prefix)},
            "continuation_ids": {
                "count": 65,
                "sha256": subject.canonical([*suffix_inputs, targets[-1]]),
            },
            "target_ids": {"count": 64, "sha256": subject.canonical(targets)},
        }},
    }
    file = {"path": "/native.pt", "bytes": 1, "sha256": "a" * 64}
    full_inputs = [*prefix, *suffix_inputs]
    native = {
        "file": file,
        "target_ids_sha256": subject.canonical(targets),
        "trace": [{
            "input_ids_sha256": subject.canonical([full_inputs]),
            "model_id": "granite",
            "model_artifacts_sha256": "artifact",
            "process_id": 7,
            "purpose": "frozen_native_full",
            "cache_present": False,
            "used_native_prefix": True,
        }],
        "execution_proof": {
            "consumed_input_ids": full_inputs,
            "target_ids": targets,
            "input_ids_sha256": subject.canonical([full_inputs]),
            "target_ids_sha256": subject.canonical([targets]),
            "execution_kind": "native_full",
        },
    }
    row = measurement(case, "case-1")
    for arm_name, arm in row["arms"].items():
        arm["evidence"]["suffix_proof"].update({
            "consumed_input_ids": suffix_inputs,
            "target_ids": targets,
            "input_ids_sha256": subject.canonical([suffix_inputs]),
            "target_ids_sha256": subject.canonical([targets]),
        })
        arm["evidence"]["suffix_trace"][0].update({
            "input_ids_sha256": subject.canonical([suffix_inputs]),
            "process_id": 7,
            "model_id": "granite",
            "model_artifacts_sha256": "artifact",
            "purpose": arm_name,
            "used_native_prefix": False,
        })
    native_evidence = row["arms"]["native_cached"]["evidence"]
    native_evidence["frozen_native_reference"] = file
    native_evidence["prefix_proof"] = {
        "input_tokens": 2,
        "consumed_input_ids": prefix,
        "input_ids_sha256": subject.canonical([prefix]),
        "resulting_cache_tokens": 2,
    }
    native_evidence["prefix_trace"][0].update({
        "process_id": 7,
        "model_id": "granite",
        "model_artifacts_sha256": "artifact",
        "generated_native_prefix": True,
        "input_ids_sha256": subject.canonical([prefix]),
    })
    subject.validate_token_proofs(
        native, row, case, launch_pid=7, target_artifact="artifact"
    )
    row["arms"]["native_cached"]["evidence"]["frozen_native_reference"] = {
        **file,
        "sha256": "b" * 64,
    }
    with pytest.raises(ValueError, match="native prefix token proof changed"):
        subject.validate_token_proofs(
            native, row, case, launch_pid=7, target_artifact="artifact"
        )
    row["arms"]["native_cached"]["evidence"]["frozen_native_reference"] = file
    suffix_trace = row["arms"]["mapped_correct_source"]["evidence"]["suffix_trace"][0]
    suffix_trace["model_artifacts_sha256"] = "changed"
    with pytest.raises(ValueError, match="cached suffix token proof changed"):
        subject.validate_token_proofs(
            native, row, case, launch_pid=7, target_artifact="artifact"
        )
    suffix_trace["model_artifacts_sha256"] = "artifact"
    native["execution_proof"]["target_ids"] = targets[::-1]
    with pytest.raises(ValueError, match="native token proof changed"):
        subject.validate_token_proofs(
            native, row, case, launch_pid=7, target_artifact="artifact"
        )


def test_outputs_are_local_and_metadata_only():
    module_file = subject.__file__
    assert isinstance(module_file, str)
    assert subject.ROOT == Path(module_file).resolve().parent
    source = Path(module_file).read_text()
    assert 'ROOT / "retrieved-evaluation-v1"' in source
    assert 'ROOT / "evaluation-physical-closure-v1.json"' in source
    assert 'ROOT / "evaluation-collector-error-v1.json"' in source
