"""Focused prehash and resource-contract checks for the evaluation retry."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "coverage_collector_repair_v2_test",
    Path(__file__).with_name("collect_evaluation_repair_v2.py"),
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
    assert "cumulative_updates')!=4096" not in text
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


def test_retry_resource_contract_excludes_protected_pid_and_requires_empty_admission():
    text = subject.REMOTE_CHECK
    assert "CUDA={'device':'cuda:0'" in text
    assert "'external_owner_baseline':[]" in text
    assert "protected_pid" not in text
    assert "admission_owners or admission_processes!=CUDA['external_owner_baseline']" in text
    assert "admission.get('own_bytes')!=0" in text
    assert "{item['pid'] for item in processes}!={launch['pid']}" in text
    assert "len(processes)!=1" in text
    compile(text, "RETRY_REMOTE_CHECK", "exec")


def test_retry_binds_and_replays_the_preserved_original_failure():
    text = subject.REMOTE_CHECK
    assert "'original_failure_closure'" in text
    assert "original-failure-physical-closure-v1.json" in text
    assert "8b8fced7485c1291206c130bb008f80176528b2191c5ab0e58e5a90515f57fa3" in text
    assert "80b1cafdc1e1740f71628ec4123a5f4b66f6fe218251bf08c11a38334ce188c0" in text
    assert "failure.get('returncode')!=1" in text
    assert "failure.get('evaluation_rows')!=0" in text
    assert "failure.get('native_reference_files')!=0" in text
    assert "failure.get('new_tensors')!=0" in text
    assert "failure.get('historical_tensors_hashed')!=0" in text
    assert "failure.get('gpu_owners')!=[]" in text
    assert "'original_failure_closure':failure_binding" in text


def _read(path: Path) -> dict:
    import json

    return json.loads(path.read_bytes())


def test_actual_acceptance_metadata_relocations_are_content_exact() -> None:
    """The failed equality was path-only; accepted bytes and hashes are identical."""
    root = Path(__file__).resolve().parent
    study = root.parent
    config = _read(root / "protocol-gh200-v1.json")
    families = {
        "capture": (
            study / "training-v1/upload-v1/capture-independent-acceptance-v1.json",
            study / "training-v1/upload-v1/capture-result.json",
            study / "training-v1/upload-v1/capture-physical-closure-v1.json",
        ),
        "fit": (
            study / "training-v1/upload-v1/fit-acceptance-v1.json",
            study / "training-v1/upload-v1/fit-result.json",
            study / "training-v1/upload-v1/fit-physical-closure-v1.json",
        ),
        "training": (
            study / "training-v1/training-independent-acceptance-v1.json",
            study / "training-v1/retrieved-training-v1/run-v1/result.json",
            study / "training-v1/training-physical-closure-v1.json",
        ),
    }
    for family, (acceptance_path, result_path, physical_path) in families.items():
        acceptance = _read(acceptance_path)
        result = _read(result_path)
        physical = _read(physical_path)
        result_binding = config[f"{family}_result"]
        physical_binding = config[f"{family}_physical_closure"]
        assert acceptance["result"] != result_binding
        assert acceptance["physical_closure"] != physical_binding
        assert subject.same_content(acceptance["result"], result_binding)
        assert subject.same_content(acceptance["physical_closure"], physical_binding)
        assert acceptance["config_sha256"] == result["config_sha256"]
        assert result["config_sha256"] == physical["config"]["sha256"]
        assert subject.same_content(physical["result"], result_binding)
        assert all(acceptance[key] is False for key in subject.FLAGS)
        assert all(result[key] is False for key in subject.FLAGS)
        assert all(physical[key] is False for key in subject.FLAGS)


def test_relocated_metadata_rejects_changed_content_identity() -> None:
    left = {"path": "/local/result.json", "bytes": 7, "sha256": "a" * 64}
    right = {"path": "/remote/result.json", "bytes": 7, "sha256": "a" * 64}
    assert subject.same_content(left, right)
    assert not subject.same_content(left, {**right, "sha256": "b" * 64})
    assert not subject.same_content(left, {**right, "bytes": 8})


def test_dry_prehash_exits_before_exactly_once_native_hashing() -> None:
    text = subject.REMOTE_CHECK
    dry = text.index("if mode=='dry-prehash':")
    hasher = text.index("hashed_native_paths=set()")
    invocation = text.index("observed_binding=bind_native_once(native_path)")
    assert dry < hasher < invocation
    assert "'new_native_reference_files_rehashed':0" in text[dry:hasher]
    assert "'native_reference_files_statted':64" in text[dry:hasher]
    assert text.count("observed_binding=bind_native_once(native_path)") == 1
    assert "observed_binding=bind(native_path)" not in text
    compile(text, "REPAIR_REMOTE_CHECK", "exec")


def test_producer_shaped_native_row_uses_file_stat_without_stat_identity() -> None:
    row = {
        "case_id": "case-0",
        "file": {"path": "/remote/native/00.pt", "bytes": 123, "sha256": "a" * 64},
        "target_ids_sha256": "b" * 64,
        "trace": [{"purpose": "frozen_native_full"}],
        "execution_proof": {"execution_kind": "native_full"},
        "shape": [1, 64, 49159],
        "dtype": "torch.float32",
    }
    observed = {
        "path": "/remote/native/00.pt",
        "bytes": 123,
        "device": 1,
        "inode": 2,
        "mtime_ns": 3,
    }
    assert "stat_identity" not in row
    assert subject.validate_native_prehash_stat(row, observed) == observed
    with pytest.raises(ValueError, match="native prehash stat"):
        subject.validate_native_prehash_stat(row, {**observed, "bytes": 124})
    text = subject.REMOTE_CHECK
    assert "native_stat!=row.get('stat_identity')" not in text
    assert "native_stat['bytes']!=row['file']['bytes']" in text
    assert "physical identities changed after dry prehash" in text


def test_repair_binds_exact_original_collector_failure() -> None:
    root = Path(__file__).resolve().parent
    binding = subject.file_binding(root / "evaluation-collector-error-v1.json")
    assert binding["bytes"] == 542
    assert (
        binding["sha256"]
        == "97c299c2350dd9bfc8853446c21083d8cb359f6e494b206f7dc741d0fdd0ecad"
    )
    text = subject.REMOTE_CHECK
    assert "'original_collector_error':original_collector_error" in text
    assert "'repair_collector':repair_collector" in text
    assert "native_content_hashes_computed_once" in text


def test_v2_binds_first_repair_failure_and_actual_flagless_anchor() -> None:
    root = Path(__file__).resolve().parent
    first = subject.file_binding(root / "evaluation-collector-repair-error-v1.json")
    assert first == {
        "path": str((root / "evaluation-collector-repair-error-v1.json").resolve()),
        "bytes": 923,
        "sha256": "79cd9a2ac95261bceb825c3c95b5f9df93461be0220ca099ac9b0faf36b385f0",
    }
    anchor = _read(root / "upload-v1/checkpoint-stat-identities-v1.json")
    assert set(anchor) == {
        "schema",
        "training_physical_closure_sha256",
        "fit_physical_closure_sha256",
        "historical_files_hashed",
        "files",
    }
    assert not set(subject.FLAGS) & set(anchor)
    text = subject.REMOTE_CHECK
    assert "flags(checkpoint_anchor,'checkpoint stat anchor')" not in text
    assert "exact(checkpoint_anchor,{'schema'" in text
    assert "'first_repair_error':first_repair_error" in text
    assert "'first_repair_failed_prehash':True" in text


def test_retry_outputs_are_local_to_retry_directory():
    module_file = subject.__file__
    assert isinstance(module_file, str)
    assert subject.ROOT == Path(module_file).resolve().parent
    source = Path(module_file).read_text()
    assert 'ROOT / "retrieved-evaluation-v1"' in source
    assert 'ROOT / "evaluation-physical-closure-v1.json"' in source
    assert 'ROOT / "evaluation-collector-error-v1.json"' in source
