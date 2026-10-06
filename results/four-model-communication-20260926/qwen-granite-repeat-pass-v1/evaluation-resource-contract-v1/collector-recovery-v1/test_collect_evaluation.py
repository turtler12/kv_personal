from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load(name: str = "repeat_collect_test") -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, HERE / "collect_evaluation.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stat(path: Path) -> dict[str, Any]:
    value = path.stat()
    return {
        "path": str(path),
        "bytes": value.st_size,
        "device": value.st_dev,
        "inode": value.st_ino,
        "mtime_ns": value.st_mtime_ns,
    }


def test_new_and_historical_stat_closures_are_distinct(tmp_path: Path) -> None:
    module = load()
    path = tmp_path / "native.pt"
    path.write_bytes(b"tensor")
    identity = stat(path)
    declared = {"path": str(path), "bytes": 6, "sha256": "a" * 64}
    observed = dict(declared)
    assert module.validate_native_stat_closure(identity, identity, declared, observed) == identity
    assert module.validate_historical_stat_closure(identity, identity, identity) == identity
    changed = dict(identity, mtime_ns=int(identity["mtime_ns"]) + 1)
    with pytest.raises(ValueError, match="historical"):
        module.validate_historical_stat_closure(identity, changed, identity)


def test_dev_contract_requires_exact_balance_and_donors() -> None:
    module = load("repeat_collect_dev")
    cases = []
    for bucket in ("approximately-256", "approximately-512"):
        for quartile in ("q1", "q2", "q3", "q4"):
            for index in range(8):
                cases.append(
                    {
                        "id": f"{bucket}-{quartile}-{index}",
                        "article_sha256": f"{len(cases):064x}",
                        "prefix_bucket": bucket,
                        "granite_prefix_quantile_stratum": quartile,
                        "study_split": "candidate_validation",
                    }
                )
    donors = {}
    evidence = []
    for bucket in ("approximately-256", "approximately-512"):
        rows = [case for case in cases if case["prefix_bucket"] == bucket]
        for index, case in enumerate(rows):
            donor = rows[(index + 1) % len(rows)]
            donors[case["id"]] = donor["id"]
            evidence.append(
                {
                    "case_id": case["id"],
                    "donor_case_id": donor["id"],
                    "method": "cyclic_next_within_bucket_in_frozen_dev_order",
                    "prefix_bucket": bucket,
                    "case_article_sha256": case["article_sha256"],
                    "donor_article_sha256": donor["article_sha256"],
                }
            )
    ids = [case["id"] for case in cases]
    value = {
        "cases": cases,
        "case_ids": ids,
        "case_ids_sha256": module.canonical(ids),
        "wrong_source_ids": donors,
        "wrong_source_evidence": evidence,
    }
    observed, plan = module.validate_dev_contract(value)
    assert len(observed) == 64 and plan == donors
    value["wrong_source_evidence"][0]["method"] = "changed"
    with pytest.raises(ValueError, match="wrong-source"):
        module.validate_dev_contract(value)


def arm(name: str, case_id: str, donor: str, native: dict[str, object]) -> dict[str, object]:
    control = {"control": "correct_source", "source_case_id": case_id, "recipient_case_id": case_id}
    source = case_id
    extra: dict[str, object] = {}
    if name == "native_cached":
        extra = {
            "frozen_native_reference": native,
            "prefix_trace": [{"purpose": "native_prefix", "cache_present": False, "used_native_prefix": True}],
        }
    elif name == "physical_source_zero":
        control = {"control": "physical_pre_adapter_source_zero", "nonzero_values": 0, "applied_before_adapter": True}
    elif name == "within_bucket_wrong_source":
        source = donor
        control = {"control": "mismatched_shuffled_source", "wrong_source_case_id": donor, "recipient_case_id": case_id}
    return {
        "kl": 0.0,
        "nll_delta": 0.0,
        "evidence": {
            "source_case_id": source,
            "control_proof": control,
            "suffix_proof": {"execution_kind": "cached_suffix", "scored_tokens": 64},
            "suffix_trace": [{"cache_present": True, "prefix_tokens_forwarded": 0}],
            **extra,
        },
    }


def test_measurement_shapes_preserve_dev_and_train_contracts() -> None:
    module = load("repeat_collect_rows")
    native = {"path": "/native.pt", "bytes": 1, "sha256": "a" * 64}
    case = {"id": "case", "article_sha256": "b" * 64, "prefix_bucket": "approximately-256", "granite_prefix_quantile_stratum": "q1"}
    base = {
        "case_id": "case",
        "article_sha256": "b" * 64,
        "bucket": "approximately-256",
        "parity": {"passed": True, "kl": 0.0, "nll_delta": 0.0, "argmax_matches": 64},
        "arms": {name: arm(name, "case", "donor", native) for name in module.ARMS},
        **module.FLAGS,
    }
    module.validate_measurement_row(base, case, "donor", scope="dev", selection=None, native_reference=native)
    selection = {"case_id": "case", "wrong_source_case_id": "donor"}
    train = {
        **base,
        "scope": "training_fit_diagnostic",
        "granite_prefix_quantile_stratum": "q1",
        "selection": selection,
    }
    module.validate_measurement_row(train, case, "donor", scope="train", selection=selection, native_reference=native)
    train["selection"] = {}
    with pytest.raises(ValueError, match="identity"):
        module.validate_measurement_row(train, case, "donor", scope="train", selection=selection, native_reference=native)


def test_native_inventory_allows_only_64_new_attempt_tensors(tmp_path: Path) -> None:
    module = load("repeat_collect_inventory")
    attempt = tmp_path / "attempt-v1"
    native = attempt / "run-v1/native"
    native.mkdir(parents=True)
    declared = []
    for index in range(64):
        path = native / f"{index:02d}.pt"
        path.write_bytes(b"x")
        declared.append(path)
    module.validate_native_inventory(attempt, declared)
    (attempt / "extra.pt").write_bytes(b"x")
    with pytest.raises(ValueError, match="exactly 64"):
        module.validate_native_inventory(attempt, declared)


def test_remote_checker_orders_metadata_before_new_native_hashes() -> None:
    module = load("repeat_collect_remote")
    source = module.REMOTE_CHECK
    assert "producer.validate_config" in source
    assert "source_files_statted':128" in source
    assert "historical_native_files_statted':64" in source
    assert "historical_native_files_rehashed':0" in source
    assert source.index("prehash_metadata_validated") > source.index("native_bindings=[]")
    assert "PASS_REPEAT_PASS_EVALUATION_PHYSICAL_CLOSURE" in source
    assert "sha(pathlib.Path(record['file']['path']))" not in source
    compile(source, "<repeat-pass-remote-collector>", "exec")


def runtime_fixture(module: ModuleType) -> dict[str, Any]:
    gib = 1 << 30
    cuda = {
        "gpu_uuid": "GPU-test",
        "external_owner_baseline": [],
        "minimum_free_bytes": 50 * gib,
        "allocator_limit_bytes": 44 * gib,
        "process_ceiling_bytes": 43 * gib,
        "minimum_host_available_bytes": 64 * gib,
        "process_rss_ceiling_bytes": 64 * gib,
        "disk_reserve_bytes": 30 * gib,
    }
    config = {
        "cuda": cuda,
        "tensor_budget": {
            "native_reference_bytes_maximum": 4 * gib,
            "disk_reserve_bytes": 30 * gib,
        },
    }
    controls = {
        "schema": "qwen-granite-repeat-pass-evaluation-runtime-controls/v1",
        "seed": 2026100222,
        "deterministic_algorithms": True,
        "cuda_visible_devices": "GPU-test",
        "cublas_workspace_config": ":4096:8",
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        **module.FLAGS,
    }
    admission = {
        "schema": "qwen-granite-repeat-pass-evaluation-admission/v1",
        "gpu": {"uuid": "GPU-test", "free_bytes": 60 * gib, "total_bytes": 96 * gib},
        "host_memory": {"available_bytes": 80 * gib, "process_rss_bytes": gib},
        "processes": [],
        "own_bytes": 0,
        "free_disk_bytes": 100 * gib,
        "unix": 1.0,
    }
    resource = {
        "gpu": {"uuid": "GPU-test", "free_bytes": 50 * gib, "total_bytes": 96 * gib},
        "host_memory": {"available_bytes": 80 * gib, "process_rss_bytes": 2 * gib},
        "processes": [{"pid": 7, "used_bytes": gib}],
        "own_bytes": gib,
        "free_disk_bytes": 40 * gib,
        "unix": 2.0,
        "allocated_bytes": gib,
        "reserved_bytes": gib,
        "peak_allocated_bytes": 2 * gib,
        "peak_reserved_bytes": 2 * gib,
    }
    resources = [{"stage": stage, **resource} for stage in module.expected_resource_stages()]
    records = [
        {
            "case_id": f"case-{index}",
            "file": {"path": f"/{index}.pt", "bytes": 1, "sha256": f"{index:064x}"},
        }
        for index in range(64)
    ]
    native_manifest = {
        "schema": "qwen-granite-repeat-pass-native-reference-manifest/v1",
        "records": records,
        "files": 64,
        "bytes": 64,
        **module.FLAGS,
    }
    native_freeze = {
        "schema": "qwen-granite-repeat-pass-native-references-frozen/v1",
        "manifest": {"bytes": 1, "sha256": "a" * 64},
        "cases": 64,
        "bytes": 64,
        "candidate_evaluation_observed": False,
        **module.FLAGS,
    }
    tensor_inventory = {
        "schema": "qwen-granite-repeat-pass-evaluation-tensor-inventory/v1",
        "records": [{"case_id": row["case_id"], "file": row["file"]} for row in records],
        "files": 64,
        "bytes": 64,
        **module.FLAGS,
    }
    return {
        "admission": admission,
        "controls": controls,
        "resources": resources,
        "launch_pid": 7,
        "config": config,
        "result": {"seeded_untrained_frozen": True},
        "native_manifest": native_manifest,
        "native_freeze": native_freeze,
        "tensor_inventory": tensor_inventory,
        "seeded_before": {"weights": "same"},
        "seeded_after": {"weights": "same"},
    }


def test_complete_serialized_runtime_proof_validates() -> None:
    module = load("repeat_collect_runtime_valid")
    proof = json.loads(json.dumps(runtime_fixture(module)))
    module.validate_runtime_evidence(**proof)
    assert len(proof["resources"]) == 327
    module.validate_metadata_inventory(module.expected_metadata_inventory())


@pytest.mark.parametrize(
    "tamper,match",
    [
        ("missing_stage", "resource stages"),
        ("reordered_stage", "resource stages"),
        ("empty_owner", "resource evidence"),
        ("wrong_own_sum", "resource evidence"),
        ("allocator_cap", "resource evidence"),
        ("missing_runtime", "runtime controls"),
        ("seed_changed", "seeded control"),
        ("inventory_changed", "inventory"),
    ],
)
def test_runtime_proof_tampering_fails_before_hash(tamper: str, match: str) -> None:
    module = load("repeat_collect_runtime_" + tamper)
    proof = deepcopy(runtime_fixture(module))
    if tamper == "missing_stage":
        proof["resources"].pop()
    elif tamper == "reordered_stage":
        proof["resources"][1], proof["resources"][2] = proof["resources"][2], proof["resources"][1]
    elif tamper == "empty_owner":
        proof["resources"][0]["processes"] = []
    elif tamper == "wrong_own_sum":
        proof["resources"][0]["own_bytes"] += 1
    elif tamper == "allocator_cap":
        proof["resources"][0]["peak_reserved_bytes"] = proof["config"]["cuda"]["allocator_limit_bytes"] + 1
    elif tamper == "missing_runtime":
        del proof["controls"]["deterministic_algorithms"]
    elif tamper == "seed_changed":
        proof["seeded_after"] = {"weights": "changed"}
    else:
        proof["tensor_inventory"]["files"] = 63
    with pytest.raises(ValueError, match=match):
        module.validate_runtime_evidence(**proof)


def test_missing_metadata_is_rejected() -> None:
    module = load("repeat_collect_metadata_inventory")
    names = module.expected_metadata_inventory()
    names.remove("run-v1/runtime-controls.json")
    with pytest.raises(ValueError, match="exact metadata inventory"):
        module.validate_metadata_inventory(names)


def test_main_uses_gh200_and_transport_metadata_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load("repeat_collect_main")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / "recovery").mkdir()
    monkeypatch.setattr(module, "HERE", tmp_path / "recovery")
    (tmp_path / "evaluation-collector-error-v1.json").write_bytes((Path(__file__).parent.parent / "evaluation-collector-error-v1.json").read_bytes())
    (tmp_path / "upload-manifest-v1.json").write_text(json.dumps({"files": {}}))
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    receipt = {
        "schema": "qwen-granite-repeat-pass-evaluation-physical-closure/v1",
        "verdict": "PASS_REPEAT_PASS_EVALUATION_PHYSICAL_CLOSURE",
        "contains_tensors": False,
        "prehash_metadata_validated": True,
        "source_files_statted": 128,
        "historical_source_files_rehashed": 0,
        "historical_native_files_statted": 64,
        "historical_native_files_rehashed": 0,
        "checkpoint_files_statted": 3,
        "historical_checkpoint_files_rehashed": 0,
        "new_native_reference_files_rehashed": 64,
        "strict_zero_cleanup": True,
        "files": {},
        **module.FLAGS,
    }

    class Transport:
        def _remote_python(self, *args, **kwargs):
            calls.append((args, kwargs))
            return SimpleNamespace(stdout=json.dumps({"closure": receipt, "files": {}}))

    retry_remote = Path(
        "/home/ubuntu/model-mesh-20260926/qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1"
    )
    fake = SimpleNamespace(REMOTE=retry_remote, transport=lambda: Transport())
    monkeypatch.setitem(sys.modules, "operate_evaluation", fake)
    module.main()
    assert calls[0][0][0] == "gh200"
    assert calls[0][0][2][0] == str(retry_remote)
    assert calls[0][1]["timeout"] == 600
    assert (tmp_path / "evaluation-physical-closure-v1.json").is_file()
