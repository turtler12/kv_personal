from __future__ import annotations

from copy import deepcopy
import importlib.util
import base64
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
PRODUCER_SHA256 = "44b9729ff8246d1ebdf72d7b366fc75c396aefa5aa3350a8cdc433f6f19396e6"


def load(name: str = "repeat_collect_test") -> ModuleType:
    return load_file(HERE / "collect_evaluation.py", name)


def load_file(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dump(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True) + "\n").encode()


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
    assert (
        module.validate_native_stat_closure(identity, identity, declared, observed)
        == identity
    )
    assert (
        module.validate_historical_stat_closure(identity, identity, identity)
        == identity
    )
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
                    "method": "cyclic_next_within_bucket",
                    "prefix_bucket": bucket,
                    "case_article_sha256": case["article_sha256"],
                    "donor_article_sha256": donor["article_sha256"],
                }
            )
    ids = [case["id"] for case in cases]
    value = {
        "validation_cases": cases,
        "validation_ids": ids,
        "validation_order_sha256": module.canonical(ids),
        "wrong_source_ids": donors,
        "wrong_source_evidence": evidence,
    }
    observed, plan = module.validate_dev_contract(value)
    assert len(observed) == 64 and plan == donors
    value["wrong_source_evidence"][0]["method"] = "changed"
    with pytest.raises(ValueError, match="wrong-source"):
        module.validate_dev_contract(value)


def arm(
    name: str, case_id: str, donor: str, native: dict[str, object]
) -> dict[str, object]:
    control = {
        "control": "correct_source",
        "source_case_id": case_id,
        "recipient_case_id": case_id,
    }
    source = case_id
    extra: dict[str, object] = {}
    if name == "native_cached":
        extra = {
            "frozen_native_reference": native,
            "prefix_trace": [
                {
                    "purpose": "native_prefix",
                    "cache_present": False,
                    "used_native_prefix": True,
                }
            ],
        }
    elif name == "physical_source_zero":
        control = {
            "control": "physical_pre_adapter_source_zero",
            "nonzero_values": 0,
            "applied_before_adapter": True,
        }
    elif name == "within_bucket_wrong_source":
        source = donor
        control = {
            "control": "mismatched_shuffled_source",
            "wrong_source_case_id": donor,
            "recipient_case_id": case_id,
        }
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
    case = {
        "id": "case",
        "article_sha256": "b" * 64,
        "prefix_bucket": "approximately-256",
        "granite_prefix_quantile_stratum": "q1",
    }
    base = {
        "case_id": "case",
        "article_sha256": "b" * 64,
        "bucket": "approximately-256",
        "parity": {"passed": True, "kl": 0.0, "nll_delta": 0.0, "argmax_matches": 64},
        "arms": {name: arm(name, "case", "donor", native) for name in module.ARMS},
        **module.FLAGS,
    }
    module.validate_measurement_row(
        base, case, "donor", scope="dev", selection=None, native_reference=native
    )
    selection = {"case_id": "case", "wrong_source_case_id": "donor"}
    train = {
        **base,
        "scope": "training_fit_diagnostic",
        "granite_prefix_quantile_stratum": "q1",
        "selection": selection,
    }
    module.validate_measurement_row(
        train,
        case,
        "donor",
        scope="train",
        selection=selection,
        native_reference=native,
    )
    train["selection"] = {}
    with pytest.raises(ValueError, match="identity"):
        module.validate_measurement_row(
            train,
            case,
            "donor",
            scope="train",
            selection=selection,
            native_reference=native,
        )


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
    assert "source_files_statted':64" in source
    assert "checkpoint_files_statted':3" in source
    assert "historical_source_files_rehashed':0" in source
    assert source.index("prehash_metadata_validated") > source.index(
        "native_bindings=[]"
    )
    assert "PASS_DIRECT_MAP_QUALITY_EVALUATION_PHYSICAL_CLOSURE" in source
    assert "sha(pathlib.Path(record['file']['path']))" not in source
    compile(source, "<repeat-pass-remote-collector>", "exec")


def test_monitor_arguments_are_exact_and_reject_hostile_mutation() -> None:
    module = load("direct_map_monitor_arguments")
    config_path = Path("/remote/code-v1/protocol-gh200-v1.json")
    launcher = "/remote/code-v1/launch_evaluation.py"
    config = {"code": {"launcher": {"path": launcher}}}
    expected = [
        "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
        launcher,
        "--config",
        str(config_path),
        "--config-sha256",
        "a" * 64,
        "--monitor",
    ]
    module.validate_monitor_arguments(
        {"arguments": expected}, config, config_path, "a" * 64
    )
    with pytest.raises(ValueError, match="monitor launcher arguments"):
        module.validate_monitor_arguments(
            {"arguments": [*expected[:-1], "--changed"]},
            config,
            config_path,
            "a" * 64,
        )


def test_actual_producer_contract_has_exact_30_file_success_inventory() -> None:
    module = load("direct_map_collect_actual_producer")
    producer_path = HERE / "evaluate_phase.py"
    producer = load_file(producer_path, "direct_map_evaluation_producer")
    builder = load_file(
        HERE / "build_evaluation_bundle.py", "direct_map_evaluation_builder"
    )

    assert hashlib.sha256(producer_path.read_bytes()).hexdigest() == PRODUCER_SHA256
    assert module.TOP_KEYS == producer.TOP_KEYS
    assert builder.CODE == {
        "driver": "evaluate_phase.py",
        "launcher": "launch_evaluation.py",
        "collector": "collect_evaluation.py",
    }
    inventory = module.expected_metadata_inventory()
    assert len(inventory) == 30
    assert "run-v1/evaluation/seeded-controls-proof.json" in inventory
    assert {
        f"run-v1/evaluation/seeded-{label}-{when}.json"
        for label in module.LABELS
        for when in ("before", "after")
    } <= inventory
    assert len(module.expected_resource_stages()) == 199


def test_actual_builder_payload_full27_passes_collector_preflight(
    tmp_path: Path,
) -> None:
    module = load("direct_map_collect_actual_builder")
    builder = load_file(
        HERE / "build_evaluation_bundle.py", "direct_map_builder_for_collector"
    )
    builder_tests = load_file(
        HERE / "test_build_evaluation_bundle.py", "direct_map_builder_fixture"
    )
    files = builder_tests.fixture(builder)
    historical = json.loads(files["historical_evaluation_config.json"])
    historical["helpers"] = {
        name: {"path": f"/accepted/{name}.py", "bytes": 1, "sha256": "a" * 64}
        for name in module.HELPERS
    }
    historical["lock"] = {
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        "device": 64769,
        "inode": 19190451,
    }
    historical["models"] = {
        "source": {
            "alias": "qwen3",
            "identity": "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
            "artifact_manifest_sha256": "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553",
            "load_dtype": "float16",
            "execution_dtype": "float32",
        },
        "target": {
            "alias": "granite",
            "identity": "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b",
            "artifact_manifest_sha256": "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a",
            "load_dtype": "bfloat16",
            "execution_dtype": "float32",
        },
    }
    files["historical_evaluation_config.json"] = dump(historical)
    built = builder.build_payload(files)
    config = built["config"]
    module.validate_config_contract(config, builder.REMOTE_ROOT)
    payloads = {
        **built["files"],
        "operate_evaluation.py": b"# frozen operator\n",
        "evaluation-code-review-v1.json": dump({"approved": True}),
    }
    assert len(payloads) == 27
    stage = tmp_path / "upload-v1"
    stage.mkdir()
    for name, raw in payloads.items():
        (stage / name).write_bytes(raw)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(builder.REMOTE_CODE),
        "contains_tensors": False,
        "files": {
            name: _binding(builder.REMOTE_CODE / name, raw)
            for name, raw in payloads.items()
        },
        **module.FLAGS,
    }
    installed = module.validate_upload_manifest(
        dump(manifest),
        stage,
        builder.REMOTE_CODE,
        payloads["protocol-gh200-v1.json"],
    )
    assert set(installed) == set(payloads)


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
        "schema": "qwen-granite-direct-map-quality-evaluation-runtime-controls/v1",
        "seed": 2026100222,
        "deterministic_algorithms": True,
        "cuda_visible_devices": "GPU-test",
        "cublas_workspace_config": ":4096:8",
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        **module.FLAGS,
    }
    admission = {
        "schema": "qwen-granite-direct-map-quality-evaluation-admission/v1",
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
    resources = [
        {"stage": stage, **resource} for stage in module.expected_resource_stages()
    ]
    records = [
        {
            "case_id": f"case-{index}",
            "file": {"path": f"/{index}.pt", "bytes": 1, "sha256": f"{index:064x}"},
        }
        for index in range(64)
    ]
    native_manifest = {
        "schema": "qwen-granite-direct-map-quality-native-reference-manifest/v1",
        "records": records,
        "files": 64,
        "bytes": 64,
        **module.FLAGS,
    }
    native_freeze = {
        "schema": "qwen-granite-direct-map-quality-native-references-frozen/v1",
        "manifest": {"bytes": 1, "sha256": "a" * 64},
        "cases": 64,
        "bytes": 64,
        "candidate_evaluation_observed": False,
        **module.FLAGS,
    }
    tensor_inventory = {
        "schema": "qwen-granite-direct-map-quality-evaluation-tensor-inventory/v1",
        "records": [
            {"case_id": row["case_id"], "file": row["file"]} for row in records
        ],
        "files": 64,
        "bytes": 64,
        **module.FLAGS,
    }
    seeded_controls = {
        label: {
            "mapping": module.MAPPINGS[label],
            "floating_state_sha256": "f" * 64,
            "before": {
                "path": f"/{label}-before.json",
                "bytes": 1,
                "sha256": "a" * 64,
            },
            "after": {
                "path": f"/{label}-after.json",
                "bytes": 1,
                "sha256": "a" * 64,
            },
            "frozen": True,
        }
        for label in module.LABELS
    }
    return {
        "admission": admission,
        "controls": controls,
        "resources": resources,
        "launch_pid": 7,
        "config": config,
        "result": {
            "seeded_controls": seeded_controls,
            "seeded_float_state_byte_identical": True,
        },
        "native_manifest": native_manifest,
        "native_freeze": native_freeze,
        "tensor_inventory": tensor_inventory,
        "seeded_controls": {
            label: ({"weights": "same"}, {"weights": "same"}) for label in module.LABELS
        },
        "seeded_proof": {
            "schema": "qwen-granite-direct-map-quality-seeded-controls-proof/v1",
            "candidate_order": list(module.LABELS),
            "controls": seeded_controls,
            "floating_state_byte_identical": True,
            "selected_maps_distinct": True,
            **module.FLAGS,
        },
        "run_started_unix": 0.5,
        "work_completed_unix": 300.0,
    }


def test_complete_serialized_runtime_proof_validates() -> None:
    module = load("repeat_collect_runtime_valid")
    proof = json.loads(json.dumps(runtime_fixture(module)))
    module.validate_runtime_evidence(**proof)
    assert len(proof["resources"]) == 199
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
        proof["resources"][1], proof["resources"][2] = (
            proof["resources"][2],
            proof["resources"][1],
        )
    elif tamper == "empty_owner":
        proof["resources"][0]["processes"] = []
    elif tamper == "wrong_own_sum":
        proof["resources"][0]["own_bytes"] += 1
    elif tamper == "allocator_cap":
        proof["resources"][0]["peak_reserved_bytes"] = (
            proof["config"]["cuda"]["allocator_limit_bytes"] + 1
        )
    elif tamper == "missing_runtime":
        del proof["controls"]["deterministic_algorithms"]
    elif tamper == "seed_changed":
        proof["seeded_controls"][module.LABELS[0]] = (
            {"weights": "same"},
            {"weights": "changed"},
        )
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


def _binding(path: Path, raw: bytes) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def remote_payload(
    module: ModuleType, remote_root: Path, installed: dict[str, str]
) -> bytes:
    attempt = remote_root / "attempt-v1"
    metadata = {
        name: (name + "\r\n").encode() for name in module.expected_metadata_inventory()
    }
    bindings = {name: _binding(attempt / name, raw) for name, raw in metadata.items()}
    stat_rows = [
        {
            "path": f"/tensor/{index}.pt",
            "bytes": 1,
            "device": 1,
            "inode": index + 1,
            "mtime_ns": 1,
        }
        for index in range(64)
    ]
    checkpoint_rows = [
        {
            "path": f"/checkpoint/{index}.pt",
            "bytes": 1,
            "device": 2,
            "inode": index + 1,
            "mtime_ns": 1,
        }
        for index in range(3)
    ]
    native = [
        {"path": row["path"], "bytes": 1, "sha256": f"{index:064x}"}
        for index, row in enumerate(stat_rows)
    ]
    closure = {
        "schema": "qwen-granite-direct-map-quality-evaluation-physical-closure/v1",
        "verdict": "PASS_DIRECT_MAP_QUALITY_EVALUATION_PHYSICAL_CLOSURE",
        "unix": 10.0,
        "config": {
            "path": str(remote_root / "code-v1/protocol-gh200-v1.json"),
            "bytes": 1,
            "sha256": installed["protocol-gh200-v1.json"],
        },
        "result": bindings["run-v1/result.json"],
        "work": bindings["run-v1/WORK-COMPLETE.json"],
        "exit": bindings["exit.json"],
        "installed": installed,
        "prehash_metadata_validated": True,
        "source_files_statted": 64,
        "source_stat_identities": stat_rows,
        "historical_source_files_rehashed": 0,
        "checkpoint_files_statted": 3,
        "checkpoint_stat_identities": checkpoint_rows,
        "historical_checkpoint_files_rehashed": 0,
        "new_native_reference_files_rehashed": 64,
        "new_native_reference_bytes_rehashed": 64,
        "native_reference_bindings": native,
        "native_reference_stat_identities": stat_rows,
        "task_pids_absent": [11, 12],
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
        "strict_zero_cleanup": True,
        "contains_tensors": False,
        "files": bindings,
        **module.FLAGS,
    }
    return json.dumps(
        {
            "files": {
                name: base64.b64encode(raw).decode() for name, raw in metadata.items()
            },
            "closure": closure,
        },
        sort_keys=True,
    ).encode()


def test_remote_payload_round_trips_raw_bytes_and_rejects_closure_tamper() -> None:
    module = load("matched_collect_decoder")
    remote = Path("/remote/evaluation-v1")
    installed = {
        "protocol-gh200-v1.json": "a" * 64,
        "evaluate_phase.py": "b" * 64,
        "collect_evaluation.py": "c" * 64,
    }
    raw = remote_payload(module, remote, installed)
    decoded, closure = module.decode_remote_payload(raw, installed, remote)
    assert decoded["run.log"].endswith(b"\r\n")
    assert len(decoded) == len(module.expected_metadata_inventory())
    assert closure["new_native_reference_files_rehashed"] == 64
    value = json.loads(raw)
    value["closure"]["source_files_statted"] = 63
    with pytest.raises(ValueError, match="transport inventory"):
        module.decode_remote_payload(json.dumps(value).encode(), installed, remote)


def test_actual_producer_shaped_metadata_replays_locally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load("direct_map_collect_full_replay")
    remote = Path("/remote/evaluation-v1")
    code = remote / "code-v1"
    attempt = remote / "attempt-v1"
    run = attempt / "run-v1"
    flags = module.FLAGS

    cases = [{"id": f"case-{index:02d}"} for index in range(64)]
    donors = {
        case["id"]: cases[(index + 1) % 64]["id"] for index, case in enumerate(cases)
    }
    monkeypatch.setattr(module, "validate_config_contract", lambda *_: None)
    monkeypatch.setattr(module, "validate_dev_contract", lambda _data: (cases, donors))
    monkeypatch.setattr(
        module, "validate_measurement_row", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(module, "validate_token_proofs", lambda *_args, **_kwargs: None)

    def stat_row(path: str, inode: int) -> dict[str, Any]:
        return {
            "path": path,
            "bytes": 1,
            "device": 1,
            "inode": inode,
            "mtime_ns": 1,
        }

    source_stats = [
        stat_row(f"/source/{index:02d}.pt", index + 1) for index in range(64)
    ]
    checkpoint_keys = (
        "pure_kl_control_endpoint_03456_checkpoint",
        "direct_map_endpoint_03456_checkpoint",
        "seeded_untrained_checkpoint",
    )
    checkpoint_stats = [
        stat_row(f"/checkpoint/{index}.pt", 100 + index) for index in range(3)
    ]
    native_stats = [
        stat_row(str(run / f"native/{index:02d}.pt"), 200 + index)
        for index in range(64)
    ]
    native_bindings = [
        {"path": row["path"], "bytes": 1, "sha256": f"{index:064x}"}
        for index, row in enumerate(native_stats)
    ]
    data_raw = dump({"fixture": "DEV64"})
    source_raw = dump(
        {
            "schema": "qwen-granite-direct-map-quality-source-combined-manifest/v1",
            "records": [
                {
                    "case_id": case["id"],
                    "file": {"path": source_stats[index]["path"]},
                    "stat_identity": source_stats[index],
                }
                for index, case in enumerate(cases)
            ],
        }
    )
    model_raw = dump({"accepted": "Granite"})
    runtime = runtime_fixture(module)
    config: dict[str, Any] = {
        "data": _binding(code / "data.json", data_raw),
        "source_manifest": _binding(code / "source-manifest.json", source_raw),
        "accepted_target_model_manifest": _binding(code / "model.json", model_raw),
        "historical_training_physical_closure": {"sha256": "1" * 64},
        "training_physical_closure": {"sha256": "2" * 64},
        "models": {"target": {"artifact_manifest_sha256": "3" * 64}},
        "cuda": runtime["config"]["cuda"],
        "tensor_budget": runtime["config"]["tensor_budget"],
        "code": {"launcher": {"path": str(code / "launch_evaluation.py")}},
    }
    for key, row in zip(checkpoint_keys, checkpoint_stats, strict=True):
        config[key] = {"path": row["path"]}
    anchor_raw = dump(
        {
            "schema": "qwen-granite-direct-map-quality-evaluation-checkpoint-stat-anchors/v1",
            "historical_training_physical_closure_sha256": "1" * 64,
            "training_physical_closure_sha256": "2" * 64,
            "historical_files_hashed": 0,
            "files": checkpoint_stats,
            **flags,
        }
    )
    config["checkpoint_stat_identities"] = _binding(code / "anchors.json", anchor_raw)
    config_raw = dump(config)
    config_sha = hashlib.sha256(config_raw).hexdigest()
    decoded: dict[str, bytes] = {}

    def put(name: str, value: Any) -> dict[str, Any]:
        raw = value if isinstance(value, bytes) else dump(value)
        decoded[name] = raw
        return _binding(attempt / name, raw)

    put(
        "dispatch.json",
        {
            "schema": "qwen-granite-direct-map-quality-evaluation-dispatch/v1",
            "monitor_pid": 12,
            "unix": 0.1,
            "config_sha256": config_sha,
            "output": str(run),
            **flags,
        },
    )
    put(
        "monitor-launch.json",
        {
            "schema": "qwen-granite-direct-map-quality-evaluation-monitor-launch/v1",
            "monitor_pid": 12,
            "unix": 0.1,
            "config_sha256": config_sha,
            "output": str(run),
            "arguments": [
                "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
                str(code / "launch_evaluation.py"),
                "--config",
                str(code / "protocol-gh200-v1.json"),
                "--config-sha256",
                config_sha,
                "--monitor",
            ],
            **flags,
        },
    )
    put("monitor.log", b"")
    launch = {
        "pid": 11,
        "monitor_pid": 12,
        "started_unix": 0.2,
        "timeout_seconds": 600,
        "config_sha256": config_sha,
        "cublas_workspace_config": ":4096:8",
        **flags,
    }
    put("launch.json", launch)
    put("run.log", b"")
    put(
        "exit.json",
        {
            **launch,
            "finished_unix": 4.0,
            "returncode": 0,
            "timed_out": False,
            "signals_received": [],
            "signals_sent": [],
            "child_reaped": True,
        },
    )
    put(
        "run-v1/RUN.json",
        {
            "schema": "qwen-granite-direct-map-quality-evaluation-run/v1",
            "pid": 11,
            "started_unix": 0.5,
            "config_sha256": config_sha,
            "worker_id": "gh200",
        },
    )
    for row in runtime["resources"]:
        row["processes"][0]["pid"] = 11
    put("run-v1/admission.json", runtime["admission"])
    put("run-v1/runtime-controls.json", runtime["controls"])
    put("run-v1/resources.jsonl", b"".join(dump(row) for row in runtime["resources"]))
    put("run-v1/model-before.json", model_raw)
    put("run-v1/model-after.json", model_raw)
    put(
        "run-v1/cleanup.json",
        {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
    )
    native_manifest = {
        "schema": "qwen-granite-direct-map-quality-native-reference-manifest/v1",
        "records": [
            {"case_id": case["id"], "file": native_bindings[index]}
            for index, case in enumerate(cases)
        ],
        "files": 64,
        "bytes": 64,
        **flags,
    }
    native_manifest_binding = put("run-v1/native/references.json", native_manifest)
    native_freeze = {
        "schema": "qwen-granite-direct-map-quality-native-references-frozen/v1",
        "manifest": native_manifest_binding,
        "cases": 64,
        "bytes": 64,
        "candidate_evaluation_observed": False,
        **flags,
    }
    native_freeze_binding = put(
        "run-v1/native/NATIVE-REFERENCES-FROZEN.json", native_freeze
    )
    checkpoint_binding = put(
        "run-v1/checkpoint-identities.json",
        {
            "schema": "qwen-granite-direct-map-quality-evaluation-checkpoint-identities/v1",
            "before": dict(zip(checkpoint_keys, checkpoint_stats, strict=True)),
            "after": dict(zip(checkpoint_keys, checkpoint_stats, strict=True)),
            "unchanged": True,
            **flags,
        },
    )
    inventory = {
        "schema": "qwen-granite-direct-map-quality-evaluation-tensor-inventory/v1",
        "records": [
            {"case_id": case["id"], "file": native_bindings[index]}
            for index, case in enumerate(cases)
        ],
        "files": 64,
        "bytes": 64,
        **flags,
    }
    inventory_binding = put("run-v1/tensor-inventory.json", inventory)
    evaluations: dict[str, Any] = {}
    seeded: dict[str, Any] = {}
    for label in module.LABELS:
        before = put(
            f"run-v1/evaluation/{label}-adapter-before.json", {"adapter": label}
        )
        after = put(f"run-v1/evaluation/{label}-adapter-after.json", {"adapter": label})
        measurements = put(
            f"run-v1/evaluation/{label}-measurements.jsonl",
            b"".join(dump({}) for _ in cases),
        )
        evaluations[label] = {
            "label": label,
            "rows": 64,
            "measurements": measurements,
            "adapter_before": before,
            "adapter_after": after,
            "adapter_frozen": True,
            "evaluation_seconds": 1.0,
            "case_ids": [case["id"] for case in cases],
            **flags,
        }
        seeded_before = put(
            f"run-v1/evaluation/seeded-{label}-before.json", {"seeded": True}
        )
        seeded_after = put(
            f"run-v1/evaluation/seeded-{label}-after.json", {"seeded": True}
        )
        seeded[label] = {
            "mapping": module.MAPPINGS[label],
            "floating_state_sha256": "f" * 64,
            "before": seeded_before,
            "after": seeded_after,
            "frozen": True,
        }
    seeded_proof = {
        "schema": "qwen-granite-direct-map-quality-seeded-controls-proof/v1",
        "candidate_order": list(module.LABELS),
        "controls": seeded,
        "floating_state_byte_identical": True,
        "selected_maps_distinct": True,
        **flags,
    }
    seeded_proof_binding = put(
        "run-v1/evaluation/seeded-controls-proof.json", seeded_proof
    )
    result = {
        "schema": "qwen-granite-direct-map-quality-evaluation-result/v1",
        "config_sha256": config_sha,
        "native_references": native_manifest_binding,
        "native_references_frozen": native_freeze_binding,
        "tensor_inventory": inventory_binding,
        "checkpoint_identities": checkpoint_binding,
        "seeded_controls": seeded,
        "seeded_controls_proof": seeded_proof_binding,
        "seeded_float_state_byte_identical": True,
        "candidate_order": list(module.LABELS),
        "native_references_frozen_before_candidates": True,
        "evaluations": evaluations,
        "resources": _binding(
            run / "resources.jsonl", decoded["run-v1/resources.jsonl"]
        ),
        "model_before": _binding(run / "model-before.json", model_raw),
        "model_after": _binding(run / "model-after.json", model_raw),
        "cleanup": _binding(run / "cleanup.json", decoded["run-v1/cleanup.json"]),
        "strict_zero": True,
        "evaluation_rows": 128,
        "training_performed": False,
        "dev_evaluation_performed": True,
        **flags,
    }
    result_binding = put("run-v1/result.json", result)
    put(
        "run-v1/WORK-COMPLETE.json",
        {
            "schema": "qwen-granite-direct-map-quality-evaluation-work-complete/v1",
            "pid": 11,
            "completed_unix": 3.0,
            "config_sha256": config_sha,
            "result": result_binding,
            "flags": flags,
        },
    )
    assert set(decoded) == module.expected_metadata_inventory()
    receipt = {
        "config": _binding(code / "protocol-gh200-v1.json", config_raw),
        "source_stat_identities": source_stats,
        "checkpoint_stat_identities": checkpoint_stats,
        "native_reference_stat_identities": native_stats,
        "native_reference_bindings": native_bindings,
        "task_pids_absent": [11, 12],
    }
    module.validate_decoded_metadata(
        decoded,
        receipt,
        config_raw,
        remote,
        {
            "data": data_raw,
            "source_manifest": source_raw,
            "checkpoint_stat_identities": anchor_raw,
            "accepted_target_model_manifest": model_raw,
        },
    )


def test_runtime_rejects_negative_counter_impossible_time_and_duplicate_owner() -> None:
    module = load("matched_collect_runtime_hostiles")
    for mutation in ("negative", "time", "owner"):
        proof = deepcopy(runtime_fixture(module))
        if mutation == "negative":
            proof["resources"][0]["allocated_bytes"] = -1
        elif mutation == "time":
            proof["resources"][0]["unix"] = proof["work_completed_unix"] + 1
        else:
            proof["resources"][0]["processes"].append({"pid": 7, "used_bytes": 0})
        with pytest.raises(ValueError, match="resource evidence"):
            module.validate_runtime_evidence(**proof)


def test_metadata_publication_is_exclusive_and_recovery_response_is_reusable(
    tmp_path: Path,
) -> None:
    module = load("matched_collect_publish")
    destination = tmp_path / "retrieved-evaluation-v1"
    identity = module.publish_metadata_tree(destination, {"run.log": b"raw\r\n"})
    assert (destination / "run.log").read_bytes() == b"raw\r\n"
    with pytest.raises(FileExistsError):
        module.publish_metadata_tree(destination, {"run.log": b"other"})
    module.rollback_published_tree(destination, identity)
    assert not destination.exists()
    response = tmp_path / "evaluation-collector-response-v1.json"
    module.publish_exclusive(response, b"remote response")
    assert module.read_regular(response) == b"remote response"


def test_metadata_publication_rejects_postrename_content_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load("matched_collect_publish_swap")
    destination = tmp_path / "retrieved-evaluation-v1"
    original_rename = module.rename_directory_exclusive

    def rename_then_swap(source: Path, target: Path) -> None:
        original_rename(source, target)
        (target / "run.log").write_bytes(b"forged")

    monkeypatch.setattr(module, "rename_directory_exclusive", rename_then_swap)
    with pytest.raises(RuntimeError, match="content changed"):
        module.publish_metadata_tree(destination, {"run.log": b"trusted"})
    assert (destination / "run.log").read_bytes() == b"forged"


def test_collection_publication_rechecks_tree_after_receipt_and_preserves_competitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load("matched_collect_cross_publication_swap")
    destination = tmp_path / "retrieved-evaluation-v1"
    receipt = tmp_path / "evaluation-physical-closure-v1.json"
    displaced = tmp_path / "displaced-owned-tree"
    original_publish = module.publish_exclusive

    def publish_receipt_after_swap(path: Path, raw: bytes) -> tuple[int, int]:
        if path == receipt:
            destination.rename(displaced)
            destination.mkdir()
            (destination / "run.log").write_bytes(b"competitor")
        return original_publish(path, raw)

    monkeypatch.setattr(module, "publish_exclusive", publish_receipt_after_swap)
    with pytest.raises(RuntimeError, match="unowned evaluation metadata tree"):
        module.publish_collection(
            destination,
            {"run.log": b"trusted"},
            receipt,
            b"receipt\n",
        )
    assert (destination / "run.log").read_bytes() == b"competitor"
    assert not receipt.exists()
    assert (displaced / "run.log").read_bytes() == b"trusted"


def test_durable_claim_rejects_tamper_and_symlink(tmp_path: Path) -> None:
    module = load("matched_collect_claim")
    remote = Path("/remote/evaluation-v1")
    raw = module.claim_payload({"protocol-gh200-v1.json": "a" * 64}, b"{}\n", remote)
    claim = tmp_path / "evaluation-collector-once.claim"
    module.publish_exclusive(claim, raw)
    identity = module.read_claim(claim, raw)
    module.revalidate_identity(claim, identity)
    replacement = tmp_path / "replacement.claim"
    replacement.write_bytes(b"x" * len(raw))
    replacement.replace(claim)
    with pytest.raises(RuntimeError, match="claim changed"):
        module.read_claim(claim, raw)
    claim.unlink()
    claim.symlink_to(replacement)
    with pytest.raises((OSError, ValueError)):
        module.read_claim(claim, raw)


def test_actual_embedded_remote_transport_suffix_reaches_local_decoder(
    tmp_path: Path,
) -> None:
    module = load("matched_collect_embedded")
    remote = tmp_path / "remote-evaluation"
    attempt = remote / "attempt-v1"
    run = attempt / "run-v1"
    code = remote / "code-v1"
    code.mkdir(parents=True)
    config_path = code / "protocol-gh200-v1.json"
    config_path.write_bytes(b"{}\n")
    for name in module.expected_metadata_inventory():
        path = attempt / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((name + "\r\n").encode())

    def statid(path: Path) -> dict[str, Any]:
        value = path.stat()
        return {
            "path": str(path),
            "bytes": value.st_size,
            "device": value.st_dev,
            "inode": value.st_ino,
            "mtime_ns": value.st_mtime_ns,
        }

    def bind(path: Path) -> dict[str, Any]:
        return _binding(path, path.read_bytes())

    source_records: dict[str, Any] = {}
    cases: list[dict[str, str]] = []
    dev_records: list[dict[str, Any]] = []
    declared: list[Path] = []
    for index in range(64):
        case_id = f"dev-{index:02d}"
        source = tmp_path / f"source-{index:02d}.pt"
        source.write_bytes(b"source")
        cases.append({"id": case_id})
        source_records[case_id] = {
            "file": {"path": str(source)},
            "stat_identity": statid(source),
        }
        native = run / "native" / f"{index:02d}.pt"
        native.parent.mkdir(parents=True, exist_ok=True)
        native.write_bytes(f"native-{index}".encode())
        declared.append(native)
        dev_records.append({"case_id": case_id, "file": bind(native)})
    checkpoint_stats: dict[str, Any] = {}
    config: dict[str, Any] = {"cuda": {"external_owner_baseline": []}}
    for key in (
        "pure_kl_control_endpoint_03456_checkpoint",
        "direct_map_endpoint_03456_checkpoint",
        "seeded_untrained_checkpoint",
    ):
        path = tmp_path / f"{key}.pt"
        path.write_bytes(b"checkpoint")
        config[key] = {"path": str(path)}
        checkpoint_stats[key] = statid(path)
    lock = tmp_path / "gpu.lock"
    lock.touch()
    lock_stat = lock.stat()
    config["lock"] = {
        "path": str(lock),
        "device": lock_stat.st_dev,
        "inode": lock_stat.st_ino,
    }
    installed = {"protocol-gh200-v1.json": hashlib.sha256(b"{}\n").hexdigest()}
    pids = {999991, 999992}
    source = module.REMOTE_CHECK
    tail = source[source.index("metadata={};metadata_bindings={}") :]

    class FakeSubprocess:
        @staticmethod
        def check_output(*_args: Any, **_kwargs: Any) -> str:
            return ""

    output = io.StringIO()
    snapshot_cache: dict[str, bytes] = {}

    def snapshot(path: Path) -> bytes:
        key = str(path)
        if key not in snapshot_cache:
            snapshot_cache[key] = path.read_bytes()
        return snapshot_cache[key]

    def snapshot_bind(path: Path) -> dict[str, Any]:
        return _binding(path, snapshot(path))

    namespace = {
        "base64": base64,
        "hashlib": hashlib,
        "json": json,
        "pathlib": __import__("pathlib"),
        "signal": __import__("signal"),
        "sys": sys,
        "time": __import__("time"),
        "os": __import__("os"),
        "fcntl": __import__("fcntl"),
        "subprocess": FakeSubprocess,
        "attempt": attempt,
        "root": remote,
        "config_sha": hashlib.sha256(b"{}\n").hexdigest(),
        "run": run,
        "config_path": config_path,
        "installed": installed,
        "raw": lambda path: path.read_bytes(),
        "snapshot": snapshot,
        "snapshot_bind": snapshot_bind,
        "revalidate_snapshots": lambda: None,
        "bind": bind,
        "statid": statid,
        "collector": module,
        "declared": declared,
        "dev_stats": [statid(path) for path in declared],
        "dev_records": dev_records,
        "source_stats": [row["stat_identity"] for row in source_records.values()],
        "inputs": {
            "dev": cases,
            "source_by_id": source_records,
            "checkpoint_stats": checkpoint_stats,
        },
        "config": config,
        "cuda": config["cuda"],
        "launch": {"pid": 999991, "monitor_pid": 999992},
        "pids": pids,
        "FLAGS": module.FLAGS,
    }
    with contextlib.redirect_stdout(output):
        exec(compile(tail, "<embedded-evaluation-remote-suffix>", "exec"), namespace)
    decoded, closure = module.decode_remote_payload(
        output.getvalue().encode(), installed, remote
    )
    assert set(decoded) == module.expected_metadata_inventory()
    assert closure["new_native_reference_files_rehashed"] == 64
    assert closure["source_files_statted"] == 64


def test_serialized_result_evaluation_map_order_does_not_override_candidate_order() -> (
    None
):
    module = load("matched_collect_sorted_result")
    result = {
        "candidate_order": list(module.LABELS),
        "evaluations": {label: {} for label in module.LABELS},
    }
    parsed = json.loads(json.dumps(result, sort_keys=True))
    assert list(parsed["evaluations"]) == [
        "direct_map_endpoint_03456",
        "pure_kl_control_endpoint_03456",
    ]
    assert parsed["candidate_order"] == list(module.LABELS)
    assert "set(evaluations)!=set(LABELS)" in module.REMOTE_CHECK
    assert "list(evaluations)!=list(LABELS)" not in module.REMOTE_CHECK


def test_actual_builder_remote_manifest_resolves_bytes_from_local_upload_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load("matched_collect_manifest")
    stage = tmp_path / "upload-v1"
    stage.mkdir()
    remote_code = Path(
        "/home/ubuntu/model-mesh-20260926/qwen-granite-direct-map-quality-v1/evaluation-v1/code-v1"
    )
    files: dict[str, Any] = {}
    for name in (
        "evaluate_phase.py",
        "collect_evaluation.py",
        "protocol-gh200-v1.json",
    ):
        raw = b"{}\n" if name == "protocol-gh200-v1.json" else (name + "\n").encode()
        (stage / name).write_bytes(raw)
        files[name] = _binding(remote_code / name, raw)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(remote_code),
        "contains_tensors": False,
        "files": files,
        **module.FLAGS,
    }
    monkeypatch.setattr(module, "validate_config_contract", lambda *_: None)
    with pytest.raises(ValueError, match="inventory"):
        module.validate_upload_manifest(
            json.dumps(manifest).encode(), stage, remote_code
        )


def test_remote_metadata_snapshot_survives_same_size_atomic_replacement(
    tmp_path: Path,
) -> None:
    module = load("matched_collect_snapshot")
    source = module.REMOTE_CHECK
    block = source[
        source.index("def raw_with_identity(path):") : source.index("def statid(path):")
    ]
    namespace = {
        "os": __import__("os"),
        "hashlib": hashlib,
        "pathlib": __import__("pathlib"),
    }
    exec(compile(block, "<remote-snapshot-cache>", "exec"), namespace)
    path = tmp_path / "result.json"
    path.write_bytes(b'{"value":1}\n')
    original = namespace["snapshot"](path)
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(b'{"value":2}\n')
    replacement.replace(path)
    assert namespace["snapshot"](path) == original
    assert path.read_bytes() != original
    with pytest.raises(RuntimeError, match="snapshotted input changed"):
        namespace["revalidate_snapshots"]()


def test_decode_failure_reuses_persisted_remote_response_without_second_hash_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = load("matched_collect_recovery")
    remote = Path("/remote/evaluation-v1")
    stage = tmp_path / "upload-v1"
    stage.mkdir()
    files: dict[str, Any] = {}
    for name in (
        "evaluate_phase.py",
        "collect_evaluation.py",
        "protocol-gh200-v1.json",
    ):
        raw = b"{}\n" if name == "protocol-gh200-v1.json" else (name + "\n").encode()
        (stage / name).write_bytes(raw)
        files[name] = _binding(remote / "code-v1" / name, raw)
    (tmp_path / "upload-manifest-v1.json").write_text(
        json.dumps(
            {
                "schema": "selected-layer-upload/v1",
                "remote_directory": str(remote / "code-v1"),
                "contains_tensors": False,
                "files": files,
                **module.FLAGS,
            }
        )
    )
    installed = {name: value["sha256"] for name, value in files.items()}
    response = remote_payload(module, remote, installed)
    calls = 0

    def remote_call(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return type("Response", (), {"stdout": response.decode()})()

    fake = type(
        "Operate",
        (),
        {
            "REMOTE": remote,
            "transport": staticmethod(
                lambda: type(
                    "Transport", (), {"_remote_python": staticmethod(remote_call)}
                )()
            ),
        },
    )
    monkeypatch.setitem(sys.modules, "operate_evaluation", fake)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(
        module,
        "validate_upload_manifest",
        lambda *_args, **_kwargs: installed,
    )
    # This test isolates response persistence/retry; the complete metadata replay
    # is exercised separately with all real producer-shaped records.
    monkeypatch.setattr(module, "staged_replay_inputs", lambda *_: {})
    replay_calls = []
    monkeypatch.setattr(
        module, "validate_decoded_metadata", lambda *args: replay_calls.append(args)
    )
    original_decode = module.decode_remote_payload
    failures = 0

    def fail_once(*args: Any, **kwargs: Any) -> Any:
        nonlocal failures
        failures += 1
        if failures == 1:
            raise ValueError("injected local decoder failure")
        return original_decode(*args, **kwargs)

    monkeypatch.setattr(module, "decode_remote_payload", fail_once)
    with pytest.raises(ValueError, match="decoder failure"):
        module._collect()
    recovery = tmp_path / "evaluation-collector-response-v1.json"
    assert recovery.read_bytes() == response
    assert calls == 1
    module._collect()
    assert calls == 1
    assert len(replay_calls) == 1
    assert (tmp_path / "evaluation-physical-closure-v1.json").is_file()
    assert (tmp_path / "retrieved-evaluation-v1/run.log").is_file()
