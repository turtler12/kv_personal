from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, Mapping

import pytest

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[2]


def load(name: str = "bridge_eval_test") -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, HERE / "evaluate_bridge.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixed_contract_and_exact_top_keys() -> None:
    module = load()
    assert module.LABEL == "current_endpoint_00576"
    assert (module.TIMEOUT, module.INNER_TIMEOUT) == (900, 780)
    assert (
        module.CONFIG_SCHEMA == "qwen-granite-repeat-pass-bridge-evaluation-config/v1"
    )
    assert (
        module.RESULT_SCHEMA == "qwen-granite-repeat-pass-bridge-evaluation-result/v1"
    )
    assert (
        module.CPU_SCHEMA
        == "qwen-granite-repeat-pass-bridge-evaluation-cpu-validation/v1"
    )
    assert module.TOP_KEYS == {
        "schema",
        "worker_id",
        "seed",
        "helpers",
        "models",
        "manifest",
        "dimensions",
        "parity",
        "tensor_budget",
        "cuda",
        "lock",
        "timeout_seconds",
        "inner_timeout_seconds",
        "output_root",
        "flags",
        "plan",
        "plan_approval",
        "prospective_inputs",
        "code",
        "fresh_dev_cases",
        "fresh_dev_acceptance",
        "dev_capture_acceptance",
        "dev_capture_result",
        "dev_capture_physical_closure",
        "dev_source_manifest",
        "repeat_evaluation_config",
        "repeat_evaluation_result",
        "repeat_evaluation_physical_closure",
        "repeat_evaluation_acceptance",
        "accepted_checkpoint_identities",
        "accepted_tensor_inventory",
        "dev_native_references",
        "dev_native_references_frozen",
        "endpoint_00576_training_acceptance",
        "endpoint_00576_training_result",
        "endpoint_00576_training_physical_closure",
        "endpoint_00576_frozen",
        "current_endpoint_00576_metadata",
        "current_endpoint_00576_checkpoint",
        "accepted_seeded_control_identity",
        "seeded_untrained_metadata",
        "seeded_untrained_checkpoint",
        "accepted_target_model_manifest",
    }
    assert (
        "/qwen-granite-repeat-pass-bridge-v1/evaluation-v1/attempt-v1"
        in (HERE / "evaluate_bridge.py").read_text()
    )


def test_real_plan_inputs_review_and_seeded_triple_stat_anchor() -> None:
    module = load("bridge_plan_inputs")
    plan = STUDY / "PLAN.md"
    prospective = json.loads((STUDY / "prospective-inputs-v1.json").read_text())
    review = json.loads((STUDY / "prospective-plan-review-v1.json").read_text())
    evidence = prospective["accepted_evidence_bindings"]
    assert review["verdict"] == "APPROVE_FIXED_REPEAT_PASS_BRIDGE_PLAN"
    assert review["plan"]["sha256"] == module.sha256(plan)
    assert review["prospective_inputs"]["sha256"] == module.sha256(
        STUDY / "prospective-inputs-v1.json"
    )
    assert prospective["historical_tensor_policy"]["historical_tensor_files"] == 130
    assert prospective["historical_tensor_policy"]["checkpoint_files"] == 2
    seeded = prospective["seeded_control"]["checkpoint_original_stat_identity"]
    identity = json.loads(
        (ROOT / evidence["accepted_seeded_control_metadata"]["path"]).read_text()
    )
    checkpoints = json.loads(
        (ROOT / evidence["accepted_checkpoint_identities"]["path"]).read_text()
    )
    physical = json.loads(
        (ROOT / evidence["repeat_evaluation_physical_closure"]["path"]).read_text()
    )
    assert seeded == identity["accepted"]
    assert seeded == checkpoints["before"]["seeded_untrained_checkpoint"]
    assert seeded == checkpoints["after"]["seeded_untrained_checkpoint"]
    assert seeded in physical["checkpoint_stat_identities"]


def test_real_metadata_prerequisites_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    module = load("bridge_real_prerequisites")
    base = ROOT / "results/four-model-communication-20260926"

    def bound(relative: str) -> dict[str, Any]:
        return module.binding(base / relative)

    config = {
        "plan": bound("qwen-granite-repeat-pass-bridge-v1/PLAN.md"),
        "plan_approval": bound(
            "qwen-granite-repeat-pass-bridge-v1/prospective-plan-review-v1.json"
        ),
        "prospective_inputs": bound(
            "qwen-granite-repeat-pass-bridge-v1/prospective-inputs-v1.json"
        ),
        "fresh_dev_cases": bound(
            "qwen-granite-repeat-pass-v1/data-v1/fresh-dev-cases-v1.json"
        ),
        "fresh_dev_acceptance": bound(
            "qwen-granite-repeat-pass-v1/data-v1/fresh-dev-independent-acceptance-v1.json"
        ),
        "dev_capture_acceptance": bound(
            "qwen-granite-repeat-pass-v1/capture-v1/capture-independent-acceptance-v1.json"
        ),
        "dev_capture_result": bound(
            "qwen-granite-repeat-pass-v1/capture-v1/retrieved-capture-v1/run-v1/result.json"
        ),
        "dev_capture_physical_closure": bound(
            "qwen-granite-repeat-pass-v1/capture-v1/capture-physical-closure-v1.json"
        ),
        "dev_source_manifest": bound(
            "qwen-granite-repeat-pass-v1/capture-v1/retrieved-capture-v1/run-v1/source/combined-manifest.json"
        ),
        "repeat_evaluation_config": bound(
            "qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/protocol-gh200-v1.json"
        ),
        "repeat_evaluation_result": bound(
            "qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/retrieved-evaluation-v1/run-v1/result.json"
        ),
        "repeat_evaluation_physical_closure": bound(
            "qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/evaluation-physical-closure-v1.json"
        ),
        "repeat_evaluation_acceptance": bound(
            "qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/evaluation-independent-acceptance-v1.json"
        ),
        "accepted_checkpoint_identities": bound(
            "qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/retrieved-evaluation-v1/run-v1/checkpoint-identities.json"
        ),
        "accepted_tensor_inventory": bound(
            "qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/retrieved-evaluation-v1/run-v1/tensor-inventory.json"
        ),
        "dev_native_references": bound(
            "qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/retrieved-evaluation-v1/run-v1/native/references.json"
        ),
        "dev_native_references_frozen": bound(
            "qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/retrieved-evaluation-v1/run-v1/native/NATIVE-REFERENCES-FROZEN.json"
        ),
        "endpoint_00576_training_acceptance": bound(
            "qwen-granite-coverage-extension-v1/training-v1/training-independent-acceptance-v1.json"
        ),
        "endpoint_00576_training_result": bound(
            "qwen-granite-coverage-extension-v1/training-v1/retrieved-training-v1/run-v1/result.json"
        ),
        "endpoint_00576_training_physical_closure": bound(
            "qwen-granite-coverage-extension-v1/training-v1/training-physical-closure-v1.json"
        ),
        "endpoint_00576_frozen": bound(
            "qwen-granite-coverage-extension-v1/training-v1/retrieved-training-v1/run-v1/training/ENDPOINT-FROZEN.json"
        ),
        "current_endpoint_00576_metadata": bound(
            "qwen-granite-coverage-extension-v1/training-v1/retrieved-training-v1/run-v1/training/adapter-endpoint-00576.json"
        ),
        "accepted_seeded_control_identity": bound(
            "qwen-granite-coverage-960-v1/training-v1/retrieved-training-v1/run-v1/training/seeded-control-identity.json"
        ),
        "seeded_untrained_metadata": bound(
            "qwen-granite-coverage-960-v1/training-v1/upload-v1/seeded-control-metadata.json"
        ),
        "accepted_target_model_manifest": bound(
            "qwen-granite-coverage-960-v1/training-v1/upload-v1/accepted-target-model-manifest.json"
        ),
    }
    endpoint = json.loads(
        Path(config["current_endpoint_00576_metadata"]["path"]).read_text()
    )
    seeded = json.loads(Path(config["seeded_untrained_metadata"]["path"]).read_text())
    config["current_endpoint_00576_checkpoint"] = endpoint["checkpoint"]
    config["seeded_untrained_checkpoint"] = seeded["checkpoint"]

    stats: dict[str, dict[str, Any]] = {}
    source = json.loads(Path(config["dev_source_manifest"]["path"]).read_text())[
        "records"
    ]
    for record in source:
        stats[record["file"]["path"]] = record["stat_identity"]
    physical = json.loads(
        Path(config["repeat_evaluation_physical_closure"]["path"]).read_text()
    )
    for stat in (
        physical["native_reference_stat_identities"]
        + physical["checkpoint_stat_identities"]
    ):
        stats[stat["path"]] = stat
    training_physical = json.loads(
        Path(config["endpoint_00576_training_physical_closure"]["path"]).read_text()
    )
    stats[training_physical["endpoint_stat"]["path"]] = training_physical[
        "endpoint_stat"
    ]

    accepted_rows = {
        "/home/ubuntu/model-mesh-20260926/qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/attempt-v1/run-v1/evaluation/dev-accepted_endpoint_01536-measurements.jsonl": base
        / "qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/retrieved-evaluation-v1/run-v1/evaluation/dev-accepted_endpoint_01536-measurements.jsonl",
        "/home/ubuntu/model-mesh-20260926/qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/attempt-v1/run-v1/evaluation/dev-repeat_pass_endpoint_02496-measurements.jsonl": base
        / "qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/retrieved-evaluation-v1/run-v1/evaluation/dev-repeat_pass_endpoint_02496-measurements.jsonl",
    }
    original_check = module.check

    def checked(value: Mapping[str, Any]) -> Path:
        local = accepted_rows.get(str(value.get("path")))
        if local is None:
            return original_check(value)
        assert local.stat().st_size == value["bytes"]
        assert module.sha256(local) == value["sha256"]
        return local

    monkeypatch.setattr(module, "check", checked)
    monkeypatch.setattr(module, "stat_check", lambda value: Path(value["path"]))
    monkeypatch.setattr(module, "stat_identity", lambda path: stats[str(path)])
    replay = module.validate_prerequisites(config)
    assert len(replay["dev_cases"]) == 64
    assert len(replay["dev_source_records"]) == 64
    assert len(replay["native_records"]) == 64
    assert set(replay["checkpoint_stats"]) == {
        "current_endpoint_00576_checkpoint",
        "seeded_untrained_checkpoint",
    }


def accepted_row() -> tuple[dict[str, Any], dict[str, Any], str]:
    payload = json.loads(
        (
            ROOT
            / "results/four-model-communication-20260926/qwen-granite-repeat-pass-v1/data-v1/fresh-dev-cases-v1.json"
        ).read_text()
    )
    cases = payload["cases"]
    row_path = (
        ROOT
        / "results/four-model-communication-20260926/qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/retrieved-evaluation-v1/run-v1/evaluation/dev-accepted_endpoint_01536-measurements.jsonl"
    )
    row = json.loads(row_path.read_text().splitlines()[0])
    return row, cases[0], payload["wrong_source_ids"][cases[0]["id"]]


def test_real_accepted_measurement_row_validates_and_hostiles_fail() -> None:
    module = load("bridge_row_validation")
    row, case, donor = accepted_row()
    module.validate_measurement_row(row, case, donor)
    bad = json.loads(json.dumps(row))
    bad["parity"]["argmax_matches"] = 63
    with pytest.raises(module.EvaluationPhaseError, match="parity"):
        module.validate_measurement_row(bad, case, donor)
    bad = json.loads(json.dumps(row))
    del bad["arms"]["physical_source_zero"]
    with pytest.raises(module.EvaluationPhaseError, match="provenance"):
        module.validate_measurement_row(bad, case, donor)
    bad = json.loads(json.dumps(row))
    bad["arms"]["physical_source_zero"]["evidence"]["control_proof"][
        "nonzero_values"
    ] = 1
    with pytest.raises(module.EvaluationPhaseError, match="source-zero"):
        module.validate_measurement_row(bad, case, donor)


def test_wrong_source_alignment_method_matches_exact_geometry() -> None:
    module = load("bridge_wrong_source_geometry")
    payload = json.loads(
        (
            ROOT
            / "results/four-model-communication-20260926/qwen-granite-repeat-pass-v1/data-v1/fresh-dev-cases-v1.json"
        ).read_text()
    )
    cases = {case["id"]: case for case in payload["cases"]}
    row_path = (
        ROOT
        / "results/four-model-communication-20260926/qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/retrieved-evaluation-v1/run-v1/evaluation/dev-accepted_endpoint_01536-measurements.jsonl"
    )
    rows = [json.loads(line) for line in row_path.read_text().splitlines()]
    by_method = {
        row["arms"]["within_bucket_wrong_source"]["evidence"]["control_proof"][
            "method"
        ]: row
        for row in rows
    }
    assert set(by_method) == {
        "identity_clone",
        "linear_interpolate_align_corners_false",
    }
    for method, row in by_method.items():
        case_id = row["case_id"]
        donor = payload["wrong_source_ids"][case_id]
        module.validate_measurement_row(row, cases[case_id], donor)

        wrong_method = json.loads(json.dumps(row))
        control = wrong_method["arms"]["within_bucket_wrong_source"]["evidence"][
            "control_proof"
        ]
        control["method"] = (
            "linear_interpolate_align_corners_false"
            if method == "identity_clone"
            else "identity_clone"
        )
        with pytest.raises(module.EvaluationPhaseError, match="wrong-source"):
            module.validate_measurement_row(wrong_method, cases[case_id], donor)

        wrong_shape = json.loads(json.dumps(row))
        wrong_shape["arms"]["within_bucket_wrong_source"]["evidence"]["control_proof"][
            "result_shape"
        ][1] += 1
        with pytest.raises(module.EvaluationPhaseError, match="wrong-source"):
            module.validate_measurement_row(wrong_shape, cases[case_id], donor)


def test_normalized_row_matches_real_accepted_shape() -> None:
    module = load("bridge_normalized_row")
    accepted, case, donor = accepted_row()
    raw_arms: dict[str, Any] = {}
    for name, arm in accepted["arms"].items():
        raw_arms[name] = {
            "metrics": {"kl_native_to_arm": arm["kl"], "nll_delta": arm["nll_delta"]},
            **arm["evidence"],
        }
    raw_arms["native_cached"]["parity"] = accepted["parity"]
    observed = module.normalized_row(
        {
            "case_id": accepted["case_id"],
            "article_sha256": accepted["article_sha256"],
            "arms": raw_arms,
        },
        case,
        scope="dev",
        selection=None,
    )
    assert observed == accepted
    module.validate_measurement_row(observed, case, donor)


def test_historical_load_uses_same_fd_stat_bracket_without_hashing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = load("bridge_stat_bracket")
    path = tmp_path / "historical.pt"
    path.write_bytes(b"payload")
    accepted = module.stat_identity(path)
    monkeypatch.setattr(
        module,
        "sha256",
        lambda _path: (_ for _ in ()).throw(AssertionError("tensor hashed")),
    )

    class Torch:
        @staticmethod
        def load(stream: Any, **_kwargs: Any) -> dict[str, bytes]:
            return {"raw": stream.read()}

    result = module.load_historical(
        {"path": str(path), "bytes": 7, "sha256": "unread"}, accepted, Torch()
    )
    assert result == {"raw": b"payload"}

    link = tmp_path / "link.pt"
    link.symlink_to(path)
    with pytest.raises(module.EvaluationPhaseError, match="bound file identity"):
        module.load_historical(
            {"path": str(link), "bytes": 7, "sha256": "unread"}, accepted, Torch()
        )


def test_historical_load_detects_path_replacement_after_open(tmp_path: Path) -> None:
    module = load("bridge_stat_race")
    path = tmp_path / "historical.pt"
    replacement = tmp_path / "replacement.pt"
    path.write_bytes(b"payload")
    replacement.write_bytes(b"changed")
    accepted = module.stat_identity(path)

    class Torch:
        @staticmethod
        def load(stream: Any, **_kwargs: Any) -> dict[str, bytes]:
            value = stream.read()
            os.replace(replacement, path)
            return {"raw": value}

    with pytest.raises(module.EvaluationPhaseError, match="changed during load"):
        module.load_historical(
            {"path": str(path), "bytes": 7, "sha256": "unread"}, accepted, Torch()
        )


def fake_inputs() -> dict[str, Any]:
    source = [
        {"file": {"path": f"/source/{i}.pt", "bytes": i + 1, "sha256": "s" * 64}}
        for i in range(64)
    ]
    native = [
        {"file": {"path": f"/native/{i}.pt", "bytes": i + 2, "sha256": "n" * 64}}
        for i in range(64)
    ]
    checkpoints = {
        "current_endpoint_00576_checkpoint": {
            "path": "/checkpoint/576.pt",
            "bytes": 1,
            "device": 1,
            "inode": 2,
            "mtime_ns": 3,
        },
        "seeded_untrained_checkpoint": {
            "path": "/checkpoint/seeded.pt",
            "bytes": 1,
            "device": 1,
            "inode": 4,
            "mtime_ns": 5,
        },
    }
    return {
        "dev_source_records": source,
        "native_records": native,
        "checkpoint_stats": checkpoints,
    }


def valid_inventory(module: ModuleType, inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-tensor-inventory/v1",
        "source_records": [r["file"] for r in inputs["dev_source_records"]],
        "native_records": [r["file"] for r in inputs["native_records"]],
        "checkpoint_records": list(inputs["checkpoint_stats"].values()),
        "historical_tensor_files": 130,
        "source_files_loaded": 64,
        "source_files_metadata_only": 64,
        "native_files_loaded": 64,
        "checkpoint_files_loaded": 2,
        "historical_files_hashed": 0,
        "historical_files_copied": 0,
        "historical_files_transported": 0,
        "new_tensor_files": 0,
        **module.FLAGS,
    }


def test_tensor_inventory_enforces_130_stat_only_and_no_train_load() -> None:
    module = load("bridge_inventory")
    inputs = fake_inputs()
    inventory = valid_inventory(module, inputs)
    module.validate_tensor_inventory(inventory, inputs)
    for key, value in (
        ("historical_tensor_files", 129),
        ("checkpoint_files_loaded", 1),
        ("source_files_metadata_only", 63),
        ("historical_files_hashed", 1),
        ("new_tensor_files", 1),
    ):
        bad = dict(inventory)
        bad[key] = value
        with pytest.raises(module.EvaluationPhaseError, match="inventory"):
            module.validate_tensor_inventory(bad, inputs)


def resource_config() -> dict[str, Any]:
    return {
        "cuda": {
            "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
            "process_ceiling_bytes": 43 << 30,
            "allocator_limit_bytes": 44 << 30,
            "process_rss_ceiling_bytes": 64 << 30,
            "minimum_host_available_bytes": 64 << 30,
        }
    }


def resource_rows(module: ModuleType, pid: int) -> list[dict[str, Any]]:
    stages = [
        "target-model-loaded",
        "historical-native-validated",
        f"candidate-{module.LABEL}-loaded",
    ]
    stages += [f"case-dev-{module.LABEL}-{i}" for i in range(1, 65)]
    stages += [f"candidate-{module.LABEL}-complete", "completed"]
    return [
        {
            "stage": stage,
            "gpu": {
                "uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
                "free_bytes": 60 << 30,
                "total_bytes": 96 << 30,
            },
            "host_memory": {"available_bytes": 70 << 30, "process_rss_bytes": 2 << 30},
            "processes": [{"pid": pid, "used_bytes": 1 << 30}],
            "own_bytes": 1 << 30,
            "free_disk_bytes": 100 << 30,
            "unix": 1.0,
            "allocated_bytes": 100,
            "reserved_bytes": 200,
            "peak_allocated_bytes": 300,
            "peak_reserved_bytes": 400,
        }
        for stage in stages
    ]


def test_resource_validator_enforces_exact_69_stage_lifecycle_and_caps() -> None:
    module = load("bridge_resources")
    rows = resource_rows(module, 42)
    module.validate_resource_receipts(rows, resource_config(), 42)
    bad = list(rows)
    bad[1] = dict(bad[1], stage="native-created")
    with pytest.raises(module.EvaluationPhaseError, match="sequence"):
        module.validate_resource_receipts(bad, resource_config(), 42)
    bad = json.loads(json.dumps(rows))
    bad[2]["processes"].append({"pid": 99, "used_bytes": 1})
    with pytest.raises(module.EvaluationPhaseError, match="resource contract"):
        module.validate_resource_receipts(bad, resource_config(), 42)


def test_cpu_receipt_is_dev_only_stat_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = load("bridge_cpu")
    monkeypatch.setattr(module, "validate_config", lambda *_args: {})
    monkeypatch.setattr(
        module,
        "load_helpers",
        lambda _config: {name: object() for name in module.HELPERS},
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False)),
    )
    config = tmp_path / "config.json"
    config.write_text("{}")
    receipt = module.validate_only(config, "a" * 64)
    assert receipt == {
        "schema": module.CPU_SCHEMA,
        "config_sha256": "a" * 64,
        "cpu_validation_passed": True,
        "cases_verified": 64,
        "source_files_statted": 64,
        "native_files_statted": 64,
        "checkpoint_files_statted": 2,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "training_performed": False,
        "data_selection_performed": False,
        "source_capture_performed": False,
        "native_reference_creation_performed": False,
        "imported_helpers": sorted(module.HELPERS),
        "torch_imported": True,
        "cuda_initialized": False,
        **module.FLAGS,
    }


def test_execute_stage_chronology_and_no_native_creation_path() -> None:
    module = load("bridge_ast")
    source = inspect.getsource(module.execute)
    seeded_load = source.index("untrained = load_adapter(")
    candidate_load = source.index("adapter = load_adapter(config, inputs, LABEL")
    candidate_stage = source.index('f"candidate-{LABEL}-loaded"')
    assert seeded_load < candidate_load < candidate_stage
    tree = ast.parse((HERE / "evaluate_bridge.py").read_text())
    called = [
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert "native_references" not in called
    assert called.count("historical_native_references") == 1
    assert '"new_tensor_files": 0' in (HERE / "evaluate_bridge.py").read_text()


def test_checkpoint_receipt_brackets_both_checkpoints() -> None:
    module = load("bridge_checkpoint_receipt")
    expected = fake_inputs()["checkpoint_stats"]
    receipt = {
        "schema": "qwen-granite-repeat-pass-bridge-evaluation-checkpoint-identities/v1",
        "before": expected,
        "after": expected,
        "unchanged": True,
        **module.FLAGS,
    }
    module.validate_checkpoint_receipt(receipt, expected)
    bad = json.loads(json.dumps(receipt))
    bad["after"]["seeded_untrained_checkpoint"]["inode"] = 99
    with pytest.raises(module.EvaluationPhaseError, match="receipt"):
        module.validate_checkpoint_receipt(bad, expected)
