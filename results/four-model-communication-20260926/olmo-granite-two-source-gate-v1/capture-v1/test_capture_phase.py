from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PAIRED_CONFIG = STUDY / "paired-training-v1/protocol-h100-v1.json"
spec = importlib.util.spec_from_file_location("h64_capture", HERE / "capture_phase.py")
assert spec and spec.loader
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


def dump(path: Path, value):
    path.write_text(json.dumps(value, sort_keys=True))
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def raw(path: Path, text="x"):
    path.write_text(text)
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def base_config(tmp: Path):
    dummy = raw(tmp / "dummy", "x")
    return {
        "schema": capture.CONFIG_SCHEMA,
        "worker_id": "h100",
        "seed": 2026100222,
        "helpers": {n: dummy for n in capture.HELPERS},
        "code": {"driver": dummy, "launcher": dummy},
        "manifest": dummy,
        "plan": dummy,
        "plan_approval": dummy,
        "prospective_inputs": dummy,
        "fresh_dev_cases": dummy,
        "fresh_dev_acceptance": dummy,
        "training_config": dummy,
        "training_acceptance": dummy,
        "training_result": dummy,
        "training_physical_closure": dummy,
        "model": {
            "alias": "olmo2",
            "identity": capture.SOURCE_IDENTITY,
            "artifact_manifest_sha256": capture.SOURCE_ARTIFACT,
            "load_dtype": "float16",
            "execution_dtype": "float32",
        },
        "capture": {
            "total_cases": 64,
            "training_cases": 0,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 64,
            "content_dtype": "float32",
            "source_only": True,
            "scored_tokens": 64,
            "total_source_tokens": capture.TOTAL_SOURCE_TOKENS,
            "total_raw_bytes": capture.TOTAL_RAW_BYTES,
            "new_source_tokens": capture.TOTAL_SOURCE_TOKENS,
            "new_raw_bytes": capture.TOTAL_RAW_BYTES,
            "dev_prefix_preprocessing_allowed": True,
            "dev_continuation_or_target_forward_allowed": False,
            "recipient_forward_allowed": False,
        },
        "tensor_budget": {
            "new_files": 64,
            "new_bytes_maximum": 64 << 30,
            "serialized_bytes_maximum": capture.SERIALIZED_BYTES_MAXIMUM,
            "disk_reserve_bytes": 30 << 30,
        },
        "cuda": {
            "allocator_limit_bytes": 44 << 30,
            "device": "cuda:0",
            "disk_reserve_bytes": 30 << 30,
            "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
            "minimum_free_bytes": 50 << 30,
            "minimum_host_available_bytes": 64 << 30,
            "process_ceiling_bytes": 43 << 30,
            "process_rss_ceiling_bytes": 64 << 30,
            "protected_pid": 68068,
        },
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 30718008,
        },
        "output_root": capture.OUTPUT_ROOT,
        "timeout_seconds": 600,
        "inner_timeout_seconds": 480,
        "flags": dict(capture.FLAGS),
    }


def staged(tmp: Path):
    config = base_config(tmp)
    evidence = dict(config["manifest"])
    config["training_config"] = capture.binding(PAIRED_CONFIG)
    config["manifest"] = dump(tmp / "manifest.json", {})
    prospective = {
        "schema": "olmo-granite-two-source-gate-prospective-inputs/v1",
        "flags": dict(capture.FLAGS),
    }
    config["prospective_inputs"] = dump(tmp / "prospective.json", prospective)
    approval = {
        "schema": "olmo-granite-two-source-gate-plan-review/v1",
        "verdict": "APPROVE_FIXED_TWO_SOURCE_GATE_PLAN",
        "approved": True,
        "scope": "prospective_plan_only",
        "gpu_execution_approved": False,
        "plan": dict(config["plan"]),
        "prospective_inputs": dict(config["prospective_inputs"]),
        **capture.FLAGS,
    }
    config["plan_approval"] = dump(tmp / "approval.json", approval)
    rows = []
    ordered = []
    total_tokens = 0
    for bucket_index, bucket in enumerate(("approximately-256", "approximately-512")):
        for quartile_index, quartile in enumerate(("q1", "q2", "q3", "q4")):
            for offset in range(8):
                index = bucket_index * 32 + quartile_index * 8 + offset
                case_id = f"fresh-dev-{index:02d}"
                tokens = 410 if index == 63 else 391
                ordered.append(case_id)
                total_tokens += tokens
                rows.append(
                    {
                        "id": case_id,
                        "article_sha256": f"{index + 1:064x}",
                        "study_split": "candidate_validation",
                        "prefix_bucket": bucket,
                        "granite_prefix_quantile_stratum": quartile,
                        "render_checks": {
                            "olmo2": {
                                "prefix_tokens": tokens,
                                "prefix_ids": {
                                    "count": tokens,
                                    "sha256": f"{index + 101:064x}",
                                },
                            }
                        },
                    }
                )
    raw_bytes = total_tokens * capture.SOURCE_LAYERS * capture.SOURCE_WIDTH * 4
    assert total_tokens == capture.TOTAL_SOURCE_TOKENS
    assert raw_bytes == capture.TOTAL_RAW_BYTES
    serialized_cap = capture.SERIALIZED_BYTES_MAXIMUM
    data = {
        "schema": capture.DATA_SCHEMA,
        "cases": rows,
        "case_ids": ordered,
        "case_ids_sha256": capture.canonical(ordered),
        "tensor_budget": {
            "source_capture_serialized_bytes_upper_bound": serialized_cap,
            "source_capture_serialized_bytes_maximum": capture.NEW_BYTES_MAX,
        },
    }
    config["capture"].update(
        {
            "total_source_tokens": total_tokens,
            "new_source_tokens": total_tokens,
            "total_raw_bytes": raw_bytes,
            "new_raw_bytes": raw_bytes,
        }
    )
    config["tensor_budget"]["serialized_bytes_maximum"] = serialized_cap
    config["fresh_dev_cases"] = dump(tmp / "cases.json", data)
    fresh = {
        "schema": capture.DATA_ACCEPTANCE_SCHEMA,
        "verdict": "ACCEPT_FROZEN_FRESH_DEV_COHORT",
        "approved": True,
        "final_dev_frozen": True,
        "cases": 64,
        "ordered_case_ids_sha256": data["case_ids_sha256"],
        "candidate": dict(config["fresh_dev_cases"]),
        **capture.FLAGS,
    }
    config["fresh_dev_acceptance"] = dump(tmp / "fresh.json", fresh)
    result = {
        "schema": capture.TRAINING_RESULT_SCHEMA,
        "config_sha256": capture.PAIRED_TRAINING_CONFIG_SHA256,
        "arm_order": [
            "contemporaneous_primary_pure_kl",
            "two_source_scalar_gate_pure_kl",
        ],
        "updates_per_arm": 2048,
        "total_updates": 4096,
        "strict_zero_each_arm": True,
        "training_performed": True,
        "evaluation_performed": False,
        "dev_tensor_values_loaded": 0,
        "endpoints": [],
        "arms": {},
        "initialized_checkpoint_identity": evidence,
        "resources": evidence,
        "model_before": evidence,
        "model_after": evidence,
        "cleanups": {
            "contemporaneous_primary_pure_kl": evidence,
            "two_source_scalar_gate_pure_kl": evidence,
        },
        "source_capture_reused": True,
        "fresh_optimizer_each_arm": True,
        **capture.FLAGS,
    }
    config["training_result"] = dump(tmp / "training-result.json", result)
    endpoints = {}
    endpoint_stats = {}
    for arm in (
        "contemporaneous_primary_pure_kl",
        "two_source_scalar_gate_pure_kl",
    ):
        endpoint_path = (
            "/home/ubuntu/model-mesh-20260926/olmo-granite-two-source-gate-v1/"
            f"paired-training-v1/attempt-v1/run-v1/training/{arm}/"
            f"adapter-endpoint-{arm}-02048.pt"
        )
        endpoint = {
            "path": endpoint_path,
            "bytes": 100 + len(arm),
            "sha256": hashlib.sha256(arm.encode()).hexdigest(),
        }
        endpoints[arm] = endpoint
        endpoint_stats[arm] = {
            "path": endpoint_path,
            "bytes": endpoint["bytes"],
            "device": 1,
            "inode": 100 + len(arm),
            "mtime_ns": 200 + len(arm),
        }
        result["endpoints"].append(
            {
                "path": endpoint_path.removesuffix(".pt") + ".json",
                "bytes": 200 + len(arm),
                "sha256": hashlib.sha256((arm + "-metadata").encode()).hexdigest(),
            }
        )
        result["arms"][arm] = {
            "summary": evidence,
            "endpoint": result["endpoints"][-1],
            "endpoint_frozen": evidence,
            "endpoint_change_proof": evidence,
            "optimizer_state_final": evidence,
            "optimizer_state_after_first_update": evidence,
        }
    config["training_result"] = dump(tmp / "training-result.json", result)
    physical = {
        "schema": capture.TRAINING_PHYSICAL_SCHEMA,
        "verdict": "PASS_TWO_SOURCE_GATE_PAIRED_TRAINING_PHYSICAL_CLOSURE",
        "config": {"sha256": capture.PAIRED_TRAINING_CONFIG_SHA256},
        "result": dict(config["training_result"]),
        "source_files_statted": 2048,
        "historical_source_files_rehashed": 0,
        "new_endpoint_files_rehashed": 2,
        "initialized_checkpoint_rehashed": False,
        "seeded_control_checkpoint_rehashed": False,
        "initialized_checkpoint_statted": True,
        "seeded_control_checkpoint_statted": True,
        "initialized_checkpoint_stat": {
            "path": "/home/ubuntu/model-mesh-20260926/olmo-granite-selected-layer-comparison-v1/initialization-trace-retry-v1/attempt-v1/run-v1/initialization/adapter-initialized-primary-monotone.pt",
            "bytes": 785536313,
            "device": 1,
            "inode": 1,
            "mtime_ns": 1,
        },
        "seeded_control_checkpoint_stat": {
            "path": "/home/ubuntu/model-mesh-20260926/olmo-granite-selected-layer-comparison-v1/initialization-trace-retry-v1/attempt-v1/run-v1/initialization/adapter-seeded-untrained.pt",
            "bytes": 785536313,
            "device": 1,
            "inode": 2,
            "mtime_ns": 1,
        },
        "endpoints": endpoints,
        "endpoint_stats": endpoint_stats,
        "strict_zero_cleanups": 2,
        "prehash_metadata_validated": True,
        "contains_tensors": False,
        "original_lock_released": True,
        "protected_pid_present": 68068,
        "task_pids_absent": [11, 12],
        "installed": {"training_phase.py": "a" * 64},
        "files": {"run-v1/result.json": {"bytes": 1}},
        **capture.FLAGS,
    }
    config["training_physical_closure"] = dump(tmp / "physical.json", physical)
    accepted = {
        "schema": capture.TRAINING_ACCEPTANCE_SCHEMA,
        "verdict": "ACCEPT_VALID_FIXED_PAIRED_TRAINING_PHASE",
        "approved": True,
        "config_sha256": capture.PAIRED_TRAINING_CONFIG_SHA256,
        "result": dict(config["training_result"]),
        "physical_closure": dict(config["training_physical_closure"]),
        **capture.FLAGS,
    }
    config["training_acceptance"] = dump(tmp / "accepted.json", accepted)
    return config, data


def test_exact_config_and_real_frozen_rows(tmp_path):
    config, data = staged(tmp_path)
    capture.validate_config(config)
    by_id, ordered = capture._rows(data, config)
    assert (
        len(by_id) == len(ordered) == 64
        and sum(by_id[x]["render_checks"]["olmo2"]["prefix_tokens"] for x in ordered)
        == config["capture"]["total_source_tokens"]
    )


def test_load_inputs_requires_independent_training_acceptance(tmp_path):
    config, _ = staged(tmp_path)
    loaded = capture.load_inputs(config)
    assert len(loaded["ordered_ids"]) == 64
    bad = json.loads(Path(config["training_acceptance"]["path"]).read_text())
    bad["approved"] = False
    config["training_acceptance"] = dump(tmp_path / "bad-accepted.json", bad)
    with pytest.raises(capture.CaptureError, match="independently accepted"):
        capture.load_inputs(config)


def test_prospective_inputs_require_nested_false_flags(tmp_path):
    config, _ = staged(tmp_path)
    assert len(capture.load_inputs(config)["ordered_ids"]) == 64
    prospective = json.loads(Path(config["prospective_inputs"]["path"]).read_text())
    prospective["flags"]["quality_certified"] = True
    config["prospective_inputs"] = dump(tmp_path / "bad-prospective.json", prospective)
    approval = json.loads(Path(config["plan_approval"]["path"]).read_text())
    approval["prospective_inputs"] = dict(config["prospective_inputs"])
    config["plan_approval"] = dump(tmp_path / "bad-plan-review.json", approval)
    with pytest.raises(capture.CaptureError, match="prospective input flags"):
        capture.load_inputs(config)


def test_load_inputs_requires_exact_endpoint_stat_anchor(tmp_path):
    config, _ = staged(tmp_path)
    physical = json.loads(Path(config["training_physical_closure"]["path"]).read_text())
    physical["endpoint_stats"]["contemporaneous_primary_pure_kl"]["path"] += (
        ".replacement"
    )
    config["training_physical_closure"] = dump(tmp_path / "bad-physical.json", physical)
    accepted = json.loads(Path(config["training_acceptance"]["path"]).read_text())
    accepted["physical_closure"] = dict(config["training_physical_closure"])
    config["training_acceptance"] = dump(tmp_path / "bad-stat-accepted.json", accepted)
    with pytest.raises(capture.CaptureError, match="endpoint identity"):
        capture.load_inputs(config)


def test_fresh_acceptance_relocation_uses_content_identity(tmp_path):
    config, _ = staged(tmp_path)
    fresh = json.loads(Path(config["fresh_dev_acceptance"]["path"]).read_text())
    fresh["candidate"]["path"] = "/different/local/path"
    config["fresh_dev_acceptance"] = dump(tmp_path / "relocated.json", fresh)
    assert len(capture.load_inputs(config)["ordered_ids"]) == 64


def test_config_rejects_scope_and_budget_mutation(tmp_path):
    config, _ = staged(tmp_path)
    config["capture"]["dev_continuation_or_target_forward_allowed"] = True
    with pytest.raises(capture.CaptureError, match="dev_continuation"):
        capture.validate_config(config)
    config, data = staged(tmp_path)
    config["tensor_budget"]["serialized_bytes_maximum"] += 1
    with pytest.raises(capture.CaptureError, match="tensor budget"):
        capture.validate_config(config)


def test_rows_reject_order_digest_and_split(tmp_path):
    config, data = staged(tmp_path)
    bad = copy.deepcopy(data)
    bad["case_ids_sha256"] = "f" * 64
    with pytest.raises(capture.CaptureError, match="order digest"):
        capture._rows(bad, config)
    bad = copy.deepcopy(data)
    bad["cases"][0]["study_split"] = "training"
    with pytest.raises(capture.CaptureError, match="split"):
        capture._rows(bad, config)


def test_disk_guard_uses_serialization_cap(monkeypatch, tmp_path):
    class Usage:
        free = 30 << 30

    monkeypatch.setattr(capture.shutil, "disk_usage", lambda _: Usage())
    with pytest.raises(capture.CaptureError, match="serialization cap"):
        capture.disk_guard(tmp_path, 1 << 30, 1, 1 << 30)


def test_actual_frozen_dev_has_exact_reviewed_budget_and_order(tmp_path):
    config, _ = staged(tmp_path)
    data_path = STUDY / "data-v1/fresh-dev-cases-v1.json"
    acceptance_path = STUDY / "data-v1/fresh-dev-independent-acceptance-v1.json"
    assert capture.sha256(data_path) == (
        "4b9b20161691856cf2d738ff3df2d5cdd37e80d89be8f93b77e1d62bccfcbd5d"
    )
    assert capture.sha256(acceptance_path) == (
        "bd76599870bccc1c7b3573723e71c36850b215200f323f13225090924a790b60"
    )
    data = json.loads(data_path.read_text())
    config["fresh_dev_cases"] = capture.binding(data_path)
    config["fresh_dev_acceptance"] = capture.binding(acceptance_path)
    by_id, ordered = capture._rows(data, config)
    assert len(by_id) == len(ordered) == 64
    assert (
        sum(
            by_id[case_id]["render_checks"]["olmo2"]["prefix_tokens"]
            for case_id in ordered
        )
        == capture.TOTAL_SOURCE_TOKENS
    )
    assert data["tensor_budget"]["source_capture_serialized_bytes_upper_bound"] == (
        capture.SERIALIZED_BYTES_MAXIMUM
    )


def test_paired_training_lineage_is_metadata_only(tmp_path):
    config, _ = staged(tmp_path)
    physical = json.loads(Path(config["training_physical_closure"]["path"]).read_text())
    for endpoint in physical["endpoints"].values():
        assert not Path(endpoint["path"]).exists()
    loaded = capture.load_inputs(config)
    assert loaded["training_result"]["total_updates"] == 4096
    assert loaded["training_result"]["strict_zero_each_arm"] is True
    assert loaded["training_physical_closure"]["new_endpoint_files_rehashed"] == 2
    assert config["training_config"]["sha256"] == capture.PAIRED_TRAINING_CONFIG_SHA256


def test_paired_training_checkpoint_stats_are_exact(tmp_path):
    config, _ = staged(tmp_path)
    path = Path(config["training_physical_closure"]["path"])
    physical = json.loads(path.read_text())
    physical["initialized_checkpoint_stat"]["bytes"] = -1
    path.write_text(json.dumps(physical, sort_keys=True))
    config["training_physical_closure"] = capture.binding(path)
    accepted_path = Path(config["training_acceptance"]["path"])
    accepted = json.loads(accepted_path.read_text())
    accepted["physical_closure"] = dict(config["training_physical_closure"])
    accepted_path.write_text(json.dumps(accepted, sort_keys=True))
    config["training_acceptance"] = capture.binding(accepted_path)
    with pytest.raises(capture.CaptureError, match="checkpoint stat evidence"):
        capture.load_inputs(config)


def test_cpu_validation_receipt_is_exact(monkeypatch, tmp_path):
    config, _ = staged(tmp_path)
    monkeypatch.setattr(
        capture,
        "load_inputs",
        lambda _config: {"ordered_ids": [f"case-{index}" for index in range(64)]},
    )
    monkeypatch.setattr(
        capture,
        "load_helpers",
        lambda _config: {name: object() for name in capture.HELPERS},
    )

    class Cuda:
        @staticmethod
        def is_initialized():
            return False

    monkeypatch.setitem(
        __import__("sys").modules, "torch", type("Torch", (), {"cuda": Cuda})()
    )
    receipt = capture.validate_only(config, "a" * 64)
    assert receipt == {
        "schema": "olmo-granite-two-source-gate-source-capture-cpu-validation/v1",
        "config_sha256": "a" * 64,
        "cpu_validation_passed": True,
        "cases_verified": 64,
        "reused_source_files_verified": 0,
        "imported_helpers": sorted(capture.HELPERS),
        "torch_imported": True,
        "cuda_initialized": False,
        **capture.FLAGS,
    }


def test_verified_snapshot_and_helper_execution_use_the_same_bytes(
    monkeypatch, tmp_path
):
    metadata = tmp_path / "metadata.json"
    metadata.write_bytes(b'{"value":1}\n')
    accepted = capture.binding(metadata)
    original_read = capture.read_regular

    def replace_after_read(path):
        raw = original_read(path)
        replacement = tmp_path / "replacement.json"
        replacement.write_bytes(b'{"value":2}\n')
        replacement.replace(path)
        return raw

    monkeypatch.setattr(capture, "read_regular", replace_after_read)
    path, raw = capture.checked_snapshot(accepted)
    assert json.loads(raw) == {"value": 1}
    assert json.loads(path.read_bytes()) == {"value": 2}

    helper = capture.load_module(path, b"VALUE = 1\n", "verified_helper_test")
    assert helper.VALUE == 1


def test_capture_source_contract_is_fp32_detached_exact_geometry():
    class Tensor:
        shape = [capture.SOURCE_LAYERS, 17, capture.SOURCE_WIDTH]
        dtype = "torch.float32"
        requires_grad = False

    capture.validate_captured_source(Tensor(), 17)
    Tensor.requires_grad = True
    with pytest.raises(capture.CaptureError, match="detached"):
        capture.validate_captured_source(Tensor(), 17)
