from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
TRAINING = STUDY / "training-v1"
PAIRED_CONFIG = TRAINING / "protocol-h100-v1.json"
SPEC = importlib.util.spec_from_file_location(
    "primary_capture", HERE / "capture_phase.py"
)
assert SPEC and SPEC.loader
capture = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(capture)


def dump(path: Path, value: Any) -> dict[str, Any]:
    path.write_text(json.dumps(value, sort_keys=True))
    return capture.binding(path)


def raw(path: Path, text: str = "x") -> dict[str, Any]:
    path.write_text(text)
    return capture.binding(path)


def cases() -> dict[str, Any]:
    rows = []
    ordered = []
    tokens = 0
    for bucket_index, bucket in enumerate(("approximately-256", "approximately-512")):
        for quartile_index, quartile in enumerate(("q1", "q2", "q3", "q4")):
            for offset in range(8):
                index = bucket_index * 32 + quartile_index * 8 + offset
                case_id = f"primary-dev-{index:02d}"
                count = 446 if index == 63 else 395
                tokens += count
                ordered.append(case_id)
                rows.append(
                    {
                        "id": case_id,
                        "article_sha256": f"{index + 1:064x}",
                        "study_split": "candidate_validation",
                        "prefix_bucket": bucket,
                        "granite_prefix_quantile_stratum": quartile,
                        "render_checks": {
                            "olmo2": {
                                "prefix_tokens": count,
                                "prefix_ids": {
                                    "count": count,
                                    "sha256": f"{index + 101:064x}",
                                },
                            }
                        },
                    }
                )
    assert tokens == capture.TOTAL_SOURCE_TOKENS
    return {
        "schema": capture.DATA_SCHEMA,
        "validation_cases": rows,
        "validation_ids": ordered,
        "validation_order_sha256": capture.canonical(ordered),
        "source_prefix_tokens_total": tokens,
        "projected_source_capture_raw_bytes": capture.TOTAL_RAW_BYTES,
        "storage_projection": {
            "source_capture_files": 64,
            "source_capture_raw_bytes": capture.TOTAL_RAW_BYTES,
            "source_serialized_bytes_maximum": capture.SERIALIZED_BYTES_MAXIMUM,
        },
    }


def staged(tmp: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    dummy = raw(tmp / "dummy", "x")
    data = cases()
    config: dict[str, Any] = {
        "schema": capture.CONFIG_SCHEMA,
        "worker_id": "h100",
        "seed": 2026100222,
        "helpers": {name: dummy for name in capture.HELPERS},
        "code": {"driver": dummy, "launcher": dummy},
        "manifest": dump(tmp / "manifest.json", {"models": {"olmo2": {}}}),
        "proposal": raw(tmp / "PROPOSAL.md", "# fixed primary capacity\n"),
        "proposal_review": dummy,
        "fresh_dev_cases": dump(tmp / "cases.json", data),
        "fresh_dev_acceptance": dummy,
        "training_config": capture.binding(PAIRED_CONFIG),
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
            "allocator_limit_bytes": 42 << 30,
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
    review = {
        "schema": "olmo-granite-primary-capacity-proposal-independent-review/v1",
        "verdict": "APPROVE_PROSPECTIVE_PRIMARY_CAPACITY_PROPOSAL_ONLY",
        "approved": True,
        "proposal": dict(config["proposal"]),
        **capture.FLAGS,
    }
    config["proposal_review"] = dump(tmp / "proposal-review.json", review)
    accepted_data = {
        "schema": capture.DATA_ACCEPTANCE_SCHEMA,
        "verdict": "ACCEPT_FROZEN_PRIMARY_CAPACITY_DEV64_COHORT",
        "approved": True,
        "data": dict(config["fresh_dev_cases"]),
        "unique_cases": 64,
        "unique_articles": 64,
        "wrong_source_donors_verified": 64,
        "order_sha256": data["validation_order_sha256"],
        "source_prefix_tokens_total": capture.TOTAL_SOURCE_TOKENS,
        "source_raw_bytes": capture.TOTAL_RAW_BYTES,
        "source_serialized_maximum": capture.SERIALIZED_BYTES_MAXIMUM,
        **capture.FLAGS,
    }
    config["fresh_dev_acceptance"] = dump(tmp / "cohort-acceptance.json", accepted_data)
    arms = ["fixed_primary_control", "independent_rank64_treatment"]
    endpoints = []
    physical_endpoints = {}
    endpoint_stats = {}
    for index, arm in enumerate(arms):
        stem = (
            "/home/ubuntu/model-mesh-20260926/olmo-granite-primary-capacity-v1/"
            f"training-v1/attempt-v1/run-v1/{arm}/adapter-endpoint-{arm}-02048"
        )
        endpoints.append(
            {
                "path": stem + ".json",
                "bytes": 100 + index,
                "sha256": f"{index + 2:064x}",
            }
        )
        physical_endpoints[arm] = {
            "path": stem + ".pt",
            "bytes": 1000 + index,
            "sha256": f"{index + 4:064x}",
        }
        endpoint_stats[arm] = {
            "path": stem + ".pt",
            "bytes": 1000 + index,
            "device": 1,
            "inode": 20 + index,
            "mtime_ns": 30 + index,
        }
    result = {
        "schema": capture.TRAINING_RESULT_SCHEMA,
        "config_sha256": capture.PAIRED_TRAINING_CONFIG_SHA256,
        "arm_order": arms,
        "updates_per_arm": 2048,
        "optimizer_steps": 4096,
        "prior_updates": 0,
        "cumulative_updates": 2048,
        "strict_zero_cleanups": 2,
        "training_performed": True,
        "dev_source_values_loaded": False,
        "dev_evaluation_performed": False,
        "historical_tensor_files_hashed": 0,
        "new_endpoint_files_hashed": 2,
        "endpoints": endpoints,
        **capture.FLAGS,
    }
    config["training_result"] = dump(tmp / "training-result.json", result)
    physical = {
        "schema": capture.TRAINING_PHYSICAL_SCHEMA,
        "verdict": "PASS_PRIMARY_CAPACITY_PAIRED_TRAINING_PHYSICAL_CLOSURE",
        "config": {"sha256": capture.PAIRED_TRAINING_CONFIG_SHA256},
        "result": dict(config["training_result"]),
        "source_files_statted": 2048,
        "historical_source_files_rehashed": 0,
        "new_endpoint_files_rehashed": 2,
        "starting_checkpoint_statted": True,
        "starting_checkpoint_rehashed": False,
        "seeded_control_checkpoint_statted": True,
        "seeded_control_checkpoint_rehashed": False,
        "strict_zero_cleanups": 2,
        "prehash_metadata_validated": True,
        "contains_tensors": False,
        "original_lock_released": True,
        "protected_owner_baseline_preserved": True,
        "task_pids_absent": [11, 12],
        "endpoints": physical_endpoints,
        "endpoint_stats": endpoint_stats,
        **capture.FLAGS,
    }
    config["training_physical_closure"] = dump(tmp / "training-physical.json", physical)
    accepted_training = {
        "schema": capture.TRAINING_ACCEPTANCE_SCHEMA,
        "verdict": "ACCEPT_VALID_PRIMARY_CAPACITY_PAIRED_TRAINING_PHASE",
        "approved": True,
        "config_sha256": capture.PAIRED_TRAINING_CONFIG_SHA256,
        "result": dict(config["training_result"]),
        "physical_closure": dict(config["training_physical_closure"]),
        **capture.FLAGS,
    }
    config["training_acceptance"] = dump(
        tmp / "training-acceptance.json", accepted_training
    )
    return config, data


def test_exact_config_and_frozen_rows(tmp_path: Path) -> None:
    config, data = staged(tmp_path)
    capture.validate_config(config)
    by_id, ordered = capture._rows(data, config)
    assert len(by_id) == len(ordered) == 64
    assert (
        sum(by_id[x]["render_checks"]["olmo2"]["prefix_tokens"] for x in ordered)
        == 25_331
    )


def test_load_inputs_requires_accepted_training_and_endpoint_stats(
    tmp_path: Path,
) -> None:
    config, _ = staged(tmp_path)
    assert len(capture.load_inputs(config)["ordered_ids"]) == 64
    physical = json.loads(Path(config["training_physical_closure"]["path"]).read_text())
    physical["endpoint_stats"]["fixed_primary_control"]["bytes"] += 1
    config["training_physical_closure"] = dump(tmp_path / "bad-physical.json", physical)
    accepted = json.loads(Path(config["training_acceptance"]["path"]).read_text())
    accepted["physical_closure"] = dict(config["training_physical_closure"])
    config["training_acceptance"] = dump(tmp_path / "bad-acceptance.json", accepted)
    with pytest.raises(capture.CaptureError, match="endpoint identity"):
        capture.load_inputs(config)


def test_capture_scope_and_h42_resource_contract_are_fixed(tmp_path: Path) -> None:
    config, _ = staged(tmp_path)
    assert config["cuda"]["allocator_limit_bytes"] == 42 << 30
    config["capture"]["dev_continuation_or_target_forward_allowed"] = True
    with pytest.raises(capture.CaptureError, match="dev_continuation"):
        capture.validate_config(config)


def test_rows_reject_order_split_and_storage_mutation(tmp_path: Path) -> None:
    config, data = staged(tmp_path)
    bad = deepcopy(data)
    bad["validation_order_sha256"] = "f" * 64
    with pytest.raises(capture.CaptureError, match="order digest"):
        capture._rows(bad, config)
    bad = deepcopy(data)
    bad["validation_cases"][0]["study_split"] = "training"
    with pytest.raises(capture.CaptureError, match="split"):
        capture._rows(bad, config)
    bad = deepcopy(data)
    bad["storage_projection"]["source_serialized_bytes_maximum"] += 1
    with pytest.raises(capture.CaptureError, match="capacity arithmetic"):
        capture._rows(bad, config)


def test_actual_cohort_matches_reviewed_capture_arithmetic(tmp_path: Path) -> None:
    config, _ = staged(tmp_path)
    data_path = STUDY / "cohort-v1/data-v1/cases-v1.json"
    acceptance_path = STUDY / "cohort-v1/cohort-independent-acceptance-v1.json"
    assert (
        capture.sha256(data_path)
        == "6f9ae2909a301d600fda32dfa927f6ad17cc14cde9f2401f2ba6455ba689235d"
    )
    data = json.loads(data_path.read_bytes())
    config["fresh_dev_cases"] = capture.binding(data_path)
    config["fresh_dev_acceptance"] = capture.binding(acceptance_path)
    by_id, ordered = capture._rows(data, config)
    assert len(by_id) == len(ordered) == 64
    assert data["source_prefix_tokens_total"] == 25_331
    assert data["projected_source_capture_raw_bytes"] == 26_561_478_656
    assert (
        data["storage_projection"]["source_serialized_bytes_maximum"] == 29_351_844_250
    )


def test_actual_training_host_contract_is_metadata_only_when_accepted(
    tmp_path: Path,
) -> None:
    acceptance = TRAINING / "training-independent-acceptance-v1.json"
    result = TRAINING / "retrieved-training-host-contract-v2/run-v1/result.json"
    physical = TRAINING / "training-host-contract-v2-physical-closure-v1.json"
    assert capture.sha256(PAIRED_CONFIG) == (
        "130c639c45a235cfbeaa8875a9ebccdbefc1f1454888f60f09adc9117dc27f82"
    )
    assert capture.sha256(acceptance) == (
        "4d0d28ef51a0e93d700565b4534c7ff8bdf32b791b58bc58e3ab83144d376cd9"
    )
    assert capture.sha256(result) == (
        "dc332786e472c65d8167cdc8613043f9f49500fabba090c305e96c6709bed576"
    )
    assert capture.sha256(physical) == (
        "d02b15a5b3751dac897662145ec3cac31b1d8b445560d761fd39114d470ed4fa"
    )
    config, _ = staged(tmp_path)
    config["training_config"] = capture.binding(PAIRED_CONFIG)
    config["training_result"] = capture.binding(result)
    config["training_physical_closure"] = capture.binding(physical)
    config["training_acceptance"] = capture.binding(acceptance)
    loaded = capture.load_inputs(config)
    assert loaded["training_result"]["optimizer_steps"] == 4096
    assert loaded["training_physical_closure"]["new_endpoint_files_rehashed"] == 2


def test_cpu_validation_receipt_is_exact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config, _ = staged(tmp_path)
    monkeypatch.setattr(
        capture, "load_inputs", lambda _: {"ordered_ids": list(range(64))}
    )
    monkeypatch.setattr(
        capture, "load_helpers", lambda _: {name: object() for name in capture.HELPERS}
    )

    class Cuda:
        @staticmethod
        def is_initialized() -> bool:
            return False

    monkeypatch.setitem(
        __import__("sys").modules, "torch", type("Torch", (), {"cuda": Cuda})()
    )
    receipt = capture.validate_only(config, "a" * 64)
    assert receipt == {
        "schema": "olmo-granite-primary-capacity-source-capture-cpu-validation/v1",
        "config_sha256": "a" * 64,
        "cpu_validation_passed": True,
        "cases_verified": 64,
        "reused_source_files_verified": 0,
        "imported_helpers": sorted(capture.HELPERS),
        "torch_imported": True,
        "cuda_initialized": False,
        **capture.FLAGS,
    }


def test_verified_snapshot_and_capture_geometry_are_strict(tmp_path: Path) -> None:
    path = tmp_path / "metadata.json"
    path.write_bytes(b'{"value":1}\n')
    accepted = capture.binding(path)
    _, observed = capture.checked_snapshot(accepted)
    assert json.loads(observed) == {"value": 1}

    class Tensor:
        shape = [capture.SOURCE_LAYERS, 17, capture.SOURCE_WIDTH]
        dtype = "torch.float32"
        requires_grad = False

    capture.validate_captured_source(Tensor(), 17)
    Tensor.requires_grad = True
    with pytest.raises(capture.CaptureError, match="detached"):
        capture.validate_captured_source(Tensor(), 17)


def test_cuda_setup_failure_runs_strict_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config, _ = staged(tmp_path)
    config["output_root"] = str(tmp_path / "attempt-v1")
    output = Path(config["output_root"]) / "run-v1"

    class NativeRuntime:
        pass

    class Guard:
        @staticmethod
        def resources(_config: dict[str, Any], *, admission: bool) -> dict[str, Any]:
            assert admission is True
            return {"admitted": True}

    roster = type("Roster", (), {"NativeRuntime": NativeRuntime})
    modules = {name: object() for name in capture.HELPERS}
    modules["resource_guard"] = Guard()
    modules["roster_runtime"] = roster
    monkeypatch.setattr(capture, "validate_config", lambda _config: None)
    monkeypatch.setattr(capture, "load_inputs", lambda _config: {})
    monkeypatch.setattr(capture, "load_helpers", lambda _config: modules)
    monkeypatch.setattr(
        capture.shutil, "disk_usage", lambda _path: type("D", (), {"free": 1 << 50})()
    )

    def fail_after_cuda(_config: dict[str, Any], _torch: Any) -> dict[str, Any]:
        raise RuntimeError("injected post-CUDA setup failure")

    cleaned: list[Any] = []

    def cleanup(_torch: Any, _roster: Any, runtime: Any, path: Path) -> dict[str, Any]:
        cleaned.append(runtime)
        receipt = {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
        capture.write(path, receipt)
        return receipt

    monkeypatch.setattr(capture, "runtime_controls", fail_after_cuda)
    monkeypatch.setattr(capture, "_cleanup", cleanup)
    monkeypatch.setitem(__import__("sys").modules, "torch", object())
    monkeypatch.setitem(__import__("sys").modules, "transformers", object())

    with pytest.raises(RuntimeError, match="post-CUDA setup failure"):
        capture.capture(config, "a" * 64, output)
    assert len(cleaned) == 1
    assert cleaned[0].model is None
    assert (
        json.loads((output / "source-cleanup.json").read_text())["strict_zero"] is True
    )
    assert (
        json.loads((output / "primary-error.json").read_text())["error_type"]
        == "RuntimeError"
    )
