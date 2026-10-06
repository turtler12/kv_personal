from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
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
            "total_source_tokens": 25147,
            "total_raw_bytes": 26368540672,
            "new_source_tokens": 25147,
            "new_raw_bytes": 26368540672,
            "dev_prefix_preprocessing_allowed": True,
            "dev_continuation_or_target_forward_allowed": False,
            "recipient_forward_allowed": False,
        },
        "tensor_budget": {
            "new_files": 64,
            "new_bytes_maximum": 64 << 30,
            "serialized_bytes_maximum": 29139612468,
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
    config["manifest"] = dump(tmp / "manifest.json", {})
    prospective = {
        "schema": "olmo-granite-selected-layer-comparison-prospective-inputs/v1",
        **capture.FLAGS,
    }
    config["prospective_inputs"] = dump(tmp / "prospective.json", prospective)
    approval = {
        "schema": "olmo-granite-selected-layer-prospective-plan-review/v1",
        "verdict": "APPROVE_FIXED_SELECTED_LAYER_STUDY_PLAN",
        "approved": True,
        "scope": "prospective_plan_only",
        "gpu_execution_approved": False,
        "plan": dict(config["plan"]),
        "prospective_inputs": dict(config["prospective_inputs"]),
        **capture.FLAGS,
    }
    config["plan_approval"] = dump(tmp / "approval.json", approval)
    data = json.loads((STUDY / "fresh-dev-candidate-repair-v1.json").read_text())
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
        "config_sha256": "a" * 64,
        **capture.FLAGS,
    }
    config["training_result"] = dump(tmp / "training-result.json", result)
    endpoint_path = tmp / "endpoint.pt"
    endpoint = raw(endpoint_path, "endpoint")
    endpoint_info = endpoint_path.stat()
    physical = {
        "schema": capture.TRAINING_PHYSICAL_SCHEMA,
        "verdict": "PASS_SELECTED_LAYER_TRAINING_PHYSICAL_CLOSURE",
        "config": {"sha256": "a" * 64},
        "result": dict(config["training_result"]),
        "historical_source_files_rehashed": 0,
        "new_endpoint_files_rehashed": 1,
        "endpoint": endpoint,
        "endpoint_stat": {
            "path": str(endpoint_path),
            "bytes": endpoint_info.st_size,
            "device": endpoint_info.st_dev,
            "inode": endpoint_info.st_ino,
            "mtime_ns": endpoint_info.st_mtime_ns,
        },
        "strict_zero_cleanup": True,
        **capture.FLAGS,
    }
    config["training_physical_closure"] = dump(tmp / "physical.json", physical)
    accepted = {
        "schema": capture.TRAINING_ACCEPTANCE_SCHEMA,
        "verdict": "ACCEPT_VALID_SELECTED_LAYER_TRAINING_PHASE",
        "approved": True,
        "config_sha256": "a" * 64,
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
        == 25147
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


def test_load_inputs_requires_exact_endpoint_stat_anchor(tmp_path):
    config, _ = staged(tmp_path)
    physical = json.loads(Path(config["training_physical_closure"]["path"]).read_text())
    physical["endpoint_stat"]["path"] += ".replacement"
    config["training_physical_closure"] = dump(tmp_path / "bad-physical.json", physical)
    accepted = json.loads(Path(config["training_acceptance"]["path"]).read_text())
    accepted["physical_closure"] = dict(config["training_physical_closure"])
    config["training_acceptance"] = dump(tmp_path / "bad-stat-accepted.json", accepted)
    with pytest.raises(capture.CaptureError, match="independently accepted"):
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
    config, _ = staged(tmp_path)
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
        capture.disk_guard(tmp_path, capture.SERIALIZED_BYTES_MAX, 1)
