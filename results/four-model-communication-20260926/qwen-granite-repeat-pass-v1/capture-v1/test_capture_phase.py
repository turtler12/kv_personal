from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent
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
        "worker_id": "gh200",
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
            "alias": "qwen3",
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
            "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
            "minimum_free_bytes": 50 << 30,
            "minimum_host_available_bytes": 64 << 30,
            "process_ceiling_bytes": 43 << 30,
            "process_rss_ceiling_bytes": 64 << 30,
            "external_owner_baseline": [],
        },
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        },
        "output_root": capture.OUTPUT_ROOT,
        "timeout_seconds": 900,
        "inner_timeout_seconds": 780,
        "flags": dict(capture.FLAGS),
    }


def staged(tmp: Path):
    config = base_config(tmp)
    config["manifest"] = dump(tmp / "manifest.json", {})
    prospective = {
        "schema": "qwen-granite-repeat-pass-prospective-inputs/v1",
        **capture.FLAGS,
        "state": "PROSPECTIVE_PLAN_ONLY_EXECUTION_BLOCKED",
    }
    config["prospective_inputs"] = dump(tmp / "prospective.json", prospective)
    approval = {
        "schema": "qwen-granite-repeat-pass-plan-review/v1",
        "verdict": "APPROVE_FIXED_REPEAT_PASS_PLAN",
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
                tokens = 256 + index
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
                            "qwen3": {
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
    serialized_cap = raw_bytes + (1 << 20)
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
        "config_sha256": "a" * 64,
        "cumulative_updates": 2496,
        **capture.FLAGS,
    }
    config["training_result"] = dump(tmp / "training-result.json", result)
    endpoint_path = tmp / "endpoint.pt"
    endpoint = raw(endpoint_path, "endpoint")
    endpoint_info = endpoint_path.stat()
    physical = {
        "schema": capture.TRAINING_PHYSICAL_SCHEMA,
        "verdict": "PASS_REPEAT_PASS_TRAINING_PHYSICAL_CLOSURE",
        "config": {"sha256": "a" * 64},
        "result": dict(config["training_result"]),
        "source_files_statted": 960,
        "source_files_rehashed": 0,
        "historical_checkpoint_files_rehashed": 0,
        "new_endpoint_files_rehashed": 1,
        "starting_checkpoint_rehashed": False,
        "seeded_control_rehashed": False,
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
        "verdict": "ACCEPT_VALID_REPEAT_PASS_TRAINING_PHASE",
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
        and sum(by_id[x]["render_checks"]["qwen3"]["prefix_tokens"] for x in ordered)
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


def test_prospective_inputs_require_top_level_false_flags(tmp_path):
    config, _ = staged(tmp_path)
    assert len(capture.load_inputs(config)["ordered_ids"]) == 64
    prospective = json.loads(Path(config["prospective_inputs"]["path"]).read_text())
    prospective["quality_certified"] = True
    config["prospective_inputs"] = dump(tmp_path / "bad-prospective.json", prospective)
    approval = json.loads(Path(config["plan_approval"]["path"]).read_text())
    approval["prospective_inputs"] = dict(config["prospective_inputs"])
    config["plan_approval"] = dump(tmp_path / "bad-plan-review.json", approval)
    with pytest.raises(capture.CaptureError, match="prospective input flags"):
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
    config, data = staged(tmp_path)
    config["tensor_budget"]["serialized_bytes_maximum"] = config["capture"]["total_raw_bytes"] - 1
    capture.validate_config(config)
    with pytest.raises(capture.CaptureError, match="capacity arithmetic"):
        capture._rows(data, config)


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


def test_resources_emit_collector_required_disk_evidence(monkeypatch, tmp_path):
    config, _ = staged(tmp_path)
    config["output_root"] = str(tmp_path / "attempt-v1")
    monkeypatch.setattr(
        capture.subprocess,
        "check_output",
        lambda command, **_kwargs: (
            "" if "compute-apps" in command[1] else
            f"{config['cuda']['gpu_uuid']}, 100000, 120000\n"
        ),
    )
    original = capture.Path.read_text

    def memory(path, *args, **kwargs):
        if str(path) == "/proc/meminfo":
            return "MemAvailable: 100000000 kB\n"
        if str(path) == "/proc/self/status":
            return "VmRSS: 1000 kB\n"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(capture.Path, "read_text", memory)
    monkeypatch.setattr(
        capture.shutil,
        "disk_usage",
        lambda _path: type("Usage", (), {"free": 100 << 30})(),
    )
    observed = capture.resources(config, admission=True)
    assert set(observed) == {
        "gpu", "host_memory", "processes", "own_bytes", "free_disk_bytes", "unix"
    }
    assert observed["processes"] == []
    assert observed["free_disk_bytes"] == 100 << 30


def test_disk_guard_uses_serialization_cap(monkeypatch, tmp_path):
    class Usage:
        free = 30 << 30

    monkeypatch.setattr(capture.shutil, "disk_usage", lambda _: Usage())
    with pytest.raises(capture.CaptureError, match="serialization cap"):
        capture.disk_guard(tmp_path, 1 << 30, 1, 1 << 30)
