from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "build_capture_runtime.py"
CAMPAIGN = HERE.parent


def load(path: Path = DRIVER, name: str = "fresh_map_capture_builder_test") -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(subject: Any) -> dict[str, bytes]:
    return subject.build_capture_runtime(
        training_config_sha256="1" * 64,
        training_acceptance_sha256="2" * 64,
        training_result_sha256="3" * 64,
        training_physical_sha256="4" * 64,
    )


def compile_runtime(raw: bytes) -> ModuleType:
    module = ModuleType("derived_fresh_map_capture_runtime_test")
    module.__file__ = "/derived/capture_phase.py"
    exec(compile(raw, module.__file__, "exec"), module.__dict__)
    return module


def bound(raw: bytes, path: str) -> dict[str, Any]:
    return {"path": path, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def capture_contract(data: dict[str, Any]) -> dict[str, Any]:
    tokens = data["source_prefix_tokens_total"]
    raw_bytes = data["projected_source_capture_raw_bytes"]
    return {
        "total_cases": 64,
        "training_cases": 0,
        "dev_cases": 64,
        "reused_cases": 0,
        "new_cases": 64,
        "content_dtype": "float32",
        "source_only": True,
        "scored_tokens": 64,
        "total_source_tokens": tokens,
        "total_raw_bytes": raw_bytes,
        "new_source_tokens": tokens,
        "new_raw_bytes": raw_bytes,
        "dev_prefix_preprocessing_allowed": True,
        "dev_continuation_or_target_forward_allowed": False,
        "recipient_forward_allowed": False,
    }


def test_exact_accepted_builder_and_deterministic_runtime() -> None:
    subject = load()
    first, second = build(subject), build(subject)
    assert first == second
    assert (
        hashlib.sha256(subject.BASE_BUILDER.read_bytes()).hexdigest()
        == subject.BASE_BUILDER_SHA256
    )
    assert set(first) == {"capture_phase.py", "launch_capture.py"}
    assert subject.bindings(first) == {
        name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        for name, raw in sorted(first.items())
    }


def test_derivation_is_only_exact_declared_replacements() -> None:
    subject = load()
    derived = build(subject)
    base = subject._load_base_builder().build_capture_runtime(
        data_sha256=subject.BASE_DATA_SHA256,
        acceptance_sha256=subject.BASE_ACCEPTANCE_SHA256,
    )
    digests = {
        "training_config": "1" * 64,
        "training_acceptance": "2" * 64,
        "training_result": "3" * 64,
        "training_physical_closure": "4" * 64,
    }
    replacements = {
        "capture_phase.py": subject._capture_replacements(digests),
        "launch_capture.py": subject._launcher_replacements(),
    }
    for name in derived:
        restored = derived[name]
        for old, new, count in reversed(replacements[name]):
            restored = subject._replace(restored, new, old, count)
        assert restored == base[name]
        assert ast.dump(ast.parse(restored)) == ast.dump(ast.parse(base[name]))


def test_fresh_cohort_namespace_and_training_gate_are_exact() -> None:
    subject = load()
    runtime = build(subject)
    capture = runtime["capture_phase.py"].decode()
    launcher = runtime["launch_capture.py"].decode()
    assert "direct-map-quality" not in capture
    assert "feasibility" not in capture
    assert "qwen-granite-direct-map-quality-source" not in launcher
    assert capture.count("qwen-granite-fresh-map-initialization-source") == 16
    assert launcher.count("qwen-granite-fresh-map-initialization-source") == 3
    for value in (
        subject.TRAINING_ACCEPTANCE_SCHEMA,
        subject.TRAINING_ACCEPTANCE_VERDICT,
        subject.TRAINING_RESULT_SCHEMA,
        subject.TRAINING_PHYSICAL_SCHEMA,
        subject.TRAINING_PHYSICAL_VERDICT,
        subject.DATA_SHA256,
        subject.COHORT_ACCEPTANCE_SHA256,
        'accepted.get("metadata_files") != 39',
        'accepted.get("historical_tensor_files_statted") != 992',
        'result.get("teacher_use_cache") is not False',
        'physical.get("new_endpoint_files_hashed_by_collector") != 0',
    ):
        assert value in capture
    assert "/fresh-dev-capture-v1/attempt-v1" in capture
    assert "/fresh-dev-capture-v1" in launcher


def test_actual_frozen_cohort_replays_rows_without_tensor_access() -> None:
    subject = load()
    module = compile_runtime(build(subject)["capture_phase.py"])
    data = json.loads((CAMPAIGN / "cohort-v1/data-v1/cases-v1.json").read_bytes())
    acceptance = json.loads(
        (CAMPAIGN / "cohort-v1/cohort-independent-acceptance-v1.json").read_bytes()
    )
    config = {
        "capture": capture_contract(data),
        "tensor_budget": {
            "serialized_bytes_maximum": data["storage_projection"][
                "source_serialized_bytes_maximum"
            ]
        },
    }
    rows, ordered = module._rows(data, config)
    assert len(rows) == len(ordered) == 64
    assert acceptance["cohort"]["sha256"] == subject.DATA_SHA256
    assert data["tensor_values_read"] is False
    assert data["model_forward_performed"] is False
    assert data["gpu_used"] is False


def test_full_metadata_gate_accepts_only_future_accepted_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subject = load()
    data_raw = (CAMPAIGN / "cohort-v1/data-v1/cases-v1.json").read_bytes()
    cohort_raw = (
        CAMPAIGN / "cohort-v1/cohort-independent-acceptance-v1.json"
    ).read_bytes()
    proposal_raw = (CAMPAIGN / "PROPOSAL.md").read_bytes()
    proposal_review_raw = (
        CAMPAIGN / "proposal-independent-review-v1.json"
    ).read_bytes()
    data = json.loads(data_raw)
    false_flags = {
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
    }
    training_config_raw = b'{"schema":"future-training-config"}\n'
    training_config_sha256 = hashlib.sha256(training_config_raw).hexdigest()
    result = {
        "schema": subject.TRAINING_RESULT_SCHEMA,
        "config_sha256": training_config_sha256,
        "arms": [
            "fresh_normalized_depth",
            "fresh_evaluated_direct_primary_monotone_2ff7d727",
        ],
        "updates_per_arm": 960,
        "total_updates": 1920,
        "endpoints_written": 2,
        "new_endpoint_hashes": 2,
        "historical_tensor_files_hashed": 0,
        "strict_zero_arm_cleanups": 2,
        "strict_zero_initialization_cleanup": True,
        "teacher_use_cache": False,
        "native_prefix_content_used": False,
        "cache_mse_computed": False,
        "arm_results": {},
        **false_flags,
    }
    endpoint_stats = []
    for index, arm in enumerate(result["arms"]):
        endpoint_stat = {
            "path": f"/attempt/{arm}/adapter-endpoint-{arm}-00960.pt",
            "bytes": 1,
            "device": 1,
            "inode": index + 1,
            "mtime_ns": 1,
            "mode": 33188,
        }
        endpoint_stats.append(endpoint_stat)
        result["arm_results"][arm] = {
            "updates": 960,
            "optimizer_steps": 960,
            "strict_zero_cleanup": True,
            "endpoint": {
                "checkpoint": {"path": endpoint_stat["path"]},
                "checkpoint_stat_identity": endpoint_stat,
            },
        }
    result_raw = (json.dumps(result, sort_keys=True) + "\n").encode()
    physical = {
        "schema": subject.TRAINING_PHYSICAL_SCHEMA,
        "verdict": subject.TRAINING_PHYSICAL_VERDICT,
        "config": bound(training_config_raw, "/inputs/training-config.json"),
        "endpoint_stat_identities": endpoint_stats,
        "new_endpoint_files_statted": 2,
        "new_endpoint_files_hashed_by_collector": 0,
        "producer_endpoint_hash_receipts": 2,
        "historical_tensor_files_statted": 992,
        "historical_tensor_files_hashed": 0,
        "tensor_files_transported": 0,
        "contains_tensors": False,
        **false_flags,
    }
    physical_raw = (json.dumps(physical, sort_keys=True) + "\n").encode()
    acceptance = {
        "schema": subject.TRAINING_ACCEPTANCE_SCHEMA,
        "verdict": subject.TRAINING_ACCEPTANCE_VERDICT,
        "approved": True,
        "reviewed_by": "/root/local_probe_review",
        "config": bound(training_config_raw, "/inputs/training-config.json"),
        "result": bound(result_raw, "/inputs/training-result.json"),
        "physical_closure": bound(physical_raw, "/inputs/training-physical.json"),
        "raw_response": {"path": "/inputs/raw.json", "bytes": 1, "sha256": "5" * 64},
        "collector": {"path": "/inputs/collector.py", "bytes": 1, "sha256": "6" * 64},
        "metadata_files": 39,
        "historical_tensor_files_statted": 992,
        "historical_tensor_files_hashed": 0,
        "endpoints_written": 2,
        "total_updates": 1920,
        "strict_zero_cleanup": True,
        **false_flags,
    }
    acceptance_raw = (json.dumps(acceptance, sort_keys=True) + "\n").encode()
    module = compile_runtime(
        subject.build_capture_runtime(
            training_config_sha256=training_config_sha256,
            training_acceptance_sha256=hashlib.sha256(acceptance_raw).hexdigest(),
            training_result_sha256=hashlib.sha256(result_raw).hexdigest(),
            training_physical_sha256=hashlib.sha256(physical_raw).hexdigest(),
        )["capture_phase.py"]
    )
    raws = {
        "fresh_dev_cases": data_raw,
        "fresh_dev_acceptance": cohort_raw,
        "training_config": training_config_raw,
        "training_acceptance": acceptance_raw,
        "training_result": result_raw,
        "training_physical_closure": physical_raw,
        "manifest": b"{}\n",
        "proposal": proposal_raw,
        "proposal_review": proposal_review_raw,
    }
    config = {
        name: bound(
            raw, f"/inputs/{name}.json" if name != "proposal" else "/inputs/proposal.md"
        )
        for name, raw in raws.items()
    }
    config["code"] = {
        "driver": bound(b"driver", "/code/capture_phase.py"),
        "launcher": bound(b"launcher", "/code/launch_capture.py"),
    }
    config["capture"] = capture_contract(data)
    config["tensor_budget"] = {
        "serialized_bytes_maximum": data["storage_projection"][
            "source_serialized_bytes_maximum"
        ]
    }
    by_path = {
        record["path"]: (Path(record["path"]), raw)
        for name, raw in raws.items()
        for record in [config[name]]
    }
    by_path["/code/capture_phase.py"] = (Path("/code/capture_phase.py"), b"driver")
    by_path["/code/launch_capture.py"] = (Path("/code/launch_capture.py"), b"launcher")
    monkeypatch.setattr(
        module, "snapshot_metadata", lambda record: by_path[record["path"]]
    )
    loaded = module.load_inputs(config)
    assert loaded["ordered_ids"] == data["validation_ids"]
    broken = json.loads(acceptance_raw)
    broken["endpoints_written"] = 1
    broken_raw = (json.dumps(broken, sort_keys=True) + "\n").encode()
    config["training_acceptance"] = bound(broken_raw, "/inputs/broken-acceptance.json")
    by_path["/inputs/broken-acceptance.json"] = (
        Path("/inputs/broken-acceptance.json"),
        broken_raw,
    )
    module.FIXED_METADATA["training_acceptance"] = config["training_acceptance"][
        "sha256"
    ]
    with pytest.raises(module.CaptureError, match="paired training"):
        module.load_inputs(config)

    changed_result = json.loads(result_raw)
    changed_result["arm_results"][changed_result["arms"][0]]["endpoint"][
        "checkpoint_stat_identity"
    ]["inode"] = 999
    changed_result_raw = (json.dumps(changed_result, sort_keys=True) + "\n").encode()
    changed_acceptance = dict(acceptance)
    changed_acceptance["result"] = bound(
        changed_result_raw, "/inputs/changed-training-result.json"
    )
    changed_acceptance_raw = (
        json.dumps(changed_acceptance, sort_keys=True) + "\n"
    ).encode()
    config["training_result"] = changed_acceptance["result"]
    config["training_acceptance"] = bound(
        changed_acceptance_raw, "/inputs/changed-training-acceptance.json"
    )
    by_path["/inputs/changed-training-result.json"] = (
        Path("/inputs/changed-training-result.json"),
        changed_result_raw,
    )
    by_path["/inputs/changed-training-acceptance.json"] = (
        Path("/inputs/changed-training-acceptance.json"),
        changed_acceptance_raw,
    )
    module.FIXED_METADATA["training_result"] = config["training_result"]["sha256"]
    module.FIXED_METADATA["training_acceptance"] = config["training_acceptance"][
        "sha256"
    ]
    with pytest.raises(module.CaptureError, match="paired training"):
        module.load_inputs(config)


@pytest.mark.parametrize("value", ["", "g" * 64, "A" * 64, "a" * 63])
def test_invalid_future_digest_fails_before_derivation(value: str) -> None:
    subject = load()
    with pytest.raises(subject.BuildError, match="invalid training acceptance digest"):
        subject.build_capture_runtime(
            training_config_sha256="1" * 64,
            training_acceptance_sha256=value,
            training_result_sha256="3" * 64,
            training_physical_sha256="4" * 64,
        )


def test_accepted_builder_drift_fails_closed(tmp_path: Path) -> None:
    subject = load()
    replacement = tmp_path / "build_capture_runtime.py"
    replacement.write_bytes(subject.BASE_BUILDER.read_bytes() + b"\n")
    subject.BASE_BUILDER = replacement
    with pytest.raises(subject.BuildError, match="builder changed"):
        build(subject)
